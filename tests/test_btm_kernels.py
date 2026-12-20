"""Optional kernels for the second-order edge integral."""
import math

import numpy as np
import pytest

from diffractroom import Room, diffraction

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.float16, torch.bfloat16, torch.complex64])
def test_transfer_precision(dtype):
    room = Room(np.zeros((6, 6)), cell=1., device="cpu", use_numba=False)
    source, mic = (1., 2., 1.), (4., 2., 1.)
    paths = room.prepare(source, mic, lmax=1.)
    with pytest.raises(ValueError, match="dtype"):
        room.transfer(source, mic, [500.], dtype=dtype)
    with pytest.raises(ValueError, match="dtype"):
        room.transfer_grid(source, [1.], [2.], 1., [500.], dtype=dtype)
    with pytest.raises(ValueError, match="dtype"):
        room.path_transfers(source, mic, [500.], lmax=1., dtype=dtype)
    with pytest.raises(ValueError, match="dtype"):
        room.rir(source, mic, fs=4000, dtype=dtype)
    with pytest.raises(ValueError, match="dtype"):
        paths.transfer([500.], dtype=dtype)
    with pytest.raises(ValueError, match="dtype"):
        paths.path_transfers([500.], dtype=dtype)
    with pytest.raises(ValueError, match="dtype"):
        room.model.transfer([0.], source, mic, {}, dtype=dtype)


def test_kernel_options():
    occ = np.zeros((4, 4))
    assert Room(occ).model.btm_kernel == "torch"
    with pytest.raises(ValueError, match="btm_kernel"):
        Room(occ, btm_kernel="other")
    with pytest.raises(ValueError, match="CUDA"):
        Room(occ, device="cpu", btm_kernel="triton")
    with pytest.raises(ValueError, match="cpu"):
        Room(occ, device="cuda", btm_kernel="numba")
    with pytest.raises(ValueError, match="double_diffraction"):
        Room(occ, double_diffraction="utd", btm_kernel="numba")


@pytest.fixture(params=["numba", "triton"])
def integral(request):
    if request.param == "numba":
        pytest.importorskip("numba")
        return "cpu", "numba", torch.float64, 1e-10
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("triton")
    return "cuda", "triton", torch.float32, 1e-3


@pytest.mark.parametrize("cut", [None, 6.4, 1.0])
def test_edge_grid(integral, cut):
    device, name, dt, tol = integral
    pi = math.pi
    items = [[3., .2, 3., 1.4, 1.2, .8, 1.5 * pi, 0., pi + x, .5, 1., 1., 1., 1.]
             for x in (-.8, -1e-4, 0., 1e-4, .8)]
    items.append([2., 2., 3., 1.7, .2, 1., 1.2, 1., 1.3, .8, .2, .6, .8, .4])
    items.append(items[0][:9] + [0.] + items[0][10:])
    args = (items, np.array([500., 1000., 1700.]), 2., device)
    ref = diffraction.btm2_each(*args, dtype=dt, lcut=cut)
    kernel = diffraction._btm_kernel(name, device)
    result = diffraction.btm2_each(*args, dtype=dt, lcut=cut, kernel=kernel)
    assert torch.isfinite(result).all()
    assert (result - ref).abs().max() <= tol * ref.abs().max()
    assert not result[-1].any()


def test_door(integral):
    device, name, dt, tol = integral
    occ = np.zeros((60, 60), np.uint8)
    occ[29, :27] = occ[29, 32:] = 1
    args = ((4.5, 4.5, 1.4), (3., 7.6, .2), np.array([300., 600., 1300.]))

    def field(kernel, dtype):
        room = Room(occ, device=device, xi=18., btm_kernel=kernel)
        return room.transfer(*args, dtype=dtype, components=True, lmax=8.)["d2"]

    ref = field("torch", dt)
    assert np.any(ref)
    actual = field(name, dt)
    assert np.max(abs(actual - ref)) <= tol * np.max(abs(ref))
    room = Room(occ, device=device, xi=18., btm_kernel=name)
    paths = room.path_transfers(args[0], [args[1]], args[2], dtype=dt, lmax=8.)
    total = sum(p["transfer"] for p in paths if p["kind"] == "d2")
    assert np.max(abs(total - actual)) <= 1e-5 * np.max(abs(actual))
    other = torch.float32 if dt == torch.float64 else torch.float64
    np.testing.assert_allclose(field(name, other), field("torch", other), rtol=1e-5, atol=1e-10)
    paths = room.prepare(args[0], args[1], lmax=8.)
    for precision, selected in ((dt, name), (other, "torch")):
        parts, stats = paths.transfer(args[2], components=True, dtype=precision, profile=True)
        assert stats["btm_blocks"][selected] > 0
        assert stats["fallback"] == (None if precision == dt else "precision")
        np.testing.assert_allclose(parts["d2"], field(name, precision), rtol=1e-5, atol=1e-10)

        split, info = paths.transfer(args[2], components=True, dtype=precision, block_size=1, profile=True)
        assert info["btm_blocks"] == stats["btm_blocks"]
        assert info["cache_hits"] >= 2 * stats["btm_blocks"][selected]
        assert info["fallback"] == stats["fallback"]
        assert 0 < info["peak_cache_bytes"] <= 32 << 20
        assert stats["cache_hits"] == stats["peak_cache_bytes"] == 0
        for key in parts:
            error = np.max(abs(split[key] - parts[key]))
            assert error <= max(tol, 1e-5) * np.max(abs(parts[key]))


def test_triple_bins():
    row = [3., .2, .2, 3., 1.4, 1.2, .8, 1.5 * math.pi, 0., 1.5 * math.pi, 0., 3.4, .25] + [1.] * 6
    items = [row, [2.5] + row[1:], [2.] + row[1:]]
    cache = diffraction._BinCache(1 << 20)

    def evaluate(freqs, cache=None):
        groups = diffraction._btm3_items(items, freqs, 1., "cpu", torch.float64, None, 8.5, group=2, cache=cache)
        return torch.cat([g for _, g in groups])

    ref = evaluate([100., 200., 300.])
    assert torch.all(ref.abs().sum(dim=1) > 0)
    torch.testing.assert_close(evaluate([100., 300.], cache), ref[:, [0, 2]])
    torch.testing.assert_close(evaluate([200., 300.], cache), ref[:, 1:])
    assert cache.hits == 2
    torch.testing.assert_close(evaluate([200.], cache), evaluate([200.]))
    assert cache.hits == 2
