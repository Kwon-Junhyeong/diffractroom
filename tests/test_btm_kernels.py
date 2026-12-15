"""Optional kernels for the second-order edge integral."""
import math

import numpy as np
import pytest

from diffractroom import Room, diffraction

torch = pytest.importorskip("torch")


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
    assert np.max(abs(field(name, dt) - ref)) <= tol * np.max(abs(ref))
    other = torch.float32 if dt == torch.float64 else torch.float64
    np.testing.assert_allclose(field(name, other), field("torch", other), rtol=1e-5, atol=1e-10)
