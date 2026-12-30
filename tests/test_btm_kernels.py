"""Optional kernels for edge integrals."""
import math

import numpy as np
import pytest

from diffractroom import Room, diffraction

torch = pytest.importorskip("torch")


def test_delayed_pair_spectrum():
    f = np.array([381.23, 1420.2, 4103.7, 7600.])
    dt = 1. / 96000
    t0 = torch.tensor([.027, .125], dtype=torch.float32)
    ir = torch.tensor([[1., 0.], [1., 0.]], dtype=torch.float32)
    bins = diffraction._PairBins(ir, t0, dt)
    expected = np.exp(-2j * np.pi * f * t0.numpy()[:, None]).sum(axis=0) / np.sinc(f * dt) ** 2
    for step in (1, 3, len(f)):
        total = torch.zeros(len(f), dtype=torch.complex64)
        diffraction._sweep_pairs(total, [(slice(0, 2), bins)], None, None, f, step, torch.float32, False)
        np.testing.assert_allclose(total.numpy(), expected, atol=4e-7, rtol=0)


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


@pytest.mark.parametrize("span", [1.e-8, .5, 1., 2.])
def test_low_frequency_taper(span):
    dz, _, u, taper = diffraction._edge_grid([63.], span, 5., torch.float64, "cpu", 333.)
    assert torch.all(u.abs() <= span)
    assert dz * taper.sum().item() == pytest.approx(1.8 * span, rel=1.e-12, abs=0.)


def test_beta_offset():
    pytest.importorskip("numba")
    from diffractroom._numba_btm import _beta_offset

    e = np.r_[0., np.geomspace(1e-300, 1e12, 257)]
    eta = np.log1p(e + np.sqrt(e * (e + 2)))
    expected = 2 * np.sinh(eta / 3) ** 2
    np.testing.assert_allclose([_beta_offset(x) for x in e], expected, rtol=1e-14, atol=0.)


def test_numba_cube_root_at_exponent_boundaries():
    pytest.importorskip("numba")
    from diffractroom._numba_btm import _cbrt_positive

    powers = np.ldexp(1., np.arange(1, 513))
    x = np.r_[1., powers, np.nextafter(powers, 0.), np.nextafter(powers, np.inf),
              np.geomspace(1., 8., 513)]
    np.testing.assert_allclose([_cbrt_positive(v) for v in x], np.cbrt(x), rtol=1e-15, atol=0.)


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


def test_wedge_transition(integral):
    device, name, dtype, _ = integral
    if name == "numba":
        from diffractroom._numba_btm import cot_transition
        atol, rtol = 1e-10, 1e-8
    else:
        from diffractroom._triton_btm import cot_transition
        atol, rtol = 1e-5, 1e-4

    # Span both ends of the transition table and both sides of a shadow boundary.
    k = torch.logspace(-6, 5, 257, device=device, dtype=dtype)
    offset = np.array([0., 1e-10, -1e-7, 2.99e-6, -3.01e-6, .01, -.01, 1.])
    phi = np.tile(np.pi + offset, 3)
    length = np.repeat([.001, .37, 180.], len(offset))
    sinb = np.linspace(.1, 1., len(phi))
    r0 = torch.linspace(-1., 1., len(phi), device=device, dtype=dtype)
    args = torch, k, phi, np.zeros_like(phi), length, sinb, r0, 1. - r0.abs()
    direct, reflected = diffraction.utd_D(*args, split=True)
    actual = diffraction.utd_D(*args, split=True, kernel=cot_transition)
    for value, expected in zip(actual, (direct, reflected)):
        torch.testing.assert_close(value, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("reverse", [False, True])
def test_uniform_band_transform(reverse):
    f = np.linspace(127.5, 2700., 2051)
    if reverse:
        f = f[::-1].copy()
    dt = 1 / (32 * f.max())
    t = torch.arange(731, dtype=torch.float64) * dt
    ft = torch.tensor(f)
    ir = torch.zeros((2, len(t)), dtype=torch.complex128)
    bins = [0, 175, 387, len(t) - 1]
    ir[:, bins] = torch.tensor([[1., 0., -.5, .25], [-.5, .1, .7, 1.]], dtype=ir.dtype)
    phase = diffraction._phases(ft, t, f, dt)
    assert isinstance(phase, diffraction._ZoomFFT)
    actual = diffraction._transform(ir, ft, t, phase).numpy()
    np.testing.assert_allclose(phase.apply(ir, budget=1024).numpy(), actual, atol=1e-12, rtol=1e-12)
    expected = ir.numpy()[:, bins] @ np.exp(-2j * np.pi * t.numpy()[bins, None] * f)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("count", [1, 13, 1025])
def test_real_time_bins_at_unordered_frequencies(count):
    f = np.resize([1300., 0., 371., 1300., 120.], count)
    dt = 1 / (32 * f.max())
    t = torch.arange(257, dtype=torch.float64) * dt
    ft = torch.tensor(f)
    ir = torch.zeros((3, len(t)), dtype=t.dtype)
    ir[0, 0], ir[1, -1], ir[2, 29], ir[2, 137] = 1., -1., .7, -.25
    expected = ir.numpy() @ np.exp(-2j * np.pi * t.numpy()[:, None] * f)
    for budget in (1024, 2 ** 24):
        phase = diffraction._phases(ft, t, f, dt, budget, real_trig=True)
        actual = diffraction._transform(ir, ft, t, phase, budget)
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-13, rtol=1e-13)


def test_uneven_frequency_spacing():
    f = np.linspace(300., 1500., 1200)
    f[521] += .0001
    dt = 1 / (32 * f.max())
    t = torch.arange(257, dtype=torch.float64) * dt
    ft = torch.tensor(f)
    ir = torch.zeros((1, len(t)), dtype=torch.complex128)
    ir[0, -1] = 1.
    for budget in (8192, 2 ** 24):
        phase = diffraction._phases(ft, t, f, dt, budget)
        actual = diffraction._transform(ir, ft, t, phase, budget).numpy()[0]
        np.testing.assert_allclose(actual, np.exp(-2j * np.pi * t[-1].item() * f), atol=1e-13, rtol=0.)


def test_shortest_edge_arrival(integral):
    device, name, dt, tol = integral
    pair = [.39, .2, .9, .2, 1.5, 1.2, 2., .3, 2.1, 1.] + [1.] * 4
    triple = [.19, .2, .2, .9, .2, 1.5, 1.2, 2., .4, 3.31, .3, 2.1, 1.] + [1.] * 6
    f = np.array([1000.])
    # A single midpoint on each edge gives the phase of the shortest path.
    phase = np.exp(2j * np.pi * f * np.hypot(1.49, 1.3) / 343.)
    for row, evaluate in [(pair, diffraction.btm2_weighted), (triple, diffraction.btm3_weighted)]:
        kernel = diffraction._btm_kernel(name, device, triple=row is triple)
        for backend in (None, kernel):
            result = evaluate([row], f, 1.e-8, device, None, dtype=dt, kernel=backend)
            value = result.cpu().numpy() * phase
            assert abs(value.imag[0]) < tol * abs(value.real[0])


def test_long_diffraction_sweep(integral):
    device, name, dt, _ = integral
    f = np.linspace(100., 1800., 4097)[::-1]
    pair = [[3., .2, 3., 1.4, 1.2, .8, 1.5 * math.pi, 0., math.pi + .2, .5, 1., 1., 1., 1.]]
    triple = [[.61, .13, .20, .49, 1., 1.12, 1.2, 2., .4, 3.31, .3, 2.1, .7, .9, .6, .8, .9, .4, .7]]
    for items, func in [(pair, diffraction.btm2_weighted), (triple, diffraction.btm3_weighted)]:
        kernel = diffraction._btm_kernel(name, device, triple=items is triple)
        options = dict(dtype=dt, kernel=kernel, grid_hz=f.max())
        sweep = func(items, f, 1., device, None, **options)
        selected = func(items, f[::64], 1., device, None, **options)
        assert selected.abs().max() > 0
        tol = 2.e-5 if dt == torch.float32 else 1.e-11
        assert (sweep[::64] - selected).abs().max() <= tol * selected.abs().max()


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


@pytest.mark.parametrize("depth", [0, 12])
def test_triton_pair_grid_with_outer_nodes(monkeypatch, depth):
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("triton")
    kernel = diffraction._btm_kernel("triton", "cuda")
    it = np.array([[.6, .2, .7, z, 1., .8, 1.5 * math.pi, 0., math.pi + .01, .5, 1., .6, .8, .4]
                   for z in (1., 1.2, 1., 1.)])
    order = np.array([1, 0, 1, 2])
    na, ca, _, ra = diffraction._pair_terms(it, 0, order)
    nb, cb, _, rb = diffraction._pair_terms(it, 1, order)
    span = .7
    dz, dtb, u, tap = diffraction._edge_grid([1000.], span, 8.5, torch.float32, "cuda")
    outer = diffraction._first_edge_grid(u, dz, span, 2, np.ones((4, 3)), np.full(4, .75))
    # Share one height grid, alternate inactive lines and include offsets smaller than a float32 ulp.
    steps = np.array([1.e-9, 1.e-9, 1., .008]), np.array([1., 1., .003, .002])
    on = tuple(a < dz for a in steps)
    t0, nloc = diffraction._bin_layout(it, 2, span, dtb, 1.85, 343., torch.float32)
    args = (it, (na, ca, nb, cb), steps, on, depth, u, tap, dz, dtb, span, 1.85, nloc,
            u.new_tensor(t0), 343.)
    opts = dict(excluded=np.column_stack((ra, rb)), outer=outer)
    expected = diffraction._btm2_block(*args, **opts)

    def unexpected(*args):
        pytest.fail("Triton should compute the line distances and weights during integration")

    monkeypatch.setattr(diffraction, "_line_grid", unexpected)
    actual = diffraction._btm2_fused(*args, kernel, **opts)
    for row, target in zip(actual, expected, strict=True):
        assert target.abs().max() > 0
        assert (row - target).abs().max() <= 1.e-3 * target.abs().max()


@pytest.mark.parametrize("paths", [1, 3])
def test_numba_split_edge(monkeypatch, paths):
    nb = pytest.importorskip("numba")
    items = [[3., .2, 3., 1.1 + .3 * i, 1.2, .8, 1.5 * math.pi, 0.,
              math.pi + .01, .5, 1., .6, .8, .4] for i in range(paths)]
    args = (items, np.array([250., 850., 1700.]), 1., "cpu")
    kernel = diffraction._btm_kernel("numba", "cpu")
    expected = diffraction.btm2_each(*args, lcut=6.7)
    monkeypatch.setattr(nb, "get_num_threads", lambda: 4)
    actual = diffraction.btm2_each(*args, lcut=6.7, kernel=kernel)
    assert expected.abs().sum(dim=1).min() > 0
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-14)


def test_numba_split_height_groups(monkeypatch):
    nb = pytest.importorskip("numba")
    items = [[r, .2, 3., z, 1.2, .8, 1.5 * math.pi, 0., math.pi + .01, .5, 1., .6, .8, .4]
             for r, heights in [(3., [1., -1., 2.]), (2.9, [1.4]), (3.1, [1.4, 1.1])]
             for z in heights]
    args = (items, np.array([200., 900., 1750.]), 1., "cpu")
    expected = diffraction.btm2_each(*args, lcut=6.5)
    kernel = diffraction._btm_kernel("numba", "cpu")
    monkeypatch.setattr(nb, "get_num_threads", lambda: 4)
    result = diffraction.btm2_each(*args, lcut=6.5, kernel=kernel)
    assert not expected[1].any()
    assert expected[[0, 2, 3, 4, 5]].abs().sum(dim=1).min() > 0
    torch.testing.assert_close(result, expected, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("limit", [3.2, 3.201, 3.35])
def test_numba_path_length_cut(limit):
    pytest.importorskip("numba")
    items = [[1.5, .2, 1.5, 1., 1., .8, 1.5 * math.pi, 0., math.pi + a, 1., 1., .3, .7, .1]
             for a in (.006, .9)]
    args = (items, np.array([125., 750., 1700.]), 1., "cpu")
    ref = diffraction.btm2_each(*args, lcut=limit)
    actual = diffraction.btm2_each(*args, kernel=diffraction._btm_kernel("numba", "cpu"), lcut=limit)
    torch.testing.assert_close(actual, ref, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("mid,rr,rise,shift", [(.2, 3., 2., -.35), (2., .001, -3., .1), (1., 1., 0., 0.)])
def test_numba_second_edge_interval(mid, rr, rise, shift):
    pytest.importorskip("numba")
    from diffractroom._numba_btm import _pair_interval

    m = 1.5
    v = np.sort(np.r_[np.linspace(-4., 4., 81), shift, rise, shift + mid * (rise - shift) / (mid + rr)])
    lengths = m + np.hypot(mid, v - shift) + np.hypot(rr, rise - v)
    for cut in [*lengths, math.inf]:
        lo, hi = _pair_interval(v, len(v), mid, rr, rise, shift, m, cut)
        inside = np.flatnonzero(lengths <= cut)
        assert 0 <= lo <= inside[0] <= inside[-1] < hi <= len(v)
    lo, hi = _pair_interval(v, len(v), mid, rr, rise, shift, m, lengths.min() + .01)
    assert 0 < lo < hi < len(v)


def test_numba_includes_path_at_exact_cut():
    pytest.importorskip("numba")
    # At equal heights of ±1/64 the outer legs are each exactly 1 + 2**-14.
    r = 1. - 2**-14
    length = 3. + 2**-13
    it = np.array([[r, 1., r, 1., 1., .8, 1.5 * math.pi, 0., math.pi + .9, 1., 1., .3, .7, .1]])
    span = 21 / 64
    dz, dtb, u, tap = diffraction._edge_grid([343. * 32 / 8.5], span, 8.5, torch.float64, "cpu")
    beta = (*diffraction._pair_terms(it, 0, None)[:2], *diffraction._pair_terms(it, 1, None)[:2])
    args = (it, beta, (None, None), (None, None), 0, u, tap, dz, dtb, span)
    tail = (4, torch.tensor([(2 * r + 1) / 343.], dtype=torch.float64), 343.)
    kernel = diffraction._btm_kernel("numba", "cpu")
    expected = diffraction._btm2_block(*args, length, *tail)
    assert expected.abs().sum() > 0
    below = diffraction._btm2_fused(*args, np.nextafter(length, 0.), *tail, kernel)
    assert not below.any()
    for cut in (length, np.nextafter(length, np.inf)):
        actual = diffraction._btm2_fused(*args, cut, *tail, kernel)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("radius", [.25, 1.e-6])
def test_numba_opposite_edge_slopes(radius):
    pytest.importorskip("numba")
    kernel = diffraction._btm_kernel("numba", "cpu")
    p = torch.ones((1, 26), dtype=torch.float64)
    p[0, :3] = radius
    u = p.new_tensor([[-1., 1.]])
    ir = p.new_zeros((1, 6))
    kernel(p, u, torch.ones_like(u), 1., 1., math.inf, ir, p.new_zeros(1), None, 1.)
    # Only the two paths with opposite offsets reach bins 4 and 5. Each
    # edge has four unit terms, two of which contribute to the excluded product.
    m = math.sqrt(radius ** 2 + 1.)
    leg = math.sqrt(radius ** 2 + 4.)
    e = (3 * radius) ** 2 / ((m * leg - 2 + radius ** 2) * radius ** 2)
    den = math.cosh(2 * math.acosh(1 + e) / 3)
    expected = 2 * (4 ** 2 - 2 ** 2) / (m * leg * m * den ** 2)
    assert ir[0, 4:].sum().item() == pytest.approx(expected, rel=1e-12, abs=0.)


@pytest.mark.parametrize("span", [.5, 2.])
def test_short_pair_integral(integral, span):
    device, name, dt, _ = integral
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    room = Room(occ, cell=.2, height=3.4, device=device, btm_kernel=name, use_numba=False,
                floor_ceiling_order=None, btm_span=span, btm_margin=0., max_reflections=0,
                diffraction_reflections=0, third_order=False, fourth_order=False)
    src, mic = [.4, 4.2, 1.4], [1.2, 4.2, 1.4]
    limit = room.first_arrival(src, mic)["length"] + .001
    paths = room.prepare(src, mic, lmax=limit)
    f = [65., 200., 360., 550.]
    # Polar quadrature in the two height offsets, with the radial limit set by the path length.
    ref = np.array([.00182225406192828 - .00407648452284702j, -.00411590821190163 + .00173136234694476j,
                    .00444778976179191 - .00039424898803420j, -.00425291981776054 + .00136045678176433j])
    expected = paths.estimate(f, dtype=dt)
    h, stats = paths.transfer(f, dtype=dt, profile=True, block_size=2, cache_bytes=expected["bin_cache_bytes"])
    assert stats["integration"] == expected["integration"]
    assert stats["cache_hits"] == 1
    assert stats["fallback"] == "length cutoff"
    np.testing.assert_allclose(h[0], ref, atol=0., rtol=.003)
    np.testing.assert_allclose(h[0], room.transfer(mic, src, f, dtype=dt, lmax=limit)[0], atol=1e-7)


def test_cut_grid_near_grazing():
    occ = np.zeros((80, 90))
    occ[30:, 30:32] = 1
    room = Room(occ, cell=.2, height=4.1, device="cpu", use_numba=False, floor_ceiling_order=None,
                btm_span=.5, btm_margin=0., max_reflections=0, diffraction_reflections=0,
                third_order=False, fourth_order=False)
    src = [6. - .28 / np.sqrt(2.), 6. + .28 / np.sqrt(2.), 1.4]
    angles = np.radians([87.689461, 87.689463, 89.5])
    mics = np.column_stack((6.4 + .28 * np.sin(angles), 6. + .28 * np.cos(angles), np.full(3, 1.4)))
    f = [65., 200., 360., 550.]
    paths = room.prepare(src, mics, lmax=.961)
    h = paths.transfer(f, channel_batch=3)
    # Magnitudes from radial integration up to the same length limit.
    np.testing.assert_allclose(abs(h[:, 0]), [.03709282024, .03709283109, .04884009], rtol=4e-4)
    backward = room.transfer(mics[-1], src, f, lmax=.961)
    np.testing.assert_allclose(h[-1], backward[0], rtol=4e-4)
    peak = 343. / (8.5 * .02)
    mic = [6.4 + .28 / np.sqrt(2.), src[1], 1.4]
    paths = room.prepare(src, mic, lmax=.98)
    low, high = (paths.transfer([65., peak + d])[0, 0] for d in (-1.e-5, 1.e-5))
    np.testing.assert_allclose(low, high, rtol=1e-7)


def test_cut_grid_mixed_rows(integral):
    device, name, dt, tol = integral
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    room = Room(occ, height=3.4, device=device, btm_kernel=name, use_numba=False, floor_ceiling_order=None,
                btm_span=1., btm_margin=0., max_reflections=1, match_reflection_order=True, xi=18.,
                diffraction_reflections=0, third_order=False, fourth_order=False)
    src = [.4, 4.2, 1.4]
    mics = [[1. + r / np.sqrt(2.), 4. + r / np.sqrt(2.), 1.5] for r in (.28, .21, .11)]
    f = [65., 200., 360., 550.]
    paths = room.prepare(src, mics, lmax=1.)
    work = paths.estimate(f, dtype=dt, channel_batch=3)
    a, stats = paths.transfer(f, dtype=dt, profile=True, block_size=2, channel_batch=3)
    assert stats["fallback"] == "length cutoff"
    assert stats["btm_blocks"][name] > 0
    assert stats["integration"] == work["integration"]
    assert stats["cache_hits"] > 0
    assert np.all(np.abs(a) > 0)
    np.testing.assert_allclose(a, paths.transfer(f, dtype=dt), rtol=tol, atol=tol * abs(a).max())


@pytest.mark.parametrize("depth", [0, 7, 42])
def test_numba_coincident_grid_points(depth):
    pytest.importorskip("numba")
    from diffractroom._numba_btm import _merge_line

    dz, span = 1 / 32, .5
    u = torch.arange(-span + dz / 2, span, dz, dtype=torch.float64)
    rows = u[None, :, None].expand(3, -1, -1).contiguous()
    # At u = dz / 2 the first point of each refinement coincides with u.
    steps = np.full(3, dz / 2)
    a, b = np.array([True, True, False]), np.array([True, False, True])
    lines = [(1.5 * rows, steps, a), (.5 * rows, steps, b)]
    v, (da, db), weight = diffraction._line_grid(u, rows, lines, depth, dz)
    weight *= diffraction._taper(v, span)
    off = diffraction._line_offsets(u, steps, torch.arange(depth, dtype=u.dtype), dz).numpy()
    centres = [line[..., 0].numpy() for line, _, _ in lines]
    keep = weight.numpy() != 0.
    result = [np.empty(v.shape[-1]) for _ in range(4)]
    for i, j in np.ndindex(keep.shape[:2]):
        count = _merge_line(u.numpy(), rows[i, j, 0].item(), centres[0][i, j], centres[1][i, j],
                            off[i], off[i], a[i], b[i], dz, span, *result)
        assert count == keep[i, j].sum()
        for got, ref in zip(result, (v, da, db, weight), strict=True):
            np.testing.assert_allclose(got[:count], ref.numpy()[i, j, keep[i, j]], rtol=1e-13, atol=1e-15)


def test_numba_uniform_grid(monkeypatch):
    pytest.importorskip("numba")
    items = [[3., .2, 3., z, 1.2, .8, 1.5 * math.pi, 0., math.pi + .8, gain, 1., 1., 1., .7]
             for z, gain in ((1.4, .5), (-1.4, -.3))]
    args = (items, np.array([250., 1000., 4000.]), .5, "cpu")
    expected = diffraction.btm2_each(*args, lcut=6.85)
    assert expected.abs().sum(dim=1).min() > 0

    def unexpected(*args):
        pytest.fail("the uniform grid should not need a two-dimensional mesh")

    monkeypatch.setattr(diffraction, "_line_grid", unexpected)
    actual = diffraction.btm2_each(*args, lcut=6.85, kernel=diffraction._btm_kernel("numba", "cpu"))
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-14)


def test_edge_integral_at_equal_wavelengths(integral):
    device, name, dt, tol = integral
    items = [[3., .2, 3., 1.4, 1.2, .8, 1.5 * math.pi, 0., 3.4, .5, 1., 1., 1., 1.]]
    f = np.array([250., 850., 1500.])
    expected = diffraction.btm2_each(items, f * (343. / 350.), 2., device, dtype=dt)
    actual = diffraction.btm2_each(items, f, 2., device, dtype=dt, sound_speed=350.,
                                    kernel=diffraction._btm_kernel(name, device))
    assert expected.abs().max() > 0
    assert (actual - expected).abs().max() <= tol * expected.abs().max()


def test_height_image_grids(integral, monkeypatch):
    device, name, dt, tol = integral
    items = [[3., .2, 3., z, 1.2, .8, 1.5 * math.pi, 0., math.pi + angle, gain, 1., 1., 1., .7]
             for angle in (.01, .04) for z, gain in ((1.4, .5), (-1.4, -.3), (3.6, .2))]
    args = (items, np.array([250., 850., 1500.]), 2., device)
    expected = diffraction.btm2_each(*args, dtype=dt)
    kernel = diffraction._btm_kernel(name, device)
    sizes = []
    original = diffraction._grid_rows

    def grid(*args):
        first, index = original(*args)
        sizes.append(len(first))
        return first, index

    monkeypatch.setattr(diffraction, "_grid_rows", grid)
    actual = diffraction.btm2_each(*args, dtype=dt, kernel=kernel)
    assert sizes == [2]
    for a, b in zip(actual, expected, strict=True):
        assert (a - b).abs().max() <= tol * b.abs().max()


@pytest.mark.parametrize("angle", [.8, 1.e-5])
def test_first_edge_blocks(angle, monkeypatch):
    rows = [[3., .2, 3., z, 1.2, .8, 1.5 * math.pi, 0., math.pi + angle, .5, 1., 1., 1., .7]
            for z in (1.4, -1.4)]
    f = np.array([250., 900., 1700.])

    def integrate(limit):
        monkeypatch.setattr(diffraction, "_TORCH_PAIR_POINTS", limit)
        stats = diffraction._IntegrationStats()
        token = diffraction._integration_stats.set(stats)
        try:
            result = diffraction.btm2_each(rows, f, 2., "cpu", dtype=torch.float64, lcut=7.)
        finally:
            diffraction._integration_stats.reset(token)
        return result, stats.grids["btm2"]

    full, grid = integrate(1 << 24)
    split, blocks = integrate(8192)
    assert blocks["rows"] == grid["rows"] == len(rows)
    assert blocks["points"] == grid["points"]
    assert blocks["max_block_points"] <= 8192 < grid["max_block_points"]
    assert full.abs().min() > 0.
    torch.testing.assert_close(split, full, atol=1.e-13, rtol=1.e-10)


def test_channel_refinement(integral):
    device, name, dt, tol = integral
    pi = math.pi
    items = [[3., .2, 3., 1.4, 1.2, .8, 1.5 * pi, 0., pi + x, .5, 1., 1., 1., 1.]
             for x in (.02, .04, 1e-5, .8, -.8)]
    f = np.array([300., 900., 1300.])
    options = dict(dtype=dt, kernel=diffraction._btm_kernel(name, device), chunk=3)
    ends = np.array([2, 2, 5])
    def evaluate(rows, **kw):
        return diffraction.btm2_weighted(rows, f, 2., device, None, **options, **kw).cpu().numpy()

    expected = np.stack([evaluate(items[:2]), np.zeros(len(f)), evaluate(items[2:])])
    actual = evaluate(items, channel_ends=ends)
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=1e-7 if name == "triton" else 1e-13)


def test_two_pairs_with_different_block_sizes(integral, monkeypatch):
    device, name, dt, tol = integral
    first = [[3., .2, 3., 1.4, 1.2, .8, 1.5 * math.pi, 0., math.pi + x, .5, 1., 1., 1., 1.]
             for x in (.02, .04, 1e-5, .8, -.8)]
    second = first[::-1]
    f = np.array([300., 900., 1300.])
    ends = np.array([2, 2, 5])
    opts = dict(dtype=dt, kernel=diffraction._btm_kernel(name, device), channel_ends=ends)
    a = diffraction.btm2_each(first, f, 2., device, chunk=2, lcut=6.4, **opts)
    b = diffraction.btm2_each(second, f, 2., device, chunk=3, **opts)
    scale = torch.arange(1, 6, device=device, dtype=dt)[:, None]
    expected = b * scale * a
    original = diffraction._btm2_items

    def blocks(items, f, span, device, dt, limit, ppw, chunk, *args, **kwargs):
        size = 2 if items is first else 3
        return original(items, f, span, device, dt, limit, ppw, size, *args, **kwargs)

    monkeypatch.setattr(diffraction, "_btm2_items", blocks)
    recorded = torch.zeros_like(a)
    total = diffraction.btm2_weighted(first, f, 2., device, lambda sl: scale[sl], lcut=6.4,
                                      second=second, record=recorded.__setitem__, **opts)
    assert torch.any(expected != 0)
    torch.testing.assert_close(recorded, expected, atol=0., rtol=tol)
    sums = torch.stack([expected[:2].sum(0), torch.zeros_like(a[0]), expected[2:].sum(0)])
    torch.testing.assert_close(total, sums, atol=1e-7 if name == "triton" else 1e-13, rtol=tol)

    def weights(sl, band):
        return scale[sl].expand(-1, len(f))[:, band]

    single = dict(dtype=dt, kernel=opts["kernel"], lcut=6.4, second=second)
    full = diffraction.btm2_weighted(first, f, 2., device, lambda sl: scale[sl], **single)
    split = diffraction.btm2_weighted(first, f, 2., device, weights, sweep=1, **single)
    torch.testing.assert_close(split, full, atol=1e-7 if name == "triton" else 1e-13, rtol=tol)


def test_overlapping_diffraction_peaks(integral):
    device, name, dt, tol = integral
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    opts = dict(cell=.2, height=3.4, device=device, max_reflections=0, diffraction_reflections=0, use_numba=False)
    src = [.24, 4.005, 1.45]
    mics = [[1.4, 4. + y, 1.95] for y in (-1e-6, 0., 1e-6)]
    paths = Room(occ, btm_kernel=name, **opts).prepare(src, mics, lmax=1.75)
    f = np.arange(200., 2400., 100.)
    data, stats = paths.transfer(f, dtype=dt, channel_batch=3, components=True, profile=True)
    assert stats["integration"] == paths.estimate(f, channel_batch=3)["integration"]
    assert stats["btm_blocks"][name] > 0
    single, double = data["d1"], data["d2"]
    # The second edge replaces the contribution lost as the first edge goes out of view.
    combined = single + double
    scale = np.linalg.norm(single[0] - single[2])
    assert np.linalg.norm(combined[0] - combined[2]) < .02 * scale
    assert np.linalg.norm(combined[0] + combined[2] - 2 * combined[1]) < .005 * scale
    ref = Room(occ, **opts).transfer(src, mics, f, lmax=1.75, components=True, dtype=dt)
    assert np.linalg.norm(double - ref["d2"]) <= tol * np.linalg.norm(ref["d2"])


def test_first_edge_refinement_during_motion(integral):
    device, name, dt, _ = integral
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    room = Room(occ, cell=.2, height=3.4, device=device, max_reflections=0, diffraction_reflections=0,
                use_numba=False, btm_kernel=name)
    # For equal legs the overlap spans one step at this frequency.
    width = math.hypot(.4, .04) * math.atan(.04 / .4)
    freq = room.sound_speed / (room.model.btm_ppw * width)
    response = []
    points = []
    for y in (4.04 - 1e-5, 4.04 + 1e-5):
        paths = room.prepare([.2, y, 1.45], [1.4, y, 1.95], lmax=1.75)
        h, stats = paths.transfer([freq], dtype=dt, profile=True)
        assert stats["integration"] == paths.estimate([freq])["integration"]
        points.append(stats["integration"]["btm2"]["points"])
        response.append(h)
    assert points[0] > points[1]
    assert np.linalg.norm(response[0] - response[1]) < .0005 * np.linalg.norm(response[0])


@pytest.mark.parametrize("x, y, receiver, peak", [
    (.54, 4.000001, 2.2, 500.), (.5775, 4.005, 1.4, 1000.),
    (.597, 4.005, 1.4, 1000.), (.52, 4.000001, 2.2, 2300.),
])
def test_short_source_leg_at_shadow_boundary(integral, x, y, receiver, peak):
    device, name, dt, _ = integral
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    room = Room(occ, cell=.2, height=3.4, device=device, max_reflections=0, diffraction_reflections=0,
                use_numba=False, btm_kernel=name)
    src, mic = [x, y, 1.45], [receiver, 4., 1.95]

    def pair(a, b):
        return room.transfer(a, b, [100., peak], lmax=2., dtype=dt, components=True)["d2"]

    forward, reverse = pair(src, mic), pair(mic, src)
    assert np.linalg.norm(forward - reverse) < .02 * np.linalg.norm(reverse)


def test_projected_edge_grids(integral):
    device, name, dt, tol = integral
    pi = math.pi
    rows = [[p, .4, 1.2, 1.45, 1.95, pi / 2 - angle, 1.5 * pi, 0., pi, .5] + [1.] * 4
            for p, angle in ((.08, 1.e-4), (.04, 2.e-4), (.05, 1.e-4), (.005, 1.2), (.003, 1.3))]
    f = np.array([100., 2300.])
    ref = diffraction.btm2_each(rows, f, 1., "cpu", dtype=torch.float64)
    kernel = diffraction._btm_kernel(name, device)
    result = diffraction.btm2_each(rows, f, 1., device, dtype=dt, kernel=kernel)
    for actual, expected in zip(result.cpu().numpy(), ref.numpy()):
        assert np.linalg.norm(actual - expected) <= tol * np.linalg.norm(expected)


@pytest.mark.parametrize("impedance", [False, True])
def test_reflection_orders_at_two_edges(integral, impedance):
    device, name, dt, tol = integral
    items = np.array([[.6, .13, .5, 1.2, 1.28, 1.2, 2., .4, 3.31, 1., .83, .42, .97, .92],
                      [.8, .17, .9, .7, .35, 1.8, 1., .65, 1.05, .5, .4, .51, .67, .24],
                      [1., .3, 1.1, 1.3, 1.4, .3, 1.97, .52, 1.32, 1., .84, .74, .69, .63]])
    f = np.array([200., 600., 1100.])
    if impedance:
        items = np.column_stack((items, np.tile([.82, .75, .89, .93], (len(items), 1))))
    opts = dict(face_order=np.array([1, 2, 0]), channel_ends=np.arange(1, 4))
    reference = diffraction.btm2_weighted(items, f, 1., "cpu", None, dtype=torch.float64, **opts)
    kernel = diffraction._btm_kernel(name, device)
    result = diffraction.btm2_weighted(items, f, 1., device, None, kernel=kernel, dtype=dt, **opts)
    np.testing.assert_allclose(result.cpu().numpy(), reference.numpy(), rtol=tol, atol=1e-7)


def test_fifth_order_pairs(integral):
    device, name, dt, tol = integral
    occ = np.zeros((25, 36), np.uint8)
    occ[:16, [8, 26]] = 1
    occ[8:, 17] = 1
    opts = dict(device=device, xi=18., max_reflections=0, diffraction_reflections=0, sound_speed=347.,
                shortest_fifth=True, btm_span=1., use_numba=False)
    s, mics = (.9, 1.3, 1.5), [(6.5, 3.7, .3), (6.6, 3.8, .3)]
    f = [200., 550., 1000.]
    ref = Room(occ, **opts).transfer(s, mics, f, lmax=10., dtype=dt, components=True)["d5"]
    paths = Room(occ, btm_kernel=name, **opts).prepare(s, mics, lmax=10.)
    work = paths.estimate(f, channel_batch=2)
    _, actual = paths.transfer(f, dtype=dt, profile=True, channel_batch=2)
    assert actual["integration"] == work["integration"]
    parts, info = paths.transfer(f, dtype=dt, components=True, profile=True, channel_batch=2, block_size=1)
    assert info["btm_blocks"][name] > 0 and info["cache_hits"] > 0
    assert np.any(ref) and np.max(abs(parts["d5"] - ref)) <= tol * np.max(abs(ref))
    gain = lambda d, hz: (.2 - .4j) * hz[None, :] / 1000.
    weighted = paths.transfer(f, dtype=dt, components=True, source_directivity=gain, channel_batch=2, block_size=1)
    np.testing.assert_allclose(weighted["d5"], ref * gain(None, np.array(f)), rtol=tol, atol=tol * np.max(abs(ref)))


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
        assert stats["integration"] == paths.estimate(args[2], dtype=precision)["integration"]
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


@pytest.mark.parametrize("limit", [None, 2.2])
def test_triple_integral(integral, limit):
    device, name, dt, tol = integral
    items = np.array([[.61, .13, .20, .49, 1., 1.12, 1.2, 2., .4, 3.31, .3, 2.1, .7, .9, .6, .8, .9, .4, .7],
                      [.56, .08, .11, .85, 1.3, .87, .7, 1.9, .3, 2.4, 0., math.pi - 2.e-5, .5] + [1.] * 6])
    f = np.array([220., 700., 1200.])
    opts = dict(lcut=limit, sound_speed=350., channel_ends=np.arange(1, 3))
    kernel = diffraction._btm_kernel(name, device, triple=True)
    ref = diffraction.btm3_weighted(items, f, .65, "cpu", dtype=torch.float64, **opts)
    actual = diffraction.btm3_weighted(items, f, .65, device, dtype=dt, kernel=kernel, **opts)
    for row, target in zip(actual.cpu().numpy(), ref.numpy()):
        assert np.max(abs(row - target)) < tol * np.max(abs(target))


def test_shadow_blend_with_mixed_channels(integral):
    device, name, dt, tol = integral
    occ = np.zeros((40, 20))
    occ[18:, :3] = 1
    occ[:21, 7:] = 1
    opts = dict(cell=.2, xi=2., use_numba=False, blend_shadow_boundaries=True, height=3.4,
                match_reflection_order=True, max_reflections=1, diffraction_reflections=0,
                floor_ceiling_order=None, third_order=False, fourth_order=False)
    src = [.24, 3.5, 1.7]
    mics = [[1.8, y, .65] for y in (4.5, 4.55, 4.25)]
    f = [90., 250., 510., 1000.]
    paths = Room(occ, device=device, btm_kernel=name, **opts).prepare(src, mics, lmax=2.23)
    ref = Room(occ, device="cpu", **opts).transfer(src, mics, f, lmax=2.23)
    data, stats = paths.transfer(f, dtype=dt, profile=True, channel_batch=3, block_size=2)
    assert stats["integration"] == paths.estimate(f, channel_batch=3)["integration"]
    assert stats["btm_blocks"][name] > 0
    assert np.max(abs(data - ref)) < tol * np.max(abs(ref))


@pytest.mark.parametrize("xi", [None, 18.])
def test_reflected_triple_blocks(integral, xi):
    device, name, dt, tol = integral
    occ = np.zeros((80, 84))
    occ[42:, 37:42] = 1
    occ[43:48, :37] = 1
    src = [.425, .68, 1.25]
    mics = [[1.175, .84 + dy, 1.25] for dy in (-1e-6, 1e-6)]
    opts = dict(cell=.02, device=device, use_numba=False, reflected_triples=True, btm_span=.5, btm_ppw=6, xi=xi)
    f = np.arange(300., 1201., 300.)
    paths = Room(occ, btm_kernel=name, **opts).prepare(src, mics, lmax=1.31)
    expected = paths.estimate(f, channel_batch=2)["integration"]
    for precision in (torch.float64, torch.float32):
        ref = Room(occ, **opts).transfer(src, mics, f, components=True, lmax=1.31, dtype=precision, channel_batch=2)
        data, stats = paths.transfer(f, components=True, profile=True, block_size=2, dtype=precision, channel_batch=2)
        used = name if precision == dt else "torch"
        assert stats["btm3_blocks"][used] > 0
        assert stats["fallback"] == (None if precision == dt else "precision")
        assert stats["integration"] == expected
        assert stats["cache_hits"] > 0
        error = np.max(abs(data["d3"] - ref["d3"]))
        assert error <= max(tol, 1.e-5) * np.max(abs(ref["d3"]))


def test_height_groups_respect_grid_and_row_limits():
    # The first plane has more images than a single output block can hold.
    counts = [13, 1, 3, 6, 1, 1, 3]
    plane = np.repeat(np.arange(len(counts)), counts)
    first = np.cumsum([0] + counts[:-1])
    blocks = list(diffraction._pair_blocks(len(plane), 6, first, 2))
    assert [i for start, n in blocks for i in range(start, start + n)] == list(range(len(plane)))
    for start, n in blocks:
        assert 0 < n <= 6
        assert len(np.unique(plane[start:start + n])) <= 2


def test_cached_pair_order_across_frequency_blocks(integral, monkeypatch):
    device, name, dt, tol = integral
    rows = np.array([[3., .2, 3., 1.4, 1.2, .8, 1.5 * math.pi, 0., math.pi + x, .5, 1., 1., 1., 1.]
                     for x in (-.8, -.0001, .8, .0001, .05)])
    f = np.array([250., 500., 1000., 1700.])
    opts = dict(dtype=dt, kernel=diffraction._btm_kernel(name, device), chunk=3, grid_hz=f[-1],
                channel_ends=np.array([2, len(rows)]))
    cache = diffraction._BinCache(1 << 20)

    def evaluate(freqs, cache=None):
        return diffraction.btm2_each(rows, freqs, 1., device, cache=cache, **opts)

    ref = evaluate(f)
    low = evaluate(f[:2], cache)
    size = cache.size
    assert 0 < size <= cache.limit and cache.hits == 0
    with monkeypatch.context() as patch:
        def unexpected(*args):
            pytest.fail("the cached batch already contains the edge integrals")

        patch.setattr(diffraction, "_pair_terms", unexpected)
        patch.setattr(diffraction, "_edge_offsets", unexpected)
        high = evaluate(f[2:], cache)
    torch.testing.assert_close(torch.cat([low, high], 1), ref, rtol=tol, atol=tol * ref.abs().max().item())
    assert cache.size == size and cache.hits > 1
    rows[0, 9] *= -1.
    changed = evaluate(f, cache)
    torch.testing.assert_close(changed[0], -ref[0], rtol=tol, atol=tol * ref.abs().max().item())
    assert cache.size > size


def test_cached_pairs_with_more_frequencies():
    items = [[1., .2, 1., 1.4, z, .8, 1.2, .4, 1.6, .5, 1., 1., 1., 1.]
             for z in np.linspace(.4, 1.4, 65)]
    f = np.linspace(100., 500., 4096)
    cache = diffraction._BinCache(1 << 20)
    sizes = []

    def evaluate(band):
        def record(sl, values):
            sizes.append(len(values))

        return diffraction.btm2_weighted(items, band, .5, "cpu", None, record=record, cache=cache)

    low = evaluate(f[[-1]])
    assert sizes == [len(items)]
    sizes.clear()
    full = evaluate(f)
    assert cache.hits > 0 and sum(sizes) == len(items) and len(sizes) > 1
    torch.testing.assert_close(full[-1:], low, rtol=1.e-10, atol=1.e-13)


def test_bins_take_priority_over_wall_factors():
    cache = diffraction._BinCache(128)
    angles = np.arange(4, dtype=float)

    def factors(x):
        return x + 1., x + 2.

    cache.face_terms(factors, angles)
    assert cache.size == 96
    bins = torch.zeros(10, dtype=torch.float64)
    key = (b"edge",)
    cache.put(key, bins)
    assert cache.get(key) is bins
    np.testing.assert_array_equal(cache.face_terms(factors, angles)[0], angles + 1.)
    assert cache.face_hits == 0
    assert cache.size == 84 and cache.peak == 96


def test_triple_bins():
    row = [3., .2, .2, 3., 1.4, 1.2, .8, 1.5 * math.pi, 0., 1.5 * math.pi, 0., 3.4, .25] + [1.] * 6
    items = [row, [2.5] + row[1:], [2.] + row[1:]]
    cache = diffraction._BinCache(1 << 20)

    def evaluate(freqs, cache=None):
        groups = diffraction._btm3_items(items, freqs, 1., "cpu", torch.float64, None, 8.5, group=2, cache=cache)
        return torch.cat([g for _, g in groups])

    ref = evaluate([100., 200., 300.])
    assert torch.all(ref.abs().sum(dim=1) > 0)
    shifted = diffraction.btm3_weighted(items, np.array([100., 200., 300.]) * (350. / 343.), 1., "cpu",
                                        sound_speed=350.)
    torch.testing.assert_close(shifted, ref.sum(0), rtol=1e-10, atol=1e-14)
    torch.testing.assert_close(evaluate([100., 300.], cache), ref[:, [0, 2]])
    torch.testing.assert_close(evaluate([200., 300.], cache), ref[:, 1:])
    assert cache.hits == 2
    torch.testing.assert_close(evaluate([200.], cache), evaluate([200.]))
    assert cache.hits == 2
