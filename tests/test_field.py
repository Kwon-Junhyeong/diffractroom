"""Array path correspondence and horizontal transfer functions."""

from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from diffractroom import C_SOUND, MicArray, PathOrder, Room, cardioid
from examples.scenes import door_grid


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_path_transfers_at_door(backend, monkeypatch):
    if backend == "torch":
        pytest.importorskip("torch")
    opts = dict(double_diffraction="utd") if backend == "numpy" else {}
    room = Room(door_grid(), device="cpu", backend=backend, use_numba=False, xi=18., **opts)
    source = (4.5, 4.5, 1.4)
    array = MicArray.square((6.775, 7.6, .2))
    f = [0., .5, 250., 500., 750., 1000.]
    parts = room.transfer(source, array, f, lmax=8., components=True)
    geometry = room.array_paths(source, array, lmax=8.)
    transfer = room.model.transfer

    def small_chunks(*args, **kwargs):
        return transfer(*args, chunk_elems=1, **kwargs)

    monkeypatch.setattr(room.model, "transfer", small_chunks)
    paths = room.path_transfers(source, array, f, lmax=8.)
    for p, g in zip(paths, geometry, strict=True):
        assert (p["kind"], p["events"]) == (g["kind"], g["events"])
        np.testing.assert_array_equal(p["present"], g["present"])
        assert p["transfer"].shape == (4, len(f))
        assert not p["transfer"][~p["present"]].any()
        assert not p["transfer"][:, :2].any()
    for kind, expected in parts.items():
        total = sum(p["transfer"] for p in paths if p["kind"] == kind)
        np.testing.assert_allclose(total, expected, atol=1e-13, rtol=1e-12)
    first = room.path_transfers(source, array.positions, f, lmax=8., limit=3)
    for p, q in zip(first, paths[:3], strict=True):
        assert p["events"] == q["events"]
        np.testing.assert_allclose(p["transfer"], q["transfer"])


def test_floor_and_ceiling_orders():
    room = Room(np.zeros((40, 40)), cell=.2, height=3., backend="numpy", double_diffraction="utd",
                floor_xi=5., ceiling_xi=12., max_reflections=0, floor_ceiling_order=1, use_numba=False)
    source = np.array([3., 3., 1.])
    mics = np.array([[4., 3., 1.5], [4., 3., 1.5], [7., 3., 2.]])
    f = np.array([0., 610., 230., 610.])
    paths = room.prepare(source, mics, lmax=7.)
    parts = paths.transfer_by_order(f)
    expected = {}
    for z, floor, ceiling in [(1., 0, 0), (-1., 1, 0), (5., 0, 1), (-5., 1, 1), (7., 1, 1)]:
        length = np.hypot(mics[:, 0] - 3., z - mics[:, 2])
        cosine = np.abs(z - mics[:, 2]) / length
        gain = ((5 * cosine - 1) / (5 * cosine + 1)) ** floor
        gain *= ((12 * cosine - 1) / (12 * cosine + 1)) ** ceiling
        gain[length > 7.] = 0.
        pressure = (gain / length)[:, None] * np.exp(-2j * np.pi * length[:, None] * f / C_SOUND)
        pressure[:, 0] = 0.
        key = PathOrder(0, 0, floor, ceiling)
        expected[key] = expected.get(key, 0.) + pressure
    assert parts.keys() == expected.keys()
    for key in parts:
        np.testing.assert_allclose(parts[key], expected[key], atol=1.e-13)
    np.testing.assert_allclose(sum(parts.values()), paths.transfer(f), atol=1.e-13)
    assert paths.transfer_by_order([0., .5]) == {}
    assert room.prepare(source, mics, lmax=.5).transfer_by_order(f) == {}


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_path_orders_at_door(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    opts = dict(double_diffraction="utd") if backend == "numpy" else {}
    room = Room(door_grid(), device="cpu", backend=backend, use_numba=False, xi=18., **opts)
    mics = [[6.77, 7.6, .2], [6.77, 7.6, .2], [6.82, 7.6, .4]]
    paths = room.prepare((4.5, 4.5, 1.4), mics, lmax=8.)
    f = [0., .5, 250., 750., 1000.]
    gains = dict(source_directivity=cardioid([1., 1., .3]),
                 receiver_directivity=[None, cardioid([0., 0., 1.]), None])
    orders = paths.transfer_by_order(f, **gains)
    assert any(key.diffractions and key.walls for key in orders)
    expected = {}
    for path in paths.path_transfers(f, **gains):
        events = [kind for kind, _ in path["events"]]
        key = events.count("corner"), events.count("wall")
        expected[key] = expected.get(key, 0.) + path["transfer"]
    for key, pressure in expected.items():
        actual = sum(v for k, v in orders.items() if k[:2] == key)
        np.testing.assert_allclose(actual, pressure, rtol=1.e-10, atol=1.e-12)
    np.testing.assert_allclose(sum(orders.values()), paths.transfer(f, **gains), rtol=1.e-10, atol=1.e-12)


def test_doorway_example(monkeypatch, capsys):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from examples import path_transfers

    path_transfers.main()
    rows = np.loadtxt(capsys.readouterr().out.splitlines()[2:])
    np.testing.assert_array_equal(rows[:, 0], [250., 500., 750., 1000.])
    assert rows.shape == (4, 5)
    assert rows[-1, -1] == -5.06


def test_doorway_response_after_frequency_changes():
    room = Room(door_grid(), device="cpu", use_numba=False)
    source = (4.5, 4.5, 1.4)
    array = MicArray.square((6.775, 7.6, .2))
    x, ix = np.unique(array.positions[:, 0], return_inverse=True)
    y, iy = np.unique(array.positions[:, 1], return_inverse=True)
    freqs = [250., 500., 750., 1000.]
    reference = room.transfer(source, array, freqs, lmax=8.).copy()
    assert np.isfinite(reference).all() and reference.any()
    other = [250., 500., 750., 1500.]
    fresh = Room(door_grid(), device="cpu", use_numba=False)
    expected = fresh.transfer(source, array, other, lmax=8.)
    assert np.isfinite(expected).all() and expected.any()
    changed = room.transfer(source, array, other, lmax=8.)
    np.testing.assert_allclose(changed, expected, atol=1e-13, rtol=1e-12)

    paths = room.path_transfers(source, array, freqs, lmax=8.)
    grid = room.transfer_grid(source, x, y, array.positions[0, 2], freqs, lmax=8.)
    repeated = room.transfer(source, array, freqs, lmax=8.)
    for result in (sum(p["transfer"] for p in paths), grid[iy, ix], repeated):
        np.testing.assert_allclose(result, reference, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_prepared_sweeps(backend, monkeypatch):
    opts = dict(double_diffraction="utd") if backend == "numpy" else {}
    room = Room(door_grid(), backend=backend, device="cpu", use_numba=False, **opts)
    source = np.array([4.5, 4.5, 1.4])
    array = MicArray.square((6.775, 7.6, .2))
    freqs = [750., 0., -1., 1000., 250., 750., 500.]
    reference = room.transfer(source, array, freqs, lmax=8., components=True)
    prepared = room.prepare(source, array, lmax=8.)
    source[:] = 0.
    array.positions[:] = 0.
    monkeypatch.setattr(room.model, "paths", lambda *a, **kw: pytest.fail("repeated search"))
    for bad in ([], [np.nan], [[1.]]):
        with pytest.raises(ValueError, match="freqs"):
            prepared.transfer(bad)
    for size in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="block_size"):
            prepared.transfer(freqs, block_size=size)
        with pytest.raises(ValueError, match="channel_batch"):
            prepared.transfer(freqs, channel_batch=size)
    for size in (-1, 1.5, True, None):
        with pytest.raises(ValueError, match="cache_bytes"):
            prepared.transfer(freqs, cache_bytes=size)
    with pytest.raises(ValueError, match="limit"):
        prepared.path_transfers(freqs, limit=0)
    work = prepared.estimate(freqs, components=True)
    assert work["frequencies"] == len(freqs) and work["max_frequency"] == max(freqs)
    assert work["integration"] == prepared.estimate([max(freqs)])["integration"]
    for bad in ([], [np.nan], [[100.]]):
        with pytest.raises(ValueError, match="freqs"):
            prepared.estimate(bad)
    with pytest.raises(ValueError, match="channel_batch"):
        prepared.estimate(freqs, channel_batch=0)
    actual, info = prepared.transfer(freqs, block_size=2, components=True, profile=True)
    assert work["output_bytes"] == info["output_bytes"]
    assert work["integration"] == info["integration"]
    batched = prepared.transfer(freqs, block_size=2, components=True, channel_batch=3)
    for k, expected in reference.items():
        np.testing.assert_allclose(batched[k], expected, atol=1e-12, rtol=1e-10)
    assert not prepared.transfer([0., .5], channel_batch=4).any()
    assert info["backend"] == backend and info["search"] == "python"
    assert info["output_bytes"] == sum(v.nbytes for v in reference.values())
    assert info["prepare_seconds"] >= 0 and info["transfer_seconds"] >= 0
    for k, expected in reference.items():
        np.testing.assert_allclose(actual[k], expected, atol=1e-12, rtol=1e-10)
    if backend == "numpy":
        assert info["cache_hits"] == info["peak_cache_bytes"] == 0
    else:
        assert info["cache_hits"] > 0
        for size in (0, 1):
            result, stats = prepared.transfer(freqs, block_size=2, profile=True, cache_bytes=size)
            np.testing.assert_allclose(result, sum(reference.values()), atol=1e-12, rtol=1e-10)
            assert stats["cache_hits"] == stats["peak_cache_bytes"] == 0
            assert stats["btm_blocks"]["torch"] > info["btm_blocks"]["torch"]
    paths = prepared.path_transfers(freqs)
    np.testing.assert_allclose(sum(p["transfer"] for p in paths), sum(reference.values()), atol=1e-12)
    np.testing.assert_allclose(prepared.transfer(freqs), sum(reference.values()), atol=1e-12)
    assert not prepared.transfer([0., -1.]).any()


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_prepared_coincident_microphones(backend, monkeypatch):
    if backend == "torch":
        pytest.importorskip("torch")
    occ = np.zeros((62, 62))
    occ[30:, 30] = 1
    room = Room(occ, cell=.2, max_reflections=0, diffraction_reflections=0, floor_ceiling_order=None,
                third_order=False, fourth_order=False, backend=backend, device="cpu", use_numba=False,
                double_diffraction="utd" if backend == "numpy" else "hybrid", btm_span=.4)
    src = [5.5, 6.2, 1.4]
    positions = np.array([[6.7, 6.2, 1.4], [6.7, 6.2, 1.42], [6.700001, 6.2, 1.4]])
    order = [0, 2, 0, 1, 1, 0, 2]
    f = [120., 180., 300., 500.]
    opts = dict(channel_batch=4, block_size=2)
    single = room.prepare(src, positions, lmax=1.3)
    expected = single.transfer(f, components=True, **opts)
    search = room._search
    calls = []

    def count(s, m, *args):
        calls.append(m)
        return search(s, m, *args)

    monkeypatch.setattr(room, "_search", count)
    paths = room.prepare(src, positions[order], lmax=1.3)
    np.testing.assert_equal(calls, room.to_grid(positions[[0, 2, 1]]))
    parts, info = paths.transfer(f, components=True, profile=True, **opts)
    for name in expected:
        np.testing.assert_allclose(parts[name], expected[name][order], atol=1e-12)
    np.testing.assert_allclose(paths.transfer(f), sum(expected.values())[order], atol=1e-12)
    assert info["channel_batches"] == 2
    work = paths.estimate(f, channel_batch=4, components=True)
    assert work["output_bytes"] == info["output_bytes"]
    assert work["integration"] == info["integration"]
    assert len(calls) == len(positions)


@pytest.mark.parametrize("single", [False, True])
def test_frequency_blocks_split_microphones_at_cache_limit(single):
    torch = pytest.importorskip("torch")
    dtype = torch.float32 if single else torch.float64
    occ = np.zeros((40, 20))
    occ[18:, :3] = 1
    occ[:21, 7:] = 1
    room = Room(occ, cell=.2, height=3.4, xi=18., device="cpu", use_numba=False, floor_ceiling_order=None,
                btm_span=.4, third_order=False, fourth_order=False, match_reflection_order=True,
                max_reflections=1, diffraction_reflections=0)
    mics = [[1.8, y, .65] for y in (4.26, 4.55, 4.25, 4.41)]
    paths = room.prepare([.24, 3.5, 1.7], mics, lmax=2.23)
    f = [250., 400., 660., 500., 0., 250.]
    full = paths.estimate(f, channel_batch=4, dtype=dtype)
    half = paths.estimate(f, channel_batch=2, dtype=dtype)
    limit = full["bin_cache_bytes"]
    assert limit > half["bin_cache_bytes"] > 0

    def pattern(directions, freqs):
        return (1. + directions[:, 0, None]) * np.exp(1j * .001 * freqs)

    opts = dict(dtype=dtype, source_directivity=pattern)
    ref = paths.transfer(f, **opts)
    for size, batches in ((limit, 1), (limit - 1, 2), (half["bin_cache_bytes"], 2), (1, 1), (0, 1)):
        data, stats = paths.transfer(f, channel_batch=4, cache_bytes=size, profile=True, block_size=2, **opts)
        assert stats["channel_batches"] == batches
        assert stats["peak_cache_bytes"] <= size
        if size > 1:
            assert stats["cache_hits"] > 0
            assert stats["integration"]["btm2"]["points"] == full["integration"]["btm2"]["points"]
        else:
            assert stats["cache_hits"] == 0
        np.testing.assert_allclose(data, ref, atol=2e-6 if single else 1e-13)
    data, stats = paths.transfer(f, channel_batch=4, cache_bytes=130, profile=True, block_size=2, **opts)
    assert stats["channel_batches"] == 1 and not stats["cache_hits"]
    np.testing.assert_allclose(data, ref, atol=2e-6 if single else 1e-13)
    _, stats = paths.transfer([0., .5, 660., 0.], channel_batch=4, cache_bytes=limit - 1,
                              profile=True, block_size=1, **opts)
    assert stats["channel_batches"] == 1 and stats["peak_cache_bytes"] == 0


def test_frequency_blocks_share_integrals_with_partial_cache():
    pytest.importorskip("torch")
    room = Room(door_grid(), device="cpu", use_numba=False, xi=18., btm_span=.5, floor_ceiling_order=1)
    paths = room.prepare([4.5, 4.5, 1.4], [[3., 7.6, .2]] * 2, lmax=7.9)
    f = [0., .3, 93., 0., 613., 215., 1350., .8, 117., 117.]
    expected = paths.transfer(f, components=True)
    work = paths.estimate(f)
    points = work["integration"]["btm2"]["points"]
    limit = work["bin_cache_bytes"]
    assert points > 0 and limit > 0

    for size in (0, limit // 2, limit):
        parts, stats = paths.transfer(f, block_size=2, cache_bytes=size, profile=True, components=True)
        for key, ref in expected.items():
            np.testing.assert_allclose(parts[key], ref, atol=1e-13, rtol=1e-10)
        assert stats["peak_cache_bytes"] <= size
        # The first block is silent. The other four share one grid when caching is enabled.
        assert stats["integration"]["btm2"]["points"] == points * (1 if size else 4)
        if size == limit:
            assert stats["cache_hits"] > 0


def test_cache_empty_quadrature():
    pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    room = Room(occ, device="cpu", use_numba=False, floor_ceiling_order=None, btm_span=.5, btm_margin=0.,
                max_reflections=0, diffraction_reflections=0, third_order=False, fourth_order=False)
    src, mic = [.4, 4.2, 1.4], [1.2, 4.2, 1.4]
    paths = room.prepare(src, mic, lmax=room.first_arrival(src, mic)["length"])
    f = [65., 200., 360., 550.]
    work = paths.estimate(f)
    expected = paths.transfer(f)
    h, stats = paths.transfer(f, profile=True, block_size=1, cache_bytes=work["bin_cache_bytes"])
    assert stats["integration"] == work["integration"]
    assert stats["cache_hits"] == 3
    np.testing.assert_allclose(h, expected, atol=1.e-14)


def test_common_diffraction_grid():
    pytest.importorskip("torch")
    occ = np.zeros((80, 84))
    occ[42:, 37:42] = 1
    occ[43:48, :37] = 1
    s = [.425, .68, 1.25]
    m = [[1.175, .84 + dy, 1.25] for dy in (-1e-6, 1e-6)]
    opts = dict(cell=.02, btm_span=.5, btm_ppw=6, device="cpu", use_numba=False, reflected_triples=True)
    room = Room(occ, btm_grid_hz=1600., **opts)
    paths = room.prepare(s, m, lmax=1.31)
    f = [400., 250., 400., 0., 850.]
    sweep = Room(occ, **opts).prepare(s, m, lmax=1.31)
    expected = sweep.transfer(f + [1600.], components=True)
    work = paths.estimate(f, channel_batch=2)
    assert work["max_frequency"] == max(f) and work["grid_hz"] == 1600.
    assert paths.estimate([.2])["grid_hz"] is None
    assert paths.estimate([1800.])["grid_hz"] == 1800.
    assert all(a["points"] > 0 for a in work["integration"].values())
    data, stats = paths.transfer(f, channel_batch=2, components=True, profile=True)
    assert stats["grid_hz"] == 1600. and stats["integration"] == work["integration"]
    for kind in data:
        np.testing.assert_allclose(data[kind], expected[kind][:, :-1], atol=1e-12)
    values = sum(data.values())
    np.testing.assert_allclose(paths.transfer(f, block_size=1, cache_bytes=0), values, atol=1e-12)
    np.testing.assert_allclose(room.transfer(s, m, f, lmax=1.31), values, atol=1e-12)
    rows = paths.path_transfers(f)
    np.testing.assert_allclose(sum(row["transfer"] for row in rows), values, atol=1e-12)
    np.testing.assert_allclose(paths.transfer([1800.]), sweep.transfer([1800.]), atol=1e-12)


def test_frequency_views():
    pytest.importorskip("torch")
    occ = np.zeros((80, 84))
    occ[42:, 37:42] = 1
    occ[43:48, :37] = 1
    room = Room(occ, cell=.02, btm_span=.5, btm_ppw=6, device="cpu", use_numba=False, reflected_triples=True)
    s, m = [.425, .68, 1.25], [1.175, .840001, 1.25]
    paths = room.prepare(s, m, lmax=1.31)
    freq = np.array([250., 500., 1600.])
    column = np.zeros(3, dtype=[("channel", "i2"), ("frequency", "f8")])["frequency"]
    column[:] = freq
    for view in (freq[::-1], freq[::-1][:1], column):
        reference = paths.transfer(view.copy())
        for size in (None, 1, 2):
            value = paths.transfer(view, block_size=size)
            np.testing.assert_allclose(value, reference, atol=1e-12)
        rows = paths.path_transfers(view)
        np.testing.assert_allclose(sum(row["transfer"] for row in rows), reference, atol=1e-12)


def test_numeric_frequency_types():
    room = Room(door_grid(), backend="numpy", double_diffraction="utd", use_numba=False)
    paths = room.prepare([4.5, 4.5, 1.4], [3., 7.6, .2], lmax=8.)
    freqs = [250.5, 550.25]
    expected = paths.transfer(freqs)
    for values in (np.array(freqs, dtype=object), [Fraction(501, 2), Decimal("550.25")]):
        np.testing.assert_array_equal(paths.transfer(values), expected)


@pytest.mark.parametrize("bad", [np.array([250.+1j]), [True, 250.], np.array([250.+1j], dtype=object),
                                 np.ma.array([250., 500.], mask=[False, True]),
                                 [np.ma.masked, 500.], np.array([True, False])])
def test_invalid_frequency_values(bad):
    room = Room(door_grid(), backend="numpy", double_diffraction="utd", use_numba=False)
    s, m = [4.5, 4.5, 1.4], [3., 7.6, .2]
    paths = room.prepare(s, m, lmax=8.)
    for fn in (paths.estimate, paths.transfer, paths.path_transfers):
        with pytest.raises(ValueError, match="freqs"):
            fn(bad)
    with pytest.raises(ValueError, match="freqs"):
        room.model.transfer(bad, s, m, {})


def test_directivity_skips_frequencies_below_one_hz():
    room = Room(np.zeros((10, 10)), max_reflections=0, use_numba=False, backend="numpy", double_diffraction="utd")
    s, m = [.4, .4, 1.], [1.2, .4, 1.]
    paths = room.prepare(s, m, lmax=1.)
    freqs = np.array([0., 250., .5, 1., 500.])

    def pattern(d, f):
        assert np.all(f >= 1.)
        return (1. + 1j * f)[None, :]

    expected = paths.transfer(freqs) * (1. + 1j * freqs)
    for size in (None, 1, 2, 3):
        value = paths.transfer(freqs, block_size=size, source_directivity=pattern)
        np.testing.assert_allclose(value, expected, atol=1e-12)
    rows = paths.path_transfers(freqs, source_directivity=pattern)
    np.testing.assert_allclose(sum(row["transfer"] for row in rows), expected, atol=1e-12)


def test_reversed_directivity_gains():
    pytest.importorskip("torch")
    room = Room(np.zeros((10, 10)), device="cpu", use_numba=False, max_reflections=0)
    paths = room.prepare([.4, .4, 1.], [1.2, .4, 1.], lmax=1.)
    freqs = np.array([1000., 500., 250.])
    gains = np.array([.9 + .25j, .3 + .4j, .25 + .1j])

    def pattern(d, f):
        return np.interp(f[::-1], freqs[::-1], gains[::-1])[None, ::-1]

    expected = paths.transfer(freqs) * gains
    for size in (None, 1, 2):
        result = paths.transfer(freqs, block_size=size, source_directivity=pattern)
        np.testing.assert_allclose(result, expected, atol=1e-12)


def test_long_sweep_and_frequency_blocks():
    pytest.importorskip("torch")
    room = Room(door_grid(), device="cpu", use_numba=False, max_reflections=1)
    paths = room.prepare([4.5, 4.5, 1.4], [3., 7.6, .2], lmax=6.)
    f = np.linspace(100., 1500., 2049)
    response, stats = paths.transfer(f, profile=True, components=True)
    assert stats["transforms"]["zoom_fft"] > 0
    blocks, info = paths.transfer(f, profile=True, components=True, block_size=64)
    assert info["transforms"]["zoom_fft"] == 0
    assert info["transforms"]["direct"] > 0
    assert np.any(response["d2"])
    for key in response:
        np.testing.assert_allclose(blocks[key], response[key], rtol=1e-11, atol=1e-13)


def test_frequency_blocks_keep_the_requested_frequencies():
    pytest.importorskip("torch")
    room = Room(door_grid(), device="cpu", use_numba=False, max_reflections=1)
    paths = room.prepare([4.5, 4.5, 1.4], [3., 7.6, .2], lmax=8.)
    frequencies = [250., 400., 1000., 500.]
    seen = set()

    def pattern(directions, f):
        assert len(f) == 1
        seen.add(f[0])
        return np.ones(len(directions))

    actual = paths.transfer(frequencies, block_size=1, source_directivity=pattern)
    assert seen == set(frequencies)
    np.testing.assert_allclose(actual, paths.transfer(frequencies), atol=1e-12)


@pytest.mark.parametrize("bad", [True, "100", [400.], 0., .5, np.nan, np.inf, 3j, np.ma.masked])
def test_invalid_grid_frequency(bad):
    with pytest.raises(ValueError, match="btm_grid_hz"):
        Room(door_grid(), device="cpu", btm_grid_hz=bad)


@pytest.mark.parametrize("backend, reflection", [("numpy", "plane"), ("torch", "spherical")])
def test_wall_factors_across_frequency_blocks(backend, reflection):
    if backend == "torch":
        pytest.importorskip("torch")
    mode = "utd" if backend == "numpy" else "hybrid"
    room = Room(door_grid(), device="cpu", backend=backend, double_diffraction=mode, use_numba=False,
                xi=18., wall_reflection=reflection, max_reflections=1, match_reflection_order=True)
    paths = room.prepare([4.5, 4.5, 1.4], [[3., 7.6, .2], [3.1, 7.6, .2]], lmax=8.)
    f = [250., 600., 0., 500., 700.]
    expected = paths.transfer(f, components=True)
    for budget in (0, 1, 4096, 1 << 20):
        parts, stats = paths.transfer(f, components=True, channel_batch=2, block_size=1,
                                      cache_bytes=budget, profile=True)
        assert stats["peak_cache_bytes"] <= budget
        if budget <= 1:
            assert stats["face_cache_hits"] == 0
        if budget == 1 << 20:
            assert stats["face_cache_hits"] > 0
        for key in parts:
            np.testing.assert_allclose(parts[key], expected[key], rtol=1e-10, atol=1e-13)


def test_estimate_at_the_shortest_path():
    pytest.importorskip("torch")
    room = Room(door_grid(), device="cpu", use_numba=False, xi=18., match_reflection_order=True,
                max_reflections=1, btm_margin=0.)
    s, m = (4.5, 4.5, 1.4), (3., 7.6, .2)
    length = room.first_arrival(s, m)["length"]
    paths = room.prepare(s, m, lmax=length)
    for f in ([500.], [2000.]):
        work = paths.estimate(f)["integration"]
        _, stats = paths.transfer(f, profile=True)
        assert work["btm2"]["rows"] == 1
        assert stats["integration"] == work


def test_estimate_includes_refined_pairs_and_triples(monkeypatch):
    pytest.importorskip("torch")
    from diffractroom import diffraction

    occ = np.zeros((80, 84))
    occ[42:, 37:42] = 1
    occ[43:48, :37] = 1
    s = [.425, .68, 1.25]
    m = [[1.175, .84 + dy, 1.25] for dy in (-1e-6, 0., 1e-6)]
    room = Room(occ, cell=.02, xi=18., btm_span=.5, btm_ppw=6, device="cpu", use_numba=False,
                reflected_triples=True, match_reflection_order=True, max_reflections=2)
    paths = room.prepare(s, m, lmax=1.31)
    f = [500., 1000., 1500.]
    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            pytest.fail("estimate must not allocate integration grids")

        patch.setattr("diffractroom.impedance._table", unexpected)
        for name in ("_edge_grid", "_btm2_block", "_btm3_block"):
            patch.setattr(diffraction, name, unexpected)
        estimate = paths.estimate(f, channel_batch=3)
        low = paths.estimate([200., 500.], channel_batch=3)
    result, stats = paths.transfer(f, channel_batch=3, profile=True)
    assert estimate["output_bytes"] == result.nbytes
    assert estimate["integration"] == stats["integration"]
    for name in ("btm2", "btm3"):
        grid = estimate["integration"][name]
        assert grid["rows"] > 0
        assert 0 < grid["max_block_points"] <= grid["points"]
        assert low["integration"][name]["points"] < grid["points"]
    _, repeated = paths.transfer(f, channel_batch=3, block_size=1, cache_bytes=0, profile=True)
    for name, grid in estimate["integration"].items():
        assert repeated["integration"][name]["points"] == len(f) * grid["points"]


def test_prepared_length_limit_and_wall():
    room = Room(door_grid(), backend="numpy", double_diffraction="utd", use_numba=False)
    source = (4.5, 4.5, 1.4)
    with pytest.raises(ValueError, match="wall"):
        room.prepare(source, (4., 6., 1.))
    with pytest.raises(ValueError, match="coincides"):
        room.prepare(source, source)
    short = room.prepare(source, (3., 7.6, .2), lmax=1.)
    assert not short.transfer(500.).any()
    assert short.path_transfers(500.) == []


def test_four_corner_first_arrival():
    grid = np.ones((28, 46), dtype=np.uint8)
    grid[1:27, 1:44] = 0
    grid[1:16, 11:19] = grid[12:16, 19:35] = 1
    grid[1:4, 34] = grid[9:12, 34] = 1
    source, mic = (1.31, 1.31, 1.41), (4.275, 1.875, .21)
    for close in (False, True):
        room = Room(grid, device="cpu", use_numba=False, close_triples=close)
        arrival = room.first_arrival(source, mic)
        assert arrival["corners"] == 4
        assert bool(arrival["modelled"]) == close


@pytest.mark.parametrize("limit", [3., 12.])
def test_source_directivity_floor_and_ceiling(limit):
    room = Room(np.zeros((10, 10)), cell=1., height=3., max_reflections=0, floor_ceiling_order=1,
                backend="numpy", double_diffraction="utd", use_numba=False)
    s = np.array([5., 5., 1.])
    mics = np.array([[5., 5., 1.5], [6., 5., 1.5]])
    f = np.array([225., 330., 770.])

    def pattern(d, hz):
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.)
        return (1 + d[:, 2:3] + .2 * d[:, :1]) * (1 + .2j * hz / 1000)

    # Reflect the receivers instead of the source to get the outgoing directions.
    images = [1.5, -1.5, 4.5, -4.5, 7.5, -7.5, 10.5]
    expected = np.zeros((2, len(f)), complex)
    for i, (x, y, _) in enumerate(mics):
        for z in images:
            v = [x, y, z] - s
            length = np.linalg.norm(v)
            if length <= limit:
                gain = pattern(v[None, :] / length, f)[0]
                expected[i] += gain * np.exp(-2j * np.pi * f * length / C_SOUND) / length
    opts = dict(lmax=limit, source_directivity=pattern)
    np.testing.assert_allclose(room.transfer(s, mics, f, channel_batch=2, **opts), expected, atol=1e-13)
    np.testing.assert_allclose(room.transfer_grid(s, [5., 6.], [5.], 1.5, f, **opts)[0], expected, atol=1e-13)
    row, = room.path_transfers(s, mics, f, **opts)
    np.testing.assert_allclose(row["transfer"], expected, atol=1e-13)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_source_directivity_at_first_leg(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    opts = dict(double_diffraction="utd") if backend == "numpy" else {}
    room = Room(door_grid(), height=40., device="cpu", backend=backend, use_numba=False, xi=18., btm_span=.25, **opts)
    source = (4.5, 4.5, 20.)
    mics = MicArray.square((6.775, 7.6, 20.))
    f = np.array([500., 0., 250., 500.])
    paths = room.prepare(source, mics, lmax=12.)

    def pattern(d, hz):
        return .6 + .2 * d[:, :1] - .1 * d[:, 1:2] + .3j * d[:, 1:2] * hz / 500.

    full = paths.path_transfers(f)
    weighted = paths.path_transfers(f, source_directivity=pattern)
    assert any(p["kind"] != "spec" and p["events"][0][0] == "wall" for p in full)
    expected = np.zeros((len(mics), len(f)), complex)
    for p, q in zip(full, weighted, strict=True):
        mask = p["present"]
        delta = p["points"][mask, 1] - p["points"][mask, 0]
        assert (np.linalg.norm(delta, axis=1) > 0).all()
        d = delta / np.linalg.norm(delta, axis=1)[:, None]
        expected[mask] += pattern(d, f) * p["transfer"][mask]
        np.testing.assert_allclose(q["transfer"][mask], pattern(d, f) * p["transfer"][mask], atol=1e-13)
        assert not q["transfer"][~mask].any()
    for batch in (1, 4):
        h = paths.transfer(f, source_directivity=pattern, channel_batch=batch, block_size=2)
        np.testing.assert_allclose(h, expected, atol=1e-12, rtol=1e-9)
    np.testing.assert_allclose(paths.transfer(f), sum(p["transfer"] for p in full), atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_coincident_microphones_with_different_axes(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    options = dict(double_diffraction="utd") if backend == "numpy" else {}
    room = Room(np.zeros((8, 8)), cell=1., height=8., backend=backend, device="cpu", use_numba=False,
                floor_ceiling_order=None, max_reflections=0, **options)
    source = [1., 1., .5]
    mics = np.tile([4., 4., 1.5], (5, 1))
    f = np.array([500., 0., 700., 500.])
    axes = np.deg2rad([0., 45., 90., 135., 180.])
    patterns = [cardioid([np.cos(a), np.sin(a), 0.]) for a in axes]
    gains = .5 - 1.5 * (np.cos(axes) + np.sin(axes)) / np.sqrt(19.)
    distance = np.sqrt(19.)
    ref = gains[:, None] * np.exp(-2j * np.pi * distance * f / C_SOUND) / distance
    ref[:, 1] = 0
    opts = dict(lmax=5., receiver_directivity=patterns, channel_batch=5)
    np.testing.assert_allclose(room.transfer(source, mics, f, **opts), ref, atol=1e-13)
    p = room.prepare(source, mics, lmax=5.)
    for block in (1, 3, 4):
        values = p.transfer(f, receiver_directivity=patterns, block_size=block, channel_batch=3)
        np.testing.assert_allclose(values, ref, atol=1e-13)
    assert not p.transfer([0.], receiver_directivity=patterns).any()
    ir, paths = room.rir(source, mics, return_paths=True, fmax=2000, **opts)
    ref_ir = room.rir(source, mics[:1], lmax=5., fmax=2000)
    np.testing.assert_allclose(ir, ref_ir * gains[:, None], atol=1e-13)
    np.testing.assert_allclose(room.rirs([source], mics, fmax=2000, **opts)[0], ir, atol=1e-13)
    np.testing.assert_allclose(paths.transfer(f, receiver_directivity=patterns[::-1]), ref[::-1], atol=1e-13)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_shared_pattern_batches_distinct_receivers(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    opts = dict(double_diffraction="utd") if backend == "numpy" else {}
    room = Room(door_grid(), device="cpu", backend=backend, use_numba=False, xi=18., **opts)
    source = (4.5, 4.5, 1.4)
    mics = [(3., 7.6, .2), (4.3, 4.55, .2), (10., 9., .2), (6.4, 7.6, .2)]
    f = [0., 300., 470., 580.]

    def receive(d, hz):
        return (.3 + d[:, :1] + .2 * d[:, 2:3]) * (1 + 1j * hz / 800)

    kw = dict(receiver_directivity=receive, source_directivity=cardioid([.3, 1., 0.]), components=True)
    ref = room.transfer(source, mics, f, lmax=6., **kw)
    batch = room.transfer(source, mics, f, channel_batch=4, lmax=6., **kw)
    p = room.prepare(source, mics + [mics[0]], lmax=6.)
    actual, stats = p.transfer(f, channel_batch=4, block_size=2, profile=True, **kw)
    assert stats["channel_batches"] == 1
    assert np.any(ref["d2"]) and np.any(ref["spec"])
    for k, expected in ref.items():
        np.testing.assert_allclose(batch[k], expected, rtol=1.e-10, atol=1.e-13)
        np.testing.assert_allclose(actual[k], expected[[0, 1, 2, 3, 0]], rtol=1.e-10, atol=1.e-13)


def test_microphone_direction_at_each_height_image():
    room = Room(np.zeros((10, 10)), cell=1., height=3., max_reflections=0, floor_ceiling_order=1,
                backend="numpy", double_diffraction="utd", use_numba=False)
    source = np.array([5., 5., 1.])
    mics = np.array([[5., 5., 1.5], [6., 5., 1.5]])
    f = np.array([0., 330., 770.])

    def pattern(d, hz):
        assert (hz >= 1.).all()
        return (1 + d[:, 2:3] + .2 * d[:, :1]) * (1 + .2j * hz / 1000)

    expected = np.zeros((2, len(f)), complex)
    for z in [1., -1., 5., -5., 7., -7., 11.]:
        v = np.array([5., 5., z]) - mics
        length = np.linalg.norm(v, axis=1)[:, None]
        expected[:, 1:] += pattern(v / length, f[1:]) * np.exp(-2j * np.pi * f[1:] * length / C_SOUND) / length
    options = dict(receiver_directivity=pattern, lmax=12.)
    np.testing.assert_allclose(room.transfer(source, mics, f, **options), expected, atol=1e-13)
    np.testing.assert_allclose(room.transfer_grid(source, [5., 6.], [5.], 1.5, f, **options)[0], expected, atol=1e-13)
    row, = room.path_transfers(source, mics, f, **options)
    np.testing.assert_allclose(row["transfer"], expected, atol=1e-13)


def test_rotation_is_independent_of_microphone_order():
    room = Room(door_grid(), yaw=.7, device="cpu", use_numba=False)
    points = np.array([[6.775, 7.6, 1.4], [6.75, 7.5, 1.4], [6.775, 7.6, 1.4]])
    for transform in (room.to_world, room.to_grid):
        expected = np.stack([transform(p) for p in points])
        np.testing.assert_array_equal(transform(points), expected)
        np.testing.assert_array_equal(transform(points[[2, 0, 1]]), expected[[2, 0, 1]])
        np.testing.assert_array_equal(transform(points[:, :2]), expected[:, :2])
        points = expected


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_both_patterns_at_doorway(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    options = dict(double_diffraction="utd") if backend == "numpy" else {}
    room = Room(door_grid(), height=40., yaw=.7, device="cpu", backend=backend, use_numba=False,
                xi=18., btm_span=.25, **options)
    source = room.to_world([4.5, 4.5, 20.])
    mics = room.to_world([[6.775, 7.6, 20.], [6.75, 7.5, 20.], [6.775, 7.6, 20.]])
    f = np.array([500., 0., 250., 500.])
    paths = room.prepare(source, mics, lmax=12., reuse=True)
    send = cardioid([1., 0., 0.], alpha=.7)
    receive = [cardioid([0., -1., 0.], alpha=0.), None, lambda d, hz: d[:, :1] - .3j * hz / 500.]
    opts = dict(source_directivity=send, receiver_directivity=receive)
    plain = paths.path_transfers(f)
    rows = paths.path_transfers(f, **opts)
    assert any(p["kind"] == "d2" for p in rows)
    assert any(p["events"][-1][0] == "wall" for p in rows if p["events"])
    expected = np.zeros((len(mics), len(f)), complex)
    for p, row in zip(plain, rows, strict=True):
        for i in np.flatnonzero(p["present"]):
            pts = p["points"][i]
            u, v = pts[1] - pts[0], pts[-2] - pts[-1]
            tx = send((u / np.linalg.norm(u))[None], f)
            rx = 1 if receive[i] is None else receive[i]((v / np.linalg.norm(v))[None], f)
            target = (tx * rx * p["transfer"][i]).ravel()
            np.testing.assert_allclose(row["transfer"][i], target, atol=1e-12)
            expected[i] += target
    for block in (2, 4):
        actual, stats = paths.transfer(f, **opts, channel_batch=3, block_size=block, profile=True)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        assert stats["channel_batches"] == 2
    np.testing.assert_allclose(room.transfer(source, mics, f, lmax=12., **opts), expected, atol=1e-12)
    rotated = paths.transfer(f, source_directivity=send, receiver_directivity=receive[::-1])
    np.testing.assert_allclose(rotated, expected[::-1], atol=1e-12)


def test_receiver_pattern_inputs():
    room = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    p = room.prepare([3., 3., 1.], [[4., 3., 1.], [2., 3., 1.]], lmax=1.5)
    for axis in ([0, 0, 0], [1, 1], [1, np.nan, 0], [True, 0, 1], ["1", "0", "0"], [10**350, 0, 0]):
        with pytest.raises(ValueError, match="axis"):
            cardioid(axis)
    for alpha in (-.1, 1.1, np.inf, True):
        with pytest.raises(ValueError, match="alpha"):
            cardioid([1, 0, 0], alpha=alpha)
    for bad in ([], [None], [None, 2], lambda d, f: np.nan, lambda d, f: np.ones((3, 3))):
        with pytest.raises(ValueError, match="receiver_directivity"):
            p.transfer([500.], receiver_directivity=bad)


def test_fixed_microphone_patterns_across_sources():
    room = Room(np.zeros((8, 8)), cell=1., xi=18., backend="numpy", double_diffraction="utd", use_numba=False)
    sources = [(3., 3., 1.)] * 2
    mics = [(4., 3., 1.)] * 2
    patterns = [cardioid([1., 0., 0.]), None]
    kwargs = dict(fmax=2000, lmax=1.5, receiver_directivity=patterns)
    response = room.iter_rirs(sources, mics, **kwargs)
    h = next(response)
    assert not h[0].any() and h[1].any()
    patterns.reverse()
    np.testing.assert_array_equal(next(response), h)
    seed = np.random.SeedSequence(42)
    with pytest.raises(ValueError, match="receiver_directivity"):
        room.iter_rirs(sources, mics[:1], seed=seed, tail=True, **kwargs)
    assert seed.n_children_spawned == 0


def test_source_directivity_response_and_input():
    room = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    s = [3., 3., 1.]
    mics = [[4., 3., 1.], [2., 3., 1.]]
    opts = dict(lmax=1.5, fs=8000, duration=.02)
    ref = room.rir(s, mics, **opts)
    opts["source_directivity"] = lambda d, f: (1 + d[:, 0]) / 2
    expected = ref.copy()
    expected[1] = 0
    np.testing.assert_allclose(room.rir(s, mics, **opts, return_paths=True)[0], expected)
    np.testing.assert_allclose(room.rirs([s], mics, **opts)[0], expected)
    for bad in (1, lambda d, f: np.inf, lambda d, f: np.zeros((len(d), 3)), lambda d, f: "loud",
                lambda d, f: np.ma.array([[1., 0.]], mask=[[False, True]])):
        with pytest.raises(ValueError, match="source_directivity"):
            room.transfer(s, mics, [300., 800.], source_directivity=bad)


def test_direct_path_height_images():
    room = Room(np.zeros((10, 10)), cell=1., height=2.5, floor_ceiling_order=0, use_numba=False,
                backend="numpy", double_diffraction="utd")
    source, mics = (5., 5., 1.1), [(6., 5., .7)]
    f = np.array([250., 500.])
    path, = room.path_transfers(source, mics, f, lmax=4.)
    assert path["events"] == ()
    lengths = np.hypot(1., [.4, 1.8, 3.2])  # direct, floor, ceiling
    expected = sum(np.exp(-2j * np.pi * f * d / C_SOUND) / d for d in lengths)
    np.testing.assert_allclose(path["transfer"][0], expected, atol=1e-13)
    assert room.path_transfers(source, mics, f, lmax=1.) == []
    path, = room.path_transfers(source, mics, .5, lmax=4.)
    np.testing.assert_array_equal(path["transfer"], [[0j]])
    with pytest.raises(ValueError, match="freqs"):
        room.path_transfers(source, mics, [])
    with pytest.raises(ValueError, match="limit"):
        room.path_transfers(source, mics, f, limit=0)


def test_array_paths_across_shadow_boundary():
    room = Room(door_grid(), use_numba=False)
    source = (4.5, 4.5, 1.4)
    array = MicArray.square((6.775, 7.6, .2))
    paths = room.array_paths(source, array, lmax=8.)
    assert len({p["events"] for p in paths}) == len(paths)
    direct, = (p for p in paths if not p["events"])
    assert direct["present"].tolist() == [False, True, False, True]
    assert direct["points"].shape == (4, 2, 3)
    assert np.isnan(direct["points"][[0, 2]]).all()
    assert np.isnan(direct["length"][[0, 2]]).all()
    assert np.isnan(direct["delay"][[0, 2]]).all()
    for i, mic in enumerate(array.positions):
        expected = room.path_geometry(source, mic, lmax=8.)
        present = {p["events"]: p for p in paths if p["present"][i]}
        assert len(expected) == len(present)
        for path in expected:
            match = present[path["events"]]
            assert match["kind"] == path["kind"]
            assert match["delay"][i] == pytest.approx(path["length"] / C_SOUND)
            np.testing.assert_allclose(match["points"][i], path["points"])
    reversed_paths = room.array_paths(source, array.positions[::-1], limit=2, lmax=8.)
    for p, q in zip(paths[:2], reversed_paths, strict=True):
        assert p["events"] == q["events"]
        np.testing.assert_allclose(p["points"], q["points"][::-1])


def test_equal_length_paths_at_limit():
    grid = np.ones((10, 10), dtype=np.uint8)
    grid[1:-1, 1:-1] = 0
    grid[3:7, 4:6] = 1
    room = Room(grid, cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    source, mic = (2., 5., 1.), (8., 5., 1.)
    paths = room.path_geometry(source, mic, lmax=10.)
    assert paths[3]["length"] == paths[4]["length"]
    expected = sorted(paths, key=lambda p: (p["length"], p["events"]))[:4]
    single = room.path_geometry(source, mic, lmax=10., limit=4)
    array = room.array_paths(source, [mic], lmax=10., limit=4)
    responses = room.path_transfers(source, [mic], [500.], lmax=10., limit=4)
    for path, p, a, r in zip(expected, single, array, responses, strict=True):
        assert path["events"] == p["events"] == a["events"] == r["events"]
        np.testing.assert_allclose(p["points"], r["points"][0])


def test_array_paths_length_cut_and_limit():
    room = Room(np.zeros((10, 10)), cell=1., origin=(1., -2.), use_numba=False)
    src = (2., 0., 1.)
    mics = [(6., 0., 1.), (3., 0., 1.), (3., 0., 1.)]
    path, = room.array_paths(src, mics, lmax=2., limit=1)
    assert path["events"] == ()
    assert path["present"].tolist() == [False, True, True]
    np.testing.assert_allclose(path["length"], [np.nan, 1., 1.])
    assert room.array_paths(src, mics, lmax=.5) == []
    with pytest.raises(ValueError, match="limit"):
        room.array_paths(src, mics, limit=0)
    with pytest.raises(ValueError, match="coincides"):
        room.array_paths(src, [mics[0], src])


def test_channel_order_and_empty_paths(monkeypatch):
    room = Room(np.zeros((10, 10)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    src = (5., 5., 1.)
    mics = MicArray([(6., 5., .7), (1., 1., .7), (6., 5., .7), (6., 5., 1.2), (7., 6., 1.2)])
    f = [0., 120., 520.]
    expected = room.transfer(src, mics, f, lmax=4.)
    evaluate = room.model._transfer_channels
    sizes = []

    def one_row(freqs, zs, zr, channels, *args, **kw):
        sizes.append(len(channels))
        return evaluate(freqs, zs, zr, channels, *args, chunk_elems=len(freqs), **kw)

    monkeypatch.setattr(room.model, "_transfer_channels", one_row)
    actual = room.transfer(src, mics, f, lmax=4., channel_batch=8)
    assert sizes == [3, 2]
    assert not actual[1].any()
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    h = room.rir(src, mics, fs=4000, duration=.02, lmax=4.)
    batched, paths = room.rir(src, mics, fs=4000, duration=.02, lmax=4., channel_batch=3, return_paths=True)
    components = room.rir(src, mics, fs=4000, duration=.02, lmax=4., components=True)
    np.testing.assert_allclose(sum(components.values()), h, atol=1e-13)
    np.testing.assert_allclose(batched, h, atol=1e-13)
    np.testing.assert_allclose(paths.transfer(f, channel_batch=3), expected, atol=1e-13)


def test_microphone_mask_matches_individual_checks():
    occ = np.zeros((9, 8))
    occ[3:6, 4] = 1
    room = Room(occ, cell=.25, origin=(-.75, -.5), use_numba=False)
    x = .25 + np.array([0., -2e-6, -5e-7, .125, .25, .25 + 2e-6])
    y = [.25, .5, 1. + 5e-7, 1.25, 2.]
    z = [0., 1., room.height]
    points = np.stack(np.meshgrid(x, y, z), axis=-1).reshape(-1, 3)
    expected = [room.is_free(p) for p in points]
    np.testing.assert_array_equal(room._free_mask(room.to_grid(points)), expected)


@pytest.mark.parametrize("components", [False, True])
def test_stream_grid_rows(components, monkeypatch):
    room = Room(door_grid(), backend="numpy", double_diffraction="utd", use_numba=False)
    source = np.array([4.5, 4.5, 1.4])
    x, y = np.array([6., 4.5, 3., 3.]), np.array([7.6, 6.1, 4.5, -1.])
    f = np.array([600., 0., 330.])
    opts = dict(components=components, lmax=6., receiver_directivity=cardioid([1., 1., 0.]), channel_batch=3)
    expected = room.transfer_grid(source, x, y, 1.4, f, **opts)
    calls = []
    transfer = room._array_transfer

    def compute(*args, **kwargs):
        calls.append(1)
        return transfer(*args, **kwargs)

    monkeypatch.setattr(room, "_array_transfer", compute)
    with pytest.raises(ValueError, match="empty"):
        room.iter_transfer_grid(source, x, [], 1.4, f)
    rows = room.iter_transfer_grid(source, x, y, 1.4, f, **opts)
    assert not calls
    source[:], x[:], y[:], f[:] = 0., -1., -1., 0.
    first = next(rows)
    assert len(calls) == 1
    result = [first, *rows]
    assert len(calls) == 3
    if components:
        for k, values in expected.items():
            np.testing.assert_array_equal(np.stack([row[k] for row in result]), values)
    else:
        np.testing.assert_array_equal(np.stack(result), expected)
        assert np.isnan(result[-1]).all()
        assert np.isnan(result[2][1]).all()


def test_transfer_grid_matches_individual_microphones():
    room = Room(door_grid(), device="cpu", use_numba=False)
    src = (4.5, 4.5, 1.4)
    x, y, z = [6.8, 3., 6.], [7.6, 6.1], .2
    f = [250., 700.]
    grid = room.transfer_grid(src, x, y, z, f, lmax=8.)
    parts = room.transfer_grid(src, x, y, z, f, lmax=8., components=True, channel_batch=3)
    assert set(parts) == {"spec", "d1", "d2", "d3", "d4"}
    assert grid.shape == (2, 3, 2)
    np.testing.assert_allclose(sum(parts.values()), grid)
    assert np.isnan(grid[1, :2]).all()
    for j, yy in enumerate(y):
        for i, xx in enumerate(x):
            p = (xx, yy, z)
            if room.is_free(p):
                expected = room.transfer(src, p, f, lmax=8., components=True)
                for k in parts:
                    np.testing.assert_allclose(parts[k][j, i], expected[k][0], atol=1e-10)
            else:
                assert all(np.isnan(g[j, i]).all() for g in parts.values())


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("values", [
    np.ma.array([3., 3.5], mask=[False, True]), [3., 3.5j], [True, False], [True, 3.5],
    np.array([3., np.bool_(False)], object), ["3", "3.5"],
])
def test_invalid_grid_axis(axis, values):
    room = Room(door_grid(), device="cpu", backend="numpy", double_diffraction="utd")
    coords = dict(x=[3., 3.5], y=[7., 7.5])
    coords[axis] = values
    with pytest.raises(ValueError, match=axis):
        room.transfer_grid((4.5, 4.5, 1.4), **coords, z=.2, freqs=[250.])


def test_repeated_grid_coordinates():
    room = Room(door_grid(), device="cpu", backend="numpy", double_diffraction="utd")
    source = (4.5, 4.5, 1.4)
    for z in (True, np.bool_(True), np.array(True), "1.0"):
        with pytest.raises(ValueError, match="z"):
            room.transfer_grid(source, [3.], [7.], z, [250.])
    grid = room.transfer_grid(source, [Decimal("3"), Fraction(7, 2), 3.], [7.], .2, [250.])
    np.testing.assert_array_equal(grid[:, 0], grid[:, 2])


def test_transfer_grid_masks_and_zero():
    room = Room(np.zeros((4, 4)), cell=1., origin=(-3., 5.), use_numba=False)
    src = (-2., 6., 1.)
    grid = room.transfer_grid(src, [-3., -2., 0.], [5., 6.], 1., 500., lmax=1.)
    assert grid.shape == (2, 3, 1)
    assert np.isnan(grid[0]).all() and np.isnan(grid[1, :2]).all()
    assert grid[1, 2, 0] == 0.
    for x, y, z, f in [([], [6.], 1., 500.), ([0.], [np.nan], 1., 500.), ([0.], [6.], 0., 500.),
                       ([0.], [6.], room.height, 500.), ([-3.], [5.], 1., []), ([-3.], [5.], 1., [np.nan])]:
        with pytest.raises(ValueError):
            room.transfer_grid(src, x, y, z, f)
