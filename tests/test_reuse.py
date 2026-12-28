"""Reuse of diffraction integrals and receiver-side paths."""
import pickle

import numpy as np
import pytest

from diffractroom import Room


def doorway(**kwargs):
    grid = np.ones((62, 62), np.uint8)
    grid[1:-1, 1:-1] = 0
    grid[30, 1:28] = grid[30, 33:-1] = 1
    return Room(grid, xi=18, device="cpu", use_numba=False, **kwargs)


SOURCE = (4.5, 4.5, 1.4)
MICS = [(3., 7.6, .2), (3.1, 7.6, .2), (3., 7.6, .2), (3.2, 7.6, .4)]


def test_bands_and_directional_gain():
    room = doorway(btm_grid_hz=800)
    paths = room.prepare(SOURCE, MICS, lmax=6, reuse=True)
    first, cold = paths.transfer([100., 400.], profile=True)
    band = [500., 700., 650.]
    def pattern(direction, freqs):
        return (direction[:, :1] + 1) * freqs[None, :] / 1000

    result, warm = paths.transfer(band, components=True, profile=True, source_directivity=pattern)
    reference = room.transfer(SOURCE, MICS, band, lmax=6, components=True, source_directivity=pattern)
    assert np.any(first) and np.any(reference["d2"])
    assert cold["peak_cache_bytes"] > 0
    assert warm["cache_hits"] > 0 and sum(warm["btm_blocks"].values()) == 0
    for key, values in reference.items():
        np.testing.assert_allclose(result[key], values, rtol=1e-10, atol=1e-12)
    for peak in (1100., 800.):
        f = [0., 250., peak]
        y = paths.transfer(f, channel_batch=2, block_size=2)
        np.testing.assert_allclose(y, room.transfer(SOURCE, MICS, f, lmax=6, channel_batch=2),
                                   rtol=1e-10, atol=1e-12)


def test_retained_size_and_pickle():
    room = doorway()
    with pytest.raises(ValueError, match="reuse"):
        room.prepare(SOURCE, MICS, reuse=1)
    paths = room.prepare(SOURCE, MICS[:1], lmax=6, reuse=True)
    f = [250., 500.]
    ref = paths.transfer(f)
    for p in (pickle.loads(pickle.dumps(paths)), paths):
        if p is paths:
            p.clear_cache()
        for limit, hit in [(65536, False), (65536, True), (1, False), (0, False), (65536, False)]:
            y, stats = p.transfer(f, profile=True, cache_bytes=limit)
            assert stats["peak_cache_bytes"] <= limit
            assert bool(stats["cache_hits"]) == hit
            np.testing.assert_array_equal(y, ref)


def test_receiver_legs_shared_only_within_call(monkeypatch):
    room = doorway(backend="numpy", double_diffraction="utd")
    src = [SOURCE, (4.6, 4.5, .8), (4.4, 4.5, .9)]
    original = room.model.pf.legs
    visits = []

    def count(*args, **kwargs):
        if kwargs.get("exclude_first") and not kwargs.get("exclude_last"):
            visits.append((tuple(args[0]), tuple(args[1])))
        return original(*args, **kwargs)

    monkeypatch.setattr(room.model.pf, "legs", count)
    opts = dict(fs=8000, duration=.04, lmax=6., fmax=1000.)
    ref = np.stack([room.rir(s, MICS, **opts) for s in src])
    n = len(visits)
    visits.clear()
    result = room.rirs(src, MICS, **opts)
    assert 0 < len(visits) < n
    np.testing.assert_array_equal(result, ref)


def test_receiver_legs_released_after_iteration(monkeypatch):
    import weakref

    from diffractroom.model import _ReceiverLegs

    room = doorway(backend="numpy", double_diffraction="utd")
    find = _ReceiverLegs.find
    seen = []

    def observe(legs, *args, **kwargs):
        seen.append(weakref.ref(legs))
        return find(legs, *args, **kwargs)

    monkeypatch.setattr(_ReceiverLegs, "find", observe)
    for exhaust in (True, False):
        responses = room.iter_rirs([SOURCE, (4.6, 4.5, .8)], MICS, fs=8000, duration=.04,
                                   lmax=6., fmax=1000.)
        first = next(responses)
        assert seen and seen[-1]() is not None
        if exhaust:
            list(responses)
        else:
            responses.close()
        assert first.any() and all(ref() is None for ref in seen)
        seen.clear()
