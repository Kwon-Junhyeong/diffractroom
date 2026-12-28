import gc
import pickle
import threading
import time
import weakref
from concurrent.futures import wait

import numpy as np
import pytest
from scipy.signal import fftconvolve

from diffractroom import Auralizer, MicArray, ResponseGrid, Room

FS = 8000


def room():
    occ = np.ones((20, 30), np.uint8)
    occ[1:19, 1:29] = 0
    occ[1:12, 14] = 1                                     # Occluded source
    return Room(occ, cell=0.2, preset="fast", double_diffraction="utd", backend="numpy")


SRC = (1.5, 1.5, 1.4)
MICS = np.array([[4.5, 1.5, 0.2], [4.6, 1.5, 0.2]])


def test_static_blocks_equal_one_convolution():
    r = room()
    sig = np.random.default_rng(0).standard_normal(3000)
    aur = Auralizer(r, fs=FS, duration=0.05, fmax=2000)
    aur.set_array(MICS)
    aur.add_source("s", SRC, sig, loop=False)
    blocks = (1, 6, 256, 100, 512, 1000, 300)
    last = len(sig) + aur.n_rir - 1 - sum(blocks)
    out = np.concatenate([aur.step(n) for n in (*blocks, last)], axis=1)
    h = r.rir(SRC, MicArray(MICS), fs=FS, duration=0.05, fmax=2000)
    ref = np.stack([fftconvolve(sig, hm) for hm in h])
    assert np.allclose(out, ref, rtol=0, atol=1e-9 * np.abs(ref).max())
    assert aur.computed == 1


def test_moves_recompute_and_cache():
    r = room()
    aur = Auralizer(r, fs=FS, duration=0.05, tol=0.1, fmax=2000)
    aur.set_array(MICS)
    aur.add_source("s", SRC, np.ones(400))
    aur.step(200)
    aur.set_array(MICS + [0.05, 0, 0])
    aur.step(200)
    assert aur.computed == 1
    aur.set_array(MICS + [0.3, 0, 0])
    y = aur.step(200)
    assert aur.computed == 2 and np.all(np.isfinite(y))
    aur.set_array(MICS)
    aur.step(200)
    assert aur.computed == 2
    aur.move_source("s", (1.5, 2.0, 1.4))
    aur.step(200)
    assert aur.computed == 3


@pytest.mark.parametrize("moving_source", [False, True])
@pytest.mark.parametrize("mode", ["active", "preload", "interpolate", "no_cache"])
def test_short_move_across_a_wall(moving_source, mode):
    occ = np.zeros((70, 100), np.uint8)
    occ[:, 31] = 1
    r = Room(occ, cell=.03, double_diffraction="utd", backend="numpy", use_numba=False,
             max_reflections=0, diffraction_reflections=0)
    fixed, left, right = (.42, 1., 1.), (.929, 1., 1.), (.961, 1., 1.)
    opts = dict(fs=FS, duration=.02, fmax=2400., lmax=.7)
    assert not r.line_of_sight(left, right)
    assert r.first_arrival(fixed, right) is None
    with Auralizer(r, cache=0 if mode == "no_cache" else 4, interpolate=mode == "interpolate", **opts) as a:
        a.set_array(fixed if moving_source else left)
        a.add_source("s", left if moving_source else fixed, np.r_[1., np.zeros(159)])
        if mode == "preload":
            a.preload()
        else:
            assert a.step(160).any()
        if moving_source:
            a.move_source("s", right)
        else:
            a.set_array(right)
        a.step(160)
        assert not a.step(160).any()
        assert a.response("s")["position_error"] == 0


@pytest.mark.parametrize("moving_source", [False, True])
def test_pinch_in_rotated_response_grid(moving_source):
    occ = np.ones((10, 10), np.uint8)
    occ[1:5, 1:5] = occ[5:9, 5:9] = 0
    r = Room(occ, cell=.2, yaw=-np.pi / 4, double_diffraction="utd", backend="numpy", use_numba=False)
    centre = r.to_world([1., 1., 1.])
    fixed = r.to_world([.69, .69, 1.])
    target = centre + [.01, 0., 0.]
    x = centre[0] + np.array([-.045, .045])
    assert not r.corners.size and r.first_arrival(fixed, target) is None
    with Auralizer(r, fs=FS, duration=.02, fmax=2400., lmax=.7, interpolate=True) as a:
        a.set_array(fixed if moving_source else target)
        a.add_source("s", target if moving_source else fixed, np.r_[1., np.zeros(159)])
        if moving_source:
            a.preload_source_grid("s", x, centre[1], 1.)
        else:
            a.preload_grid("s", x, [centre[1], centre[1] + .01], 1.)
        assert not a.step(160).any()
        assert not a.response("s")["interpolated"]


@pytest.mark.parametrize("moving_source", [False, True])
@pytest.mark.parametrize("x", [np.arange(.7, 1.21, .05), [.9999, 1.09],
                               np.arange(.5, 1.2, .05, dtype=np.float32), [1.0001, 1.09]])
def test_response_grid_across_source(moving_source, x):
    occ = np.ones((16, 16), np.uint8)
    occ[1:-1, 1:-1] = 0
    r = Room(occ, cell=.2, double_diffraction="utd", backend="numpy", use_numba=False)
    fixed, target = [1., 1., 1.], [1.025, 1., 1.]
    src, mic = (target, fixed) if moving_source else (fixed, target)
    opts = dict(fs=FS, duration=.02, fmax=2000.)
    with Auralizer(r, interpolate=True, **opts) as a:
        a.set_array(mic)
        a.add_source("s", src, np.r_[1., np.zeros(159)])
        if moving_source:
            a.preload_source_grid("s", x, 1., 1.)
        else:
            a.preload_grid("s", x, [1., 1.05], 1.)
        np.testing.assert_allclose(a.step(160), r.rir(src, mic, **opts), atol=1e-12)
    almost = [np.nextafter(1., 2.), 1., 1.]
    with pytest.raises(ValueError, match="coincides"):
        r.rir(fixed, almost, **opts)
    with pytest.raises(ValueError, match="coincides"):
        r.first_arrival(fixed, almost)
    assert np.isnan(r.transfer_grid(fixed, [almost[0]], [1.], 1., [200.])).all()


@pytest.mark.parametrize("mode", ["route", "grid_and_route", "cache"])
def test_close_pass_by_one_microphone(mode):
    occ = np.ones((16, 16), np.uint8)
    occ[1:-1, 1:-1] = 0
    r = Room(occ, cell=.2, origin=(-1.6, -1.6), backend="numpy", double_diffraction="utd", use_numba=False)
    mics = [[.35, 0., 1.], [0., 0., 1.]]
    src = [.025, 0., 1.]
    route = [[1e-5, 0., 1.], [.05, 0., 1.]]
    opts = dict(fs=FS, duration=.02, fmax=2400., lmax=.7)
    with Auralizer(r, interpolate=mode != "cache", **opts) as a:
        a.set_array(mics)
        a.add_source("s", src, np.r_[1., np.zeros(159)])
        if mode == "cache":
            a.move_source("s", route[0])
            a.step(160)
            a.move_source("s", src)
            a.step(160)
        else:
            a.preload_source_route("s", route)
            if mode == "grid_and_route":
                a.preload_source_grid("s", [1e-5, .05], 0., 1.)
        np.testing.assert_allclose(a.step(160), r.rir(src, mics, **opts), atol=1e-11)


def test_crossfade_block():
    """The block in which the responses change is the old output faded out plus the new one faded in."""
    r = room()
    sig = np.random.default_rng(1).standard_normal(2000)
    a = Auralizer(r, fs=FS, duration=0.05, fmax=2000)
    a.set_array(MICS)
    a.add_source("s", SRC, sig, loop=False)
    a.step(400)
    a.set_array(MICS + [0.3, 0, 0])
    y = a.step(400)
    h0 = r.rir(SRC, MicArray(MICS), fs=FS, duration=0.05, fmax=2000)
    h1 = r.rir(SRC, MicArray(MICS + [0.3, 0, 0]), fs=FS, duration=0.05, fmax=2000)
    y0 = np.stack([fftconvolve(sig, hm)[400:800] for hm in h0])
    y1 = np.stack([fftconvolve(sig, hm)[400:800] for hm in h1])
    w = (np.arange(400) + 0.5) / 400
    assert np.allclose(y, y0 * (1 - w) + y1 * w, atol=1e-9 * np.abs(y0).max())


def test_mixed_source_blocks(monkeypatch):
    from diffractroom import stream

    # These block sizes give transform lengths 80 and 81 with the same number of bins.
    blocks = [17, 17, 18, 18, 18, 130, 17, 17]
    signals = np.random.default_rng(314).standard_normal((3, sum(blocks)))
    r = room()
    opts = dict(fs=FS, duration=64 / FS, fmax=2000)
    mics = np.array([[2.2, 1.4, 1.], [2.3, 1.4, 1.]])
    source = np.array([[1., 1., 1.], [1.2, 1.3, 1.], [1.45, 1.5, 1.]])
    poses = (source, source + [.25, 0., 0.])
    reference = []
    for positions in poses:
        h = [r.rir(pos, mics, **opts) for pos in positions]
        reference.append(np.array([[np.convolve(x, row) for row in ir] for x, ir in zip(signals, h, strict=True)]))
    transforms = []
    original = stream.rfft

    def record(x, length, **kwargs):
        if x.ndim == 2:
            transforms.append(length)
        return original(x, length, **kwargs)

    monkeypatch.setattr(stream, "rfft", record)
    with Auralizer(r, **opts) as player:
        player.set_array(mics)
        for i, x in enumerate(signals):
            player.add_source(i, source[i], x, loop=False)
        state = [0, 0, 0]
        start = 0
        for step, n in enumerate(blocks):
            previous = state.copy()
            if step in (1, 3, 7):
                i = {1: 1, 3: 0, 7: 2}[step]
                state[i] = 1
                player.move_source(i, poses[1][i])
            part = slice(start, start + n)
            w = (np.arange(n) + .5) / n
            expected = sum((1 - w) * reference[previous[i]][i, :, part] + w * reference[state[i]][i, :, part]
                           for i in range(3))
            transforms.clear()
            np.testing.assert_allclose(player.step(n), expected, atol=1e-12)
            if step == 1:
                assert transforms == [80]
            if step == 4:
                assert not transforms
            start += n


@pytest.mark.parametrize("first,last,freq", [(120, 123, 8000), (123, 120, 8000), (130, 134, 16000)])
def test_moving_arrival_and_fixed_reflection(first, last, freq):
    fs = 48000
    n = 512
    offset = 64
    t = np.arange(3 * n)
    tone = lambda x: np.sin(2 * np.pi * freq / fs * x)
    p = np.column_stack(((np.array([first, last]) - offset) * 343 / fs, np.ones((2, 2))))
    h = np.zeros((2, n))
    pulse = [.25, .5, .25]
    for row, delay in zip(h, [first, last]):
        row[delay:delay + len(pulse)] = pulse
        row[400] = -.2
    with Auralizer(fs=fs, duration=n / fs) as a:
        a.add_measured_source("x", (0., 1., 1.), tone(t), ResponseGrid(p, h), align=True,
                              time_offset=offset / fs, half_width=8 / fs, variable_delay=True)
        a.set_array(p[0])
        a.step(n)
        a.set_array(p[1])
        y = a.step(n)[0]
        steady = a.step(n)[0]
    delay = first + (last - first) * (np.arange(n) + .5) / n
    expected = sum(g * tone(t[n:2*n] - delay - j) for j, g in enumerate(pulse))
    expected -= .2 * tone(t[n:2*n] - 400)
    assert np.linalg.norm(y - expected) < .001 * np.linalg.norm(expected)
    np.testing.assert_allclose(steady, np.convolve(tone(t), h[1])[2*n:3*n], atol=1e-12)


@pytest.mark.parametrize("radius", [.2, 16.25, 96., 130.])
def test_variable_delay_array_matches_individual_playback(radius):
    fs = 48000
    rng = np.random.default_rng(749)
    delays = np.array([150., 153.125, 175.75, 202.5, 255., 348.25, 360.])
    p = np.column_stack((delays * 343 / fs, np.ones((len(delays), 2))))
    h = rng.normal(size=(len(p), 512))
    h[[2, 6]] = 0.
    grid = ResponseGrid(p, h)
    x = rng.normal(size=4096)
    # Opposite directions, one silent channel, one stationary microphone.
    first, last = p[[0, 5, 2, 4]], p[[1, 3, 6, 4]]

    def play(start, end):
        with Auralizer(fs=fs, duration=512 / fs) as player:
            player.add_measured_source("x", (0., 1., 1.), x, grid, align=True,
                                       variable_delay=True, half_width=radius / fs)
            player.set_array(start)
            player.step(512)
            blocks = []
            for pose, size in [(end, 128), (start, 1), (end, 519), (start, 1025)]:
                player.set_array(pose)
                blocks.append(player.step(size))
            return np.concatenate(blocks, axis=1)

    expected = np.vstack([play(a, b) for a, b in zip(first, last)])
    np.testing.assert_allclose(play(first, last), expected, rtol=1e-12, atol=1e-12)


def test_variable_delay_requires_alignment_and_preserves_causality():
    fs = 48000
    p = np.array([[.3, 1., 1.], [.4, 1., 1.], [.5, 1., 1.]])
    h = np.random.default_rng(97).standard_normal((3, 128))
    grid = ResponseGrid(p, h)
    signal = np.zeros(192)
    signal[-1] = 1.
    with Auralizer(fs=fs, duration=128 / fs) as a:
        a.set_array(p[0])
        with pytest.raises(ValueError, match="align=True"):
            a.add_measured_source("x", SRC, signal, grid, variable_delay=True)
        a.add_measured_source("x", (0., 1., 1.), signal, grid, align=True, variable_delay=True, half_width=16/fs)
        a.step(128)
        a.set_array(p[1])
        np.testing.assert_allclose(a.step(64)[0, :-1], 0., atol=1e-13)


@pytest.mark.parametrize("fs,speed", [(16000, 343.), (44100, 340.), (48000, 320.)])
def test_variable_delay_at_window_limits(fs, speed):
    length = 1024
    margin = 16 + .002 * fs
    delays = np.array([margin, length - 1 - margin, margin - 1.e-7, length - 1 - margin + 1.e-7])
    p = np.zeros((4, 3))
    p[:, 0] = delays * speed / fs
    h = np.eye(length)[np.rint(delays).astype(int)]
    with Auralizer(fs=fs, duration=length / fs) as player:
        grid = ResponseGrid(p, h, layout="scattered")
        player.add_measured_source("x", (0., 0., 0.), [1.], grid, sound_speed=speed,
                                   align=True, variable_delay=True)
        player.set_array(p[0])
        player.step(length)
        for invalid, valid in zip(p[2:], p[:2]):
            player.set_array(invalid)
            with pytest.raises(ValueError, match="16 samples"):
                player.step(64)
            player.set_array(valid)
            np.testing.assert_allclose(player.step(64), 1., atol=1.e-12)


@pytest.mark.parametrize("first", [1, 14, 490, 502])
def test_moving_pulse_near_recording_ends(first):
    fs = 48000
    delays = np.array([first, first + 3])
    p = np.column_stack((delays * 343 / fs, np.ones((2, 2))))
    h = np.eye(512)[delays] - np.eye(512)[delays + 6]
    x = np.sin(np.arange(2048) * (2 * np.pi / 6))
    src = (0., 1., 1.)
    with Auralizer(fs=fs, duration=512 / fs) as a:
        a.add_measured_source("x", src, x, ResponseGrid(p, h), align=True, variable_delay=True)
        a.set_array(p[0])
        with pytest.raises(ValueError, match="16 samples"):
            a.step(960)
    padded = np.pad(h, ((0, 0), (128, 128)))
    with Auralizer(fs=fs, duration=768 / fs) as a:
        a.add_measured_source("x", src, x, ResponseGrid(p, padded), align=True, variable_delay=True,
                              time_offset=128 / fs)
        a.set_array(p[0])
        a.step(960)
        a.set_array(p[1])
        np.testing.assert_allclose(a.step(512), 0., atol=1e-12)


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_precomputed_playback_tracks_motion_and_decay(layout):
    rng = np.random.default_rng(42)
    p = np.array([[1., 1., 1.], [2., 1., 1.], [3., 1., 1.]])
    grid = ResponseGrid(p, rng.normal(size=(3, 256)).astype("f"), layout=layout)
    signals = rng.normal(size=(2, 400))
    with Auralizer(fs=FS, duration=256 / FS) as a, Auralizer(fs=FS, duration=256 / FS) as b:
        for i, x in enumerate(signals):
            a.add_measured_source(i, SRC, x, grid, loop=False)
            b.add_measured_source(i, SRC, x, grid, loop=False, precompute=i == 0)
        for j, n in enumerate([128, 64, 256, 80, 180, 128]):
            q = p[:2] + [.25 * (j % 3), 0., 0.]
            a.set_array(q)
            b.set_array(q)
            if j == 1:
                b.set_array(q - [2., 0., 0.])
                with pytest.raises(ValueError):
                    b.step(n)
                b.set_array(q)
            np.testing.assert_allclose(a.step(n), b.step(n), atol=1e-12)
            for key in ("recording_indices", "microphones"):
                np.testing.assert_array_equal(a.response(0)[key], b.response(0)[key])
        assert b.estimate(128)["precomputed_bytes"] == 3 * (400 + 256 - 1) * 8
        assert b.estimate(128)["plan_bytes"] > 0
        b.remove_source(0)
        assert b.estimate(128)["plan_bytes"] == 0
        np.testing.assert_allclose(b.step(32), 0., atol=1e-12)


def test_precomputed_playback_validation_preserves_source():
    grid = ResponseGrid([SRC], np.eye(1, 32))
    with Auralizer(fs=FS, duration=32 / FS) as player:
        player.set_array(SRC)
        player.add_measured_source("x", SRC, [1.], grid)
        for opts in ({}, {"loop": False, "align": True}, {"loop": False, "max_bytes": 255}):
            with pytest.raises(ValueError, match="precompute"):
                player.add_measured_source("x", SRC, [0.], grid, precompute=True, **opts)
        np.testing.assert_allclose(player.step(32), 1., atol=1e-12)


@pytest.mark.parametrize("length", [16384, 16411, 48000])
def test_long_response_blocks_and_fades(length):
    blocks = [length + 5, 1, 32, 128, 128, 130, length // 16, length // 16 + 1, 960, 960, length]
    rng = np.random.default_rng(333)
    h = rng.normal(size=(2, 4, length)) / np.sqrt(length)
    signals = rng.normal(size=(2, sum(blocks)))
    points = np.array([[1. + .25 * i, .5, 1.] for i in range(4)])
    ref = np.array([sum(fftconvolve(x, row[i]) for x, row in zip(signals, h)) for i in range(4)])
    with Auralizer(fs=48000, duration=length / 48000, cache=0) as player:
        for i, (signal, rows) in enumerate(zip(signals, h)):
            player.add_measured_source(i, SRC, signal, ResponseGrid(points, rows), loop=False)
        previous = np.array([0, 1])
        start = 0
        for step, n in enumerate(blocks):
            current = (previous + (step % 3 != 0)) % len(points)
            player.set_array(points[current])
            samples = slice(start, start + n)
            w = (np.arange(n) + .5) / n
            expected = ref[previous, samples] * (1 - w) + ref[current, samples] * w
            np.testing.assert_allclose(player.step(n), expected, atol=2e-12)
            previous = current
            start += n


@pytest.mark.parametrize("length,n,channels", [(64, 18, 2), (64, 256, 1), (16411, 511, 2), (48000, 960, 12)])
def test_playback_estimate_matches_retained_arrays(length, n, channels):
    p = np.array([[1., .5, 1.]])
    grid = ResponseGrid(p, np.eye(1, length))
    with Auralizer(fs=48000, duration=length / 48000, cache=2) as player:
        with pytest.raises(ValueError, match="set_array"):
            player.estimate(n)
        player.set_array(np.repeat(p, channels, axis=0))
        assert player.estimate(n)["spectrum_bytes"] == 0
        for i in range(2):
            player.add_measured_source(i, SRC, [1., 2., 3.], grid, loop=False)
        before = player.estimate(n)
        assert before["block_seconds"] == n / 48000
        assert not player._recordings
        assert player.response(0) is None
        out = player.step(n)
        assert before["output_bytes"] == out.nbytes
        np.testing.assert_allclose(out[:, :3], np.tile([2., 4., 6.], (channels, 1)), atol=1e-12)
        assert before["response_bytes"] == player._src[0]["active"].response.h.nbytes
        assert before["full_cache_bytes"] == sum(r.h.nbytes for r in player._recordings.values())
        spectra = [s["spectrum"] for s in player._src.values() if s["spectrum"] is not None]
        assert before["spectrum_bytes"] == sum(s.nbytes for s in spectra)
        if spectra:
            bins = before["partitions"] * (before["fft_length"] // 2 + 1)
            assert spectra[0].size == channels * bins
        assert player.estimate(n) == before
        player.remove_source(1)
        assert player.estimate(n)["spectrum_bytes"] == before["spectrum_bytes"] // 2


def test_estimate_does_not_compute_a_room_response():
    with Auralizer(room(), fs=FS, duration=.05, cache=0) as player:
        player.set_array(MICS)
        player.add_source("s", SRC, [1.])
        for n in [0, -1, True, 1.5, np.nan]:
            with pytest.raises(ValueError, match="positive integer"):
                player.estimate(n)
        assert player.estimate(128)["full_cache_bytes"] == 0
        assert player.computed == 0
        assert player.response("s") is None


@pytest.mark.parametrize("cache", [0, 2])
def test_outgoing_samples_follow_cache_policy(cache):
    grid = ResponseGrid(MICS, np.eye(2, 16))
    with Auralizer(fs=FS, duration=.002, cache=cache) as player:
        player.add_measured_source("s", SRC, [1.], grid)
        player.set_array(MICS[0])
        player.step(8)
        outgoing = weakref.ref(player._src["s"]["active"].response.h)
        player.set_array(MICS[1])
        player.step(8)
        gc.collect()
        assert (outgoing() is None) == (cache == 0)
        previous = player.response("s", previous=True)
        np.testing.assert_array_equal(previous["recording_indices"], [0])
        np.testing.assert_array_equal(previous["microphones"], MICS[:1])
        player.set_array(MICS[0])
        np.testing.assert_allclose(player.step(8), 1., atol=1e-12)
        if cache:
            assert player._src["s"]["active"].response.h is outgoing()


def test_large_source_sum():
    p = [[1., 1.2, 1.3]]
    grid = ResponseGrid(p, [[1., 0.]])
    with Auralizer(fs=48000, duration=2 / 48000, cache=0) as player:
        player.set_array(p)
        for i in range(2):
            player.add_measured_source(i, SRC, [1e305], grid)
        np.testing.assert_allclose(player.step(1023), 2e305, rtol=1e-14)


def test_failed_output_keeps_playback_position():
    p = [[1., 1.2, 1.3]]
    with Auralizer(fs=FS, duration=2 / FS) as player:
        player.set_array(p)
        player.add_measured_source("dry", SRC, [1., 2., 3.], ResponseGrid(p, [[1., 0.]]))
        player.add_measured_source("loud", SRC, [1e308], ResponseGrid(p, [[4., 0.]]))
        with np.errstate(over="ignore", invalid="ignore"), pytest.raises(FloatingPointError, match="nonfinite"):
            player.step(1)
        player.remove_source("loud")
        np.testing.assert_allclose(player.step(2), [[1., 2.]], atol=1e-13)


def test_background_and_labels():
    r = room()
    r.rir(SRC, MicArray(MICS + [0.3, 0, 0]), fs=FS, duration=0.05, fmax=2000)
    aur = Auralizer(r, fs=FS, duration=0.05, fmax=2000, background=True)
    aur.set_array(MICS)
    aur.add_source("s", SRC, np.ones(400))
    got = False
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if np.abs(aur.step(80)).max() > 0:
            got = True
            break
        time.sleep(0.02)
    aur.close()
    assert got and aur.computed == 1
    lab = aur.labels()["s"]
    assert lab["corners"] >= 1 and -180 <= lab["azimuth"] <= 360


def test_closed_worker_drops_calls_not_started():
    from diffractroom.stream import _Worker
    gate, late = threading.Event(), []
    w = _Worker()
    first, second = w.submit(gate.wait, 30), w.submit(int)
    second.add_done_callback(lambda f: late.append(w.submit(int)))
    while not first.running():
        time.sleep(0.01)
    w.shutdown()
    assert second.cancelled() and late[0].cancelled() and first.running()
    gate.set()
    done, not_done = wait([first, second], timeout=10)
    assert not not_done and first.result() is True and w.submit(int).cancelled()


def test_unclosed_auralizer_ends_its_thread():
    before = set(threading.enumerate())
    aur = Auralizer(room(), fs=FS, duration=.01, lmax=1., background=True)
    new = set(threading.enumerate()) - before
    assert len(new) == 1
    aur.set_array(MICS)
    aur.add_source("s", SRC, np.zeros(400))
    aur.step(80)
    aur._src["s"]["pending"][0].result(timeout=10)
    del aur
    gc.collect()
    new.pop().join(timeout=10)
    assert set(threading.enumerate()) <= before


def test_context_waits_for_running_call():
    started = threading.Event()
    def task():
        started.set()
        time.sleep(.05)

    with pytest.raises(ValueError, match="negative"):
        with Auralizer(room(), fs=FS, background=True) as a:
            job = a._pool.submit(task)
            assert started.wait(timeout=5)
            a.set_array(MICS)
            a.step(-1)
    assert job.done() and job.result() is None


@pytest.mark.parametrize("cache", [0, 128])
def test_background_retry_keeps_completed_responses(cache, monkeypatch):
    r = room()
    r.rir((4., 1., 1.), MicArray(MICS), fs=FS, duration=.01, lmax=1.)
    calculate = r.rir

    def fail_one_source(pos, *args, **kwargs):
        if pos[1] == 1.5:
            raise RuntimeError("calculation failed")
        return calculate(pos, *args, **kwargs)

    monkeypatch.setattr(r, "rir", fail_one_source)
    with Auralizer(r, fs=FS, duration=.01, lmax=1., background=True, cache=cache) as a:
        a.set_array(MICS)
        for name, pos in zip("abc", [(4., 1., 1.), (4., 1.5, 1.), (4., 2., 1.)]):
            a.add_source(name, pos, np.zeros(1200), loop=False)
        a.step(320)
        a._src["c"]["pending"][0].result(timeout=10)
        with pytest.raises(RuntimeError, match="calculation failed"):
            a.step(320)
        a.move_source("b", (4., 1.4, 1.))
        a.step(320)
        for name in "ac":
            state = a.response(name)
            assert state["requested"] == 0 and state["applied"] == 320
        assert a.response("b") is None
        a._src["b"]["pending"][0].result(timeout=10)
        a.step(320)
        assert a.response("b")["requested"] == 320


@pytest.mark.parametrize("source,mic", [
    ((-1., 1., 1.), (4., 2., 1.)),
    ((4., 2., 1.), (4., 2., 1.)),
    ((4., 1., 1.), (4., 2., -.01)),
])
def test_background_rejects_invalid_first_block(source, mic):
    r = room()
    options = dict(fs=FS, duration=.02, fmax=1500., lmax=2.)
    good = (4., 1., 1.)
    with Auralizer(r, **options, background=True) as a:
        a.set_array(mic)
        a.add_source("first", good, [1.], loop=False)
        a.add_source("second", source, [1.], loop=False)
        with pytest.raises(ValueError):
            a.step(80)
        assert all(s["pending"] is None for s in a._src.values())
        a.set_array(MICS[:1])
        a.move_source("second", good)
        a.preload()
        reference = r.rir(good, MICS[:1], **options)
        assert np.any(reference)
        np.testing.assert_allclose(a.step(160), 2 * reference, atol=1e-12)
        assert a.response("first")["applied"] == a.response("second")["applied"] == 0


@pytest.mark.parametrize("track_paths", [False, True])
def test_nonfinite_response_is_not_cached(track_paths, monkeypatch):
    r = room()
    options = dict(fs=FS, duration=.02, fmax=1500., lmax=2.)
    pos = (4., 1., 1.)
    real = r.rir
    with Auralizer(r, **options, track_paths=track_paths) as a:
        a.set_array(MICS)
        a.add_source("s", pos, [1.], loop=False)
        bad = np.full((2, 160), np.nan)
        monkeypatch.setattr(r, "rir", lambda *args, **kw: (bad, None) if track_paths else bad)
        with pytest.raises(FloatingPointError, match="nonfinite"):
            a.preload()
        assert a.computed == 0
        monkeypatch.setattr(r, "rir", real)
        np.testing.assert_allclose(a.step(160), real(pos, MICS, **options), atol=1e-12)
        assert a.computed == 1


def test_retry_preserves_source_alignment():
    def render(retry):
        with Auralizer(room(), fs=FS, duration=.05, fmax=2000) as a:
            a.set_array(MICS)
            for i in range(3):
                a.add_source(i, SRC, np.arange(500.) + i, loop=i != 1)
            a.step(120)
            a.move_source(0, (1., 1., 1.4))
            if retry:
                a.move_source(1, (-1., 1., 1.4))
                with pytest.raises(ValueError):
                    a.step(320)
                assert a.response(0)["applied"] == 0
                a.move_source(1, SRC)
            h = a.step(320)
            assert a.response(0)["applied"] == 120
            return np.concatenate([h, a.step(160)], axis=1)

    np.testing.assert_array_equal(render(True), render(False))


def test_position_error_uses_last_rendered_block():
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    with Auralizer(r, fs=FS, duration=.02, tol=.1, lmax=2.) as a:
        a.add_source("s", (1., 3., 1.), [1.])
        a.set_array([(2., 3., 1.), (2., 4., 1.)])
        a.step(160)
        a.move_source("s", (1.01, 3., 1.))
        a.set_array([(2., 3., 1.), (2.03, 4.04, 1.)])
        a.step(160)
        assert a.response("s")["position_error"] == pytest.approx(.05)
        a.move_source("s", (1.5, 3., 1.))
        a.set_array([(2., 3., 1.), (-1., 4., 1.)])
        a.step(0)
        with pytest.raises(ValueError):
            a.step(160)
        assert a.response("s")["position_error"] == pytest.approx(.05)
        a.set_array([(2., 3., 1.), (2., 4., 1.)])
        a.step(160)
        assert a.response("s")["position_error"] == 0.
        assert a.response("s", previous=True)["position_error"] == pytest.approx(.5)


def test_invalid_arguments():
    r = room()
    for kw in (dict(cache=1), dict(tail=True)):
        with pytest.raises(ValueError, match="interpolation"):
            Auralizer(r, interpolate=True, **kw)
    for kw in (dict(tol=0.0), dict(cache=-1), dict(components=True)):
        with pytest.raises(ValueError):
            Auralizer(r, fs=FS, **kw)
    aur = Auralizer(r, fs=FS)
    aur.set_array(MICS)
    with pytest.raises(ValueError):
        aur.step(-1)
    for bad in (lambda: Auralizer(r, fs=FS, tol=float("nan")), lambda: aur.set_array(MICS * np.nan),
                lambda: aur.add_source("s", SRC, np.ones((2, 100))), lambda: aur.add_source("s", (1.0, np.inf, 1.0),
                                                                                         np.ones(100))):
        with pytest.raises(ValueError):
            bad()


@pytest.mark.parametrize("mode", ["active", "background", "interpolate", "preload", "cache"])
@pytest.mark.parametrize("src_x, mic_x, height, change", [
    (1., 2.99, 1., "receiver"),
    (2.99, 1., 1., "source"),
    (1., 1.01, 1., "collision"),
    (1., 2.99, .01, "floor"),
])
def test_reuse_checks_position(mode, src_x, mic_x, height, change):
    occ = np.zeros((8, 8), np.uint8)
    occ[3, 3] = 1
    r = Room(occ, cell=1., max_reflections=0, double_diffraction="utd", backend="numpy", use_numba=False)
    opts = dict(fs=FS, duration=.02, fmax=1800., lmax=4.)
    src = (src_x, 3.5, 1.)
    mic = (mic_x, 3.5, height)
    target = (3.01, 3.5, 1.) if change == "source" else src
    receiver = {"receiver": (3.01, 3.5, 1.), "collision": src, "floor": (mic_x, 3.5, -.01)}.get(change, mic)
    with pytest.raises(ValueError) as error:
        r.rir(target, receiver, **opts)
    pulse = np.r_[1., np.zeros(159)]
    with Auralizer(r, **opts, background=mode == "background", interpolate=mode == "interpolate") as a:
        a.set_array(mic)
        a.add_source("s", src, pulse)
        if mode in ("background", "preload", "cache"):
            a.preload()
        if mode not in ("preload", "cache"):
            a.step(160)
        a.set_array(receiver)
        a.move_source("s", target)
        with pytest.raises(ValueError) as actual:
            a.preload() if mode == "preload" else a.step(80)
        assert str(actual.value) == str(error.value)
        a.set_array(mic)
        a.move_source("s", src)
        np.testing.assert_allclose(a.step(160), r.rir(src, mic, **opts), atol=1e-12)
        assert a.computed == 1


def test_stream_rejects_invalid_sizes_and_preserves_signal():
    r = room()
    for options in (dict(fs=8000.5), dict(fs=0), dict(cache=1.5), dict(duration=0), dict(fs=FS, duration=1 / FS)):
        with pytest.raises(ValueError):
            Auralizer(r, **options)
    with Auralizer(r, fs=FS, duration=.02, fmax=1500., lmax=4.) as a:
        a.set_array(MICS)
        a.add_source("s", SRC, [1.], loop=False)
        for n in (-.5, 3.5, True, np.inf):
            with pytest.raises(ValueError):
                a.step(n)
        for value in (np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError):
                a.add_source("s", SRC, [value])
        expected = r.rir(SRC, MICS, fs=FS, duration=.02, fmax=1500., lmax=4.)
        assert np.any(expected)
        np.testing.assert_allclose(a.step(np.int64(160)), expected, atol=1e-12)


def test_empty_step_failed_position_and_context():
    r = room()
    with Auralizer(r, fs=FS, duration=0.05, fmax=2000, background=True) as aur:
        aur.set_array(MICS)
        assert aur.step(0).shape == (2, 0)
    assert aur._pool is None
    aur.add_source("s", SRC, np.ones(400))
    aur.step(100)
    aur.set_array(MICS + [0, 3.0, 0])
    for _ in range(2):
        with pytest.raises(ValueError):
            aur.step(100)
    aur.set_array(MICS)
    assert np.all(np.isfinite(aur.step(100))) and aur.computed == 1


def test_preload_first_block_and_cache_pose():
    r = room()
    with Auralizer(r, fs=FS, duration=.05, fmax=2000, background=True, track_paths=True) as a:
        a.add_source("s", SRC, np.ones(400))
        a.set_array(MICS)
        a.preload()
        assert a.response("s") is None and a.labels(applied=True)["s"] is None
        assert np.any(a.step(80)) and a.computed == 1
        first = a.response("s")
        assert first["requested"] == first["applied"] == 0
        assert first["paths"] is not None
        a.set_array(MICS + [.3, 0, 0])
        a.preload()
        a.step(80)
        assert a.response("s")["applied"] == 80
        assert a.response("s", previous=True)["paths"] is first["paths"]
        a.set_array(MICS + [.01, 0, 0])
        a.step(80)
        state = a.response("s")
        assert state["paths"] is first["paths"] and a.computed == 2
        np.testing.assert_array_equal(state["microphones"], MICS)
        state["microphones"][:] = -1
        state["source"][:] = -1
        assert a.labels(applied=True)["s"] == r.first_arrival(SRC, MICS.mean(0), check_model=False)
        assert a.labels()["s"] != a.labels(applied=True)["s"]
        a.step(80)
        assert a.response("s", previous=True) is None


@pytest.mark.parametrize("background", [False, True])
def test_interpolated_arrivals(background):
    r = Room(np.zeros((10, 10)), cell=1., height=6., max_reflections=0, backend="numpy",
             double_diffraction="utd", use_numba=False)
    src = (1., 1., 3.)
    left = np.array([[2., 1., 3.], [2.2, 1., 3.]])
    right = left + [.05, 0., 0.]
    mid = (left + right) / 2
    kw = dict(fs=FS, duration=.02, fmax=2000., lmax=2.)
    with Auralizer(r, **kw, interpolate=True, tol=.05, track_paths=True, background=background) as a:
        a.add_source("s", src, np.r_[1., np.zeros(159)], loop=False)
        for pose in (left, right):
            a.set_array(pose)
            a.preload()
        a.set_array(mid)
        h = a.step(160)
        ref = r.rir(src, mid, **kw)
        assert np.linalg.norm(h - ref) < .01 * np.linalg.norm(ref)
        assert a.computed == 2
        state = a.response("s")
        assert state["interpolated"] and state["paths"] is None
        np.testing.assert_array_equal(state["microphones"], mid)
        assert a.labels(applied=True) == a.labels()
        a.set_array(right)
        a.step(160)
        assert a.response("s", previous=True)["interpolated"]
        assert not a.response("s")["interpolated"] and a.response("s")["paths"] is not None
        assert a.computed == 2


def test_source_patterns_share_only_matching_responses():
    class Pattern:
        __hash__ = None

        def __init__(self, sign):
            self.sign = sign

        def __call__(self, direction, frequencies):
            return (1. + self.sign * direction[:, 0]) / 2.

        def __eq__(self, other):
            raise AssertionError("pattern equality is undefined")

    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    kw = dict(fs=FS, duration=.02, fmax=1500., lmax=1.5)
    src = [3., 3., 1.]
    mics = [[4., 3., 1.], [2., 3., 1.]]
    left, right = Pattern(-1), Pattern(1)
    impulse = np.r_[1., np.zeros(159)]
    with Auralizer(r, **kw, source_directivity=left) as a:
        a.set_array(mics)
        a.add_source("left", src, impulse)
        a.add_source("right", src, 2 * impulse, source_directivity=right)
        a.add_source("same", src, 3 * impulse, source_directivity=left)
        a.preload()
        assert a.computed == 2
        with pytest.raises(ValueError, match="source_directivity"):
            a.add_source("right", src, impulse, source_directivity=False)
        ref = r.rir(src, mics, **kw)
        np.testing.assert_allclose(a.step(160), ref * [[2.], [4.]], atol=1e-12)
        a.add_source("right", src, impulse)
        np.testing.assert_allclose(a.step(160), ref * [[0.], [5.]], atol=1e-12)
        assert a.computed == 2


@pytest.mark.parametrize("moving_source", [False, True])
def test_directional_routes_at_the_same_position(moving_source):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    kw = dict(fs=FS, duration=.02, fmax=1500., lmax=1.5)
    src = np.array([3., 3., 1.])
    mics = np.array([[4., 3., 1.], [2., 3., 1.]])
    signal = np.r_[1., np.zeros(159)]
    shift = np.array([.025, 0., 0.])
    poses = [src + i * shift if moving_source else mics - i * shift for i in range(3)]
    with Auralizer(r, **kw, interpolate=True, tol=.1, cache=4) as a:
        a.set_array(mics)
        a.add_source("a", src, signal, source_directivity=lambda d, f: (1 + d[:, 0]) / 2)
        a.add_source("b", src, 2 * signal, source_directivity=lambda d, f: (1 - d[:, 0]) / 2)
        if moving_source:
            for name in ("a", "b"):
                a.preload_source_route(name, poses)
            a.move_source("a", poses[1])
            a.move_source("b", poses[1])
        else:
            assert a.preload_route(poses, split_on_visibility=True) == 2
            a.set_array(poses[1])
        h = a.step(160)
        ref = r.rir(src, mics - shift, **kw) * [[1.], [2.]]
        assert np.linalg.norm(h - ref) < .01 * np.linalg.norm(ref)
        assert a.computed == 4
        assert all(a.response(name)["interpolated"] for name in ("a", "b"))


@pytest.mark.parametrize("moving_source", [False, True])
def test_directional_grids_and_replacement(moving_source):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    kw = dict(fs=FS, duration=.02, fmax=1500., lmax=1.5)
    src = [3., 3., 1.]
    mics = [[4., 3., 1.]]
    impulse = np.r_[1., np.zeros(159)]
    with Auralizer(r, **kw, interpolate=True, background=True) as a:
        a.set_array(mics)
        a.add_source("a", src, impulse)
        a.add_source("b", src, impulse, source_directivity=lambda d, f: .5)
        load = a.preload_source_grid if moving_source else a.preload_grid
        x = 3. if moving_source else 4.
        for name in ("a", "b"):
            load(name, [x, x + .05], [3., 3.05], 1., wait=False).result(timeout=10)
        ref = r.rir(src, mics, **kw)
        np.testing.assert_allclose(a.step(160), 1.5 * ref, atol=1e-12)
        count = a.computed
        a.add_source("b", src, impulse)
        load("b", [x, x + .05], [3., 3.05], 1.)
        np.testing.assert_allclose(a.step(160), 2 * ref, atol=1e-12)
        assert a.computed == count


@pytest.mark.parametrize("moving_source", [False, True])
@pytest.mark.parametrize("receiving", [False, True])
def test_route_with_one_microphone_in_a_null(moving_source, receiving):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    source = np.array([3., 3., 1.])
    mics = np.array([[4., 3., 1.], [2., 3., 1.]])
    kw = dict(fs=FS, duration=.02, fmax=1500., lmax=1.5)
    if receiving:
        kw["receiver_directivity"] = lambda d, f: (1 - d[:, 0]) / 2
    else:
        kw["source_directivity"] = lambda d, f: (1 + d[:, 0]) / 2
    shift = np.array([.025, 0., 0.])
    poses = [source + i * shift if moving_source else mics - i * shift for i in range(3)]
    with Auralizer(r, **kw, interpolate=True, tol=.1) as a:
        a.add_source("s", source, np.r_[1., np.zeros(159)])
        a.set_array(mics)
        if moving_source:
            a.preload_source_route("s", poses)
        else:
            a.preload_route(poses)
        a.step(160)
        if moving_source:
            a.move_source("s", poses[1])
        else:
            a.set_array(poses[1])
        a.step(160)
        mid = a.step(160)
        assert a.response("s")["interpolated"] and a.computed == 2
        assert not mid[1].any()
        ref = r.rir(source, mics - shift, **kw)
        assert np.linalg.norm(mid[0] - ref[0]) < .01 * np.linalg.norm(ref[0])


def test_interpolation_needs_a_shared_segment():
    r = room()
    with Auralizer(r, fs=FS, duration=.01, lmax=2., interpolate=True, tol=.05) as a:
        src = (4., 1., 1.)
        a.add_source("s", src, np.zeros(100))
        for pose in (MICS, MICS + [.05, 0., 0.]):
            a.set_array(pose)
            a.preload()
        a.set_array(MICS + [[.01, 0., 0.], [.03, 0., 0.]])
        a.step(80)
        assert a.computed == 3 and not a.response("s")["interpolated"]
        a.move_source("s", (4., 1.2, 1.))
        a.set_array(MICS + [.02, 0., 0.])
        a.step(80)
        assert a.computed == 4 and not a.response("s")["interpolated"]


@pytest.mark.parametrize("background", [False, True])
def test_grid_playback(background):
    r = Room(np.zeros((8, 8)), cell=1., max_reflections=0, backend="numpy",
             double_diffraction="utd", use_numba=False)
    kw = dict(fs=FS, duration=.02, fmax=1500., lmax=2.)
    x = np.array([2., 2.02, 2.04])
    y = [1., 1.02]
    src = (1., 1., 1.)
    with Auralizer(r, **kw, interpolate=True, cache=2, tol=.025, background=background) as a:
        a.add_source("s", src, np.r_[1., np.zeros(159)])
        assert a.preload_grid("s", x, y, 1.) == 6 * 160 * 8
        x[:] = 0.
        m = np.array([[2., 1., 1.], [2.011, 1.015, 1.], [2.04, 1.02, 1.]])
        a.set_array(m)
        h = a.step(160)
        exact = r.rir(src, m, **kw)
        np.testing.assert_allclose(h[[0, 2]], exact[[0, 2]], atol=1e-12)
        assert np.linalg.norm(h[1] - exact[1]) < .02 * np.linalg.norm(exact[1])
        a.set_array(m[::-1])
        a.step(160)
        state = a.response("s")
        assert state["interpolated"] and state["paths"] is None
        np.testing.assert_array_equal(state["microphones"], m[::-1])
        assert a.computed == 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grid_heights_and_storage(dtype):
    r = Room(np.zeros((8, 8)), cell=1., max_reflections=0, double_diffraction="utd",
             backend="numpy", use_numba=False)
    kw = dict(fs=FS, duration=.02, fmax=2000., lmax=2.)
    src = (1., 1., 1.)
    x, y, z = [2., 2.02], [1., 1.02], [.98, 1., 1.02]
    size = 12 * 160 * np.dtype(dtype).itemsize
    with Auralizer(r, **kw, interpolate=True, tol=.025) as a:
        a.add_source("s", src, np.r_[1., np.zeros(159)])
        with pytest.raises(ValueError, match="max_bytes"):
            a.preload_grid("s", x, y, z, storage_dtype=dtype, max_bytes=size - 1)
        assert a.preload_grid("s", x, y, z, storage_dtype=dtype, max_bytes=size) == size
        m = np.array([[2., 1., .98], [2.01, 1.01, 1.009], [2.02, 1.02, 1.02]])
        z[:] = [1., 1.02, 1.04]
        a.set_array(m)
        h = a.step(160)
        ref = r.rir(src, m, **kw)
        np.testing.assert_allclose(h[[0, 2]], ref[[0, 2]], atol=1e-7)
        assert np.linalg.norm(h[1] - ref[1]) < .03 * np.linalg.norm(ref[1])
        assert a.computed == 6
        m[1, 2] = 1.021
        a.set_array(m)
        a.step(160)
        assert not a.response("s")["interpolated"] and a.computed == 7


@pytest.mark.parametrize("background", [False, True])
def test_source_grid_playback(background):
    r = Room(np.zeros((8, 8)), cell=1., max_reflections=0, double_diffraction="utd",
             backend="numpy", use_numba=False)
    opts = dict(fs=FS, duration=.02, fmax=1500., lmax=3.)
    mics = np.array([[2., 1., 1.], [2.1, 1., 1.2]])
    axis = np.array([.98, 1., 1.02, 1.04])
    with Auralizer(r, **opts, interpolate=True, background=background, cache=2, tol=.025) as a:
        a.set_array(mics)
        a.add_source("s", (1., 1., 1.), np.r_[1., np.zeros(159)])
        size = a.preload_source_grid("s", axis, 1., 1., method="cubic", storage_dtype=np.float32)
        assert size == 4 * 2 * 160 * 4
        axis[:] = 0.
        prev = None
        for x in (1., 1.015, 1., 1.02):
            pos = (x, 1., 1.)
            a.move_source("s", pos)
            output = a.step(160)
            state = a.response("s")
            assert state["interpolated"] and state["paths"] is None
            np.testing.assert_array_equal(state["source"], pos)
            np.testing.assert_array_equal(state["microphones"], mics)
            h = r.rir(pos, mics, **opts)
            w = (np.arange(160) + .5) / 160
            ref = h if prev is None else prev * (1 - w) + h * w
            assert np.linalg.norm(output - ref) < .01 * np.linalg.norm(ref)
            prev = h
        assert a.computed == 4


@pytest.mark.parametrize("compiled", [False, True])
def test_source_grid_volume(monkeypatch, compiled):
    if compiled:
        pytest.importorskip("numba")
    r = Room(np.zeros((8, 8)), cell=1., double_diffraction="utd", backend="numpy", use_numba=compiled)
    mics = np.column_stack((np.linspace(2., 3., 17), np.ones((17, 2))))
    axis = 1 + np.arange(4) / 16
    signal = np.r_[1., np.zeros(159)]

    def responses(pos, arr, **kwargs):
        x, y, z = pos
        return (x ** 3 + y * z ** 2 + arr.positions[:, :1]) * signal

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.add_source("s", (1., 1., 1.), signal)
        with pytest.raises(ValueError, match="set_array"):
            a.preload_source_grid("s", axis, axis, axis)
        a.set_array(mics)
        size = 64 * len(mics) * 160 * 8
        with pytest.raises(ValueError, match="max_bytes"):
            a.preload_source_grid("s", axis, axis, axis, max_bytes=size - 1)
        assert a.computed == 0
        assert a.preload_source_grid("s", axis, axis, axis, max_bytes=size) == size
        pos = (1.1, 1.11, 1.09)
        a.move_source("s", pos)
        a.preload_source_grid("s", axis, axis, axis, method="cubic")
        np.testing.assert_allclose(a.step(160), responses(pos, MicArray(mics)), atol=1e-12)
        assert a.computed == 64
        for points, interpolated in ((mics[::-1], False), (mics, True)):
            a.set_array(points)
            a.step(160)
            assert a.response("s")["interpolated"] == interpolated
            np.testing.assert_array_equal(a.response("s")["microphones"], points)
        assert a.computed == 65


def test_source_grid_reuse_and_replacement():
    with Auralizer(room(), fs=FS, duration=.02, fmax=1200., interpolate=True, tol=.025) as a:
        a.set_array(MICS)
        a.add_source("s", SRC, np.ones(160))
        a.add_source("t", (1.51, 1.5, 1.4), np.ones(160))
        axes = [1.5, 1.52], 1.5, 1.4
        size = a.preload_source_grid("s", *axes)
        assert a.preload_source_grid("t", *axes) == size
        assert a.computed == 2
        with pytest.raises(ValueError, match="no valid"):
            a.preload_source_grid("s", *MICS[0])
        with pytest.raises(ValueError, match="no valid"):
            a.preload_source_grid("s", 2.9, 1.5, 1.4)
        a.step(160)
        for name in ("s", "t"):
            assert a.response(name)["interpolated"]
        a.set_array(MICS[::-1])
        a.preload_source_grid("t", *axes)
        assert a.computed == 4


def test_source_grid_overlap(monkeypatch):
    r = room()
    pulse = np.r_[1., np.zeros(159)]
    calls = []

    def responses(pos, arr, **kwargs):
        calls.append(tuple(pos))
        return (pos @ [1., 2., 3.] + arr.positions[:, :1]) * pulse

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.set_array(MICS)
        a.add_source("s", SRC, pulse)
        axis = np.arange(4) / 16 + 1.5
        a.preload_source_grid("s", axis[:3], axis[:3], axis[:3])
        assert len(calls) == 27
        a.preload_source_grid("s", axis[1:], axis[1:], axis[1:])
        assert len(calls) == len(set(calls)) == 46
        a.preload_source_grid("s", axis[2], axis[1:3], axis[1])
        assert len(calls) == 46
        pos = np.array([axis[2], axis[1], axis[1]])
        a.move_source("s", pos)
        np.testing.assert_allclose(a.step(160), responses(pos, MicArray(MICS)), atol=1e-12)
        a.preload_source_grid("s", np.nextafter(axis[2], 2.), axis[1], axis[1])
        assert a.computed == 47
        a.preload_source_grid("s", np.nextafter(axis[2], 2.), axis[1], axis[1], storage_dtype=np.float32)
        assert a.computed == 48


def test_source_grid_background_swap():
    r = Room(np.zeros((8, 8)), cell=1., max_reflections=0, double_diffraction="utd",
             backend="numpy", use_numba=False)
    opts = dict(fs=FS, duration=.02, fmax=1500., lmax=4.)
    with Auralizer(r, **opts, interpolate=True) as sync:
        with pytest.raises(ValueError, match="background"):
            sync.preload_source_grid("s", *SRC, wait=False)

    with Auralizer(r, **opts, interpolate=True, background=True) as a:
        a.add_source("s", SRC, np.r_[1., np.zeros(159)])
        a.set_array(MICS)
        axis = np.array([1.5, 1.55, 1.6, 1.65])
        size = a.preload_source_grid("s", axis[:3], 1.5, 1.4)
        gate = threading.Event()
        a._pool.submit(gate.wait, 10)
        try:
            future = a.preload_source_grid("s", axis[1:], 1.5, 1.4, wait=False)
            axis[:] = 0.
            with pytest.raises(ValueError, match="max_bytes"):
                a.preload_source_grid("s", *SRC, wait=False, max_bytes=1)
            h = r.rir(SRC, MICS, **opts)
            assert np.any(h)
            np.testing.assert_allclose(a.step(160), h, atol=1e-12)
            assert not future.done() and a.computed == 3
        finally:
            gate.set()
        assert future.result(timeout=10) == size and a.computed == 4
        pos = (1.65, 1.5, 1.4)
        a.move_source("s", pos)
        w = (np.arange(160) + .5) / 160
        new = r.rir(pos, MICS, **opts)
        np.testing.assert_allclose(a.step(160), h * (1 - w) + new * w, atol=1e-12)
        np.testing.assert_allclose(a.step(160), new, atol=1e-12)
        assert a.response("s")["interpolated"]
        assert a.preload_source_grid("s", [1.55, 1.6, 1.65], 1.5, 1.4, wait=False).result(timeout=1) == size
        assert a.computed == 4


@pytest.mark.parametrize("moving_source", [True, False])
@pytest.mark.parametrize("direction", [-1, 1])
def test_grid_window_lookahead(monkeypatch, moving_source, direction):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    axis = 3. + np.arange(-10, 11) / 32
    samples = []

    def responses(pos, arr, **kwargs):
        y = np.full(len(arr.positions), pos[1]) if moving_source else arr.positions[:, 1]
        samples.extend(y)
        return np.repeat(y[:, None], 160, axis=1)

    monkeypatch.setattr(r, "rir", responses)
    mics = np.array([[2., 3., 1.], [2., 3. + direction / 32, 1.]])
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True, tol=.05) as a:
        a.add_source("s", (1., 3., 1.), np.ones(160))
        a.set_array(mics)
        preload = a.preload_source_grid if moving_source else a.preload_grid
        args = ("s", 1. if moving_source else 2., axis, 1.)
        window = (1, 7, 1)
        move = np.array([0., direction * 5 / 32, 0.])
        with pytest.raises(ValueError, match="lookahead requires"):
            preload(*args, lookahead=move)
        for bad in ([0., 1.], [0., np.nan, 0.], 2 * move):
            with pytest.raises(ValueError, match="lookahead"):
                preload(*args, window=window, lookahead=bad)
        assert not samples
        size = preload(*args, window=window, lookahead=move)
        assert size == 7 * 160 * 8 * (2 if moving_source else 1)
        assert len(set(samples)) == 7
        for y in ([3.] if moving_source else mics[:, 1]):
            assert y in samples and y + move[1] in samples
        a.step(160)
        if moving_source:
            a.move_source("s", np.array([1., 3., 1.]) + move)
        else:
            a.set_array(mics + move)
        a.step(160)
        state = a.response("s")
        if moving_source:
            np.testing.assert_array_equal(state["source"], [1., 3. + move[1], 1.])
        else:
            np.testing.assert_array_equal(state["microphones"], mics + move)


@pytest.mark.parametrize("moving_source", [True, False])
def test_grid_window_moves_and_reverses(monkeypatch, moving_source):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    axis = 3. + np.arange(-64, 65) / 32
    samples = []

    def responses(pos, arr, **kwargs):
        y = pos[1] if moving_source else arr.positions[0, 1]
        samples.append((y, threading.current_thread()))
        h = np.zeros((1, 160))
        h[0, 0] = y
        return h

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True, tol=.05) as a:
        a.add_source("s", (1., 3., 1.), np.ones(160))
        a.set_array((2., 3., 1.))
        preload = a.preload_source_grid if moving_source else a.preload_grid
        size = 7 * 160 * 8
        assert preload("s", 1. if moving_source else 2., axis, 1., window=(1, 7, 1), max_bytes=size) == size
        np.testing.assert_array_equal(sorted(y for y, _ in samples), axis[61:68])
        previous = 3.
        w = (np.arange(160) + .5) / 160
        # Pause for three blocks, then briefly reverse at the first window boundary.
        for offset in np.r_[0:12, 11, 11, 11, 12, 11, 12:33, 31:-33:-1]:
            y = 3. + offset / 128
            if moving_source:
                a.move_source("s", (1., y, 1.))
            else:
                a.set_array((2., y, 1.))
            output = a.step(160)
            state = a.response("s")
            assert state["interpolated"]
            assert state["source"][1] == (y if moving_source else 3.)
            assert state["microphones"][0, 1] == (3. if moving_source else y)
            np.testing.assert_allclose(output[0], previous * (1 - w) + y * w, atol=1e-12)
            previous = y
            loading = a._src["s"].get("loading")
            if loading is not None:
                loading[0].result(timeout=10)
            if offset == 32:
                assert len({point for point, _ in samples}) == len(samples)
        assert 7 < len(samples) < len(axis)
        assert all(worker is not threading.current_thread() for _, worker in samples[7:])


@pytest.mark.parametrize("moving_source", [True, False])
@pytest.mark.parametrize("direction", [-1, 1])
def test_grid_window_centres_cubic_while_stationary(monkeypatch, moving_source, direction):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    axis = 3. + np.arange(-6, 7) / 32
    waiting = {n: (threading.Event(), threading.Event()) for n in (5, 6)}

    def responses(pos, arr, **kwargs):
        y = pos[1] if moving_source else arr.positions[0, 1]
        n = direction * (y - 3.) * 32
        if n in waiting:
            entered, gate = waiting[n]
            entered.set()
            assert gate.wait(10)
        h = np.zeros((1, 160))
        h[0, 0] = n == 4
        return h

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True, tol=.05) as a:
        def move(n):
            y = 3. + direction * n / 32
            if moving_source:
                a.move_source("s", (1., y, 1.))
            else:
                a.set_array((2., y, 1.))

        a.add_source("s", (1., 3., 1.), np.ones(160))
        a.set_array((2., 3., 1.))
        preload = a.preload_source_grid if moving_source else a.preload_grid
        preload("s", 1. if moving_source else 2., axis, 1., window=(1, 7, 1), method="cubic")
        try:
            move(1.75)
            a.step(160)
            assert waiting[5][0].wait(10)
            move(3.5)
            # At 3.5, the weight of sample 4 is 5/16 on [1, 4] and 9/16 on [2, 5].
            w = (np.arange(160) + .5) / 160
            np.testing.assert_allclose(a.step(160)[0], w * 5 / 16, atol=1e-12)
            assert a.response("s")["interpolated"] and a._src["s"]["pending"] is None
            waiting[5][1].set()
            assert waiting[6][0].wait(10)
            np.testing.assert_allclose(a.step(160)[0], (5 + 4 * w) / 16, atol=1e-12)
            np.testing.assert_allclose(a.step(160)[0], 9 / 16, atol=1e-12)
        finally:
            for _, gate in waiting.values():
                gate.set()


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("moving_source", [True, False])
def test_grid_window_uses_ready_intermediate_position(monkeypatch, moving_source, direction):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    entered, gate = threading.Event(), threading.Event()

    def responses(pos, arr, **kwargs):
        y = pos[1] if moving_source else arr.positions[0, 1]
        offset = direction * (y - 3.) * 32
        if offset == 5:
            entered.set()
            assert gate.wait(10)
        h = np.zeros((1, 160))
        h[0, 0] = offset
        return h

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True, tol=.05) as a:
        def move(offset):
            y = 3. + direction * offset / 32
            if moving_source:
                a.move_source("s", (1., y, 1.))
            else:
                a.set_array((2., y, 1.))

        a.add_source("s", (1., 3., 1.), np.ones(160))
        a.set_array((2., 3., 1.))
        axis = 3. + np.arange(-6, 7) / 32
        preload = a.preload_source_grid if moving_source else a.preload_grid
        preload("s", 1. if moving_source else 2., axis, 1., window=(1, 7, 1), method="cubic")
        try:
            move(2.)
            a.step(160)
            assert entered.wait(10)
            move(3.)
            a.step(160)
            move(5.)
            weights = (np.arange(160) + .5) / 160
            np.testing.assert_allclose(a.step(160)[0], 3 + weights, atol=1e-12)
            state = a.response("s")
            actual = state["source"] if moving_source else state["microphones"][0]
            assert actual[1] == 3. + direction * 4 / 32
        finally:
            gate.set()
        a._src["s"]["loading"][0].result(timeout=10)
        np.testing.assert_allclose(a.step(160)[0], 4 + weights, atol=1e-12)


def test_grid_window_overtakes_loading_grid(monkeypatch):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    entered, gate = threading.Event(), threading.Event()

    def responses(pos, arr, **kwargs):
        offset = (pos[1] - 3.) * 32
        if offset == 4:
            entered.set()
            assert gate.wait(10)
        return np.full((1, 160), offset)

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True, tol=.05) as a:
        a.add_source("s", (1., 3., 1.), np.ones(160))
        a.set_array((2., 3., 1.))
        axis = 3. + np.arange(-3, 16) / 32
        a.preload_source_grid("s", 1., axis, 1., window=(1, 7, 1))
        try:
            a.move_source("s", (1., 3. + 2 / 32, 1.))
            a.step(160)
            assert entered.wait(10)
            first = a._src["s"]["loading"][0]
            a.move_source("s", (1., 3. + 9.5 / 32, 1.))
            a.step(160)
            assert first.cancelled()
            queued = a._src["s"]["pending"][0]
            a.move_source("s", (1., 3. + 10 / 32, 1.))
            a.step(160)
            assert queued.cancelled()
        finally:
            gate.set()
        a._src["s"]["loading"][0].result(timeout=10)
        a.step(160)
        assert a.response("s")["source"][1] == 3. + 10 / 32
        assert a._src["s"]["grid"].y[-1] >= 3. + 10 / 32


@pytest.mark.parametrize("turn_back", [False, True])
def test_grid_window_queues_latest_pose_while_calculating(monkeypatch, turn_back):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    started, resume = threading.Event(), threading.Event()
    next_started, finish = threading.Event(), threading.Event()
    calls = []

    def position(i):
        return (1., 3. + i / 32, 1.)

    def responses(pos, arr, **kwargs):
        i = (pos[1] - 3.) * 32
        calls.append(i)
        if i == 9:
            started.set()
            assert resume.wait(10)
        elif i == 15:
            next_started.set()
            assert finish.wait(10)
        return np.full((1, 160), i)

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True, tol=.05, cache=2) as a:
        a.add_source("s", position(0), np.ones(160))
        a.set_array((2., 3., 1.))
        a.preload_source_grid("s", 1., 3. + np.arange(-3, 21) / 32, 1., window=(1, 7, 1))
        a.step(160)
        calls.clear()
        try:
            a.move_source("s", position(9))
            a.step(160)
            assert started.wait(10)
            a.move_source("s", position(12))
            a.step(160)
            queued = a._src["s"]["pending"][0]
            a.move_source("s", position(0 if turn_back else 15))
            a.step(160)
            assert queued.cancelled()
            resume.set()
            if turn_back:
                a._pool.submit(int).result(timeout=10)
                a.step(160)
                assert calls == [9]
                assert a.response("s")["source"][1] == 3.
                return
            assert next_started.wait(10)
            assert calls == [9, 15]
            a.step(160)
            assert a.response("s")["source"][1] == position(9)[1]
            assert a.response("s")["requested"] == 160
            assert a.response("s")["position_error"] == 6 / 32
        finally:
            resume.set()
            finish.set()
        a._pool.submit(int).result(timeout=10)
        a.step(160)
        assert a.response("s")["source"][1] == position(15)[1]


@pytest.mark.parametrize("destination,first", [(5., 4), (5., 5), (4., 4), (3., 4)])
def test_grid_window_reuses_latest_playback_request(monkeypatch, destination, first):
    room = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    started, resume = threading.Event(), threading.Event()
    calls = []

    def responses(pos, arr, **kwargs):
        offset = (pos[1] - 3.) * 32
        calls.append(offset)
        if offset == first:
            started.set()
            assert resume.wait(10)
        return np.full((1, 160), offset)

    monkeypatch.setattr(room, "rir", responses)
    with Auralizer(room, fs=FS, duration=.02, interpolate=True, background=True, tol=.05) as a:
        a.add_source("s", (1., 3., 1.), np.ones(160))
        a.set_array((2., 3., 1.))
        axis = 3. + np.arange(-3, 7) / 32
        a.preload_source_grid("s", 1., axis, 1., window=(1, 7, 1))
        try:
            a.move_source("s", (1., 3. + first / 64, 1.))
            a.step(160)
            assert started.wait(10)
            a.move_source("s", (1., 3. + 4.5 / 32, 1.))
            a.step(160)
            queued = a._src["s"]["pending"][0]
            a.move_source("s", (1., 3. + destination / 32, 1.))
            a.step(160)
            assert queued.cancelled()
            if destination == 3.:
                assert a.response("s")["source"][1] == 3. + destination / 32
                assert a._src["s"]["pending"] is None
                return
        finally:
            resume.set()
        a._src["s"]["loading"][0].result(timeout=10)
        a.step(160)
        assert a.response("s")["source"][1] == 3. + destination / 32
        assert sorted(calls) == list(range(-3, 7))


@pytest.mark.parametrize("channels,batch,pose", [(1, 1, "exact"), (2, 1, "exact"), (2, 2, "exact"),
                                                (2, 2, "reversed"), (1, 1, "adjacent")])
def test_microphone_window_reuses_playback_array(monkeypatch, channels, batch, pose):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    original, calls = r.rir, []

    def record(pos, arr, **kw):
        h = original(pos, arr, **kw)
        calls.append((arr.positions.copy(), h))
        return h

    monkeypatch.setattr(r, "rir", record)
    x = 2. + np.arange(channels) / 32
    y = 3. + np.arange(-3, 21) / 32
    mics = np.column_stack((x, np.full(channels, 3.), np.ones(channels)))
    with Auralizer(r, fs=FS, duration=.01, fmax=900., lmax=1.5, interpolate=True, background=True,
                   tol=.05, cache=2, channel_batch=batch) as a:
        a.add_source("s", (1., 3., 1.), [1.])
        a.set_array(mics)
        a.preload_grid("s", x, y, 1., window=(channels, 7, 1), storage_dtype=np.float32)
        a.step(80)
        before = a.computed
        calls.clear()
        mics[:, 1] = 3. + 9 / 32
        target = mics.copy()
        if pose == "reversed":
            target = target[::-1]
        elif pose == "adjacent":
            target[0, 1] = np.nextafter(target[0, 1], np.inf)
        a.set_array(target)
        a.step(80)
        a._src["s"]["loading"][0].result(timeout=10)
        a.step(80)
        assert a.computed - before == len(calls) == (7 if pose == "exact" else 8)
        np.testing.assert_array_equal(calls[0][0], target)
        h, = [h for points, h in calls if np.array_equal(points, mics)]
        grid = a._src["s"]["grid"]
        np.testing.assert_array_equal(grid.h[0, 3], h.astype(np.float32))


def test_grid_window_includes_wall_samples(monkeypatch):
    r = room()
    edge = 12 * r.cell

    def responses(pos, arr, **kwargs):
        return np.repeat(arr.positions[:, 1:2] > edge, 160, axis=1).astype(float)

    monkeypatch.setattr(r, "rir", responses)
    axes = (3.12, [edge - .02, edge + .02], .2)
    window = (1, 5, 1)
    size = 5 * 160 * 8
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.add_source("s", SRC, np.ones(160))
        a.set_array((3.12, edge, .2))
        with pytest.raises(ValueError, match="background"):
            a.preload_grid("s", *axes, window=window)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True) as a:
        a.add_source("s", SRC, np.r_[1., np.zeros(159)])
        with pytest.raises(ValueError, match="set_array"):
            a.preload_grid("s", *axes, window=window)
        a.set_array([[3.12, edge - .001, .2], [3.12, edge + .001, .2]])
        with pytest.raises(ValueError, match="wait"):
            a.preload_grid("s", *axes, window=window, wait=False)
        with pytest.raises(ValueError, match="max_bytes"):
            a.preload_grid("s", *axes, window=window, max_bytes=size - 1)
        assert a.computed == 0
        assert a.preload_grid("s", *axes, window=window, max_bytes=size) == size
        np.testing.assert_allclose(a.step(160), [np.zeros(160), np.ones(160)], atol=1e-12)


@pytest.mark.parametrize("moving_source", [True, False])
def test_grid_ready_before_entry(moving_source):
    r = Room(np.zeros((9, 9)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False,
             max_reflections=0)
    with Auralizer(r, fs=FS, duration=.02, background=True, interpolate=True, tol=.05, lmax=3., fmax=2000.) as a:
        a.add_source("s", (1., 1., 1.), np.ones(200))
        a.set_array((2., 1., 1.))

        def load(dx, wait):
            x = dx + np.arange(4) * .02
            if moving_source:
                return a.preload_source_grid("s", 1. + x, 1., 1., wait=wait)
            return a.preload_grid("s", 2. + x, [1., 1.02], 1., wait=wait)

        size = load(0., True)
        a.step(32)
        assert load(.04, False).result(timeout=10) == size
        count = a.computed
        for dx in (.01, .03, .045, .08):
            if moving_source:
                a.move_source("s", (1. + dx, 1., 1.))
            else:
                a.set_array((2. + dx, 1., 1.))
            a.step(32)
            state = a.response("s")
            assert state["interpolated"] and a.computed == count
            assert state["source"][0] == 1. + (dx if moving_source else 0.)
            assert state["microphones"][0, 0] == 2. + (0. if moving_source else dx)


@pytest.mark.parametrize("moving_source", [True, False])
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("method, stop", [("linear", 2), ("cubic", 3)])
def test_grid_exit_during_replacement(monkeypatch, moving_source, dim, direction, method, stop):
    r = Room(np.zeros((8, 8)), cell=1., max_reflections=1, double_diffraction="utd",
             backend="numpy", use_numba=False)
    entered, gate = threading.Event(), threading.Event()
    axis = 1. + np.arange(-3, 4) * .02
    original = r.rir
    batch = 2 if not moving_source and dim == 0 else 1
    if batch == 2:
        stop = 3

    def responses(pos, arr, **kw):
        if (pos[dim] if moving_source else arr.positions[0, dim]) == axis[3 + direction * stop]:
            entered.set()
            assert gate.wait(10)
        return original(pos, arr, **kw)

    monkeypatch.setattr(r, "rir", responses)
    pulse = np.r_[1., np.zeros(159)]
    with Auralizer(r, fs=FS, duration=.02, fmax=1800., lmax=3.6, interpolate=True, background=True,
                   channel_batch=batch) as a:
        def load(x, wait):
            opts = dict(method=method, wait=wait, storage_dtype=np.float32)
            axes = [1., 1., 1.] if moving_source else [[1., 1.02], [1., 1.02], 1.]
            axes[dim] = x
            preload = a.preload_source_grid if moving_source else a.preload_grid
            return preload("s", *axes, **opts)

        def move(offset):
            point = np.ones(3)
            point[dim] += direction * offset
            if moving_source:
                a.move_source("s", point)
            else:
                a.set_array(point)

        a.add_source("s", (1., 1., 1.) if moving_source else (2., 1., 1.), pulse)
        a.set_array((2., 1., 1.) if moving_source else (1., 1., 1.))
        load(axis[:4] if direction > 0 else axis[3:], True)
        a.step(160)
        old = a._src["s"]["grid"]
        saved = old.h.copy()
        future = load(axis, False)
        try:
            assert entered.wait(10)
            move(.008)
            a.step(160)
            early = a.step(160)
            assert a.response("s")["interpolated"] and a._src["s"]["pending"] is None
            assert not future.done() and a._src["s"]["grid"] is old
            # The next interval needs one more sample, even though its linear pair may already exist.
            move(.048 if batch == 2 and method == "linear" else .028)
            a.step(160)
            assert a._src["s"]["pending"] is not None
        finally:
            gate.set()
        future.result(timeout=10)
        move(0.)
        a.step(160)
        new = a._src["s"]["grid"]
        assert new is not old
        np.testing.assert_array_equal(old.h, saved)
        overlap = slice(0, 4) if direction > 0 else slice(3, None)
        np.testing.assert_array_equal(np.moveaxis(new.h, 2 - dim, 0)[overlap], np.moveaxis(saved, 2 - dim, 0))
        move(.008)
        a.step(160)
        np.testing.assert_array_equal(a.step(160), early)


@pytest.mark.parametrize("outcome", ["finish", "cancel", "fail"])
def test_grid_exit_with_invalid_cubic_neighbour(monkeypatch, outcome):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    axis = 1. + np.arange(7) * .02
    entered, gate = threading.Event(), threading.Event()
    pulse = np.r_[1., np.zeros(159)]

    def responses(pos, arr, **kw):
        if pos[0] == axis[6]:
            entered.set()
            assert gate.wait(10)
            if outcome == "fail":
                raise RuntimeError("last sample failed")
        return pulse[None, :] * pos[0] ** 2

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True) as a:
        # The outer cubic neighbour coincides with the microphone. The linear pair is valid.
        a.set_array((axis[5], 1., 1.))
        a.add_source("s", (axis[3], 1., 1.), pulse)
        a.preload_source_grid("s", axis[:4], 1., 1., method="cubic")
        old = a._src["s"]["grid"]
        future = a.preload_source_grid("s", axis, 1., 1., method="cubic", wait=False)
        try:
            assert entered.wait(10)
            a.move_source("s", (1.07, 1., 1.))
            early = a.step(160)
            assert a.response("s")["interpolated"]
            np.testing.assert_allclose(early[0], pulse * np.mean(axis[3:5] ** 2), atol=1e-12)
            if outcome == "cancel":
                assert future.cancel()
        finally:
            gate.set()
        if outcome == "fail":
            with pytest.raises(RuntimeError, match="last sample"):
                future.result(timeout=10)
        elif outcome == "finish":
            future.result(timeout=10)
        a.move_source("s", (axis[3], 1., 1.))
        a.step(160)
        if outcome == "finish":
            a.move_source("s", (1.07, 1., 1.))
            a.step(160)
            np.testing.assert_array_equal(a.step(160), early)
        else:
            assert a._src["s"]["grid"] is old
            np.testing.assert_allclose(a.step(160)[0], pulse * axis[3] ** 2, atol=1e-12)


@pytest.mark.parametrize("action", ["reverse", "remove", "close", "cancel", "replace"])
def test_source_grid_interrupt(monkeypatch, action):
    entered, gate = threading.Event(), threading.Event()
    r, calls = room(), []
    pulse = np.r_[1., np.zeros(159)]

    def responses(pos, arr, **kwargs):
        calls.append(pos[0])
        if pos[0] == 1.55:
            entered.set()
            assert gate.wait(10)
        return np.stack([pulse, -pulse]) * pos[0]

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True) as a:
        a.set_array(MICS)
        a.add_source("s", SRC, pulse)
        size = a.preload_source_grid("s", *SRC)
        f = a.preload_source_grid("s", [1.5, 1.55, 1.6], 1.5, 1.4, wait=False)
        try:
            assert entered.wait(10)
            if action == "reverse":
                other = a.preload_source_grid("s", [1.45, 1.5], 1.5, 1.4, wait=False)
            elif action == "remove":
                a.remove_source("s")
            elif action == "close":
                a.close()
            elif action == "replace":
                assert a.preload_source_grid("s", *SRC) == size
            else:
                assert f.cancel()
            assert f.cancelled()
        finally:
            gate.set()
        assert not wait([f], timeout=10).not_done
        if action == "reverse":
            assert other.result(timeout=10) == 2 * size
            a.move_source("s", (1.45, 1.5, 1.4))
        if action != "remove":
            amplitude = 1.45 if action == "reverse" else 1.5
            np.testing.assert_allclose(a.step(160)[0], pulse * amplitude, atol=1e-12)
            assert a.response("s")["interpolated"]
    assert calls == ([1.5, 1.55, 1.45] if action == "reverse" else [1.5, 1.55])


def test_grid_yields_to_playback_and_preserves_grid_on_error(monkeypatch):
    r, calls = room(), []
    gate, entered = threading.Event(), threading.Event()

    def responses(pos, arr, **kwargs):
        calls.append(pos[0])
        if pos[0] == 1.55:
            entered.set()
            assert gate.wait(10)
        if pos[0] == 1.6:
            raise RuntimeError("invalid sample")
        return np.zeros((2, 160))

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True) as a:
        a.set_array(MICS)
        a.add_source("s", SRC, np.ones(160))
        a.preload_source_grid("s", *SRC)
        f = a.preload_source_grid("s", [1.55, 1.6], 1.5, 1.4, wait=False)
        try:
            assert entered.wait(10)
            a.move_source("s", (1.8, 1.5, 1.4))
            a.step(160)
        finally:
            gate.set()
        with pytest.raises(RuntimeError, match="invalid sample"):
            f.result(timeout=10)
        assert calls == [1.5, 1.55, 1.8, 1.6]
        a.move_source("s", SRC)
        a.step(160)
        assert a.response("s")["interpolated"]


def test_source_grid_reentry_before_background_result():
    with Auralizer(room(), fs=FS, duration=.02, fmax=1200., background=True, interpolate=True) as a:
        a.set_array(MICS)
        a.add_source("s", SRC, np.ones(160))
        a.preload_source_grid("s", [1.5, 1.52], 1.5, 1.4)
        a.step(160)
        a.move_source("s", (1.53, 1.5, 1.4))
        a.step(160)
        pending = a._src["s"]["pending"][0]
        a.move_source("s", (1.51, 1.5, 1.4))
        a.step(160)
        pending.result(timeout=10)
        a.step(160)
        state = a.response("s")
        assert state["interpolated"] and state["applied"] == 320
        np.testing.assert_array_equal(state["source"], (1.51, 1.5, 1.4))


def test_grid_return_after_source_move():
    with Auralizer(room(), fs=FS, duration=.02, fmax=1200., interpolate=True, tol=.025) as a:
        a.add_source("s", SRC, np.ones(160))
        a.set_array([4.51, 1.51, .2])
        a.preload_grid("s", [4.5, 4.52], [1.5, 1.52], .2)
        for pos, interpolated in ((SRC, True), ((1.515, 1.5, 1.4), False), (SRC, True)):
            a.move_source("s", pos)
            a.step(160)
            assert a.response("s")["interpolated"] == interpolated
            np.testing.assert_array_equal(a.response("s")["source"], pos)
        assert a.computed == 3


def test_grid_reuse(monkeypatch):
    r = room()
    calls = []

    def responses(pos, arr, **kwargs):
        calls.append(pos.copy())
        return np.full((len(arr), 160), pos[0])

    monkeypatch.setattr(r, "rir", responses)
    x, y = [4.5, 4.52], [1.5, 1.52]
    pulse = np.r_[1., np.zeros(159)]
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.add_source("s", SRC, pulse)
        size = a.preload_grid("s", x, y, .2)
        a.set_array([4.51, 1.51, .2])
        a.step(160)
        a.add_source("s", SRC, 2 * pulse)
        np.testing.assert_allclose(a.step(160), 2 * SRC[0])
        assert a.response("s")["interpolated"]
        a.add_source("t", SRC, pulse)
        assert a.preload_grid("t", x, y, .2, method="cubic") == size
        assert a.preload_grid("s", x, y, .2, storage_dtype="float64") == size
        assert len(calls) == 2
        a.move_source("s", (1., 1., 1.))
        a.preload_grid("s", x, y, .2)
        assert len(calls) == 4
        a.remove_source("s")
        a.step(160)
        assert a.response("t")["interpolated"]
        assert a.preload_grid("t", x, y, .2, storage_dtype=np.float32) == size // 2
        a.preload_grid("t", [4.5, 4.51], y, .2, storage_dtype=np.float32)
        assert len(calls) == 8


@pytest.mark.parametrize("batch", [1, 4, 32])
def test_microphone_grid_background_overlap(monkeypatch, batch):
    r, calls = room(), []
    pulse = np.r_[1., np.zeros(159)]

    def responses(pos, arr, **kwargs):
        calls.extend(map(tuple, arr.positions))
        return (arr.positions @ [1., 2., 3.] - pos[0])[:, None] * pulse

    monkeypatch.setattr(r, "rir", responses)
    axis = np.arange(5) / 16
    x, y, z = 4 + axis, 1 + axis, .5 + axis
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True, channel_batch=batch) as a:
        a.add_source("s", SRC, pulse)
        size = a.preload_grid("s", x[:4], y[:4], z[:4])
        assert len(calls) == 64
        result = a.preload_grid("s", x[1:], y[1:], z[1:], wait=False)
        assert result.result(timeout=10) == size
        assert len(calls) == len(set(calls)) == 128 - 27
        assert a.computed == 16 + {1: 16, 4: 10, 32: 4}[batch]
        mics = np.column_stack([x[1:], y[1:], z[1:]])
        a.set_array(mics)
        expected = (mics @ [1., 2., 3.] - SRC[0])[:, None] * pulse
        np.testing.assert_allclose(a.step(160), expected, atol=1e-12)
        assert a.response("s")["interpolated"]
        count = a.computed
        assert a.preload_grid("s", x[2:], y[2:], z[2:]) == size * 27 // 64
        assert a.computed == count
        a.move_source("s", (1.51, 1.5, 1.4))
        a.preload_grid("s", x[2:], y[2:], z[2:])
        assert a.computed == count + 9


def test_grid_failed_replacement(monkeypatch):
    r = room()
    pulse = np.r_[1., np.zeros(159)]
    x, y = [4.5, 4.52], [1.5, 1.52]
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True) as a:
        a.add_source("s", SRC, pulse)
        a.set_array([4.51, 1.51, .2])
        monkeypatch.setattr(r, "rir", lambda pos, arr, **kw: np.tile(pulse, (len(arr), 1)))
        a.preload_grid("s", x, y, .2)
        monkeypatch.setattr(r, "rir", lambda pos, arr, **kw: np.full((len(arr), 160), np.nan))
        with pytest.raises(FloatingPointError, match="nonfinite"):
            a.preload_grid("s", x, y, [.2, .22], wait=False).result(timeout=10)
        np.testing.assert_allclose(a.step(160), pulse[None, :], atol=1e-12)
        assert a.response("s")["interpolated"]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("method, degree", [("cubic", 3), ("quintic", 5)])
def test_grid_polynomial_playback(monkeypatch, compiled, dtype, method, degree):
    if compiled:
        pytest.importorskip("numba")
    r = Room(np.zeros((8, 8)), cell=1., double_diffraction="utd", backend="numpy", use_numba=compiled)
    axis = np.arange(6) / 16.
    pulse = np.r_[1., np.zeros(159)]

    def values(p):
        x, y, z = (p - [4., 1., .5]).T * 16
        return (x ** degree + y ** 2 * z ** degree)[:, None] * pulse

    monkeypatch.setattr(r, "rir", lambda pos, arr, **kw: values(arr.positions))
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.add_source("s", SRC, pulse)
        a.preload_grid("s", 4 + axis, 1 + axis, .5 + axis, method=method, storage_dtype=dtype)
        t = np.linspace(0., 5., 131) if degree == 3 else np.linspace(2., 3., 131)
        z = np.sqrt(t) if degree == 3 else 2 + (t - 2) ** 2
        m = [4., 1., .5] + np.column_stack((t, t[::-1], z)) / 16
        a.set_array(m)
        np.testing.assert_allclose(a.step(160), values(m), atol=1e-11)
        assert a.computed == 36


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_restore_response_grid_from_050(dtype):
    from diffractroom._stream_grid import _Grid

    axes = (np.array([.4, .6, .8]), np.array([1., 1.2]), np.array([.5, .9]))
    rows = np.array([[[8, 2, 1], [3, 6, 0]], [[10, 9, 5], [4, 7, 11]]])
    z, y, x = np.meshgrid(*axes[::-1], indexing="ij")
    p = np.column_stack([v.ravel() for v in (x, y, z)])[rows.ravel().argsort()]
    h = np.eye(len(p), 96, k=20)
    saved = ResponseGrid.__new__(ResponseGrid)
    saved._axes = tuple(a.astype(dtype).astype(float) for a in axes)
    saved._precision = np.dtype(dtype) if dtype == np.float32 else None
    saved._rows = rows
    saved._grid = _Grid(*saved._axes, h, None, "linear", None, None, False)
    grid = pickle.loads(pickle.dumps(saved))
    values, ids = grid.sample(p, return_indices=True)
    np.testing.assert_array_equal(values, h)
    np.testing.assert_array_equal(ids, np.arange(len(h)))
    q = [.5, 1.1, .7]
    source = [.1, 1., .75]
    fresh = ResponseGrid(p.astype(dtype), h)
    np.testing.assert_array_equal(grid.sample(q), fresh.sample(q))
    np.testing.assert_array_equal(grid.sample_aligned(q, source, FS), fresh.sample_aligned(q, source, FS))


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_restore_response_grid_distance_limit(layout):
    grid = ResponseGrid([[1., 1., 1.], [2., 1., 1.]], np.eye(2), layout=layout, max_distance=.6)
    restored = pickle.loads(pickle.dumps(grid))
    np.testing.assert_array_equal(restored.sample([1.5, 1., 1.]), [.5, .5])
    with pytest.raises(ValueError, match="max_distance"):
        restored.sample([1.2, 1., 1.])


@pytest.mark.parametrize("method", ["linear", "cubic", "quintic"])
def test_response_grid_shuffled_positions(method):
    from itertools import product

    positions = np.array(list(product([1., 2., 4.], [-.5, .25], [.2, .3])))
    np.random.default_rng(81).shuffle(positions)

    def responses(x, y, z):
        return np.column_stack((x * y, z, x + 2 * y - 3 * z, x * y * z))

    h = responses(*positions.T)
    grid = ResponseGrid(positions, h)
    assert grid.sample(positions[:0]).shape == (0, h.shape[1])
    query = np.array([[1.1, 0., .26], [3., -.4, .22], [2., .25, .3]])
    np.testing.assert_array_equal(grid.sample(positions, method=method), h)
    np.testing.assert_allclose(grid.sample(query, method=method), responses(*query.T), atol=1e-13)
    np.testing.assert_allclose(grid.sample(query[1], method=method), responses(*query.T)[1])


@pytest.mark.parametrize("method, degree", [("linear", 1), ("cubic", 3), ("quintic", 5)])
def test_response_grid_single_axis(method, degree):
    p = np.column_stack((np.arange(6), np.ones((6, 2))))
    h = np.array([p[:, 0] ** k for k in range(1, degree + 1)], np.float32).T
    grid = ResponseGrid(p, h)
    query = [2.25, 1., 1.]
    np.testing.assert_allclose(grid.sample(query, method=method), 2.25 ** np.arange(1, degree + 1))


@pytest.mark.parametrize("stored, requested", [(np.float32, float), (float, np.float32)])
def test_response_grid_coordinate_precision(stored, requested):
    x = np.arange(1, 7) / 10
    p = np.column_stack((x, np.full(6, .2), np.full(6, 1.4)))
    h = x[:, None] ** 3
    grid = ResponseGrid(p.astype(stored), h)
    np.testing.assert_array_equal(grid.sample(p.astype(requested)), h)
    q = np.array([.35, .2, 1.4], dtype=requested)
    for method in ("cubic", "quintic"):
        np.testing.assert_allclose(grid.sample(q, method=method), [.35 ** 3], rtol=1e-6)
    with pytest.raises(ValueError, match="within"):
        grid.sample([.35, .2, 1.40001])


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("dtype", [float, np.float32])
def test_scattered_responses(dimension, dtype):
    rng = np.random.default_rng(968)
    basis = np.linalg.qr(rng.normal(size=(3, 3)))[0][:dimension]
    p = (rng.normal(size=(18, dimension)) @ basis + [1., 2., 1.]).astype(dtype)
    h = np.column_stack((p, p @ [2., -1., 3.], np.ones(len(p))))
    grid = ResponseGrid(p, h, layout="scattered")
    q = (p[1:5] + p[5:9]) / 2
    np.testing.assert_array_equal(grid.sample(p.astype(float)), h)
    np.testing.assert_allclose(grid.sample(q), (h[1:5] + h[5:9]) / 2, atol=2e-6)
    np.testing.assert_array_equal(grid.sample(np.vstack([p[3], q, p[-1]]))[[0, -1]], h[[3, -1]])
    with pytest.raises(ValueError, match="within|line or plane"):
        grid.sample(q[0] + 20.)
    with pytest.raises(ValueError, match="linear"):
        grid.sample(p[0], method="cubic")


@pytest.mark.parametrize("stored, queried", [(np.float32, float), (float, np.float32)])
def test_scattered_positions_at_room_coordinates(stored, queried):
    p = np.array([[1.4, 2.3, 1.4], [1.42, 2.3, 1.4], [1.4, 2.32, 1.4]])
    grid = ResponseGrid(p.astype(stored), np.eye(3), layout="scattered", max_distance=.1)
    np.testing.assert_array_equal(grid.sample(p.astype(queried)), np.eye(3))
    mid = p.mean(axis=0)
    np.testing.assert_allclose(grid.sample(mid.astype(queried)), [1 / 3] * 3, atol=2e-5)
    with pytest.raises(ValueError, match="plane"):
        grid.sample(mid + [0., 0., .00001])


@pytest.mark.parametrize("stored, queried", [(np.float32, float), (float, np.float32), (float, float)])
def test_scattered_tilted_array(stored, queried):
    centre = np.array([2.15, 3.67, 1.44])
    basis = np.array([[.8, .6, 0.], [-.36, .48, .8]])
    cells = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j])
    p = centre + .02 * cells @ basis
    grid = ResponseGrid(p.astype(stored), np.eye(len(p)), layout="scattered", max_distance=.02)
    h = grid.sample(np.vstack((p, centre)).astype(queried))
    np.testing.assert_array_equal(h[:-1], np.eye(len(p)))
    np.testing.assert_allclose(h[-1] @ p, centre, atol=4e-7)
    with pytest.raises(ValueError, match="plane"):
        grid.sample(centre + [.0, .0, .0001])


def test_scattered_measured_and_interpolated_positions():
    from scipy.spatial.transform import Rotation

    centre = np.array([1.2, 2.3, 1.4])
    basis = Rotation.from_euler("xyz", [30, 50, 70], degrees=True).as_matrix()
    p = centre + .02 * (np.indices((2, 2, 2)).reshape(3, -1).T - .5) @ basis
    grid = ResponseGrid(p, np.eye(len(p)), layout="scattered", max_distance=.03)
    h = grid.sample(np.vstack((p, centre)))
    np.testing.assert_array_equal(h[:-1], np.eye(len(p)))
    np.testing.assert_allclose(h[-1], grid.sample(centre))


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("dtype", [float, np.float32])
def test_scattered_boundary_edges(dimension, dtype):
    from scipy.spatial.transform import Rotation

    basis = Rotation.from_euler("xyz", [3, 5, 7], degrees=True).as_matrix()[:dimension]
    cells = np.indices((5,) * dimension).reshape(dimension, -1).T - 2
    cells = cells[cells.any(axis=1)]
    p = ([1.2, 2.3, 1.4] + .02 * cells @ basis).astype(dtype)
    h = np.eye(len(p))
    grid = ResponseGrid(p, h, layout="scattered", max_distance=.011)
    a, b = np.nonzero(np.abs(cells[:, None] - cells).sum(axis=2) == 1)
    q = (p[a] + p[b]) / 2
    np.testing.assert_allclose(grid.sample(q), (h[a] + h[b]) / 2, atol=2e-5)


@pytest.mark.parametrize("y", [321, 322])
def test_scattered_thin_triangle(y):
    p = np.array([[0, 0, 0], [32, 64, 0], [160, y, 0]]) / 1024
    grid = ResponseGrid(p, np.eye(3), layout="scattered", max_distance=.15)
    np.testing.assert_allclose(grid.sample(p[1:].mean(axis=0)), [0., .5, .5])
    with pytest.raises(ValueError, match="convex hull"):
        grid.sample(p[1:].mean(axis=0) + [.000001, 0., 0.])


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_response_distance_at_limit(layout):
    p = np.array([[1.2, 1.2, 1.4], [1.24, 1.2, 1.4]])
    grid = ResponseGrid(p, np.eye(2), layout=layout, max_distance=.02)
    np.testing.assert_allclose(grid.sample([1.22, 1.2, 1.4]), [.5, .5])
    with pytest.raises(ValueError, match="max_distance"):
        grid.sample([1.220001, 1.2, 1.4])


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_response_distance_at_large_coordinates(layout):
    p = np.array([[65536., 0., 1.], [65536. + 1 / 64, 0., 1.]], dtype=np.float32)
    grid = ResponseGrid(p, np.eye(2), layout=layout, max_distance=.0001)
    with pytest.raises(ValueError, match="max_distance"):
        grid.sample(p.mean(axis=0))


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_response_fraction_at_large_coordinates(layout):
    p = np.array([[65536., 0., 1.], [65536. + 1 / 32, 0., 1.]], dtype=np.float32)
    grid = ResponseGrid(p, np.eye(2), layout=layout)
    np.testing.assert_allclose(grid.sample([65536. + 1 / 256, 0., 1.]), [.875, .125])
    with pytest.raises(ValueError, match="within"):
        grid.sample([65536. - 1 / 256, 0., 1.])


@pytest.mark.parametrize("distant", [False, True])
def test_scattered_local_weights(distant):
    p = np.array([[0., 0., 1.], [1 / 32, 0., 1.], [0., 1 / 32, 1.], [65536., 0., 1.]], dtype=np.float32)
    if not distant:
        p = p[:3]
        p[:, 0] += 65536.
    q = .75 * p[0] + .25 * p[1]
    h = np.eye(len(p))
    grid = ResponseGrid(p, h, layout="scattered")
    np.testing.assert_allclose(grid.sample(q), .75 * h[0] + .25 * h[1])
    with pytest.raises(ValueError, match="convex hull"):
        grid.sample(p[0] - [1 / 128, 0., 0.])
    with pytest.raises(ValueError, match="max_distance"):
        ResponseGrid(p, h, layout="scattered", max_distance=.01).sample(q)


def test_scattered_rounded_line_through_origin():
    t = .02 * (np.arange(18) - 8.5)
    p = ([0., 0., 1.4] + t[:, None] * [.8, .6, 0.]).astype(np.float32)
    h = np.eye(len(p))
    grid = ResponseGrid(p, h, layout="scattered", max_distance=.011)
    q = p[8:10].mean(axis=0)
    np.testing.assert_allclose(grid.sample(q), h[8:10].mean(axis=0), atol=1e-6)
    with pytest.raises(ValueError, match="line or plane"):
        grid.sample(q + [0., .00001, 0.])


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_play_measured_responses(layout, align):
    p = np.array([[1., .5, 1.1], [1.04, .5, 1.1]])
    h = np.random.default_rng(325).normal(size=(2, 80))
    grid = ResponseGrid(p, h, layout=layout)
    source = [.2, .5, 1.1]
    signal = np.random.default_rng(578).normal(size=103)
    target = np.vstack((p.mean(axis=0), p[0]))
    with Auralizer(fs=FS, duration=.01, background=True) as player:
        player.add_measured_source("a", source, signal, grid, align=align, loop=False)
        player.set_array(p)
        player.preload()
        first = player.step(37)
        assert not player.response("a")["interpolated"]
        np.testing.assert_array_equal(player.response("a")["recording_indices"], [0, 1])
        player.set_array(target)
        second = player.step(41)
        assert player.response("a")["interpolated"]
        np.testing.assert_array_equal(player.response("a")["recording_indices"], [-1, 0])
        np.testing.assert_array_equal(player.response("a", previous=True)["recording_indices"], [0, 1])
        player.response("a")["recording_indices"][0] = 10
        third = player.step(132)
        np.testing.assert_array_equal(player.response("a")["recording_indices"], [-1, 0])
        assert player.computed == 0
        assert player.response("a")["position_error"] == 0
    y = np.array([np.convolve(signal, impulse) for impulse in h])
    moved = grid.sample_aligned(target, source, FS) if align else grid.sample(target)
    z = np.array([np.convolve(signal, impulse) for impulse in moved])
    expected = np.pad(z, ((0, 0), (0, 28)))
    expected[:, :37] = y[:, :37]
    fade = (np.arange(41) + .5) / 41
    expected[:, 37:78] = y[:, 37:78] * (1 - fade) + z[:, 37:78] * fade
    np.testing.assert_allclose(np.hstack((first, second, third)), expected, atol=1e-12)


@pytest.mark.parametrize("method", ["linear", "cubic", "quintic", "lanczos"])
def test_recording_indices_use_input_order(method):
    p = np.array([[x, y, 1.] for x in range(8) for y in range(8)])
    np.random.default_rng(22).shuffle(p)
    h = np.eye(len(p))
    grid = ResponseGrid(p, h)
    queries = np.vstack([p[9], [3.5, 2., 1.], p[13], [.25, 4.2, 1.], p[0]])
    queries = np.tile(queries, (20, 1))
    for sample in (grid.sample, lambda q, **kw: grid.sample_aligned(q, [-.2, 1., 1.], FS, **kw)):
        responses, indices = sample(queries, method=method, return_indices=True)
        np.testing.assert_array_equal(indices, np.tile([9, -1, 13, -1, 0], 20))
        exact = indices >= 0
        np.testing.assert_array_equal(responses[exact], h[indices[exact]])
        assert sample(queries[2], method=method, return_indices=True)[1] == 13
        assert sample(queries[:0], method=method, return_indices=True)[1].shape == (0,)


def test_measured_sources_have_separate_caches_and_retry_failed_blocks():
    h = np.eye(2, 16)
    grid = ResponseGrid([[1., 1., 1.], [2., 1., 1.]], h)
    narrow = ResponseGrid([[1., 1., 1.], [1.5, 1., 1.]], h * 3)
    source = [.2, 1., 1.]
    signal = np.arange(100, dtype=float)
    with Auralizer(fs=FS, duration=.002) as player:
        player.set_array([1., 1., 1.])
        player.add_measured_source("left", source, signal, grid)
        player.add_measured_source("right", source, signal, narrow)
        player.preload()
        np.testing.assert_allclose(player.step(13)[0], 4 * signal[:13], atol=1e-12)
        player.set_array([2., 1., 1.])
        with pytest.raises(ValueError, match="within"):
            player.step(7)
        player.set_array([1., 1., 1.])
        np.testing.assert_allclose(player.step(7)[0], 4 * signal[13:20], atol=1e-12)
        with pytest.raises(ValueError, match="fixed position"):
            player.move_source("left", [1., 0., 0.])
        player.add_measured_source("right", source, signal, grid)
        np.testing.assert_allclose(player.step(5)[0], signal[20:25] + signal[:5], atol=1e-12)


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("retry", ["step", "preload"])
def test_measured_failure_preserves_simulation(background, retry):
    r = Room(np.zeros((40, 40)), cell=.1, backend="numpy", use_numba=False, double_diffraction="utd",
             max_reflections=0, diffraction_reflections=0)
    mic = [1.48, 1., 1.]
    src = [.2, 1., 1.]
    signal = np.eye(1, 80)[0]
    options = dict(fs=FS, duration=.01, fmax=3000)
    expected = r.rir(src, mic, **options)
    with Auralizer(r, cache=3, background=background, **options) as player:
        player.add_source("sim", src, signal)
        for end in (2., 1.5):
            grid = ResponseGrid([[1., 1., 1.], [end, 1., 1.]], np.eye(2, 80))
            player.add_measured_source(end, [.4, 1., 1.], .02 * signal, grid)
            expected += .02 * grid.sample(mic)
        if background:
            player.set_array(mic)
            player.preload()
        player.set_array([1.8 if background else 1.524, 1., 1.])
        with pytest.raises(ValueError, match="within"):
            if retry == "step":
                player.step(80)
            else:
                player.preload()
        assert player.computed == int(background)
        player.set_array(mic)
        np.testing.assert_allclose(player.step(80), expected, atol=1e-12)
        assert player.response("sim")["position_error"] == 0.


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_failed_second_source_leaves_first_source_unchanged(background, mixed):
    r = Room(np.zeros((40, 40)), cell=.1, backend="numpy", use_numba=False, double_diffraction="utd",
             max_reflections=0, diffraction_reflections=0)
    mic = [1.48, 1., 1.]
    src = [.2, 1., 1.]
    other = [1.8 if background else 1.524, 1., 1.]
    options = dict(fs=FS, duration=.01, fmax=3000)
    pulse = np.eye(1, 80)[0]
    with Auralizer(r, cache=2, background=background, **options) as player:
        player.add_source("first", src, pulse)
        player.add_source("second", other, .01 * pulse)
        expected = r.rir(src, mic, **options) + .01 * r.rir(other, mic, **options)
        if mixed:
            grid = ResponseGrid([[1., 1., 1.], [2., 1., 1.]], np.eye(2, 80))
            player.add_measured_source("rec", [.4, 1., 1.], .02 * pulse, grid)
            expected += .02 * grid.sample(mic)
        if background:
            player.set_array(mic)
            player.preload()
        player.set_array(other)
        with pytest.raises(ValueError, match="coincides"):
            player.preload()
        with pytest.raises(ValueError, match="coincides"):
            player.step(80)
        assert player.computed == 2 * int(background)
        player.set_array(mic)
        np.testing.assert_allclose(player.step(80), expected, atol=1e-12)
        assert player.computed == 2


def test_measured_playback_preserves_preloaded_route():
    r = room()
    poses = np.stack([MICS, MICS + [.04, 0., 0.]])
    p = np.vstack(poses)
    with Auralizer(r, fs=FS, duration=.01, fmax=2000, cache=2, interpolate=True, background=True) as player:
        player.add_measured_source("rec", SRC, [1.], ResponseGrid(p, np.eye(4, 80)))
        player.add_source("sim", SRC, [1.])
        assert player.preload_route(poses) == 2
        for pose in (poses[0], poses[1], poses[0]):
            player.set_array(pose)
            player.step(80)
            assert player.response("sim")["position_error"] == 0.
        assert player.computed == 2


@pytest.mark.parametrize("layout", ["grid", "scattered"])
@pytest.mark.parametrize("cache", [0, 2])
def test_measured_playback_respects_query_precision(cache, layout):
    p = np.array([[1.1, 1., 1.], [1.5, 1., 1.]])
    q = p[0].astype(np.float32)
    grid = ResponseGrid(p, np.eye(2, 16), layout=layout, max_distance=.1)
    with Auralizer(fs=FS, duration=.002, cache=cache) as player:
        player.add_measured_source("a", [.2, 1., 1.], [1.], grid)
        array = MicArray(q)
        for pose in (array, q):
            player.set_array(pose)
            np.testing.assert_allclose(player.step(16), 1., atol=1e-12)
        array.positions[0, 0] += 1e-10
        for pose in (q.astype(float), array):
            player.set_array(pose)
            with pytest.raises(ValueError, match="max_distance"):
                player.step(16)


def test_measured_playback_rejects_invalid_coordinates():
    p = np.array([1., 1., 2.49999998])
    r = Room(np.zeros((30, 30)), cell=.1, height=2.5)
    grid = ResponseGrid([p], np.eye(1, 16))
    with pytest.raises(ValueError):
        grid.sample_aligned(p.astype(np.float32), [.1, .5, 1.], FS, room=r)
    with Auralizer(fs=FS, duration=.002) as player:
        for bad in (list(np.ma.masked_equal(p, 1.)), p + 1j):
            with pytest.raises(ValueError, match="masked|real"):
                MicArray(bad)
            with pytest.raises(ValueError, match="masked|real"):
                player.set_array(bad)
            with pytest.raises(ValueError, match="masked|real"):
                player.add_measured_source("s", bad, [1.], grid)


@pytest.mark.parametrize("shape", ["square", "circle"])
def test_measured_array_centres(shape):
    def make(centre, **kw):
        if shape == "square":
            return MicArray.square(centre, side=.2, **kw)
        return MicArray.circle(centre, radius=.1, n=4, **kw)

    centre = np.array([.5, .5, 1.4])
    h = np.eye(4, 16)
    measured = make(centre)
    grid = ResponseGrid(measured, h, layout="scattered")
    sample = make(centre.astype(np.float32))
    np.testing.assert_array_equal(grid.sample(sample), h)
    with Auralizer(fs=FS, duration=.002) as player:
        player.add_measured_source("a", [.1, .2, 1.], np.eye(1, 16)[0], grid)
        player.set_array(sample)
        np.testing.assert_allclose(player.step(16), h, atol=1e-12)
        measured.positions = measured.positions.astype(np.float32)
        player.set_array(measured)
        np.testing.assert_allclose(player.step(16), h, atol=1e-12)
    for bad in (np.ma.masked_equal(centre, 1.4), centre + 1j):
        with pytest.raises(ValueError, match="masked|real"):
            make(bad)
    with pytest.raises(ValueError, match="real"):
        make(centre[:2], height=np.complex128(1.4 + 1j))


@pytest.mark.parametrize("value", [np.ma.array(.1, mask=True), np.complex128(.1 + 1j)])
def test_measured_array_rejects_invalid_parameters(value):
    centre = [.5, .5, 1.]
    with pytest.raises(ValueError):
        MicArray.square(centre, side=value)
    with pytest.raises(ValueError):
        MicArray.circle(centre, radius=value, n=4)
    with pytest.raises(ValueError):
        MicArray.circle(centre, radius=.1, n=4, start_deg=value)
    with pytest.raises(ValueError):
        ResponseGrid([centre], np.eye(1, 16), max_distance=value)
    grid = ResponseGrid([centre], np.eye(1, 16))
    for option in ("sound_speed", "half_width"):
        with pytest.raises(ValueError):
            grid.sample_aligned(centre, [0., 0., 1.], FS, **{option: value})


@pytest.mark.parametrize("layout", ["grid", "scattered"])
@pytest.mark.parametrize("parameter", ["centre", "height", "side"])
def test_square_measurements_preserve_parameter_precision(parameter, layout):
    centre = np.array([1.2, 2.3])
    exact = dict(centre=centre, height=1.4, side=.2)
    rounded = dict(exact)
    rounded[parameter] = np.float32(rounded[parameter])
    a, b = MicArray.square(**exact), MicArray.square(**rounded)
    h = np.eye(4, 80, k=45)
    for recording, target in [(a, b), (b, a)]:
        grid = ResponseGrid(recording, h, layout=layout, max_distance=.05)
        for sample in (grid.sample, lambda q: grid.sample_aligned(q, [.2, .2, 1.], FS)):
            np.testing.assert_array_equal(sample(target), h)
        with Auralizer(fs=FS, duration=.01) as player:
            player.add_measured_source("a", [.2, .2, 1.], np.eye(1, 80)[0], grid)
            player.set_array(target)
            player.preload()
            np.testing.assert_allclose(player.step(80), h, atol=1e-13)
            np.testing.assert_array_equal(player.response("a")["recording_indices"], np.arange(4))
    moved = MicArray.square(**rounded)
    moved.positions[0, 0] += 1e-5
    with pytest.raises(ValueError):
        ResponseGrid(a, h, layout=layout, max_distance=.05).sample(moved)


@pytest.mark.parametrize("parameter", ["centre", "height", "radius", "start_deg"])
def test_circle_measurements_preserve_parameter_precision(parameter):
    exact = dict(centre=np.array([1.2, 2.3]), height=1.4, radius=.1, start_deg=17.3, n=16)
    rounded = dict(exact)
    rounded[parameter] = np.float32(rounded[parameter])
    a, b = MicArray.circle(**exact), MicArray.circle(**rounded)
    h = np.eye(16, 80)
    for recording, target in [(a, b), (b, a)]:
        grid = ResponseGrid(recording, h, layout="scattered", max_distance=.01)
        np.testing.assert_array_equal(grid.sample(target), h)


def test_array_precision_does_not_hide_motion_on_other_axes():
    a = MicArray.square([1.2, 2.3], height=1.4, side=.2)
    b = MicArray.square([1.2 + 1e-9, 2.3], height=np.float32(1.4), side=.2)
    with pytest.raises(ValueError):
        ResponseGrid(a, np.eye(4), max_distance=.05).sample(b)


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_mixed_centre_precision(layout):
    p = MicArray.square([1.2, 2.3, 1.4], side=.2)
    h = np.eye(4)
    for axis in range(3):
        centre = [1.2, 2.3, 1.4]
        centre[axis] = np.float32(centre[axis])
        q = MicArray.square(tuple(centre), side=.2)
        for a, b in [(p, q), (q, p)]:
            grid = ResponseGrid(a, h, layout=layout)
            np.testing.assert_array_equal(grid.sample(b), h)
        centre[(axis + 1) % 3] += 1e-9
        with pytest.raises(ValueError):
            ResponseGrid(p, h, layout=layout).sample(MicArray.square(centre, side=.2))


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_moving_one_microphone_keeps_other_coordinates(layout):
    p = MicArray.square([1.2, 2.3, 1.4], side=.2)
    q = MicArray.square(np.float32([1.2, 2.3, 1.4]), side=.2)
    grid = ResponseGrid(p, np.eye(4), layout=layout)
    grid.sample(q)
    q.positions[0, 0] += .05
    h, ids = grid.sample(q, return_indices=True)
    np.testing.assert_array_equal(ids, [-1, 1, 2, 3])
    np.testing.assert_allclose(h[0], [.75, .25, 0., 0.], rtol=0, atol=3e-7)
    q.positions[0, 2] = 1.4 + 1e-9
    with pytest.raises(ValueError):
        grid.sample(q)


def test_circle_precision_per_channel():
    a = MicArray.circle([1., 2., 1.5], .125, 2)
    b = MicArray.circle([1., 2. + 1e-9, 1.5], np.float32(.125), 2)
    for p, q in [(a, b), (b, a)]:
        with pytest.raises(ValueError, match="line or plane"):
            ResponseGrid(p, np.eye(2), layout="scattered").sample(q)


@pytest.mark.parametrize("side", [.2, .25])
def test_scattered_height_between_recordings(side):
    p = MicArray.square([1.2, 2.3, 1.4], side=side).positions
    t = np.vstack([p, p + [0., 0., .1]])
    q = MicArray.square([1.2, 2.3, 1.4 + 1e-9], side=np.float32(side))
    grid = ResponseGrid(t, t, layout="scattered")
    h, ids = grid.sample(q, return_indices=True)
    np.testing.assert_array_equal(ids, [-1] * len(p))
    np.testing.assert_allclose(h, p + [0., 0., 1e-9], rtol=0, atol=2e-15)


def test_scattered_float32_midpoint_on_a_tilted_edge():
    p = np.array([[1.2141421, 2.27, 1.41], [1.1858579, 2.29, 1.43],
                  [1.2341422, 2.3041422, 1.4041421]], np.float32)
    q = (p[0] + p[2]) / 2
    grid = ResponseGrid(p, np.eye(3), layout="scattered", max_distance=.021)
    np.testing.assert_allclose(grid.sample(q), [.5, 0., .5], rtol=0, atol=4e-6)
    with pytest.raises(ValueError, match="max_distance"):
        grid.sample(q * .99 + p[1] * .01)


def test_scattered_float32_point_on_a_tilted_face():
    p = np.float32([[1.2, 2.3, 1.4], [1.1653501, 2.294594, 1.3807604],
                    [1.1823784, 2.2900999, 1.4345176], [1.1383017, 2.3230708, 1.4214724]])
    q = .5 * (p[0] + .5 * (p[1] + p[2]))
    grid = ResponseGrid(p, np.eye(4), layout="scattered", max_distance=.032)
    h, row = grid.sample(q, return_indices=True)
    np.testing.assert_allclose(h, [.5, .25, .25, 0.], rtol=0, atol=5e-6)
    assert row == -1 and h[3] == 0.
    with pytest.raises(ValueError, match=r"microphone 1 is .* m from recording 3, exceeding max_distance=0.032 m"):
        grid.sample(np.stack([p[0], q * .99 + p[3] * .01]))


@pytest.mark.parametrize("shift", [0., .05])
def test_scattered_height_outside_two_sloping_faces(shift):
    p = np.array([[1.1, 2., 1.5], [1.1 + shift, 2.1, 1.5], [1.2, 2., 1.6], [1., 2., 1.6]])
    grid = ResponseGrid(p, p, layout="scattered")
    x = 1. + shift / 4
    for height in (1.5, 1.5 + 1e-9):
        q = MicArray.circle([x, 2.025, height], np.float32(.1), 1)
        h = grid.sample(q)[0]
        assert abs(h[0] - q.positions[0, 0]) <= np.spacing(np.float32(.1)) / 2
        np.testing.assert_allclose(h[1:], [2.025, height], rtol=0, atol=5e-15)
    with pytest.raises(ValueError, match="convex hull"):
        grid.sample(MicArray.circle([x, 2.025, 1.5 - 1e-9], np.float32(.1), 1))


@pytest.mark.parametrize("count", [2, 3, 4])
def test_scattered_rounded_radius_preserves_height(count):
    p = np.array([[1., 2., 1.5], [1.1, 2., 1.6], [1., 2.1, 1.5], [1., 2., 1.6]])[:count]
    y = 2. if count == 2 else 2.025
    q = MicArray.circle([.925, y, 1.525], np.float32(.1), 1)
    grid = ResponseGrid(p, p, layout="scattered")
    np.testing.assert_allclose(grid.sample(q)[0], [1.025, y, 1.525], rtol=0, atol=5e-15)


def test_scattered_distance_near_a_vertex():
    t = [1.125, 2., 1.5] + .125 * np.array([[0, 0, 0], [1, 0, 1], [0, 1, 1], [-1, -1, 1]])
    q = MicArray.circle([1., 2., 1.5 + 1e-9], np.float32(.125), 1)
    for pos in (q, q.positions):
        with pytest.raises(ValueError, match="max_distance"):
            ResponseGrid(t, np.eye(4), layout="scattered", max_distance=.05).sample(pos)


@pytest.mark.parametrize("sign", [-1, 1])
def test_scattered_motion_along_a_sloping_face(sign):
    p = [1.1, 2., 1.5] + .125 * np.array([[0, 0, 0], [0, 0, 1], [-1, 0, sign], [0, 1, 0]])
    q = MicArray.circle([1., 2., 1.5 + 1e-9], np.float32(.1), 1)
    for t in (p[:3], p):
        grid = ResponseGrid(t, t, layout="scattered")
        h, ids = grid.sample(q, return_indices=True)
        np.testing.assert_array_equal(ids, [-1])
        np.testing.assert_allclose(h[0], [1.1, 2., 1.5 + 1e-9], rtol=0, atol=1e-15)
        with pytest.raises(ValueError, match="max_distance"):
            ResponseGrid(t, t, layout="scattered", max_distance=.05).sample(q)


@pytest.mark.parametrize("align", [False, True])
def test_separate_recordings_at_the_same_coordinates(align):
    p = np.array([[1., .5, 1.1], [1.04, .5, 1.1]])
    src = [.2, .5, 1.1]
    rng = np.random.default_rng(69)
    h = rng.normal(size=(2, 2, 80))
    signal = rng.normal(size=120)
    grids = [ResponseGrid(p, h[0]), ResponseGrid(p[::-1], h[1], layout="scattered")]
    q = p.mean(axis=0)
    start = np.stack([h[0, 0], h[1, 1]])
    end = np.stack([g.sample_aligned(q, src, FS) if align else g.sample(q) for g in grids])
    with Auralizer(fs=FS, duration=.01) as player:
        player.add_measured_source("s", src, signal, grids, align=align, loop=False)
        grids.reverse()
        player.set_array(np.stack([p[0]] * 2).astype(np.float32))
        player.preload()
        a = player.step(40)
        player.set_array([q, q])
        b = player.step(40)
        np.testing.assert_array_equal(player.response("s", previous=True)["recording_indices"], [0, 1])
        np.testing.assert_array_equal(player.response("s")["recording_indices"], [-1, -1])
        c = player.step(40)
    before = np.stack([np.convolve(signal, row)[:120] for row in start])
    after = np.stack([np.convolve(signal, row)[:120] for row in end])
    fade = (np.arange(40) + .5) / 40
    np.testing.assert_allclose(a, before[:, :40], atol=1e-12)
    np.testing.assert_allclose(b, before[:, 40:80] * (1 - fade) + after[:, 40:80] * fade, atol=1e-12)
    np.testing.assert_allclose(c, after[:, 80:], atol=1e-12)


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_colocated_channels_keep_their_own_recordings(align, layout):
    p = np.array([[1., .5, 1.], [1.05, .5, 1.], [1.1, .5, 1.]])
    h = np.random.default_rng(312).normal(size=(5, 3, 80))
    src = [.2, .5, 1.]
    grids = [ResponseGrid(p, rows, layout=layout) for rows in h]
    grids[-1] = ResponseGrid(p[::-1], h[-1], layout=layout)
    q = p[:2].mean(axis=0)
    for points in ([q, q, p[1], p[1], p[1]], [p[0], p[0], p[0], p[0], p[0]]):
        expected, indices = [], []
        for grid, point in zip(grids, points):
            if align:
                row, i = grid.sample_aligned(point, src, FS, return_indices=True)
            else:
                row, i = grid.sample(point, return_indices=True)
            expected.append(row)
            indices.append(i)
        with Auralizer(fs=FS, duration=.01) as player:
            player.add_measured_source("s", src, [1.], grids, loop=False, align=align)
            player.set_array(points)
            np.testing.assert_allclose(player.step(80), expected, atol=1e-12)
            np.testing.assert_array_equal(player.response("s")["recording_indices"], indices)


def test_colocated_channel_precision():
    point = [1., .5, 1.]
    q = [1. + 1e-8, .5, 1.]
    h = np.eye(1, 16)
    low = ResponseGrid(np.float32([point]), h)
    high = ResponseGrid([point], h)
    with Auralizer(fs=FS, duration=.002) as player:
        player.set_array([q, q])
        player.add_measured_source("s", SRC, [1.], [low, high])
        with pytest.raises(ValueError, match="channel 1"):
            player.step(16)


def test_recording_channel_count_and_retry():
    wide = ResponseGrid(MICS, np.eye(2, 16))
    narrow = ResponseGrid(MICS[:1], 3 * np.eye(1, 16))
    args = ("s", SRC, [1., 2., 3.])
    with Auralizer(fs=FS, duration=.002) as player:
        for bad in ([], [wide, None]):
            with pytest.raises(TypeError, match="ResponseGrid"):
                player.add_measured_source(*args, bad)
        player.add_measured_source(*args, [wide])
        player.add_measured_source(*args, (wide, narrow))
        with pytest.raises(ValueError, match="per microphone"):
            player.add_measured_source("t", SRC, [1.], [wide])
        with pytest.raises(ValueError, match="per microphone"):
            player.set_array(MICS[0])
        player.set_array(MICS)
        with pytest.raises(ValueError, match="per microphone"):
            player.add_measured_source(*args, [narrow])
        with pytest.raises(ValueError, match="channel 1"):
            player.step(3)
        player.set_array(MICS[[0, 0]])
        np.testing.assert_allclose(player.step(3), [[1., 2., 3.], [3., 6., 9.]], atol=1e-12)


def test_recording_error_identifies_source_and_channel():
    p = np.array([[1., .5, 1.1], [1.1, .5, 1.1]])
    wide = ResponseGrid(p, np.eye(2, 16))
    tight = ResponseGrid(p, np.eye(2, 16), max_distance=.06)
    with Auralizer(fs=FS, duration=.002) as player:
        player.set_array([[1.03, .5, 1.1]] * 3)
        player.add_measured_source("left", SRC, [1.], wide)
        player.add_measured_source("right", SRC, [1.], [wide, wide, tight])
        error = r"source 'right', channel 2: position is 0\.07 m from recording 1"
        with pytest.raises(ValueError, match=error):
            player.preload()
        with pytest.raises(ValueError, match=error):
            player.step(8)


def test_channel_grids_preserve_array_precision():
    p = MicArray.square([1.1, 1.3, 1.2], side=.04)
    grids = [ResponseGrid([point], [row]) for point, row in zip(p.positions, np.eye(4, 16))]
    with Auralizer(fs=FS, duration=.002) as player:
        player.set_array(MicArray.square(np.float32([1.1, 1.3, 1.2]), side=np.float32(.04)))
        player.add_measured_source("s", SRC, [1.], grids, loop=False)
        np.testing.assert_allclose(player.step(4), np.eye(4), atol=1e-12)


def test_measured_source_configuration():
    p = np.array([[1., 1.2, 1.4], [1.04, 1.2, 1.4]])
    grid = ResponseGrid(p, np.eye(2, 16), layout="scattered")
    with Auralizer(fs=FS, duration=.002, interpolate=True) as player:
        args = ("s", [.1, .2, 1.], [1., 2.])
        player.add_measured_source(*args, grid)
        player.set_array(p.astype(np.float32))
        with pytest.raises(ValueError, match="16 samples"):
            player.add_measured_source(*args, ResponseGrid(p, np.eye(2, 15)))
        with pytest.raises(ValueError, match="linear"):
            player.add_measured_source(*args, grid, method="cubic")
        with pytest.raises(ValueError, match="room"):
            player.add_source(*args)
        with pytest.raises(ValueError, match="room"):
            player.labels()
        with pytest.raises(ValueError, match="measured"):
            player.preload_grid("s", [1.], [1.], 1.)
        with pytest.raises(ValueError, match="fixed position"):
            player.preload_source_route("s", p)
        with pytest.raises(ValueError, match="simulated"):
            player.preload_route(p)
        np.testing.assert_allclose(player.step(4), [[1., 2., 1., 2.], [0., 1., 2., 1.]], atol=1e-12)


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_wall_error_identifies_query_and_original_recording(layout):
    occ = np.zeros((10, 10))
    occ[:7, 5] = 1
    r = Room(occ, cell=.1, backend="numpy", double_diffraction="utd", use_numba=False)
    p = np.array([[.75, .45, 1.], [.25, .45, 1.]])
    grid = ResponseGrid(p, np.eye(2), layout=layout)
    queries = np.tile(p[1], (2050, 1))
    queries[-1, 0] = .35
    with pytest.raises(ValueError, match="microphone 2049 and recording 0"):
        grid.sample(queries, room=r)
    np.testing.assert_array_equal(grid.sample(p, room=r), np.eye(2))


@pytest.mark.parametrize("align", [False, True])
def test_measured_playback_wall(align):
    occ = np.zeros((10, 10))
    occ[:7, 5] = 1
    r = Room(occ, cell=.1, backend="numpy", double_diffraction="utd")
    p = np.array([[.25, .45, 1.], [.75, .45, 1.]])
    grid = ResponseGrid(p, np.eye(2, 80))
    with Auralizer(r, fs=FS, duration=.01) as player:
        player.add_measured_source("s", [.1, .45, 1.], [1.], grid, align=align)
        player.set_array([.35, .45, 1.])
        with pytest.raises(ValueError, match="source 's'.*through a wall.*recording 1"):
            player.step(16)
        player.set_array(p[0])
        np.testing.assert_allclose(player.step(16), 1., atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lanczos_weights_and_limits(dtype):
    x = 1. + .04 * np.arange(12)
    p = np.column_stack((x, np.ones((len(x), 2))))
    grid = ResponseGrid(p.astype(dtype), np.eye(len(p)))
    q = np.vstack((p, p[0] * .75 + p[1] * .25, p[5] * .625 + p[6] * .375))
    out = grid.sample(q, method="lanczos")
    np.testing.assert_array_equal(out[:len(p)], np.eye(len(p)))
    np.testing.assert_allclose(out[-2, :2], [.75, .25], atol=5e-6)
    d = (q[-1, 0] - x) / .04
    weights = np.where(abs(d) < 4, np.sinc(d) * np.sinc(d / 4), 0.)
    np.testing.assert_allclose(out[-1], weights / weights.sum(), atol=5e-6)
    np.testing.assert_allclose(out.sum(axis=1), 1., atol=1e-14)
    with pytest.raises(ValueError, match="max_distance"):
        ResponseGrid(p, np.eye(len(p)), max_distance=.1).sample(q, method="lanczos")
    with pytest.raises(ValueError, match="equally spaced"):
        ResponseGrid(p[1:] ** 2, np.eye(len(p) - 1)).sample(q[-1], method="lanczos")


def test_cubic_cancellation_in_last_sample():
    points = np.column_stack((np.arange(1., 5.), np.ones((4, 2))))
    q = [[2.39, 1., 1.], [2.5, 1., 1.]]
    h = np.full((4, 32769), 30001.3)
    h[::2] *= -1
    full = ResponseGrid(points, h).sample(q, method="cubic")
    last = ResponseGrid(points, h[:, -1:]).sample(q, method="cubic")
    np.testing.assert_array_equal(full[:, -1:], last)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_long_recordings_with_shared_neighbours(dtype):
    points = np.array([[1., 1., 1.], [2., 1., 1.], [3., 1., 1.]])
    h = np.random.default_rng(23).integers(-800, 800, size=(3, 65542)).astype(dtype)[:, ::2]
    grid = ResponseGrid(points, h)
    q = [[1.1, 1., 1.], [1.8, 1., 1.], [2., 1., 1.], [2.5, 1., 1.]]
    weights = [[.9, .1, 0.], [.2, .8, 0.], [0., 1., 0.], [0., .5, .5]]
    np.testing.assert_allclose(grid.sample(q), weights @ h, rtol=1e-12, atol=5e-13)


@pytest.mark.parametrize("method", ["cubic", "quintic", "lanczos"])
def test_interpolation_along_different_axes_in_one_batch(method):
    axis = 1. + .04 * np.arange(8)
    p = np.array(np.meshgrid(axis, axis, axis)).reshape(3, -1).T
    h = np.random.default_rng(23).normal(size=(len(p), 511)).astype(np.float32)
    grid = ResponseGrid(p, h)
    q = np.vstack([axis[3] + .02 * np.eye(3), p[37], [1.14, 1.14, 1.14]])
    for sample in (grid.sample, lambda pos, **kw: grid.sample_aligned(pos, [1., 1., .2], FS, **kw)):
        batch, indices = sample(q, method=method, return_indices=True)
        np.testing.assert_array_equal(indices, [-1, -1, -1, 37, -1])
        singles = np.stack([sample(pos, method=method) for pos in q])
        np.testing.assert_allclose(batch, singles, atol=1e-13)


@pytest.mark.parametrize("method", ["linear", "cubic", "quintic", "lanczos"])
def test_grid_roundoff_at_recorded_positions(method):
    x = .1 + .04 * np.arange(12)
    p = np.column_stack((x, np.ones((len(x), 2))))
    h = np.eye(len(p), 96)
    grid = ResponseGrid(p, h, max_distance=.02)
    q = np.array([.34, 1., 1.])
    for sample in (grid.sample, lambda pos, **kw: grid.sample_aligned(pos, [.2, .5, 1.], FS, **kw)):
        out, row = sample(q, method=method, return_indices=True)
        assert row == 6
        np.testing.assert_array_equal(out, h[6])
        with pytest.raises(ValueError, match="max_distance"):
            sample(q + [1e-6, 0., 0.], method=method)
        np.testing.assert_array_equal(sample(np.nextafter(p[-1], np.inf), method=method), h[-1])
        with pytest.raises(ValueError, match="within"):
            sample(p[-1] + [1e-6, 0., 0.], method=method)


@pytest.mark.parametrize("origin,precision", [(500000., float), (1., np.float32)])
def test_lanczos_uniform_steps_after_coordinate_rounding(origin, precision):
    x = (origin + .02 * np.arange(12)).astype(precision)
    p = np.column_stack((x, np.ones((len(x), 2))))
    h = np.eye(len(p))
    grid = ResponseGrid(p, h)
    q = p[5] * .625 + p[6] * .375
    d = 5.375 - np.arange(len(p))
    w = np.where(abs(d) < 4, np.sinc(d) * np.sinc(d / 4), 0.)
    np.testing.assert_allclose(grid.sample(q, method="lanczos"), w / w.sum(), atol=1e-8)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_compiled_response_grid(dtype, layout):
    pytest.importorskip("numba")
    axes = np.arange(8) * .04
    p = np.stack(np.meshgrid(axes, axes, axes), -1).reshape(-1, 3)
    rng = np.random.default_rng(15)
    h = rng.standard_normal((len(p), 240)).astype(dtype)[:, ::2]
    h.flags.writeable = False
    q = np.vstack((p[0], [.135, .144, .154], [.125, .137, .142], [.248, .18, .011], p[-1]))
    ref, fast = [ResponseGrid(p, h, layout=layout, use_numba=v) for v in (False, True)]
    methods = ["linear"] if layout == "scattered" else ["linear", "cubic", "quintic", "lanczos"]
    for method in methods:
        np.testing.assert_array_equal(fast.sample(p, method=method), h)
        a = ref.sample(q, method=method, return_indices=True)
        b = fast.sample(q, method=method, return_indices=True)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_allclose(a[0], b[0], atol=1e-13)
        for offset, width in [(0., .002), (-.002, .001), (.013, .003), (2., .002), (0., 10.), (0., 1e-12)]:
            args = dict(method=method, time_offset=offset, half_width=width)
            a, b = [g.sample_aligned(q, [.3, .5, .4], FS, **args) for g in (ref, fast)]
            np.testing.assert_allclose(a, b, atol=1e-13)


@pytest.mark.parametrize("layout", ["grid", "scattered"])
def test_measured_playback_compiles_before_motion(layout):
    pytest.importorskip("numba")
    from diffractroom._numba_stream import align_rows, delay_kernel, mix_rows

    def signatures():
        return [set(fn.signatures) for fn in (mix_rows, delay_kernel, align_rows)]

    axis = np.arange(10) * .04
    p = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)
    h = np.zeros((len(p), 441), np.float32)
    h[:, 200] = 1.
    grid = ResponseGrid(p, h, layout=layout, use_numba=True)
    q = .04 * np.array([[2.2, 2.3, 1.4], [2.4, 1.5, 1.6], [2.5, 1.6, .6], [2.3, .8, .7]])
    with Auralizer(fs=44100, duration=.01, cache=0) as player:
        method = "lanczos" if layout == "grid" else "linear"
        player.add_measured_source("s", [.8, .4, .2], [1.], grid, align=True, method=method)
        ready = signatures()
        assert all(ready)
        for pose in (p[:4], p[444:448] + .003, q):
            player.set_array(pose)
            assert np.isfinite(player.step(441)).all()
            assert signatures() == ready


def test_compiled_delay_kernel():
    pytest.importorskip("numba")
    from diffractroom._stream_grid import _delay_kernel

    shifts = np.r_[np.linspace(-2., 2., 4097), -1e5, 1e6, 1e-14, -.5 + 1e-14, .5 - 1e-14]
    gains = np.cos(shifts)
    ref = _delay_kernel(gains, shifts, 80)
    fast = _delay_kernel(gains, shifts, 80, compiled=True)
    np.testing.assert_array_equal(fast[0], ref[0])
    np.testing.assert_allclose(fast[1], ref[1], rtol=0, atol=3e-15)


def test_compiled_response_grid_input():
    with pytest.raises(ValueError, match="use_numba"):
        ResponseGrid([[0, 0, 0]], [[1]], use_numba="yes")
    with pytest.raises(ValueError, match="float32"):
        ResponseGrid([[0, 0, 0]], [[1]], use_numba=True)


def test_lanczos_oblique_wave():
    x = np.arange(8) * .04
    p = np.array(np.meshgrid(x, x, x)).reshape(3, -1).T
    k = 2 * np.pi * 2400 / 343
    direction = np.array([.6, 0., .8])

    def wave(points):
        phase = k * (points @ direction)
        return np.column_stack((np.sin(phase), np.cos(phase)))

    q = np.array([[.14, .14, .14], [.123, .137, .14]])
    grid = ResponseGrid(p, wave(p))
    out = grid.sample(q, method="lanczos")
    np.testing.assert_allclose(out, wave(q), atol=.02)
    assert np.linalg.norm(out - wave(q)) < np.linalg.norm(grid.sample(q) - wave(q))


def test_scattered_rounded_edge():
    p = np.array([[1., 1.2, 1.], [1.2, 1.2, 1.], [1., 2.2, 1.]])
    grid = ResponseGrid(p, np.eye(3), layout="scattered", max_distance=.101)
    np.testing.assert_allclose(grid.sample(np.array([1.1, 1.2, 1.], "f")), [.5, .5, 0.], atol=1e-6)
    with pytest.raises(ValueError, match="max_distance"):
        grid.sample([1.1, 1.20001, 1.])


def test_scattered_boundaries_and_missing_positions():
    p = np.array([[0., 0., 1.], [0., 2., 1.], [3., 0., 1.]])
    h = np.eye(3)
    grid = ResponseGrid(p, h, layout="scattered", max_distance=1.)
    np.testing.assert_allclose(grid.sample([0., 1., 1.]), [.5, .5, 0.])
    np.testing.assert_array_equal(grid.sample(p), h)
    with pytest.raises(ValueError, match="max_distance"):
        grid.sample([1., .5, 1.])
    with pytest.raises(ValueError, match="convex hull"):
        grid.sample([2., 1., 1.])
    with pytest.raises(ValueError, match="line or plane"):
        grid.sample([0., 1., 1.001])
    with pytest.raises(ValueError, match="distinct"):
        ResponseGrid(p[[0, 1, 1]], h, layout="scattered")
    with pytest.raises(ValueError, match="layout"):
        ResponseGrid(p, h, layout="unknown")
    with pytest.raises(ValueError, match="max_distance"):
        ResponseGrid(p[:2], h[:2], max_distance=.8).sample([0., 1., 1.])


def test_scattered_alignment_and_wall():
    p = np.array([[.45, .55, 1.], [.85, .55, 1.], [.45, .85, 1.]])
    source = [.25, .55, 1.]
    h = np.zeros((3, 96))
    h[0, 10] = h[1, 30] = 1.
    grid = ResponseGrid(p, h, layout="scattered")
    q = [.75, .55, 1.]
    result = grid.sample_aligned(q, source, 17000, sound_speed=340.)
    np.testing.assert_allclose(result, np.eye(1, 96, k=25)[0], atol=1e-14)
    occ = np.zeros((12, 12), np.uint8)
    occ[:7, 6] = 1
    room = Room(occ, cell=.1, backend="numpy", double_diffraction="utd", use_numba=False)
    with pytest.raises(ValueError, match="through a wall"):
        grid.sample_aligned(q, source, 17000, room=room)
    np.testing.assert_array_equal(grid.sample_aligned(p, source, 17000, room=room), h)


def test_recording_offset_and_search_window():
    p = np.array([[1.04, 0., 0.], [1., 0., 0.], [1.08, 0., 0.], [1.12, 0., 0.]])
    h = np.zeros((4, 160), dtype=np.int16)
    h[0, 47] = -32768
    h[1, 45] = 100
    h[2, 49] = 50
    h[:, 110] = 1000
    grid = ResponseGrid(p, h)
    kw = dict(source=[0., 0., 0.], fs=17000, sound_speed=340.)
    lag, offsets = grid.estimate_time_offset(**kw, window=[45 / 17000, 110 / 17000], return_offsets=True)
    np.testing.assert_allclose(offsets * 17000, [-5., -5., -5., np.nan], atol=1e-12)
    assert lag == pytest.approx(-5 / 17000)
    assert grid.estimate_time_offset(**kw) > 0.
    with pytest.raises(ValueError, match="nonzero"):
        grid.estimate_time_offset(**kw, window=(0., 45 / 17000))
    for window in ([0.], [2., 1.], [-1., 1.], [0., np.nan], [1., 2.], [0., 1j], [0., np.ma.masked]):
        with pytest.raises(ValueError, match="window"):
            grid.estimate_time_offset(**kw, window=window)


def test_recording_offset_window_precision():
    fs = 16000
    h = np.zeros((1, 64))
    h[0, [16, 21, 32]] = [2., 1., 3.]
    grid = ResponseGrid([[.34, 0., 0.]], h)

    def offset(window):
        return grid.estimate_time_offset([0., 0., 0.], fs, sound_speed=340., window=window)

    assert offset([16 / fs, 32 / fs]) == pytest.approx(0.)
    rounded = np.array([16 / fs, 32 / fs], dtype=np.float32)
    for times in (rounded, rounded.astype(float)):
        assert offset(times) == pytest.approx(16 / fs)


def test_recording_offset_skips_blocked_paths():
    occ = np.zeros((10, 10))
    occ[:7, 5] = 1
    r = Room(occ, cell=.1, sound_speed=340., backend="numpy", double_diffraction="utd", use_numba=False)
    p = [[.25, .45, 1.], [.75, .45, 1.]]
    h = np.zeros((2, 80))
    h[0, 17] = -1.
    h[1, 70] = 2.
    grid = ResponseGrid(p, h, layout="scattered")
    s = [.15, .45, 1.]
    lag, offsets = grid.estimate_time_offset(s, 17000, room=r, return_offsets=True)
    assert lag == pytest.approx(12 / 17000)
    assert offsets[0] == lag and np.isnan(offsets[1])
    with pytest.raises(ValueError, match="direct path"):
        ResponseGrid(p[1:], h[1:]).estimate_time_offset(s, 17000, room=r)


def test_response_grid_aligned_impulse_and_late_reflection():
    p = [[1., 0., 0.], [1.04, 0., 0.]]
    h = np.zeros((2, 128))
    h[0, [55, 111]] = [1., .2]
    h[1, [57, 116]] = [1., .3]
    grid = ResponseGrid(p, h)
    query = [1.02, 0., 0.]
    kw = dict(source=[0., 0., 0.], fs=17000, sound_speed=340.)
    kw["time_offset"] = grid.estimate_time_offset(**kw)
    assert kw["time_offset"] == pytest.approx(5 / 17000)
    expected = np.zeros(128)
    expected[[56, 111, 116]] = [1., .1, .15]
    np.testing.assert_allclose(grid.sample_aligned(query, **kw), expected, atol=1e-14)
    np.testing.assert_array_equal(grid.sample_aligned(p, **kw), h)
    assert grid.sample_aligned(np.empty((0, 3)), **kw).shape == (0, 128)


@pytest.mark.parametrize("method", ["linear", "cubic", "quintic"])
def test_response_grid_aligned_fractional_delay(method):
    x = 1. + .015 * np.arange(6)
    p = np.column_stack((x, np.zeros((6, 2))))
    t = np.arange(160)
    h = np.sinc(.35 * (t - x[:, None] * 50))
    grid = ResponseGrid(p, h)
    q = (p[2] + p[3]) / 2
    aligned = grid.sample_aligned(q, [0., 0., 0.], 17000, sound_speed=340., method=method)
    np.testing.assert_allclose(aligned[36:68], np.sinc(.35 * (t[36:68] - q[0] * 50)), atol=5e-5)
    ordinary = grid.sample(q, method=method)
    late = t > q[0] * 50 + .002 * 17000
    weights = ResponseGrid(p, np.eye(len(p))).sample(q, method=method)
    delay = np.abs(t[late] - x[:, None] * 50)
    decay = .5 + .5 * np.cos(np.pi * np.clip((delay - 17) / 17, 0., 1.))
    np.testing.assert_allclose(aligned[late], ordinary[late] - weights @ (h[:, late] * decay), atol=1e-15)
    outside = t > x.max() * 50 + .002 * 17000
    np.testing.assert_array_equal(aligned[outside], ordinary[outside])


def test_response_grid_fractional_delay_is_continuous():
    h = np.zeros((2, 160))
    h[0, 50] = h[1, 84] = 1.
    grid = ResponseGrid([[1., 0., 0.], [1.68, 0., 0.]], h)
    samples = 66.5 + np.array([-1e-8, 0., 1e-8])
    q = np.column_stack((samples / 50., np.zeros((3, 2))))
    result = grid.sample_aligned(q, [0., 0., 0.], 17000, sound_speed=340.)
    np.testing.assert_allclose(result[0], result[-1], rtol=0., atol=3e-8)
    np.testing.assert_allclose(result[1, 51:83], result[1, 82:50:-1], atol=1e-14)
    np.testing.assert_allclose(result.sum(axis=1), 1., atol=1e-14)


@pytest.mark.parametrize("offset", [-.003, 0., .007])
def test_response_grid_aligned_batch(offset):
    p = np.indices((8, 8, 8)).reshape(3, -1).T * .04
    rng = np.random.default_rng(321)
    h = rng.normal(size=(len(p), 128)).astype(np.float32)
    grid = ResponseGrid(p, h)
    q = rng.uniform(.08, .18, (47, 3))
    q[::5] = p[::55][:len(q[::5])]
    q[1::5, :2] = [.04, .08]
    kw = dict(source=[.4, .1, .3], fs=16000, time_offset=offset, method="quintic")
    expected = np.stack([grid.sample_aligned(mic, **kw) for mic in q])
    result = grid.sample_aligned(q, **kw)
    np.testing.assert_allclose(result, expected, atol=5e-14)
    np.testing.assert_array_equal(result[::5], h[::55][:len(q[::5])])


@pytest.mark.parametrize("method", ["linear", "quintic"])
def test_response_grid_single_arrivals_at_recording_ends(method):
    p = np.array([[.04 * i, .2, 1.4] for i in range(90)], dtype=np.float32)
    h = np.random.default_rng(451).normal(size=(len(p), 192)).astype(np.float32)[:, ::2]
    grid = ResponseGrid(p, h)
    # Target windows can clip either end or miss the recording while a neighbour still overlaps.
    q = np.array([[x, .2, 1.4] for x in [.15, .75, 1.67, 2.73, 3.35]])
    kw = dict(source=[0., .2, 1.4], fs=16000, sound_speed=320., time_offset=-.0025, method=method)
    batch = grid.sample_aligned(q, **kw)
    single = np.stack([grid.sample_aligned(mic, **kw) for mic in q])
    np.testing.assert_allclose(single, batch, rtol=1e-14, atol=1e-14)


def test_response_grid_aligns_around_a_pillar():
    occ = np.zeros((16, 16), np.uint8)
    occ[6, 5] = 1
    r = Room(occ, cell=.1, sound_speed=340., backend="numpy", double_diffraction="utd", use_numba=False)
    src = np.array([.15, .65, 1.])
    p = np.array([[1.05, .25 + .2 * j, 1.] for j in range(6)])
    t = np.arange(120)
    length = np.linalg.norm(p - src, axis=1)
    length[2] = np.hypot(.35, .05) + .1 + np.hypot(.45, .05)
    h = np.sinc(.35 * (t - length[:, None] * 50))
    q = np.array([[1.05, y, 1.] for y in [.35, .50, .65, .95]])
    np.testing.assert_array_equal(r.line_of_sight(src, p), [True, True, False, True, True, True])
    np.testing.assert_array_equal(r.line_of_sight(src, q), [True, True, False, True])
    grid = ResponseGrid(p, h)
    aligned = grid.sample_aligned(q, src, 17000, sound_speed=340.)
    result = grid.sample_aligned(q, src, 17000, room=r)
    np.testing.assert_array_equal(result[[0, 3]], aligned[[0, 3]])
    np.testing.assert_array_equal(result[2], h[2])
    assert np.max(abs(result[1] - aligned[1])) > .01
    expected = np.sinc(.35 * (t - np.linalg.norm(q[1] - src) * 50))
    np.testing.assert_allclose(result[1, 34:59], expected[34:59], atol=5e-5)

    # Both neighbours are clear but the path to the midpoint crosses the pillar.
    sparse = ResponseGrid(p[[0, 4]], h[[0, 4]])
    actual = sparse.sample_aligned(q[2], src, 17000, room=r)
    np.testing.assert_allclose(actual[34:59], h[2, 34:59], atol=5e-5)
    with pytest.raises(ValueError, match="source"):
        grid.sample_aligned(q, [.55, .65, 1.], 17000, room=r)
    with pytest.raises(ValueError, match="microphone"):
        ResponseGrid(p + [0., 0., 2.], h).sample_aligned(q + [0., 0., 2.], src, 17000, room=r)
    with pytest.raises(TypeError, match="room"):
        grid.sample_aligned(q, src, 17000, room=occ)


def test_response_grid_checks_only_contributing_microphones():
    occ = np.zeros((16, 16), np.uint8)
    occ[6, 5] = 1
    r = Room(occ, cell=.1, backend="numpy", double_diffraction="utd")
    src = np.array([.15, .65, 1.])
    p = np.array([[1.05, .65 + .15 * j, 1.] for j in range(6)], dtype=np.float32)
    np.testing.assert_array_equal(r.line_of_sight(src, p), [False, True, True, True, True, True])
    h = np.eye(6, 120, k=48)
    grid = ResponseGrid(p, h)
    q = [1.05, 1.025, 1.]
    cubic = grid.sample_aligned(q, src, 17000, method="cubic")
    assert np.max(abs(cubic - grid.sample(q, method="cubic"))) > .1
    np.testing.assert_array_equal(grid.sample_aligned(q, src, 17000, method="cubic", room=r), cubic)
    shifted = grid.sample_aligned(q, src, 17000, method="quintic", room=r)
    straight = grid.sample_aligned(q, src, 17000, method="quintic")
    assert np.max(abs(shifted - straight)) > .001


def test_response_grid_disconnected_room_uses_ordinary_interpolation():
    occ = np.zeros((12, 12), np.uint8)
    occ[:, 5] = 1
    r = Room(occ, cell=.1, origin=(-1., -1.), backend="numpy", double_diffraction="utd", use_numba=False)
    p = np.array([[-.2, -.7, 1.], [-.2, -.5, 1.]])
    grid = ResponseGrid(p, np.eye(2, 100, k=30))
    q = p.mean(axis=0)
    src = [-.8, -.4, 1.]
    assert r.first_arrival(src, q, check_model=False) is None
    np.testing.assert_array_equal(grid.sample_aligned(q, src, 16000, room=r), grid.sample(q))
    p = [[-.75, -.7, 1.], [-.2, -.7, 1.]]
    grid = ResponseGrid(p, np.array([[1., 0.], [0., 0.]]))
    for x in (-.65, -.25):
        with pytest.raises(ValueError, match="separate grids"):
            grid.sample_aligned([x, -.7, 1.], src, 16000, room=r)


def test_response_grid_wide_spacing_does_not_duplicate_arrivals():
    h = np.zeros((2, 256))
    h[0, 50] = h[1, 150] = 1.
    h[:, 220] = .25
    grid = ResponseGrid([[1., 0., 0.], [3., 0., 0.]], h)
    q = [[1.5, 0., 0.], [2., 0., 0.], [2.5, 0., 0.]]
    result = grid.sample_aligned(q, [0., 0., 0.], 16500, sound_speed=330.)
    expected = np.zeros_like(result)
    expected[np.arange(3), [75, 100, 125]] = 1.
    expected[:, 220] = .25
    np.testing.assert_allclose(result, expected, atol=1e-13)


@pytest.mark.parametrize("shift", [4, 16, 17, 23, 34, 40])
@pytest.mark.parametrize("lag", [13, 17, 25, 34, 39])
def test_aligned_reflection_moves_once(shift, lag):
    arrivals = np.array([60, 60 + 2 * shift])
    positions = np.column_stack((arrivals / 50., np.zeros((2, 2))))
    h = np.zeros((2, 200))
    h[np.arange(2), arrivals] = 1.
    h[np.arange(2), arrivals + lag] = .5
    actual = ResponseGrid(positions, h).sample_aligned(positions.mean(axis=0), [0., 0., 0.],
                                                       17000, sound_speed=340.)
    fraction = .5 + .5 * np.cos(np.pi * np.clip((lag - 17) / 17, 0., 1.))
    expected = np.zeros(200)
    expected[60 + shift] = 1.
    expected[60 + shift + lag] += .5 * fraction
    expected[arrivals + lag] += .25 * (1 - fraction)
    np.testing.assert_allclose(actual, expected, atol=3e-14)


def test_response_grid_reuses_horizontal_paths_across_heights(monkeypatch):
    occ = np.zeros((14, 20), np.uint8)
    occ[:7, 10] = 1
    r = Room(occ, cell=.1, backend="numpy", double_diffraction="utd", use_numba=False)
    src = np.array([.25, .3, .65])
    p = np.array([[x, .45, z] for x in (1.5, 1.7) for z in (1., 1.2)])
    q = np.array([[1.6, .45, z] for z in (1.05, 1.1, 1.15)])
    t = np.arange(180)

    def pulse(points):
        lengths = [r.first_arrival(src, m, check_model=False)["length"] for m in points]
        return np.sinc(.35 * (t - 50 * np.array(lengths)[:, None]))

    grid = ResponseGrid(p, pulse(p))
    expected = pulse(q)
    original = r.line_of_sight
    seen = []

    def record(a, b):
        if np.array_equal(a, src):
            seen.extend(b[:, :2].tolist())
        return original(a, b)

    monkeypatch.setattr(r, "line_of_sight", record)
    result = grid.sample_aligned(q, src, 17150, sound_speed=343., room=r)
    np.testing.assert_allclose(result[:, 70:86], expected[:, 70:86], atol=5e-5)
    assert sorted(seen) == [[1.5, .45], [1.6, .45], [1.7, .45]]


def test_response_grid_aligned_boundary_and_invalid_input():
    h = np.zeros((2, 120))
    h[0, -1] = 1.
    grid = ResponseGrid([[0., 0., 0.], [.04, 0., 0.]], h)
    q = [.02, 0., 0.]
    kw = dict(source=[0., 0., 0.], fs=17000, sound_speed=340.)
    np.testing.assert_array_equal(grid.sample_aligned(q, **kw)[:40], np.zeros(40))
    for changes in (dict(fs=0), dict(sound_speed=np.nan), dict(source=[0., 0.]),
                    dict(time_offset=np.inf), dict(half_width=-.1), dict(method="unknown")):
        with pytest.raises(ValueError):
            grid.sample_aligned(q, **{**kw, **changes})


def test_response_grid_rejects_masked_measurements():
    p = np.array([[1., 0., 0.], [1.04, 0., 0.]])
    h = np.zeros((2, 128))
    h[1, 52] = 9.96921e36
    with pytest.raises(ValueError, match="masked"):
        ResponseGrid(p, np.ma.masked_equal(h, h[1, 52]))
    with pytest.raises(ValueError, match="masked"):
        ResponseGrid(p, list(np.ma.masked_equal(h, h[1, 52])))
    with pytest.raises(ValueError, match="masked"):
        ResponseGrid(tuple(np.ma.masked_equal(p, 1.)), h)
    with pytest.raises(ValueError, match="masked"):
        ResponseGrid(np.ma.masked_equal(p, 1.), h)
    grid = ResponseGrid(p, np.ma.array(np.zeros_like(h), mask=False))
    missing = np.ma.masked_equal(p[0], 1.)
    with pytest.raises(ValueError, match="masked"):
        grid.sample(missing)
    with pytest.raises(ValueError, match="masked"):
        grid.sample([p[1], missing])
    with pytest.raises(ValueError, match="masked"):
        grid.sample_aligned(p, missing, 16000)


def test_response_grid_invalid_measurements():
    p = np.array([[0., 1., 2.], [0., 2., 2.], [1., 1., 2.], [1., 2., 2.]])
    h = np.ones((4, 10))
    for invalid in (p[:-1], p[[0, 1, 2, 2]], p[:, :2], p * np.nan, p + 1j):
        with pytest.raises(ValueError):
            ResponseGrid(invalid, h[:len(invalid)])
    for invalid in (h.T, h[:, :0], h[0], h * np.inf, h + 1j):
        with pytest.raises(ValueError):
            ResponseGrid(p, invalid)
    grid = ResponseGrid(p, h)
    for invalid in ([], [1., 2.], [1., 1., np.nan], [0., 1., 2.01], [1., 0., 2.], p + 1j):
        with pytest.raises(ValueError):
            grid.sample(invalid)
    with pytest.raises(ValueError, match="method"):
        grid.sample(p[0], method="nearest")


def test_grid_quintic_neighbours():
    from diffractroom._stream_grid import _grid_weights

    axis = np.r_[np.arange(7.), 7.25]
    points = np.array([0., .5, 1.5, 2.25, 3.75, 4.5, 6.5, 7.25])
    i, w = _grid_weights(axis, points, True, quintic=True)
    ci, cw = _grid_weights(axis, points, True)
    expected = (axis[ci] ** 5 * cw).sum(axis=1)
    expected[3:5] = points[3:5] ** 5
    np.testing.assert_allclose((axis[i] ** 5 * w).sum(axis=1), expected)


def test_grid_quintic_during_replacement(monkeypatch):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    axis = 1. + np.arange(6) / 16
    entered, gate = threading.Event(), threading.Event()
    pulse = np.r_[1., np.zeros(159)]

    def responses(pos, arr, **kw):
        if pos[0] == axis[-1]:
            entered.set()
            assert gate.wait(10)
        return ((pos[0] - 1.) * 16) ** 5 * pulse[None, :]

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, background=True) as a:
        a.set_array((2., 1., 1.))
        a.add_source("s", (1., 1., 1.), pulse)
        a.preload_source_grid("s", axis[:3], 1., 1., method="quintic")
        a.step(160)
        future = a.preload_source_grid("s", axis, 1., 1., method="quintic", wait=False)
        try:
            assert entered.wait(10)
            a.move_source("s", (1. + 2.5 / 16, 1., 1.))
            a.step(160)
            cubic = (-1 + 9 * 2**5 + 9 * 3**5 - 4**5) / 16
            np.testing.assert_allclose(a.step(160)[0, 0], cubic)
            assert a.response("s")["interpolated"]
        finally:
            gate.set()
        future.result(timeout=10)
        a.step(160)
        np.testing.assert_allclose(a.step(160)[0, 0], 2.5**5)
        assert a.computed == 6


def test_grid_weights_nonuniform_endpoints():
    from diffractroom._stream_grid import _grid_weights

    axis = np.array([0., .01, .02, .04, .06, .08, .1, .11])
    points = np.array([0., .005, .03, .05, .07, .095, .105, .11])
    ids, weights = _grid_weights(axis, points, True)
    y = (axis[ids] ** 3 * weights).sum(axis=1)
    expected = np.interp(points, axis, axis ** 3)
    expected[3:5] = points[3:5] ** 3
    np.testing.assert_allclose(y, expected, atol=1e-15)


@pytest.mark.parametrize("count", [2, 3, 4, 8])
def test_grid_polynomial_order(count):
    from diffractroom._stream_grid import _grid_weights

    axis = 1.7 + .02 * np.arange(count)
    query = np.r_[axis, np.linspace(axis[0], axis[-1], 77)]
    ids, weights = _grid_weights(axis, query, True)
    for degree in range(min(count, 4)):
        v = ((axis - 1.7) / .02) ** degree
        expected = ((query - 1.7) / .02) ** degree
        np.testing.assert_allclose((v[ids] * weights).sum(axis=1), expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("method", ["cubic", "quintic"])
def test_grid_cubic_missing_neighbour(monkeypatch, method):
    r = room()
    axis = np.arange(6) / 16.
    src = np.array([4., 1., .5])
    pulse = np.r_[1., np.zeros(159)]

    def responses(pos, arr, **kw):
        x = (arr.positions[:, :1] - pos[0]) * 16
        return x ** 3 * pulse

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.add_source("s", src, pulse)
        a.preload_grid("s", *(c + axis for c in src), method=method)
        m = src + np.array([[1.5, 1.5, 1.5], [1.5, 2.5, 1.5], [2.5, 2.5, 2.5]]) / 16
        a.set_array(m)
        np.testing.assert_allclose(a.step(160)[:, 0], [(1 + 8) / 2, 1.5 ** 3, 2.5 ** 3])


def test_grid_storage_overflow(monkeypatch):
    r = room()
    pulse = np.r_[1., np.zeros(159)]
    axes = [4., 4.02], [1., 1.02], .5
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.add_source("s", SRC, pulse)
        monkeypatch.setattr(r, "rir", lambda *args, **kw: pulse[None, :])
        a.preload_grid("s", *axes)
        monkeypatch.setattr(r, "rir", lambda *args, **kw: 1e40 * pulse[None, :])
        with pytest.raises(FloatingPointError):
            a.preload_grid("s", *axes, storage_dtype=np.float32)
        a.set_array([4.01, 1.01, .5])
        np.testing.assert_allclose(a.step(160)[0], pulse, atol=1e-14)


def test_grid_limits_and_replacement():
    r = room()
    x, y = [4.5, 4.52], [1.5, 1.52]
    with Auralizer(r) as a, pytest.raises(ValueError, match="interpolate"):
        a.preload_grid("s", x, y, .2)
    with Auralizer(r, fs=FS, duration=.02, fmax=1200., interpolate=True, tol=.025) as a:
        with pytest.raises(KeyError):
            a.preload_grid("s", x, y, .2)
        a.add_source("s", SRC, np.ones(160))
        for axis in ([4.5], [4.5, 4.5], [4.5, np.inf], [4.6, 4.5], [4.5, 4.6], [[4.5, 4.51]]):
            with pytest.raises(ValueError):
                a.preload_grid("s", axis, y, .2)
        for z in ([], [.2, .2], [.3, .2], [.2, .3], [np.nan], r.height, [[.2, .21]]):
            with pytest.raises(ValueError):
                a.preload_grid("s", x, y, z)
        with pytest.raises(ValueError, match="storage_dtype"):
            a.preload_grid("s", x, y, .2, storage_dtype=np.float16)
        with pytest.raises(ValueError, match="method"):
            a.preload_grid("s", x, y, .2, method="unknown")
        with pytest.raises(ValueError, match="max_bytes"):
            a.preload_grid("s", x, y, .2, max_bytes=5119)
        assert a.computed == 0
        a.preload_grid("s", x, y, .2, max_bytes=5120)
        with pytest.raises(ValueError, match="no valid"):
            a.preload_grid("s", [2.85, 2.86], y, .2)
        a.set_array([4.51, 1.51, .2])
        a.step(160)
        assert a.response("s")["interpolated"]
        for point in ([4.521, 1.51, .2], [4.51, 1.51, .201]):
            a.set_array(point)
            a.step(160)
            assert not a.response("s")["interpolated"]
            np.testing.assert_array_equal(a.response("s")["microphones"], [point])
            a.set_array([4.51, 1.51, .2])
            a.step(160)
        a.move_source("s", (1.501, 1.5, 1.4))
        a.step(160)
        assert not a.response("s")["interpolated"]
        np.testing.assert_array_equal(a.response("s")["source"], [1.501, 1.5, 1.4])


def test_grid_invalid_neighbour_and_replacement():
    occ = np.zeros((11, 11), np.uint8)
    occ[4, 4] = 1
    r = Room(occ, cell=.5, double_diffraction="utd", backend="numpy", use_numba=False)
    with Auralizer(r, fs=FS, duration=.02, fmax=1200., interpolate=True, tol=.4) as a:
        a.add_source("s", SRC, np.ones(160))
        a.preload_grid("s", [1.7, 1.9, 2.1], [1.7, 1.9, 2.1], .2)
        for point, expected in [([1.9, 1.9, .2], True), ([1.999995, 2.01, .2], False), ([1.85, 1.85, .2], True)]:
            assert r.is_free(point)
            a.set_array(point)
            a.step(160)
            assert a.response("s")["interpolated"] == expected
        a.preload_grid("s", [2.8, 3.], [2.8, 3.], .2)
        a.step(160)
        assert not a.response("s")["interpolated"]


def test_grid_wall_extension(monkeypatch):
    r = room()
    edge = 12 * r.cell

    def responses(pos, arr, **kwargs):
        return np.repeat(arr.positions[:, 1:2] > edge, 160, axis=1).astype(float)

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.add_source("s", SRC, np.r_[1., np.zeros(159)])
        a.preload_grid("s", [3.1, 3.14], [edge - .02, edge + .02], .2)
        a.set_array([[3.12, edge - .001, .2], [3.12, edge + .001, .2]])
        np.testing.assert_allclose(a.step(160), [np.zeros(160), np.ones(160)], atol=1e-12)


def _rotated_corner(yaw):
    grid = np.zeros((8, 8))
    grid[4:, 4:] = 1
    origin = (7., -5.)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

    def world(points):
        return np.asarray(points) @ rotation.T + [*origin, 0.]

    return Room(grid, cell=1., origin=origin, yaw=yaw, backend="numpy", double_diffraction="utd",
                use_numba=False), world


@pytest.mark.parametrize("yaw", [0., np.pi / 2, np.pi / 4, -.4])
@pytest.mark.parametrize("moving_source", [False, True])
def test_rotated_grid_wall_extension(monkeypatch, yaw, moving_source):
    r, world = _rotated_corner(yaw)
    centre = world([3.8, 4., 1.])
    normal = np.array([-np.sin(yaw), np.cos(yaw), 0.])

    def responses(pos, arr, **kwargs):
        points = np.atleast_2d(pos) if moving_source else arr.positions
        return np.repeat(1. + ((points - centre) @ normal > 0)[:, None], 160, axis=1)

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, tol=.05, interpolate=True) as a:
        fixed = world([3., 3., 1.])
        a.add_source("s", centre if moving_source else fixed, np.r_[1., np.zeros(159)], loop=True)
        a.set_array(fixed if moving_source else centre)
        x, y = centre[:2, None] + [-.02, .02]
        prepare = a.preload_source_grid if moving_source else a.preload_grid
        prepare("s", x, y, 1.)
        aligned = yaw in (0., np.pi / 2)
        for offset, value in [(-.001, 1.), (.001, 2.)]:
            point = centre + offset * normal
            if moving_source:
                a.move_source("s", point)
            else:
                a.set_array(point)
            a.step(160)
            np.testing.assert_allclose(a.step(160), value, atol=1e-12)
            assert a.response("s")["interpolated"] == aligned


def test_oblique_grid_uses_safe_linear_pair(monkeypatch):
    r, world = _rotated_corner(np.pi / 4)
    x, y, z = world([3.8, 4., 1.])

    def responses(pos, arr, **kwargs):
        return np.full((1, 160), 2. if pos[0] < x else 1.)

    monkeypatch.setattr(r, "rir", responses)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True) as a:
        a.set_array(world([3., 3., 1.]))
        a.add_source("s", [x + .02, y, z], np.r_[1., np.zeros(159)])
        a.preload_source_grid("s", x + np.arange(-3, 8, 2) / 100, y, z, method="quintic")
        np.testing.assert_allclose(a.step(160), 1., atol=1e-12)
        assert a.response("s")["interpolated"]


@pytest.mark.parametrize("background", [False, True])
def test_source_route_turn_and_return(background):
    r = Room(np.zeros((8, 8)), cell=1., height=6., max_reflections=0, backend="numpy",
             double_diffraction="utd", use_numba=False)
    mics = np.array([[2., 1., 3.], [2.1, 1., 3.]])
    p = np.array([[1., 1., 3.], [1.01, 1., 3.], [1.02, 1., 3.], [1.02, 1.01, 3.], [1.02, 1.02, 3.]])
    route = np.concatenate([p, p[-2::-1]])
    options = dict(fs=FS, duration=.02, fmax=2000., lmax=2.)
    with Auralizer(r, **options, interpolate=True, cache=3, tol=.025, background=background) as a:
        a.set_array(mics)
        a.add_source("s", p[1], np.r_[1., np.zeros(159)])
        assert a.preload_source_route("s", route) == 3
        assert a.response("s") is None
        h = a.step(160)
        reference = r.rir(p[1], mics, **options)
        assert np.linalg.norm(h - reference) < .01 * np.linalg.norm(reference)
        with Auralizer(r, **options, interpolate=True, tol=.025) as b:
            b.add_source("s", p[0], [1.], loop=False)
            b.preload_route([mics, mics - [.02, 0., 0.]])
            b.set_array(mics - [.01, 0., 0.])
            np.testing.assert_allclose(h, b.step(160), atol=1e-12)
        for i, pos in enumerate(route):
            a.move_source("s", pos)
            a.step(160)
            state = a.response("s")
            np.testing.assert_array_equal(state["source"], pos)
            assert state["interpolated"] == bool(i % 2)
            assert a.labels() == a.labels(applied=True)
        assert a.computed == 3


@pytest.mark.parametrize("background", [False, True])
def test_joint_route_turn_and_return(background):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    t = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0]) / 64
    sources = np.array([1., 1., 1.]) + t[:, None] * [1., 0., 0.]
    arrays = np.tile([[2., 1., 1.], [2.0625, 1., 1.]], (len(t), 1, 1))
    arrays[:, :, 0] -= np.minimum(t, t[2])[:, None] / 2
    arrays[:, :, 1] += np.maximum(t - t[2], 0.)[:, None] * [1., -1.]
    kw = dict(fs=FS, duration=.02, fmax=1500., lmax=1.5)
    with Auralizer(r, **kw, interpolate=True, tol=.08, cache=3, background=background) as a:
        a.add_source("s", sources[1], [1.], loop=False)
        count = a.preload_source_route("s", sources, microphones=[MicArray(p) for p in arrays])
        assert count == 3 and a.response("s") is None
        a.set_array(arrays[1])
        ref = r.rir(sources[1], arrays[1], **kw)
        assert np.linalg.norm(a.step(160) - ref) < .01 * np.linalg.norm(ref)
        for i in range(len(t)):
            a.move_source("s", sources[i])
            a.set_array(arrays[i])
            a.step(160)
            applied = a.response("s")
            assert applied["position_error"] == 0. and applied["interpolated"] == bool(i % 2)
        assert a.computed == 3


def test_joint_route_is_per_source():
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    p = np.array([[1., 1., 1.], [1.04, 1., 1.]])
    arrays = p[:, None, :] + [1., 0., 0.]
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, tol=.05) as a:
        for name in "ab":
            a.add_source(name, p.mean(0), [1.], loop=False)
        a.set_array(arrays.mean(0))
        a.preload_source_route("a", p, microphones=arrays)
        a.step(80)
        assert a.response("a")["interpolated"] and not a.response("b")["interpolated"]
        assert a.computed == 3


@pytest.mark.parametrize("background", [False, True])
def test_joint_route_survives_signal_replacement(background):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    p = np.array([[1., 1., 1.], [1.04, 1., 1.]])
    m = p[:, None, :] + [1., 0., 0.]
    with Auralizer(r, fs=FS, duration=.02, lmax=1.5, interpolate=True, tol=.05, background=background) as a:
        a.add_source("s", p.mean(0), [1.], loop=False)
        a.set_array(m.mean(0))
        assert a.preload_source_route("s", p, microphones=m) == 2
        first = a.step(160)
        assert a.response("s")["interpolated"] and np.any(first)
        a.add_source("s", p.mean(0), [2.], loop=False)
        np.testing.assert_allclose(a.step(160), 2 * first, atol=1e-12)
        assert a.computed == 2 and a.response("s")["interpolated"]


@pytest.mark.parametrize("background", [False, True])
def test_joint_route_refinement_at_current_pose(background):
    grid = np.zeros((9, 9))
    grid[4, 4] = 1
    r = Room(grid, cell=1., max_reflections=0, backend="numpy", double_diffraction="utd", use_numba=False)
    dy = np.array([-.015, -.005, .005, .015])[:, None] * [0., 1., 0.]
    p, m = [2., 4.5, 1.] + dy, [6., 5.5, 1.] + dy
    kw = dict(fs=FS, duration=.02, fmax=2000., lmax=6.)
    with Auralizer(r, **kw, interpolate=True, tol=.05, cache=4, background=background) as a:
        a.add_source("s", p[1], np.r_[1., np.zeros(159)])
        a.set_array(m[1])
        assert a.preload_source_route("s", p, microphones=m[:, None, :]) == 2
        a.step(160)
        assert a.response("s")["interpolated"]
        assert a.preload_source_route("s", p, microphones=m[:, None, :], split_on_visibility=True) == 4
        assert a.response("s")["interpolated"]
        a.step(160)
        assert not a.response("s")["interpolated"] and a.response("s", previous=True)["interpolated"]
        np.testing.assert_allclose(a.step(160), r.rir(p[1], m[1], **kw), atol=1e-12)
        assert a.computed == 4


@pytest.mark.parametrize("case", ["ordinary", "evicted", "different speeds", "crossing", "too far"])
def test_joint_route_requires_a_valid_link(case):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    p = np.array([[1., 1., 1.], [1.04, 1., 1.]])
    m = p + [1., 0., 0.]
    if case == "crossing":
        m = p[::-1]
    if case == "too far":
        m[1, 0] += .02
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, tol=.05, cache=2) as a:
        a.add_source("s", p[0], [1.], loop=False)
        if case != "ordinary":
            a.preload_source_route("s", p, microphones=m[:, None, :])
        if case in ("ordinary", "evicted"):
            if case == "evicted":
                a.set_array(m[0] + [.2, 0., 0.])
                a.preload()
            for source, mic in zip(p, m, strict=True):
                a.move_source("s", source)
                a.set_array(mic)
                a.preload()
        before = a.computed
        a.move_source("s", .75 * p[0] + .25 * p[1])
        a.set_array(m.mean(0) if case == "different speeds" else .75 * m[0] + .25 * m[1])
        a.step(80)
        assert a.computed == before + 1 and not a.response("s")["interpolated"]


@pytest.mark.parametrize("moving_source", [False, True])
def test_joint_route_visibility_break(moving_source):
    grid = np.zeros((9, 9))
    grid[4, 4] = 1
    r = Room(grid, cell=1., max_reflections=0, backend="numpy", double_diffraction="utd", use_numba=False)
    dy = np.array([-.015, -.005, .005, .015])[:, None] * [0., 1., 0.]
    p, m = [2., 4.5, 1.] + dy, [6., 5.5, 1.] + dy
    if not moving_source:
        p[:, 1] = 4.5
    np.testing.assert_array_equal(r.line_of_sight(p, m), [False, False, True, True])
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, tol=.05, cache=5, lmax=6.) as a:
        a.add_source("s", (3 * p[1] + p[2]) / 4, [1.], loop=False)
        a.set_array((3 * m[1] + m[2]) / 4)
        assert a.preload_source_route("s", p, microphones=m[:, None, :]) == 2
        assert a.preload_source_route("s", p, microphones=m[:, None, :], split_on_visibility=True) == 4
        a.step(80)
        assert a.computed == 5 and not a.response("s")["interpolated"]


@pytest.mark.parametrize("moving_source", [False, True])
@pytest.mark.parametrize("extra", [False, True])
def test_single_device_route_visibility_break(moving_source, extra):
    grid = np.zeros((9, 9))
    grid[4, 4] = 1
    r = Room(grid, cell=1., max_reflections=0, backend="numpy", double_diffraction="utd", use_numba=False)
    fixed = (2., 4.5, 1.)
    p = np.array([[6., y, 1.] for y in (5.47, 5.49, 5.51, 5.53)])
    np.testing.assert_array_equal(r.line_of_sight(fixed, p), [False, False, True, True])
    target = .75 * p[1] + .25 * p[2]
    source, mic = (target, fixed) if moving_source else (fixed, target)
    kw = dict(fs=FS, duration=.02, fmax=1500., lmax=6.)
    with Auralizer(r, **kw, interpolate=True, tol=.07, cache=6) as a:
        a.add_source("s", source, [1.], loop=False)
        a.set_array(mic)
        if extra:
            nearby = [6., 5.493, 1.]
            a.move_source("s", nearby if moving_source else fixed)
            a.set_array(fixed if moving_source else nearby)
            a.preload()
            a.move_source("s", source)
            a.set_array(mic)
        if moving_source:
            assert a.preload_source_route("s", p, split_on_visibility=True) == 4
        else:
            assert a.preload_route(p[:, None, :], split_on_visibility=True) == 4
        np.testing.assert_allclose(a.step(160), r.rir(source, mic, **kw), atol=1e-12)
        assert a.computed == 5 + extra and not a.response("s")["interpolated"]


def test_joint_route_cannot_cross_a_sealed_wall():
    grid = np.zeros((9, 9))
    grid[4] = 1
    r = Room(grid, cell=1., max_reflections=0, backend="numpy", double_diffraction="utd", use_numba=False)
    p = np.array([[2., 3.5, 1.], [2., 5.5, 1.]])
    m = p + [1., 0., 0.]
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, tol=2.1, lmax=1.5) as a:
        a.add_source("s", [2., 3.75, 1.], [1.], loop=False)
        a.set_array((3., 3.75, 1.))
        a.preload_source_route("s", p, microphones=m[:, None, :])
        a.step(80)
        assert a.computed == 3 and not a.response("s")["interpolated"]


def test_joint_route_checks_every_pose_before_computing():
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    p = np.array([[1., 1., 1.], [1.02, 1., 1.], [1.04, 1., 1.]])
    m = p[:, None, :] + [1., 0., 0.]
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, tol=.05, cache=2) as a:
        a.add_source("s", p[0], [1.])
        a.set_array(m[0])
        for bad in (m[1:], m[:, 0], np.repeat(m, 2, axis=1)):
            with pytest.raises(ValueError):
                a.preload_source_route("s", p, microphones=bad)
        for value, message in ((np.nan, "finite"), (-1., "microphone"), (1.02, "coincides"), (2.03, "cache")):
            m[1, 0, 0] = value
            with pytest.raises(ValueError, match=message):
                a.preload_source_route("s", p, microphones=m)
        assert a.computed == 0


def test_source_route_checks_every_sample_and_capacity():
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, cache=2, tol=.05) as a:
        a.add_source("s", SRC, [1.])
        with pytest.raises(ValueError, match="set_array"):
            a.preload_source_route("s", [SRC])
        a.set_array([2., 1., 1.])
        with pytest.raises(KeyError):
            a.preload_source_route("other", [SRC])
        with pytest.raises(ValueError, match="cache"):
            a.preload_source_route("s", [[x, 1., 1.] for x in (1., 1.04, 1.08)])
        with pytest.raises(ValueError, match="coincides"):
            a.preload_source_route("s", [[x, 1., 1.] for x in (1.99, 2., 2.01)])
        for bad in ([], [1., 1., 1.], [[1., 1., np.nan]], [SRC, [-1., 1., 1.]]):
            with pytest.raises(ValueError):
                a.preload_source_route("s", bad)
        assert a.computed == 0


@pytest.mark.parametrize("moving_source", [False, True])
def test_segment_cannot_pass_through_a_microphone(moving_source):
    r = Room(np.zeros((8, 8)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    points = np.array([[1.98, 1., 1.], [2.02, 1., 1.]])
    centre, target = (2., 1., 1.), (1.99, 1., 1.)
    options = dict(fs=FS, duration=.02, lmax=.5, fmax=1500.)
    with Auralizer(r, **options, interpolate=True, tol=.05) as a:
        source, receiver = (target, centre) if moving_source else (centre, target)
        a.add_source("s", source, [1.], loop=False)
        a.set_array(receiver)
        if moving_source:
            a.preload_source_route("s", points)
        else:
            a.preload_route(points[:, None, :])
        np.testing.assert_allclose(a.step(160), r.rir(source, receiver, **options), atol=1e-12)
        assert a.computed == 3 and not a.response("s")["interpolated"]


def test_coincident_sources_share_route_capacity():
    poses = [MICS, MICS + [.01, 0., 0.]]
    with Auralizer(room(), fs=FS, duration=.01, lmax=2., interpolate=True, cache=2) as a:
        for name in "ab":
            a.add_source(name, (4., 1., 1.), [1.])
        assert a.preload_route(poses) == a.computed == 2


@pytest.mark.parametrize("moving_source", [False, True])
@pytest.mark.parametrize("yaw", [0., .47])
def test_route_across_an_oblique_shadow_boundary(moving_source, yaw):
    grid = np.zeros((9, 9))
    grid[4, 4] = 1
    r = Room(grid, cell=1., yaw=yaw, max_reflections=0, backend="numpy", double_diffraction="utd", use_numba=False)
    fixed = (2., 4.5, 1.)
    points = np.array([[6., y, 1.] for y in (5.47, 5.49, 5.51, 5.53)])
    if yaw:
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        fixed, points = rotation @ fixed, points @ rotation.T
    assert [r.line_of_sight(fixed, p) for p in points] == [False, False, True, True]
    options = dict(fs=FS, duration=.02, fmax=1500., lmax=6.)
    with Auralizer(r, **options, interpolate=True, tol=.07, cache=4) as a:
        a.add_source("s", points[1] if moving_source else fixed, [1.], loop=False)
        a.set_array(fixed if moving_source else points[1])
        if moving_source:
            assert a.preload_source_route("s", points) == 2
            assert a.preload_source_route("s", points, split_on_visibility=True) == 4
            expected = r.rir(points[1], fixed, **options)
        else:
            assert a.preload_route(points[:, None, :]) == 2
            assert a.preload_route(points[:, None, :], split_on_visibility=True) == 4
            expected = r.rir(fixed, points[1], **options)
        np.testing.assert_allclose(a.step(160), expected, atol=1e-12)
        assert not a.response("s")["interpolated"] and a.computed == 4


def test_preload_route_turns_and_reversals():
    poses = [MICS + [x, y, 0.] for x, y in [(0., 0.), (.02, 0.), (.04, 0.), (.04, .02), (.04, .04),
                                             (.04, .02), (.04, 0.)]]
    settings = dict(fs=FS, duration=.01, lmax=2., interpolate=True, tol=.05)
    with Auralizer(room(), cache=3, **settings) as a:
        a.add_source("s", (4., 1., 1.), np.zeros(200))
        a.set_array(poses[0])
        assert a.preload_route([MicArray(p) for p in poses]) == 3
        assert a.response("s") is None
        a.step(80)
        np.testing.assert_array_equal(a.response("s")["microphones"], poses[0])
        for i, p in enumerate(poses):
            a.set_array(p)
            a.step(80)
            state = a.response("s")
            assert state["interpolated"] == (i % 2 == 1)
            np.testing.assert_array_equal(state["microphones"], p)
        assert a.computed == 3
    with Auralizer(room(), cache=2, **settings) as a:
        a.add_source("s", (4., 1., 1.), np.zeros(200))
        with pytest.raises(ValueError, match="cache"):
            a.preload_route(poses)
        assert a.computed == 0


def test_route_crosses_corner_extension():
    grid = np.zeros((8, 8))
    grid[4:, 4:] = 1
    r = Room(grid, cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    poses = np.array([[[3.8, y, 1.]] for y in (3.98, 3.99, 4.01, 4.02)])
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, tol=.05, lmax=2.) as a:
        a.add_source("s", (3., 3., 1.), np.zeros(200))
        assert a.preload_route(poses) == 4
        with pytest.raises(ValueError, match="microphone"):
            a.preload_route([[[4.5, 4.5, 1.]]])
        with pytest.raises(ValueError, match="positions"):
            a.preload_route([])


@pytest.mark.parametrize("yaw", [np.pi / 2, np.pi / 4, -.4])
def test_rotated_route_crosses_corner_extension(yaw):
    r, world = _rotated_corner(yaw)
    crossing = world([[[3.8, y, 1.]] for y in (3.98, 3.99, 4.01, 4.02)])
    clear = world([[[x, 3.75, 1.]] for x in (3.73, 3.74, 3.76, 3.77)])
    with Auralizer(r, fs=FS, duration=.02, interpolate=True, tol=.05, lmax=2.) as a:
        a.add_source("s", world([3., 3., 1.]), [1.])
        assert a.preload_route(crossing) == 4
        assert a.preload_route(clear) == 2
        a.set_array(clear[1])
        a.step(160)
        assert a.response("s")["interpolated"]


def test_preload_preserves_samples_and_fades():
    r = room()
    audio = np.random.default_rng(7).normal(size=800)
    poses = [MICS, MICS + [.35, 0, 0], MICS]
    def render(preload):
        with Auralizer(r, fs=FS, duration=.05, fmax=2000, background=preload, track_paths=preload) as a:
            a.add_source("s", SRC, audio, loop=False)
            if preload:
                for p in poses:
                    a.set_array(p)
                    a.preload()
            blocks = []
            for p in poses:
                a.set_array(p)
                blocks.append(a.step(240))
            assert a.computed == 2
            return np.concatenate(blocks, axis=1)
    np.testing.assert_array_equal(render(True), render(False))


def test_late_response_does_not_replace_current_pose():
    with Auralizer(room(), fs=FS, duration=.05, fmax=2000, background=True) as a:
        a.set_array(MICS)
        a.add_source("s", SRC, np.ones(400))
        a.preload()
        a.step(80)
        a.set_array(MICS + [.3, 0, 0])
        a.step(80)
        a._src["s"]["pending"][0].result(timeout=30)
        a.set_array(MICS)
        a.step(80)
        assert a.response("s")["applied"] == 0
        assert a.response("s", previous=True) is None
        np.testing.assert_array_equal(a.response("s")["microphones"], MICS)


def test_replace_queued_pose():
    gate = threading.Event()
    with Auralizer(room(), fs=FS, duration=.05, fmax=2000, background=True) as a:
        a._pool.submit(gate.wait, 30)
        try:
            a.add_source("s", SRC, np.ones(400))
            a.set_array(MICS)
            a.step(80)
            old = a._src["s"]["pending"][0]
            a.set_array(MICS + [.35, 0, 0])
            a.step(80)
            assert old.cancelled()
            pending = a._src["s"]["pending"][0]
        finally:
            gate.set()
        pending.result(timeout=30)
        a.step(80)
        assert a.computed == 1
        assert a.response("s")["requested"] == 80
        assert a.response("s")["applied"] == 160
        np.testing.assert_array_equal(a.response("s")["microphones"], MICS + [.35, 0, 0])


def test_preload_errors():
    a = Auralizer(room(), cache=0)
    with pytest.raises(ValueError):
        a.preload()
    a.set_array(MICS)
    with pytest.raises(ValueError):
        a.preload()
    with pytest.raises(ValueError):
        Auralizer(room(), return_paths=True)


def test_render_impulse():
    r = room()
    kw = dict(fs=FS, duration=.05, fmax=2000)
    h = r.rirs(SRC, MICS[:1], **kw)[0]
    y = r.render(SRC, MICS[0], [3], **kw)
    assert y.dtype == np.float64 and y.shape == (1, 400)
    np.testing.assert_allclose(y, 3 * h, atol=1e-14)


def test_render_mix_with_tail():
    r = Room(np.zeros((28, 30)), cell=.2, xi=18., backend="numpy", double_diffraction="utd", use_numba=False)
    sources = [SRC, (3.2, 2.1, .8)]
    array = MicArray([MICS[0], (2., 4., 1.)])
    x = np.random.default_rng(12).standard_normal((2, 12000)).astype(np.float32)
    kw = dict(fs=FS, duration=.08, lmax=6., fmax=1800, tail=True, seed=33)
    h = r.rirs(sources, array.positions, **kw)
    expected = np.stack([sum(np.convolve(x[s], h[s, m]) for s in range(2)) for m in range(2)])
    y = r.render(sources, array, x, **kw)
    assert y.dtype == np.float64 and y.shape == (2, 12639)
    np.testing.assert_allclose(y, expected, atol=1e-12, rtol=1e-12)
    assert np.any(y[:, x.shape[1]:])


@pytest.mark.parametrize("signals", [1., [], [[1.], [2.]], [[[1.]]], [np.inf], [np.nan], [1j], ["1"]])
def test_render_invalid_signals(signals):
    with pytest.raises(ValueError, match="signals"):
        room().render(SRC, MICS, signals, FS)


def test_render_requires_one_signal_per_source():
    with pytest.raises(ValueError, match="signals"):
        room().render([SRC, SRC], MICS, np.ones(12), FS)
