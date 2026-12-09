import gc
import threading
import time
from concurrent.futures import wait

import numpy as np
import pytest
from scipy.signal import fftconvolve

from diffractroom import Auralizer, MicArray, Room

FS = 8000


def room():
    occ = np.ones((20, 30), np.uint8)
    occ[1:19, 1:29] = 0
    occ[1:12, 14] = 1                                     # a wall stub: the source is out of sight of the array
    return Room(occ, cell=0.2, preset="fast", double_diffraction="utd", backend="numpy")


SRC = (1.5, 1.5, 1.4)
MICS = np.array([[4.5, 1.5, 0.2], [4.6, 1.5, 0.2]])


def test_static_blocks_equal_one_convolution():
    r = room()
    sig = np.random.default_rng(0).standard_normal(3000)
    aur = Auralizer(r, fs=FS, duration=0.05, fmax=2000)
    aur.set_array(MICS)
    aur.add_source("s", SRC, sig, loop=False)
    out = np.concatenate([aur.step(n) for n in (256, 100, 512, 1000, 300)], axis=1)
    h = r.rir(SRC, MicArray(MICS), fs=FS, duration=0.05, fmax=2000)
    ref = np.stack([fftconvolve(sig, hm)[:out.shape[1]] for hm in h])
    assert np.allclose(out, ref, rtol=0, atol=1e-9 * np.abs(ref).max())
    assert aur.computed == 1


def test_moves_recompute_and_cache():
    r = room()
    aur = Auralizer(r, fs=FS, duration=0.05, tol=0.1, fmax=2000)
    aur.set_array(MICS)
    aur.add_source("s", SRC, np.ones(400))
    aur.step(200)
    aur.set_array(MICS + [0.05, 0, 0])                    # within tol: same responses
    aur.step(200)
    assert aur.computed == 1
    aur.set_array(MICS + [0.3, 0, 0])
    y = aur.step(200)
    assert aur.computed == 2 and np.all(np.isfinite(y))
    aur.set_array(MICS)                                   # back: from the cache
    aur.step(200)
    assert aur.computed == 2
    aur.move_source("s", (1.5, 2.0, 1.4))
    aur.step(200)
    assert aur.computed == 3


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


def test_background_and_labels():
    r = room()
    r.rir(SRC, MicArray(MICS + [0.3, 0, 0]), fs=FS, duration=0.05, fmax=2000)    # path search compiled before the clock
    aur = Auralizer(r, fs=FS, duration=0.05, fmax=2000, background=True)
    aur.set_array(MICS)
    aur.add_source("s", SRC, np.ones(400))
    got = False
    deadline = time.monotonic() + 60.0      # the worker thread can be slow on a loaded machine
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
    second.add_done_callback(lambda f: late.append(w.submit(int)))          # a callback that submits must not block
    while not first.running():
        time.sleep(0.01)
    w.shutdown()
    assert second.cancelled() and late[0].cancelled() and first.running()    # at once, while the first still runs
    gate.set()
    done, not_done = wait([first, second], timeout=10)                       # the cancelled call wakes its waiters
    assert not not_done and first.result() is True and w.submit(int).cancelled()   # none after shutdown


def test_unclosed_auralizer_ends_its_thread():
    before = set(threading.enumerate())
    aur = Auralizer(room(), fs=FS, background=True)
    new = set(threading.enumerate()) - before
    assert len(new) == 1
    del aur
    gc.collect()
    new.pop().join(timeout=10)
    assert set(threading.enumerate()) <= before


def test_invalid_arguments():
    r = room()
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


def test_empty_step_failed_position_and_context():
    r = room()
    with Auralizer(r, fs=FS, duration=0.05, fmax=2000, background=True) as aur:
        aur.set_array(MICS)
        assert aur.step(0).shape == (2, 0)
    assert aur._pool is None
    aur.add_source("s", SRC, np.ones(400))
    aur.step(100)
    aur.set_array(MICS + [0, 3.0, 0])                     # out of the room: no responses there
    for _ in range(2):                                    # the failed position is computed again, not skipped
        with pytest.raises(ValueError):
            aur.step(100)
    aur.set_array(MICS)
    assert np.all(np.isfinite(aur.step(100))) and aur.computed == 1
