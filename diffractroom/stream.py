"""Signals at a moving microphone array, block by block (for robot simulators: one block per simulation step).

Each source plays a signal recorded 1 m from it, as for Room.rir. The impulse responses come from Room.rir and are
reused while neither the array nor the source has moved more than `tol`; when they are replaced, that block is
computed with the old and the new responses and cross-faded, so the output has no clicks. Responses of positions met
before are kept (`cache`). With background=True the new responses are computed in a worker thread and the old ones
are used until they are ready: the caller never waits, and the sound follows the motion with the delay of the
computation (silence until the first responses of a source are ready).
"""
import queue
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import Future

import numpy as np
from scipy.signal import fftconvolve

from .room import MicArray


class _Worker:
    """One daemon thread that runs the calls submitted to it in order; the interpreter does not wait for it at exit,
    as it would for a ThreadPoolExecutor in the middle of a long computation."""

    def __init__(self):
        self._q = queue.SimpleQueue()
        self._guard = threading.Lock()            # orders submit, shutdown and the start of each call
        self._closed = False
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, fn, *args):
        """A Future of fn(*args); cancelled at once after shutdown."""
        fut = Future()
        with self._guard:
            closed = self._closed
            if not closed:
                self._q.put((fut, fn, args))
        if closed:
            _drop(fut)
        return fut

    def shutdown(self):
        """Cancel the calls not yet started; one in progress finishes in the thread, and none starts after this."""
        waiting = []
        with self._guard:
            self._closed = True
            while True:
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    waiting.append(item[0])
            self._q.put(None)
        for fut in waiting:
            _drop(fut)

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            fut, fn, args = item
            with self._guard:
                closed = self._closed
                start = not closed and fut.set_running_or_notify_cancel()   # False also if its caller cancelled it
            if closed:
                _drop(fut)
            elif start:
                try:
                    result = fn(*args)
                except BaseException as e:
                    fut.set_exception(e)
                else:
                    fut.set_result(result)


def _drop(fut):
    """Cancel a call that has not started and wake those waiting on it (concurrent.futures.wait); outside the lock,
    since its done callbacks run here and may submit."""
    fut.cancel()
    fut.set_running_or_notify_cancel()


def _position(p):
    p = np.asarray(p, float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("a source position must be (x, y, z), three finite numbers")
    return p.copy()


class Auralizer:
    """Multichannel signals at a microphone array that moves in a Room, from sources playing signals.

    Parameters
    ----------
    room : Room
        The room.
    fs : int, optional
        Sampling rate, Hz.
    duration : float, optional
        Length of the impulse responses, s.
    tol : float, optional
        Largest move before the responses are recomputed, m: of a microphone along any axis, or of a source
        (distance).
    cache : int, optional
        Number of response sets kept.
    background : bool, optional
        Compute new responses in a worker thread.
    **rir_kw
        Arguments of `Room.rir` (fmax, tail, lmax, ...) but components.

    Attributes
    ----------
    computed : int
        Number of response sets computed so far (cache misses).

    Raises
    ------
    ValueError
        If tol is not a finite positive number, cache is negative or components is given.

    Notes
    -----
    A response set costs what `Room.rir` costs for the array; fmax below fs / 2 keeps it down.

    Examples
    --------
    >>> aur = Auralizer(room, fs=16000, fmax=4000)
    >>> aur.set_array(mic_positions)                 # (M, 3), world frame
    >>> aur.add_source("speech", (2.0, 3.0, 1.4), signal)
    >>> for step in range(n_steps):
    ...     aur.set_array(positions_now)
    ...     block = aur.step(320)                    # (M, 320): 20 ms
    """

    def __init__(self, room, fs=16000, duration=0.25, tol=0.1, cache=128, background=False, **rir_kw):
        if not 0 < tol < np.inf:
            raise ValueError("tol must be a finite positive number")
        if cache < 0:
            raise ValueError("cache must not be negative")
        if rir_kw.get("components"):
            raise ValueError("the signals come from the sum of the parts; components cannot be used")
        self.room, self.fs, self.duration, self.tol = room, int(fs), float(duration), float(tol)
        self.n_rir = max(1, int(round(self.duration * self.fs)))
        self.rir_kw = rir_kw
        self.cache_size = int(cache)
        self.computed = 0                         # response sets computed so far (cache misses)
        self._cache = OrderedDict()
        self._lock = threading.Lock()             # one response computation at a time (the room is not thread-safe)
        self._pool = _Worker() if background else None
        if background:                            # the thread ends when an Auralizer that was not closed is collected
            weakref.finalize(self, self._pool.shutdown)
        self._mics = None
        self._src = {}

    def set_array(self, positions):
        """Set the microphone positions now.

        Parameters
        ----------
        positions : array_like of shape (M, 3) or (3,), or MicArray
            Positions (x, y, z), world frame, m.

        Raises
        ------
        ValueError
            If the positions are not an (M, 3) array of finite numbers or a single (x, y, z), or if the number of
            microphones changes.
        """
        p = positions.positions if isinstance(positions, MicArray) else np.atleast_2d(np.asarray(positions, float))
        if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.all(np.isfinite(p)):
            raise ValueError("microphone positions must be an [M, 3] array of finite numbers")
        if self._mics is not None and p.shape != self._mics.shape:
            raise ValueError("the number of microphones cannot change")
        self._mics = p.copy()

    def add_source(self, name, position, signal, loop=True):
        """Add a source playing a signal.

        Parameters
        ----------
        name : hashable
            Name of the source.
        position : array_like, shape (3,)
            Position (x, y, z), world frame, m.
        signal : array_like, shape (N,)
            Signal at fs, as recorded 1 m from the source.
        loop : bool, optional
            Play the signal in a loop; otherwise once, then silence.

        Raises
        ------
        ValueError
            If the signal is not a 1D array with samples or the position is not three finite numbers.
        """
        sig = np.asarray(signal, float)
        if sig.ndim != 1 or not len(sig):
            raise ValueError("the signal must be a 1D array with at least one sample")
        self._src[name] = dict(pos=_position(position), sig=sig.copy(), loop=bool(loop), i=0,
                               hist=np.zeros(self.n_rir - 1), h=None, pos_h=None, mics_h=None, pending=None)

    def move_source(self, name, position):
        """Move a source to a position (x, y, z), world frame, m; KeyError for a name not added, ValueError for a
        position that is not three finite numbers."""
        pos = _position(position)
        self._src[name]["pos"] = pos

    def remove_source(self, name):
        """Remove a source; KeyError for a name not added."""
        del self._src[name]

    def labels(self):
        """The first sound of each source at the array centre now, from the geometry alone.

        Returns
        -------
        dict
            Per source name, the dict of `Room.first_arrival` without "modelled" ("length", "delay", "azimuth",
            "corners", "kind"), or None when the centre cannot be reached.

        Raises
        ------
        ValueError
            If no array was set or a source is not in the free space.
        """
        if self._mics is None:
            raise ValueError("set_array first")
        c = self._mics.mean(0)
        return {k: self.room.first_arrival(s["pos"], c, check_model=False) for k, s in self._src.items()}

    def step(self, n):
        """The next samples at the microphones.

        Parameters
        ----------
        n : int
            Number of samples.

        Returns
        -------
        ndarray, shape (M, n)
            The sum of the sources at each microphone.

        Raises
        ------
        ValueError
            If no array was set or n is negative.
        """
        if self._mics is None:
            raise ValueError("set_array first")
        n = int(n)
        if n < 0:
            raise ValueError("n must not be negative")
        out = np.zeros((len(self._mics), n))
        if n == 0:
            return out
        for s in self._src.values():
            buf = np.concatenate([s["hist"], self._take(s, n)])
            s["hist"] = buf[len(buf) - (self.n_rir - 1):]
            new = self._update(s)
            if s["h"] is None:
                if new is None:                                  # background: not ready yet
                    continue
                s["h"], new = new, None
            y = self._conv(buf, s["h"])
            if new is not None:
                w = (np.arange(n) + 0.5) / n
                y = y * (1 - w) + self._conv(buf, new) * w
                s["h"] = new
            out += y
        return out

    def close(self):
        """Stop the worker thread (background=True) without waiting: responses not yet started are dropped and one in
        progress finishes in the background; later steps compute their responses in the calling thread, after that
        one. The Auralizer is also a context manager that closes on exit."""
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown()
        for s in self._src.values():
            s["pending"] = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _take(self, s, n):
        sig, i = s["sig"], s["i"]
        if s["loop"]:
            s["i"] = (i + n) % len(sig)
            return sig[(i + np.arange(n)) % len(sig)]
        x = np.zeros(n)
        seg = sig[i:i + n]
        x[:len(seg)] = seg
        s["i"] = i + n
        return x

    def _conv(self, buf, h):
        """The last n output samples of buf (n_rir - 1 past samples, then the n new ones) through h [M, n_rir]."""
        return fftconvolve(buf[None, :], h, mode="valid", axes=1)

    def _moved(self, s):
        return (s["h"] is None or np.abs(self._mics - s["mics_h"]).max() > self.tol
                or np.linalg.norm(s["pos"] - s["pos_h"]) > self.tol)

    def _update(self, s):
        """New responses for source s, or None to keep the current ones."""
        pool = self._pool                                   # read once: close() may run in another thread
        if pool is None:
            if not self._moved(s):
                return None
            pos, mics = s["pos"].copy(), self._mics.copy()
            h = self._get(pos, mics)
            s["pos_h"], s["mics_h"] = pos, mics            # only once the responses exist: a failed position is retried
            return h
        pending = s["pending"]
        if pending is not None:
            fut, pos, mics = pending
            if not fut.done():
                return None
            s["pending"] = None
            if fut.cancelled():
                return None
            h = fut.result()
            s["pos_h"], s["mics_h"] = pos, mics
            return h
        if self._moved(s):
            pos, mics = s["pos"].copy(), self._mics.copy()
            s["pending"] = (pool.submit(self._get, pos, mics), pos, mics)
        return None

    def _get(self, pos, mics):
        q = self.tol / 2
        key = (tuple(np.round(pos / q).astype(int)), tuple(np.round(mics / q).astype(int).ravel()))
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            h = np.asarray(self.room.rir(pos, MicArray(mics), fs=self.fs, duration=self.duration, **self.rir_kw),
                           float)
            self.computed += 1
            self._cache[key] = h
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            return h
