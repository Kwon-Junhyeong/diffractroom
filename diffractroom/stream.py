"""Render microphone signals in blocks as sources and receivers move."""
import threading
import weakref
from collections import OrderedDict, deque, namedtuple
from concurrent.futures import Future
from functools import lru_cache, partial
from time import perf_counter

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import convolve

from ._stream_grid import (ResponseGrid, _Grid, _GridProgress, _GridWindow, _recording_alignment, _check_method,
                           _copy_overlap, _covers, _grid_axis, _grid_sample, _grid_weights, _in_grid, _near_first,
                           _shared_indices, _arrival_window, _delay_kernel, _mix_rows, _TAPS)
from .floorplan import _whole
from .room import MicArray, _batch_size, _check_directivity, _measurement, _mic_input, _positive, _receiver_patterns

_Response = namedtuple("_Response", "h source microphones paths delays interpolated grid token recording_indices weights",
                       defaults=(None, False, None, None, None, None))
_Active = namedtuple("_Active", "response requested applied")


class _PatternKey:
    """Keep a callable alive and compare it by identity, even if it is unhashable."""

    __slots__ = ("function",)

    def __init__(self, function):
        self.function = function

    def __hash__(self):
        return id(self.function)

    def __eq__(self, other):
        return isinstance(other, _PatternKey) and self.function is other.function


class _Worker:
    """Serve playback requests before continuing a grid calculation."""

    def __init__(self):
        self._q = deque()
        self._grids = OrderedDict()
        self._guard = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, fn, *args):
        """A Future of fn(*args); cancelled at once after shutdown."""
        fut = Future()
        with self._guard:
            closed = self._closed
            if not closed:
                self._q.append((fut, fn, args))
                self._guard.notify()
        if closed:
            _drop(fut)
        return fut

    def prepare(self, key, steps):
        """Run one grid step at a time, keeping only the latest request per source."""
        fut = Future()
        with self._guard:
            closed = self._closed
            old = self._grids.pop(key, None)
            if not closed:
                self._grids[key] = (fut, steps)
                self._guard.notify()
        if old is not None:
            _drop(old[0])
        if closed:
            _drop(fut)
        return fut

    def shutdown(self, wait=False):
        """Cancel the calls not yet started; one in progress finishes in the thread, and none starts after this."""
        with self._guard:
            self._closed = True
            waiting = [task[0] for task in self._q]
            waiting.extend(task[0] for task in self._grids.values())
            self._q.clear()
            self._grids.clear()
            self._guard.notify_all()
        for fut in waiting:
            _drop(fut)
        if wait and threading.current_thread() is not self._thread:
            self._thread.join()

    def _run(self):
        while True:
            with self._guard:
                self._guard.wait_for(lambda: self._closed or self._q or self._grids)
                if self._closed:
                    return
                key = None
                if self._q:
                    item = self._q.popleft()
                else:
                    key, item = self._grids.popitem(last=False)
            if key is None:
                self._execute(*item)
            else:
                self._advance(key, *item)
            del item

    def _advance(self, key, fut, steps):
        # Keep the future cancellable until all samples are ready.
        if fut.cancelled():
            _drop(fut)
            return
        try:
            next(steps)
        except StopIteration as done:
            if fut.set_running_or_notify_cancel():
                fut.set_result(done.value)
        except BaseException as exc:
            if fut.set_running_or_notify_cancel():
                fut.set_exception(exc)
        else:
            with self._guard:
                if not self._closed and not fut.cancelled() and key not in self._grids:
                    self._grids[key] = (fut, steps)
                    return
            _drop(fut)

    def _execute(self, fut, fn, args):
        with self._guard:
            closed = self._closed
            start = not closed and fut.set_running_or_notify_cancel()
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
    """Cancel outside the lock so completion callbacks can submit new work."""
    fut.cancel()
    fut.set_running_or_notify_cancel()


class _ChannelSamplers:
    """Sample each microphone from its own set of recordings."""

    def __init__(self, grids, method, room, arrival):
        self.grids = grids
        self.method = method
        self.room = room
        self.arrival = arrival
        self.shared = [False] + [a._same_layout(b) for a, b in zip(grids, grids[1:])]

    def __call__(self, positions):
        points, dtype, error = _mic_input(positions)
        h = np.empty((len(points), self.grids[0]._h.shape[1]))
        indices = np.empty(len(points), dtype=np.intp)
        alignment = self.arrival() if self.arrival is not None else None
        start = 0
        while start < len(points):
            end = start + 1
            while (end < len(points) and self.shared[end] and np.array_equal(points[end], points[start])
                   and (error is None or error[end] == error[start])):
                end += 1
            query = points[start:start + 1]
            if error is not None or dtype.itemsize < 8:
                query = MicArray(query)
                query._set_precision(dtype, None if error is None else error[start])
            group = self.grids[start:end], h[start:end]
            try:
                _, index = self.grids[start]._sample(query, self.method, alignment, self.room,
                                                      return_indices=True, group=group)
            except ValueError as exc:
                raise ValueError(f"channel {start}: {exc}") from exc
            indices[start:end] = index[0]
            start = end
        return h, indices


def _check_channels(sources, count):
    for s in sources:
        if "measured" in s:
            sample = s["measured"][0]
            if isinstance(sample, _ChannelSamplers) and len(sample.grids) != count:
                raise ValueError("provide one response grid per microphone")


@lru_cache(maxsize=1)
def _delay_filters():
    phases = np.linspace(-.5, .5, 4097)
    return _delay_kernel(np.ones_like(phases), phases, 1)[1]


def _move_arrival(out, signal, h, centre, radius, shift, gain):
    pad = _TAPS[-1]
    start = max(0, int(np.ceil(centre - radius)))
    stop = min(len(h), int(np.floor(centre + radius)) + 1)
    if start >= stop:
        return
    window = _arrival_window(np.arange(start, stop) - centre, radius)
    early = h[start:stop] * window
    if not early.any():
        return
    bank = _delay_filters()
    whole = np.rint(shift).astype(np.intp)
    a = min(0, whole.min()) - pad
    b = max(0, whole.max()) + pad
    phase = np.rint((shift - whole + .5) * (len(bank) - 1)).astype(np.intp)
    x = signal[len(h) - stop + a:len(signal) - start + b]
    y = np.convolve(x, early, mode="valid") if len(early) <= 256 else convolve(x, early, mode="valid")
    frames = sliding_window_view(y, len(_TAPS))
    for first in range(0, len(out), 1024):
        sl = slice(first, first + 1024)
        rows = first + np.arange(len(out[sl])) + whole[sl] - a - pad
        moved = np.einsum("ij,ij->i", frames[rows], bank[phase[sl]])
        out[sl] += gain[sl] * (moved - y[first - a:first - a + len(rows)])


def _move_batch(out, signal, old, new, before, after, radius, w, ids):
    """Apply both sides of a short fade in one batch of fractional delay filters."""
    n = len(w)
    pad = _TAPS[-1]
    centres = np.concatenate((before[ids], after[ids]))
    start = np.ceil(centres - radius).astype(np.intp)
    stop = np.floor(centres + radius).astype(np.intp) + 1
    cols = start[:, None] + np.arange((stop - start).max())
    window = _arrival_window(cols - centres[:, None], radius)
    left, right = np.split(cols, 2)
    early = np.concatenate((old[ids[:, None], left], new[ids[:, None], right])) * window
    if not early.any():
        return

    delta = after[ids] - before[ids]
    shift = np.concatenate((-w * delta[:, None], (1 - w) * delta[:, None]))
    whole = np.rint(shift).astype(np.intp)
    bank = _delay_filters()
    phase = np.rint((shift - whole + .5) * (len(bank) - 1)).astype(np.intp)
    a = np.minimum(0, whole.min(axis=1)) - pad
    b = np.maximum(0, whole.max(axis=1)) + pad
    # Each row needs a different amount of history. Pack its valid samples
    # together with the others so one sliding view serves all the filters.
    size = n + b - a
    ends = size.cumsum()
    y = np.zeros(ends[-1])
    for i, (first, last) in enumerate(zip(ends - size, ends)):
        if stop[i] <= start[i]:
            continue
        x = signal[old.shape[1] - stop[i] + a[i]:len(signal) - start[i] + b[i]]
        y[first:last] = np.convolve(x, early[i, :stop[i] - start[i]], mode="valid")
    rows = (ends - size - a)[:, None] + np.arange(n)
    frames = sliding_window_view(y, len(_TAPS))
    moved = np.einsum("ijk,ijk->ij", frames[rows + whole - pad], bank[phase])
    left, right = np.split(moved - y[rows], 2)
    out[ids] += (1 - w) * left
    out[ids] += w * right


def _move_recordings(out, signal, old, new, alignment):
    travel, offset, radius = alignment
    before = travel(old.microphones) + offset
    after = travel(new.microphones) + offset
    n = out.shape[1]
    w = (np.arange(n) + .5) / n
    ids = np.flatnonzero(before != after)
    # Bound both the filter lookup and the history packed for large moves.
    if len(ids) > 1 and n <= 1024 and radius < 128 and np.max(abs(after - before)) <= 2048:
        batch = min(32, 1024 // n)
        for i in range(0, len(ids), batch):
            _move_batch(out, signal, old.h, new.h, before, after, radius, w, ids[i:i + batch])
        return
    for i, (left, right) in enumerate(zip(before, after)):
        if left == right:
            continue
        delta = right - left
        _move_arrival(out[i], signal, old.h[i], left, radius, -w * delta, 1 - w)
        _move_arrival(out[i], signal, new.h[i], right, radius, (1 - w) * delta, w)


def _preconvolve(signal, grid, max_bytes):
    if not _whole(max_bytes) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    rows, length = grid._h.shape
    size = len(signal) + length - 1
    required = rows * size * np.dtype(float).itemsize
    if required > max_bytes:
        raise ValueError(f"precomputed audio needs {required} bytes, exceeding max_bytes={max_bytes}")
    tracks = np.empty((rows, size))
    for i, h in enumerate(grid._h):
        tracks[i] = convolve(signal, np.asarray(h, float))
        if not np.isfinite(tracks[i]).all():
            raise FloatingPointError("nonfinite precomputed audio. Reduce the signal level or response gain")
    return tracks


def _play_tracks(out, tracks, start, current, previous):
    audio = tracks[:, start:start + out.shape[1]]
    size = audio.shape[1]
    if not size:
        return
    part = np.empty((len(out), size))
    for sl, rows, weights in current.response.weights:
        _mix_rows(audio, rows, weights, part[sl])
    if previous is not None:
        w = (np.arange(size) + .5) / out.shape[1]
        part *= w
        before = np.empty_like(part)
        for sl, rows, weights in previous.response.weights:
            _mix_rows(audio, rows, weights, before[sl])
        part += before * (1 - w)
    out[:, :size] += part


def _signal(signal):
    sig = _measurement(signal, "signal")
    if sig.dtype.kind not in "fiu":
        raise ValueError("the signal must contain real samples")
    sig = np.asarray(sig, float)
    if sig.ndim != 1 or not len(sig) or not np.isfinite(sig).all():
        raise ValueError("the signal must be a nonempty 1D array of finite samples")
    return sig


class _BlockMix:
    """Sum source spectra before applying one inverse transform per side of a fade."""

    def __init__(self, length, n, channels):
        self.parts = 1
        if length >= 8192 and length >= 16 * n and length * channels >= 32768:
            # Balance the padding of each partition against two inverse transforms.
            self.parts = min(16, length // (4 * n), round((2 * length / n) ** .5))
        self.width = (length + self.parts - 1) // self.parts
        self.pad = self.width * self.parts - length
        self.nfft = next_fast_len(self.width - 1 + n, real=True)
        self.shape = self.parts, self.nfft
        self.retain = self.parts * self.nfft <= 2 * length
        self.current = self.outgoing = None

    def _spectrum(self, h):
        if self.parts > 1:
            if self.pad:
                padded = np.empty((len(h), self.parts * self.width), dtype=h.dtype)
                padded[:, :-self.pad] = h
                padded[:, -self.pad:] = 0.
                h = padded
            h = h.reshape(len(h), self.parts, self.width)
        return rfft(h, self.nfft)

    def _product(self, h, x):
        if self.parts == 1:
            return h * x
        return np.einsum("mpk,pk->mk", h, x)

    def add(self, signal, response, previous, cached):
        if self.parts > 1:
            if self.pad:
                signal = np.concatenate((np.zeros(self.pad), signal))
            # The first partition acts on the most recent input.
            size = len(signal) - (self.parts - 1) * self.width
            signal = sliding_window_view(signal, size)[::-self.width]
        x = rfft(signal, self.nfft, norm="forward")
        if previous is not None:
            before = cached if cached is not None else self._spectrum(previous.response.h)
            if self.outgoing is None:
                self.outgoing = self._product(before, x)
                # Sources already mixed before the first fade stay on both sides.
                if self.current is not None:
                    self.outgoing += self.current
            else:
                self.outgoing += self._product(before, x)
            cached = None
        spectrum = cached if cached is not None else self._spectrum(response.h)
        term = self._product(spectrum, x)
        if previous is None and self.outgoing is not None:
            self.outgoing += term
        if self.current is None:
            self.current = term
        else:
            self.current += term
        return spectrum

    def write(self, out):
        if self.current is None:
            return
        n = out.shape[1]
        # Overlap-save discards the prefix affected by circular wraparound.
        take = slice(self.width - 1, self.width - 1 + n)
        out[:] = irfft(self.current, self.nfft, norm="forward", overwrite_x=True)[:, take]
        if self.outgoing is not None:
            w = (np.arange(n) + .5) / n
            out *= w
            out += irfft(self.outgoing, self.nfft, norm="forward", overwrite_x=True)[:, take] * (1 - w)
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite output. Reduce the signal level or response gain")


def _position(p):
    p = np.asarray(_measurement(p, "source"), float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("a source position must be (x, y, z), three finite numbers")
    return p.copy()


def _blend(a, b, weight, fs):
    """Shift both arrivals to their weighted delay before mixing the responses."""
    n = a.h.shape[1]
    phase = 2j * np.pi * np.fft.rfftfreq(2 * n, 1 / fs) * (b.delays - a.delays)[:, None]
    left = np.fft.rfft(a.h, 2 * n) * np.exp(-weight * phase)
    right = np.fft.rfft(b.h, 2 * n) * np.exp((1 - weight) * phase)
    return np.fft.irfft((1 - weight) * left + weight * right, 2 * n)[:, :n]


def _near_source(start, end):
    """Test whether the relative trajectory comes within half a step of the source."""
    step = end - start
    length2 = np.sum(step * step, axis=1)
    fraction = -np.sum(start * step, axis=1) / np.where(length2 > 0., length2, 1.)
    closest = start + np.clip(fraction, 0., 1.)[:, None] * step
    return np.any(np.sum(closest * closest, axis=1) <= .25 * length2)


def _near_source_between(a, b):
    return _near_source(a.microphones - a.source, b.microphones - b.source)


def _current_grid(source, mics=None):
    """Keep both completed windows available across a change in direction."""
    loading = source.get("loading")
    window = source.get("window")
    if loading is not None and loading[0].done():
        future, ready = loading
        if window is not None and not future.cancelled():
            window.target = None
            if future.exception() is not None:
                del source["window"], source["loading"]
                future.result()
            window.spare = ready[0]
        elif not future.cancelled() and future.exception() is None:
            old = source["grid"]
            if old is not None and mics is not None and not _covers(ready[0], source["pos"], mics):
                if _covers(old, source["pos"], mics):
                    return old
            source["grid"] = ready[0]
        del source["loading"]
    if window is not None and window.spare is not None:
        if not _covers(source["grid"], source["pos"], mics) and _covers(window.spare, source["pos"], mics):
            source["grid"], window.spare = window.spare, source["grid"]
    return source["grid"]


def _cancel_grid(source):
    loading = source.pop("loading", None)
    if loading is not None:
        loading[0].cancel()


def _route_links(tokens, segments):
    # Eviction breaks a link even when a later request revisits the same pose.
    links = {token: set() for token in tokens.values()}
    for i, j in segments:
        links[tokens[i]].add(tokens[j])
        links[tokens[j]].add(tokens[i])
    return links


def _route_indices(poses, regions, tol, visibility=None):
    """Yield each retained index and whether it connects to the previous one."""
    start = 0
    yield start, False
    direction = None
    for i in range(1, len(poses)):
        step = poses[i] - poses[i - 1]
        size = np.linalg.norm(step, axis=1).max()
        if size == 0:
            continue
        unit = step / size
        boundary = not np.array_equal(regions[i], regions[i - 1])
        if visibility is not None and visibility[i]:
            boundary = True
        bend = direction is not None and np.max(np.abs(direction - unit)) > 1e-8
        if boundary or bend or np.linalg.norm(poses[i] - poses[start], axis=1).max() > tol + 1e-9:
            if start != i - 1:
                yield i - 1, True
            start = i - 1
        if boundary or size > tol + 1e-9:
            yield i, False
            start = i
        direction = unit
    if start != len(poses) - 1:
        yield len(poses) - 1, True


class Auralizer:
    """Render signals for a moving microphone array.

    Parameters
    ----------
    room : Room, optional
        Simulated room. Omit it to use only recorded responses with add_measured_source.
    fs : int, optional
        Sampling rate, Hz.
    duration : float, optional
        Length of the impulse responses, s.
    tol : float, optional
        Largest move before the responses are recomputed, m: of a microphone along any axis, or of a source
        (distance). A wall between positions or a change in direct visibility
        triggers an update even for a smaller move.
    cache : int, optional
        Number of response sets kept. Simulated responses take priority over recordings.
    background : bool, optional
        Compute new responses in a worker thread. Skip queued poses superseded by a move beyond tol.
    track_paths : bool, optional
        Retain early paths with each response, including cached responses. This uses additional memory.
    interpolate : bool, optional
        Interpolate early responses on a grid or between cached positions of a source or array.
        To move both together, pass microphones to preload_source_route. Each segment must be
        clear and at most tol metres long, with the same fraction traversed by the moving
        source and microphones. A segment cannot cross a wall extension through
        a diffraction edge. A joint route or a route split on visibility
        restricts interpolation to its own segments. Requires cache >= 2 and tail=False.
        Without a matching segment the usual update policy applies.
    **rir_kw
        Arguments of `Room.rir` except components and return_paths. A source_directivity
        function sets the default for simulated sources. Receiver patterns have fixed
        world directions. Keep each function fixed while responses are cached.

    Attributes
    ----------
    computed : int
        Number of simulated response sets computed so far. A microphone grid counts calls to
        Room.rir, a source grid counts newly computed positions.

    Raises
    ------
    ValueError
        If fs is not a positive integer, duration gives fewer than two samples, tol is
        not finite and positive, cache is not a nonnegative integer, interpolation is
        incompatible with the cache or tail settings, or components or return_paths is requested.

    Notes
    -----
    Responses are cross-faded when a source or microphone moves beyond tol.
    In background mode, playback uses the current responses until replacements are ready.
    A source is silent until its first responses arrive.
    Sources reuse response spectra across blocks with the same partition count
    and transform length. The combined transform length per microphone and
    source is limited to twice the impulse response length for reuse.
    Exiting a context manager waits for the running calculation to finish.
    """

    def __init__(self, room=None, fs=16000, duration=0.25, tol=0.1, cache=128, background=False, track_paths=False,
                 interpolate=False, **rir_kw):
        if not 0 < tol < np.inf:
            raise ValueError("tol must be a finite positive number")
        if not _whole(cache) or cache < 0:
            raise ValueError("cache must be a nonnegative integer")
        if not _whole(fs) or fs <= 0:
            raise ValueError("fs must be a positive integer")
        duration = _positive("duration", duration)
        samples = int(fs) * duration
        if not np.isfinite(samples) or round(samples) < 2:
            raise ValueError("duration * fs must round to at least two samples")
        if interpolate and (cache < 2 or rir_kw.get("tail")):
            raise ValueError("interpolation requires cache >= 2 and tail=False")
        self.interpolate = bool(interpolate)
        if self.interpolate and room is not None:
            corners = room.geometry._cpos
            if room.geometry._pinched:
                # Diagonally touching rooms have no diffraction edge at the contact.
                contact = np.argwhere(room.geometry.pinch)[:, ::-1] * room.cell
                corners = np.vstack((corners, contact))
            self._world_edges = room.to_world(corners).T
            if room.yaw:
                # Keep points on a wall extension on the same side after a round trip.
                corners = corners + room._coord_tol
            else:
                corners = self._world_edges.T
            self._edges = [np.unique(axis) for axis in corners.T]
            self._oblique = bool(len(corners) and room.yaw % (np.pi / 2))
        if rir_kw.get("components"):
            raise ValueError("the signals come from the sum of the parts; components cannot be used")
        if rir_kw.pop("return_paths", False):
            raise ValueError("use track_paths to keep the paths of each response")
        self.track_paths = bool(track_paths)
        self._sample = 0
        self._mix_shape = None
        self.room, self.fs, self.duration, self.tol = room, int(fs), float(duration), float(tol)
        self.n_rir = round(samples)
        if isinstance(rir_kw.get("receiver_directivity"), list):
            rir_kw["receiver_directivity"] = tuple(rir_kw["receiver_directivity"])
        self.rir_kw = rir_kw
        self.cache_size = int(cache)
        self.computed = 0
        self._cache = OrderedDict()
        self._recordings = OrderedDict()
        self._cache_lock = threading.Lock()
        self._lock = threading.Lock()             # Room response calculations share state
        self._pool = _Worker() if background else None
        if background:
            weakref.finalize(self, self._pool.shutdown)
        self._mics = None
        self._src = {}

    def set_array(self, positions):
        """Set the microphone positions for the next block.

        Parameters
        ----------
        positions : array_like of shape (M, 3) or (3,), or MicArray
            Positions (x, y, z), world frame, m.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the positions are not an (M, 3) array of finite numbers or a single (x, y, z), or if the number of
            microphones changes.
        """
        raw, dtype, error = _mic_input(positions)
        p = np.atleast_2d(np.asarray(raw, float))
        if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.all(np.isfinite(p)):
            raise ValueError("microphone positions must be an [M, 3] array of finite numbers")
        if self._mics is not None and p.shape != self._mics.shape:
            raise ValueError("the number of microphones cannot change")
        if self._mics is None:
            _receiver_patterns(self.rir_kw.get("receiver_directivity"), len(p))
            _check_channels(self._src.values(), len(p))
        self._mics = p.copy()
        dtype = dtype if dtype.kind == "f" and dtype.itemsize < 8 else self._mics.dtype
        self._mic_precision = dtype, error
        self._sample_positions = self._mics
        if error is not None or dtype.itemsize < 8:
            self._sample_positions = MicArray(self._mics)
            self._sample_positions._set_precision(dtype, error)

    def add_source(self, name, position, signal, loop=True, *, source_directivity=None):
        """Add a source playing a signal.

        Replacing a signal at the same position preserves its grid and route when
        the directivity function is unchanged.

        Parameters
        ----------
        name : hashable
            Name of the source.
        position : array_like, shape (3,)
            Position (x, y, z), world frame, m.
        signal : array_like, shape (N,)
            Signal at fs, as recorded 1 m from the source.
        loop : bool, optional
            Repeat the signal or play it once followed by silence.
        source_directivity : callable, optional
            Directional pressure gain as in Room.transfer. None uses the default
            set on the Auralizer. Sources can share cached responses only when
            they use the same function.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the signal or position is invalid, or source_directivity is not callable.
        """
        if self.room is None:
            raise ValueError("add_source requires a room. Use add_measured_source for recordings")
        if source_directivity is None:
            source_directivity = self.rir_kw.get("source_directivity")
        _check_directivity(source_directivity)
        self._add(name, position, signal, loop, pattern=_PatternKey(source_directivity))

    def add_measured_source(self, name, position, signal, grid, *, loop=True, method="linear", align=False,
                            sound_speed=None, time_offset=0., half_width=.002, variable_delay=False,
                            precompute=False, max_bytes=256 << 20):
        """Play a signal through recordings made with a fixed source.

        Parameters
        ----------
        name : hashable
            Source name.
        position : array_like of shape (3,)
            Fixed source coordinates in metres, in the frame of the recordings.
        signal : array_like of shape (N,)
            Mono input sampled at fs.
        grid : ResponseGrid or list or tuple of ResponseGrid
            Recorded impulse responses at fs, each of length round(duration * fs).
            Pass a single grid to share recordings across the array or one grid per
            microphone, in the same order as set_array.
        loop : bool, optional
            Repeat the signal or play once followed by silence.
        method : {"linear", "cubic", "quintic", "lanczos"}, optional
            Interpolation method for the microphone positions.
        align : bool, optional
            Align the initial arrivals before mixing. Requires a common time reference.
        sound_speed, time_offset, half_width : float, optional
            Propagation speed in m/s, recording offset and window radius in seconds.
            Used only with align=True, as in ResponseGrid.sample_aligned.
        variable_delay : bool, optional
            Vary the first arrival delay linearly within each playback block.
            Requires align=True and 16 samples beyond both ends of the
            arrival window. Choose half_width to isolate the moving arrival.
            Reflections inside this window move with it. Later samples crossfade as usual.
        precompute : bool, optional
            Convolve the signal with each recording before playback. Requires one
            shared grid, loop=False and align=False.
        max_bytes : int, optional
            Limit the stored precomputed audio per source to this many bytes.
            Excludes temporary buffers. The default is 256 MiB.

        Notes
        -----
        Sampling runs synchronously at each new array position. Positions outside the
        grid raise an error. The renderer never fills a missing recording with a simulation.
        For a grid with use_numba=True, this call compiles the interpolation loops
        before playback starts.
        """
        separate = isinstance(grid, (list, tuple))
        grids = tuple(grid) if separate else (grid,)
        if not grids or not all(isinstance(g, ResponseGrid) for g in grids):
            raise TypeError("grid must be a ResponseGrid or a nonempty list or tuple of ResponseGrid objects")
        if separate:
            if self._mics is not None and len(grids) != len(self._mics):
                raise ValueError("provide one response grid per microphone")
            old = self._src.get(name)
            others = (s for s in self._src.values() if s is not old)
            _check_channels(others, len(grids))
        if any(g._h.shape[1] != self.n_rir for g in grids):
            raise ValueError(f"recorded responses must have {self.n_rir} samples at {self.fs} Hz")
        if not isinstance(align, (bool, np.bool_)):
            raise ValueError("align must be a boolean")
        if not isinstance(variable_delay, (bool, np.bool_)):
            raise ValueError("variable_delay must be a boolean")
        if variable_delay and not align:
            raise ValueError("variable_delay requires align=True")
        if not isinstance(precompute, (bool, np.bool_)):
            raise ValueError("precompute must be a boolean")
        if precompute and (loop or align or separate):
            raise ValueError("precompute requires one shared grid, loop=False and align=False")
        pos = _position(position)
        if self.room is not None:
            self.room._check(pos, "source")
        arrival = None
        if align:
            arrival = partial(_recording_alignment, pos, self.fs, sound_speed, time_offset, half_width, self.room)
        alignment = arrival() if align else None
        for g in grids:
            g._sample(np.empty((0, 3)), method, alignment, self.room)
        for g in grids:
            g._prepare_playback(align)
        if precompute:
            tracks = _preconvolve(_signal(signal), grid, max_bytes)
            sample = partial(grid._sample, method=method, room=self.room, return_indices=True)
        elif separate:
            sample = _ChannelSamplers(grids, method, self.room, arrival)
        elif align:
            sample = partial(grid.sample_aligned, source=pos, fs=self.fs, method=method, room=self.room,
                             sound_speed=sound_speed, time_offset=time_offset, half_width=half_width,
                             return_indices=True)
        else:
            sample = partial(grid.sample, method=method, room=self.room, return_indices=True)
        self._add(name, pos, signal, loop, sample)
        if precompute:
            self._src[name]["tracks"] = tracks
        if variable_delay:
            _delay_filters()
            self._src[name]["variable_delay"] = arrival

    def _add(self, name, position, signal, loop, sample=None, pattern=None):
        sig = _signal(signal)
        pos = _position(position)
        grid = None
        window = None
        segments = None
        if name in self._src:
            old = self._src[name]
            if sample is None and old["pattern"] == pattern and np.array_equal(old["pos"], pos):
                grid = _current_grid(old, self._mics)
                window = old.get("window")
                segments = old.get("segments")
            self.remove_source(name)
        self._src[name] = dict(pos=pos, sig=sig.copy(), loop=bool(loop), i=0, pattern=pattern,
                               hist=np.zeros(self.n_rir - 1), active=None, previous=None, running=None,
                               pending=None, grid=grid, segments=segments, spectrum=None)
        if sample is not None:
            self._src[name]["measured"] = sample, object()
        if window is not None:
            self._src[name]["window"] = window

    def move_source(self, name, position):
        """Set a source position for the next block.

        Parameters
        ----------
        name : hashable
            Source name.
        position : array_like, shape (3,)
            World coordinates (x, y, z) in metres.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If the source is missing.
        ValueError
            If the position does not contain three finite coordinates.
        """
        source = self._src[name]
        pos = _position(position)
        if "measured" in source and not np.array_equal(pos, source["pos"]):
            raise ValueError("a measured source has a fixed position")
        source["pos"] = pos

    def remove_source(self, name):
        """Remove a source from playback.

        Parameters
        ----------
        name : hashable
            Source name.

        Returns
        -------
        None

        Raises
        ------
        KeyError
            If the source is missing.
        """
        s = self._src.pop(name)
        if "measured" in s:
            token = s["measured"][1]
            with self._cache_lock:
                for key in list(self._recordings):
                    if key[0] is token:
                        del self._recordings[key]
        _cancel_grid(s)
        pending = s["pending"]
        if pending is not None:
            pending[0].cancel()

    def preload(self):
        """Compute and cache responses at the current positions without advancing playback.

        This call blocks even in background mode. Set each known array pose and
        preload it before playback. Each combination of source position, directivity
        function and microphone array uses one cache entry.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If no array was set, caching is disabled or Room.rir rejects a position.
        """
        if self._mics is None:
            raise ValueError("set_array first")
        if not self.cache_size:
            raise ValueError("preload requires a positive cache size")
        recordings = self._prepare_block()
        for s in self._src.values():
            if "measured" in s:
                continue
            pos = s["pos"]
            response = self._get(pos.copy(), self._mics.copy(), s["pattern"])
            if len(self._src) == 1:
                self._check_reuse(pos, response.source, response.microphones)
        self._store_recordings(recordings)

    def _regions(self, mics):
        # Crossing the extension of a wall can change the illuminated face of its edge.
        if self.room.yaw:
            mics = self.room.to_grid(mics[..., :2])
        return np.stack([np.searchsorted(edge, mics[..., i]) for i, edge in enumerate(self._edges)], axis=-1)

    def preload_grid(self, name, x, y, z, *, method="linear", storage_dtype=np.float64, max_bytes=256 << 20,
                     wait=True, window=None, lookahead=None):
        """Prepare a grid of early responses for a fixed source.

        During playback, each microphone samples the grid at its current position.
        Grid cells touching invalid samples and positions outside the grid use the normal
        update policy. Moving the source suspends the grid until it returns to its original
        position. A replacement reuses coincident samples at the same source position
        and storage precision. Sources at the same position can share a complete grid
        when they use the same directivity function.
        Outside the old grid, playback can use a replacement as soon as all samples
        needed for interpolation at every microphone have been computed.

        Parameters
        ----------
        name : hashable
            Source added with add_source.
        x, y : array_like
            Increasing world coordinates in metres. Spacing must not exceed tol or the room cell size.
            Axis-aligned wall extensions get extra samples on both sides. At oblique wall
            extensions, playback reduces the interpolation order or computes a new response
            to avoid mixing samples from opposite sides.
        z : float or array_like
            One height or increasing heights in metres, spaced by at most tol.
        method : {"linear", "cubic", "quintic"}, optional
            Linear along each axis by default. Cubic uses four equally spaced samples,
            including in the outer intervals. An axis with three equally spaced samples
            uses a quadratic. Unequal spacing or an invalid neighbour gives a linear pair.
            Quintic uses six equally spaced samples around the interval when available
            and otherwise follows the cubic rules.
        storage_dtype : {numpy.float32, numpy.float64}, optional
            Precision of stored samples, float64 by default. The room controls calculation precision.
        max_bytes : int, optional
            Limit for the new array. Both arrays occupy memory during replacement.
        wait : bool, optional
            Block until ready by default. With background=True, pass False to prepare
            one batch at a time between playback requests. A new background request
            for the same source supersedes the pending one.
        window : tuple of three ints, optional
            Maximum samples along x, y and z, including extra points near walls.
            Set the array first. With background=True and wait=True, prepare only
            the portion covering the array, then move it during playback. Each moving
            axis needs at least two points. A fixed axis can have one coordinate.
            max_bytes applies to each window. The default prepares the full grid.
        lookahead : array_like of shape (3,), optional
            Expected initial array displacement (dx, dy, dz) in metres. The first
            window must cover all microphones before and after this translation.
            Later windows follow the actual motion.

        Returns
        -------
        int or concurrent.futures.Future
            Size in bytes. With wait=False, call result() on the future for the size
            or a calculation error. Playback retains the old grid while only that
            grid covers the current positions. Cancellation or failure keeps it intact.

        Raises
        ------
        KeyError
            If the source is unknown.
        ValueError
            If interpolation is disabled, a grid option is invalid, the storage limit is
            exceeded or wait=False is used without a background worker.
        FloatingPointError
            If a response is nonfinite or would overflow the requested precision.
        """
        return self._preload_grid(name, x, y, z, method, storage_dtype, max_bytes, False, wait, window, lookahead)

    def preload_source_grid(self, name, x, y, z, *, method="linear", storage_dtype=np.float64, max_bytes=256 << 20,
                            wait=True, window=None, lookahead=None):
        """Prepare early responses for a moving source and the current microphone array.

        Parameters
        ----------
        name : hashable
            Source added with add_source.
        x, y, z : float or array_like
            Fixed or increasing coordinates in metres. Spacing limits follow preload_grid.
        method : {"linear", "cubic", "quintic"}, optional
            Interpolation along each axis, as in preload_grid.
        storage_dtype : {numpy.float32, numpy.float64}, optional
            Precision of the stored responses.
        max_bytes : int, optional
            Limit for the new array. Both arrays occupy memory during replacement.
        wait : bool, optional
            Block until ready by default. With background=True, pass False to prepare
            one position at a time between playback requests.
        window : tuple of three ints, optional
            Maximum samples along x, y and z as in preload_grid. With background=True
            and wait=True, prepare the portion around the source and follow it during
            playback. The default prepares the full grid.
        lookahead : array_like of shape (3,), optional
            Expected initial source displacement (dx, dy, dz) in metres. The first
            window must cover the current and expected positions. Later windows
            follow the actual motion.

        Returns
        -------
        int or concurrent.futures.Future
            Size in bytes, including all channels. With wait=False, call result() on
            the future for the size or a calculation error. Playback retains the old grid
            while only that grid covers the current positions. Cancellation or failure keeps it intact.

        Raises
        ------
        KeyError
            If the source is unknown.
        ValueError
            If the array is unset, grid options are invalid or wait=False is used
            without a background worker.
        FloatingPointError
            If a response is nonfinite or would overflow the requested precision.

        Notes
        -----
        Each valid source position requires one Room.rir call for the whole array.
        Coincident points are reused when the array, directivity function and storage precision match.
        Outside the old grid, playback can use a replacement as soon as all samples
        needed for interpolation at the source have been computed.
        The grid applies only to the microphone positions and order at submission.
        A new background request for the same source supersedes the pending one.
        A calculation already in progress can finish its current position.
        """
        return self._preload_grid(name, x, y, z, method, storage_dtype, max_bytes, True, wait, window, lookahead)

    def _preload_grid(self, name, x, y, z, method, storage_dtype, max_bytes, moving_source, wait, window, lookahead):
        if not self.interpolate:
            raise ValueError("response grids require interpolate=True")
        if lookahead is not None and window is None:
            raise ValueError("lookahead requires a moving window")
        if not wait and self._pool is None:
            raise ValueError("wait=False requires background=True and an open worker")
        s = self._src[name]
        if "measured" in s:
            raise ValueError("a measured source already has a response grid")
        fixed = self._mics if moving_source else s["pos"]
        if fixed is None:
            raise ValueError("set_array first")
        for p in np.atleast_2d(fixed):
            self.room._check(p, "microphone" if moving_source else "source")
        z = np.atleast_1d(np.array(z, float))
        if z.ndim != 1 or not len(z) or not np.all((0 < z) & (z < self.room.height)):
            raise ValueError("z must lie between the floor and ceiling")
        if np.any(np.diff(z) <= 0) or np.any(np.diff(z) > self.tol + 1e-12):
            raise ValueError("heights must be increasing with spacing at most tol")
        limit = min(self.room.cell, self.tol)
        edges = self._edges
        if self._oblique:
            edges = (np.empty(0),) * 2
        elif self.room.yaw:
            edges = self._world_edges
        x = _grid_axis(x, edges[0], limit, allow_single=moving_source or window is not None)
        y = _grid_axis(y, edges[1], limit, allow_single=moving_source or window is not None)
        if window is not None:
            if self._pool is None or not wait:
                raise ValueError("window requires background=True and wait=True")
            if self._mics is None:
                raise ValueError("set_array first")
            points = s["pos"][None, :] if moving_source else self._mics
            window = _GridWindow((x, y, z), window, points)
            if lookahead is not None:
                delta = np.asarray(lookahead, float)
                if delta.shape != (3,) or not np.isfinite(delta).all():
                    raise ValueError("lookahead must be three finite displacements in metres")
                points = np.vstack((points, points + delta))
            axes = window.around(points)
            if axes is None:
                if lookahead is not None:
                    raise ValueError("window must cover both the current positions and the lookahead within the grid")
                raise ValueError("window must cover the current positions within the grid")
            x, y, z = axes
        _check_method(method)
        try:
            dtype = np.dtype(storage_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError("storage_dtype must be float32 or float64") from exc
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("storage_dtype must be float32 or float64")
        samples = self.n_rir * (len(fixed) if moving_source else 1)
        size = int(len(z) * len(y) * len(x) * samples * dtype.itemsize)
        if not isinstance(max_bytes, (int, np.integer)) or size > max_bytes:
            raise ValueError("grid requires integer max_bytes >= %d" % size)
        previous = None
        ready = []
        for source in self._src.values():
            if source["pattern"] != s["pattern"]:
                continue
            g = source["grid"] if "window" in source else _current_grid(source, self._mics)
            if g is None or g.h.dtype != dtype:
                continue
            if g.moving_source != moving_source or not np.array_equal(fixed, g.fixed):
                continue
            if np.array_equal(x, g.x) and np.array_equal(y, g.y) and np.array_equal(z, g.z):
                ready.append(g if method == g.method else g._replace(token=object(), method=method))
                break
            if source is s:
                previous = g

        if not ready:
            if "window" in s:
                s["window"].spare = None
            steps = self._fill_grid(x, y, z, fixed, moving_source, dtype, samples, method, previous, ready, not wait,
                                    s["pattern"])
            if wait:
                for _ in steps:
                    pass
        _cancel_grid(s)
        s.pop("window", None)
        if not wait:
            if ready:
                future = Future()
                future.set_result(size)
            else:
                future = self._pool.prepare(id(s), steps)
            s["loading"] = future, ready
            return future
        s["grid"] = ready[0]
        if window is not None:
            s["window"] = window
        return size

    def _follow_grid(self, s, interval):
        grid, window = s["grid"], s["window"]
        fixed, points = (self._mics, s["pos"][None, :]) if grid.moving_source else (s["pos"], self._mics)
        if "loading" not in s:
            window.target = None
        old = window.target
        focus = window.advance(grid, points if np.array_equal(fixed, grid.fixed) else None, interval)
        if window.target is old:
            return
        _cancel_grid(s)
        if window.target is not None:
            window.spare = None
            ready = []
            steps = self._fill_grid(*window.target, fixed, grid.moving_source, grid.h.dtype, grid.h.shape[-1],
                                    grid.method, grid, ready, True, s["pattern"], focus=focus, window=window)
            s["loading"] = self._pool.prepare(id(s), steps), ready

    def _fill_grid(self, x, y, z, fixed, moving_source, dtype, samples, method, previous, ready, background,
                   pattern, focus=None, window=None):
        """Yield between calculations and publish only samples whose storage is complete."""
        from itertools import chain

        elapsed = deque(maxlen=5)
        h = np.full((len(z), len(y), len(x), samples), np.nan, dtype=dtype)
        kernel = None
        if self.room.model.pf.use_numba:
            from ._numba_stream import interpolate
            kernel = interpolate
        grid = _Grid(x, y, z, h, object(), method, kernel, fixed, moving_source)

        progress = None
        populated = False
        rows, heights = range(len(y)), range(len(z))
        all_cols = np.ones(len(x), dtype=bool)
        if previous is not None:
            ix = _shared_indices(previous.x, x)
            iy = _shared_indices(previous.y, y)
            iz = _shared_indices(previous.z, z)
            new_cols = ix < 0
            if background:
                progress = _GridProgress(h.shape[:3])
                cols = _near_first(previous.x, x)
                rows = _near_first(previous.y, y)
                heights = _near_first(previous.z, z)
            populated = _copy_overlap(previous, h, iz, iy, ix, progress)
            if progress is not None:
                ready.append(grid._replace(progress=progress))

        options = self._rir_options(pattern)
        array = MicArray(fixed) if moving_source else None
        batch = _batch_size(options.get("channel_batch", 1))
        if window is not None:
            # Playback may have crossed the boundary while the worker was busy.
            latest = window.previous
            if latest is not None and not _in_grid(previous, latest) and _in_grid(grid, latest):
                focus = latest

        def store(row, index, source, mics):
            # Reuse a playback response only for the same source and ordered array.
            if focus is not None and len(mics) == len(self._mics):
                cached = self._cached(self._key(source, mics.positions, pattern))
                if cached is not None:
                    with np.errstate(over="raise"):
                        row[index] = cached.h.ravel() if np.isscalar(index) else cached.h
                    return
            elapsed.append(self._store_grid(row, index, source, mics, options))

        needed = progress.needed(grid, focus) if progress is not None and focus is not None else {}
        grouped = not moving_source and previous is not None and batch > 1
        first = tuple(needed)
        for k in chain(first, heights):
            height = z[k]
            pending = deque()
            priority = needed.pop(k, None)
            revisit = not priority and k in first
            for j in rows:
                reused = previous is not None and iy[j] >= 0 and iz[k] >= 0
                fresh = progress.unfinished(k, j) if revisit else (new_cols if reused else all_cols)
                if priority and not grouped:
                    wanted = [i for row, i in priority if row == j]
                    if not wanted:
                        continue
                    if moving_source:
                        fresh = np.zeros(len(x), bool)
                        fresh[wanted] = True
                if (reused or revisit) and not fresh.any() and not (pending and j == rows[-1]):
                    continue
                if grouped and revisit:
                    # Forming the batches has already identified every invalid point at this height.
                    valid = fresh
                else:
                    points = np.column_stack((x, np.full(len(x), y[j]), np.full(len(x), height)))
                    valid = np.zeros(len(x), dtype=bool)
                    valid[fresh] = self.room._free_mask(self.room.to_grid(points[fresh]))
                    if not moving_source:
                        valid &= ~self.room._coincident(points, fixed)
                    # Invalid points keep their NaNs, so cubic interpolation can fall back to linear.
                    if progress is not None and not valid[fresh].all():
                        progress.mark(k, j, fresh & ~valid)
                if moving_source or grouped:
                    indices = cols[valid[cols]] if progress is not None else np.flatnonzero(valid)
                if moving_source:
                    for i in indices:
                        if self.room._coincident(fixed, points[i]).any():
                            if progress is not None:
                                progress.mark(k, j, i)
                            continue
                        store(h[k, j], i, points[i], array)
                        populated = True
                        if progress is not None:
                            progress.mark(k, j, i)
                        yield
                    if not valid.any():
                        yield
                    continue

                if not grouped:
                    if valid.any():
                        store(h[k, j], valid, fixed, MicArray(points[valid]))
                        populated = True
                        if progress is not None:
                            progress.mark(k, j, valid)
                    yield
                    continue

                # A shift along x may leave only one new receiver per row at this height.
                pending.extend((j, i) for i in indices)
                while len(pending) >= batch or (pending and j == rows[-1]):
                    group = [pending.popleft() for _ in range(min(batch, len(pending)))]
                    # Skip whole batches to preserve channel groups on the second pass.
                    if priority and priority.isdisjoint(group):
                        continue
                    jj, ii = np.array(group).T
                    mics = np.column_stack((x[ii], y[jj], np.full(len(ii), height)))
                    store(h[k], (jj, ii), fixed, MicArray(mics))
                    populated = True
                    if progress is not None:
                        progress.mark(k, jj, ii)
                    yield
        if not populated:
            raise ValueError("grid contains no valid positions")
        if kernel is not None:
            # Compile before the first audio block.
            _grid_sample(grid, np.array([[x[0], y[0], z[0]]]))
        seconds = float(np.median(elapsed)) if elapsed else previous.seconds
        ready[:] = [grid._replace(seconds=seconds)]
        return h.nbytes

    def _store_grid(self, row, index, source, array, options):
        start = perf_counter()
        with self._lock, np.errstate(over="raise"):
            h = self.room.rir(source, array, **options)
            if not np.isfinite(h).all():
                raise FloatingPointError("grid response contains nonfinite samples")
            row[index] = h.ravel() if np.isscalar(index) else h
            self.computed += 1
        return perf_counter() - start

    def _array_poses(self, positions):
        poses = np.asarray([p.positions if isinstance(p, MicArray) else p for p in positions], float)
        if poses.ndim != 3 or not poses.size or poses.shape[2] != 3 or not np.isfinite(poses).all():
            raise ValueError("microphone positions must contain finite [N, M, 3] coordinates")
        if self._mics is not None and poses.shape[1] != len(self._mics):
            raise ValueError("the number of microphones cannot change")
        for mic in poses.reshape(-1, 3):
            self.room._check(mic, "microphone")
        return poses

    def preload_route(self, positions, *, split_on_visibility=False):
        """Cache early responses along a sampled array trajectory without advancing playback.

        Parameters
        ----------
        positions : array_like of shape (N, M, 3) or sequence of MicArray
            N poses of M microphones in metres. Add the sources before calling this method.
            Playback uses set_array and step at each pose. The current array stays unchanged.
        split_on_visibility : bool, optional
            Trace direct and wall-reflected paths at every pose. Keep samples on both
            sides of a path change. This can increase preparation time and cache use.

        Returns
        -------
        int
            Number of distinct poses retained per source. Turns, changes of direction and
            crossings of wall extensions add poses. A curved route can require every pose.

        Raises
        ------
        ValueError
            If interpolation is disabled, there are no sources, a pose is invalid or the cache is too small.
        """
        if not self.interpolate or not self._src:
            raise ValueError("preload_route requires interpolate=True and at least one source")
        simulated = [s for s in self._src.values() if "measured" not in s]
        if not simulated:
            raise ValueError("preload_route requires a simulated source")
        poses = self._array_poses(positions)
        sources = {(s["pattern"], s["pos"].tobytes()): s["pos"] for s in simulated}
        for pos in sources.values():
            self.room._check(pos, "source")
            if np.any(np.all(poses == pos, axis=-1)):
                raise ValueError("a microphone coincides with the source")
        indices, segments = self._route_poses(poses, sources.values(), split_on_visibility)
        routes = {}
        for key, pos in sources.items():
            tokens = {i: self._get(pos.copy(), poses[i].copy(), key[0]).token for i in indices}
            routes[key] = _route_links(tokens, segments) if split_on_visibility else None
        for source in simulated:
            source["segments"] = routes[source["pattern"], source["pos"].tobytes()]
        return len(indices)

    def preload_source_route(self, name, positions, *, microphones=None, split_on_visibility=False):
        """Cache early responses for a moving source and a fixed or moving array.

        Call move_source and, for a moving array, set_array before each step. Preparation
        leaves both positions and playback unchanged and waits for all selected responses.

        Parameters
        ----------
        name : hashable
            Source added with add_source.
        positions : array_like, shape (N, 3)
            Source positions in metres, in order of travel.
        microphones : array_like of shape (N, M, 3) or sequence of MicArray, optional
            One array pose per source position, in metres. Omit to use the current array.
            Joint interpolation follows the last such route for this source while both
            endpoints of a segment remain cached.
        split_on_visibility : bool, optional
            Trace direct and wall-reflected paths at every position. Keep samples on
            both sides of a path change. This can increase preparation time and cache use.

        Returns
        -------
        int
            Number of distinct source and array pairs cached. Turns and crossings of wall extensions
            split the trajectory into segments of at most tol between sampled positions.

        Raises
        ------
        KeyError
            If the source is unknown.
        ValueError
            If interpolation is disabled, the array is missing, the route lengths differ,
            a position is invalid or the cache is too small.
        """
        if name not in self._src:
            raise KeyError(name)
        if "measured" in self._src[name]:
            raise ValueError("a measured source has a fixed position")
        if not self.interpolate or (microphones is None and self._mics is None):
            raise ValueError("preload_source_route requires interpolate=True and set_array or microphones")
        points = np.asarray(positions, float)
        if points.ndim != 2 or not len(points) or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("positions must contain finite [N, 3] coordinates")
        poses = points[:, None, :]
        if microphones is None:
            for mic in self._mics:
                self.room._check(mic, "microphone")
        else:
            arrays = self._array_poses(microphones)
            if len(arrays) != len(points):
                raise ValueError("provide one microphone array per source position")
            poses = np.concatenate((poses, arrays), axis=1)
        for pose in poses:
            pos = pose[0]
            self.room._check(pos, "source")
            mics = self._mics if microphones is None else pose[1:]
            if np.any(np.all(mics == pos, axis=1)):
                raise ValueError("a microphone coincides with the source")
        indices, segments = self._route_poses(poses, None, split_on_visibility)
        tokens = {}
        for i in indices:
            mics = self._mics if microphones is None else poses[i, 1:]
            tokens[i] = self._get(points[i].copy(), mics.copy(), self._src[name]["pattern"]).token
        linked = microphones is not None or split_on_visibility
        self._src[name]["segments"] = _route_links(tokens, segments) if linked else None
        return len(indices)

    def _route_poses(self, poses, sources, split_on_visibility):
        joint = sources is None and poses.shape[1] > 1
        changes = None
        if split_on_visibility:
            limit = self.room._rir_limit(self.duration, self.rir_kw.get("lmax"))
            changes = np.zeros(len(poses), dtype=bool)
            previous = None
            if sources is not None:
                positions = {pos.tobytes(): pos for pos in sources}.values()
            for i, pose in enumerate(poses):
                if sources is None:
                    current = self.room._specular_paths(pose[0], pose[1:] if joint else self._mics, limit)
                else:
                    current = tuple(self.room._specular_paths(s, pose, limit) for s in positions)
                changes[i] = i > 0 and current != previous
                previous = current
        indices = _route_indices(poses, self._regions(poses), self.tol, changes)
        unique, segments = {}, set()
        previous = None
        for i, linked in indices:
            current = unique.setdefault(poses[i].tobytes(), i)
            if linked and current != previous:
                segments.add((previous, current))
            previous = current
        count = len(unique) * (1 if sources is None else len(sources))
        if count > self.cache_size:
            raise ValueError("route requires cache >= %d" % count)
        return unique.values(), segments

    def response(self, name, *, previous=False):
        """Return the pose and timing of a response used in the last nonempty block.

        Parameters
        ----------
        name : hashable
            Source name.
        previous : bool, optional
            Select the outgoing response during a crossfade.

        Returns
        -------
        dict or None
            Source and microphone positions in metres (source, microphones), the sample indices of the
            request and first block of use (requested, applied), and paths (PreparedPaths with track_paths,
            otherwise None). For an interpolated response, interpolated is True and paths is None.
            For measured sources, recording_indices gives the row in each microphone's
            grid or -1 for a blend. If any microphone uses a blend, interpolated is True.
            position_error is the largest Euclidean distance in metres between a source or microphone
            and its requested position in that block. Both sides of a fade use the same target.
            Returns None before the first response or when the requested side of a fade is absent.

        Raises
        ------
        KeyError
            If the source is unknown.
        """
        s = self._src[name]
        active = s["previous" if previous else "active"]
        if active is None:
            return None
        r = active.response
        pos, mics = s["target"]
        error = max(np.linalg.norm(pos - r.source), np.linalg.norm(mics - r.microphones, axis=1).max())
        result = dict(source=r.source.copy(), microphones=r.microphones.copy(), position_error=float(error),
                      requested=active.requested, applied=active.applied, paths=r.paths, interpolated=r.interpolated)
        if r.recording_indices is not None:
            result["recording_indices"] = r.recording_indices.copy()
        return result

    def labels(self, *, applied=False):
        """Geometric first arrivals at the array centre.

        Parameters
        ----------
        applied : bool, optional
            Use the pose of the active response, including the incoming side of a crossfade.
            The default uses the latest positions passed to the renderer.

        Returns
        -------
        dict
            Per source name, the dict of `Room.first_arrival` without "modelled" ("length", "delay", "azimuth",
            "corners", "kind"), or None when the centre cannot be reached or no response is active in applied mode.

        Raises
        ------
        ValueError
            If no array was set or a source is not in the free space.
        """
        if self._mics is None:
            raise ValueError("set_array first")
        if self.room is None:
            raise ValueError("geometric labels require a room")
        labels = {}
        for name, s in self._src.items():
            if applied and s["active"] is None:
                labels[name] = None
                continue
            if applied:
                r = s["active"].response
                pos, mics = r.source, r.microphones
            else:
                pos, mics = s["pos"], self._mics
            labels[name] = self.room.first_arrival(pos, mics.mean(0), check_model=False)
        return labels

    def estimate(self, n):
        """Estimate array sizes for a playback block without computing responses.

        Parameters
        ----------
        n : int
            Positive block length in samples. Call set_array first.

        Returns
        -------
        dict
            block_seconds is the playback duration of the block. partitions and
            fft_length give the partition count and transform length per part.
            output_bytes counts the samples returned by step. response_bytes
            counts one source's response at the current array. full_cache_bytes
            assumes every cache entry holds a response of that size. For
            precomputed audio, plan_bytes counts the index and weight arrays
            currently held in place of responses, including cached positions.
            spectrum_bytes counts the spectra retained after a block if every
            registered source has an active response. precomputed_bytes counts
            the audio stored by precompute=True across all sources.

        Notes
        -----
        Active responses can also be cache entries. Adding the sizes can count
        a response twice. Temporary buffers, input signals and history, paths
        and preloaded grids are excluded. Playback stays unchanged.
        """
        if self._mics is None:
            raise ValueError("set_array first")
        if not _whole(n) or n <= 0:
            raise ValueError("n must be a positive integer")
        n = int(n)
        channels = len(self._mics)
        mix = _BlockMix(self.n_rir, n, channels)
        row_bytes = channels * np.dtype(float).itemsize
        response = self.n_rir * row_bytes
        bins = mix.parts * (mix.nfft // 2 + 1) if mix.retain else 0
        tracks = [s["tracks"] for s in self._src.values() if "tracks" in s]
        with self._cache_lock:
            plans = {id(r): r.weights for r in self._recordings.values() if r.weights}
        for src in self._src.values():
            for state in (src["active"], src["previous"]):
                if state and state.response.weights:
                    plans[id(state.response)] = state.response.weights
        return dict(block_seconds=n / self.fs, partitions=mix.parts, fft_length=mix.nfft,
                    output_bytes=n * row_bytes, response_bytes=response, full_cache_bytes=self.cache_size * response,
                    precomputed_bytes=sum(x.nbytes for x in tracks),
                    plan_bytes=sum(i.nbytes + w.nbytes for plan in plans.values() for _, i, w in plan),
                    spectrum_bytes=bins * channels * (len(self._src) - len(tracks)) * np.dtype(complex).itemsize)

    def step(self, n):
        """The next samples at the microphones.

        If processing fails, no source advances. Correct the input and retry the block.
        A failed automatic update raises its error once and leaves the last complete grid in place.
        Call the grid method again to resume automatic updates.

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
            If no array was set, n is not a nonnegative integer or the requested positions are invalid.
        FloatingPointError
            If the mixed samples are outside the finite range.
        """
        if self._mics is None:
            raise ValueError("set_array first")
        if not _whole(n) or n < 0:
            raise ValueError("n must be a nonnegative integer")
        n = int(n)
        out = np.zeros((len(self._mics), n))
        if n == 0:
            return out
        updates, requests = [], []
        recordings = self._prepare_block()
        mix = _BlockMix(self.n_rir, n, len(self._mics))
        correction = None
        for name, s in self._src.items():
            if "measured" in s:
                current = recordings[name]
                running = pending = None
            else:
                active, distance, running, pending = self._responses(s)
                current, pending = self._update(s, requests, active, distance, running, pending)
                if len(self._src) == 1:
                    if current is not None:
                        self._check_reuse(s["pos"], current.response.source, current.response.microphones)
                    elif pending is not None:
                        self._check_reuse(s["pos"], pending[1], pending[2])
                    else:
                        self._check_pose(s["pos"])
            old = s["active"]
            previous = old if current is not old else None
            if "tracks" in s:
                if correction is None:
                    correction = np.zeros_like(out)
                _play_tracks(correction, s["tracks"], s["i"], current, previous)
                updates.append((s, s["i"] + n, s["hist"], previous, current, None, None, None))
                continue
            samples, cursor = self._take(s, n)
            buf = np.concatenate([s["hist"], samples])
            spectrum = None
            if current is not None:
                cached = s["spectrum"] if self._mix_shape == mix.shape else None
                spectrum = mix.add(buf, current.response, previous, cached)
            if previous is not None:
                if "variable_delay" in s:
                    if correction is None:
                        correction = np.zeros_like(out)
                    _move_recordings(correction, buf, previous.response, current.response, s["variable_delay"]())
                # response(previous=True) needs the pose and paths after the fade.
                previous = previous._replace(response=previous.response._replace(h=None, delays=None))
            hist = buf[n:] if mix.retain else buf[n:].copy()
            updates.append((s, cursor, hist, previous, current, running, pending, spectrum if mix.retain else None))
        mix.write(out)
        if correction is not None:
            out += correction
            if not np.isfinite(out).all():
                raise FloatingPointError("nonfinite output. Reduce the signal level or response gain")
        self._store_recordings(recordings)
        self._mix_shape = mix.shape
        for s, cursor, hist, previous, current, running, pending, spectrum in updates:
            s["i"], s["hist"], s["previous"], s["active"] = cursor, hist, previous, current
            s["spectrum"] = spectrum
            s["target"] = s["pos"], self._mics
            s["running"], s["pending"] = running, pending
        for s, pos, mics, grid in requests:
            future = self._pool.submit(self._get, pos, mics, s["pattern"], grid)
            s["pending"] = (future, pos, mics, self._sample)
        for s in self._src.values():
            if "window" in s:
                self._follow_grid(s, n / self.fs)
        self._sample += n
        return out

    def close(self, *, wait=False):
        """Cancel queued calls and stop the worker. Later steps run synchronously.

        Parameters
        ----------
        wait : bool, optional
            Wait for the running call to finish. Context exit uses True.

        Returns
        -------
        None
        """
        pool, self._pool = self._pool, None
        for s in self._src.values():
            s.pop("window", None)
            if "loading" in s:
                s["loading"][0].cancel()
        if pool is not None:
            pool.shutdown(wait=wait)
        for s in self._src.values():
            s["running"] = s["pending"] = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(wait=True)

    def _take(self, s, n):
        sig, i = s["sig"], s["i"]
        if s["loop"]:
            return sig[(i + np.arange(n)) % len(sig)], (i + n) % len(sig)
        x = np.zeros(n)
        seg = sig[i:i + n]
        x[:len(seg)] = seg
        return x, i + n

    def _distance(self, s, pos, mics):
        distance = max(np.abs(self._mics - mics).max(), np.linalg.norm(s["pos"] - pos))
        if 0 < distance <= self.tol and not self._can_reuse(s["pos"], self._mics, pos, mics):
            return np.inf
        return distance

    def _can_reuse(self, pos, mics, source, microphones):
        if _near_source(mics - pos, microphones - source):
            return False
        a = np.vstack((pos, mics))[:, :2]
        b = np.vstack((source, microphones))[:, :2]
        if np.array_equal(a, b):
            return True
        if self.interpolate and self._oblique and not np.array_equal(self._regions(a), self._regions(b)):
            return False
        if not self.room.line_of_sight(a, b).all():
            return False
        return np.array_equal(self.room.line_of_sight(pos, mics), self.room.line_of_sight(source, microphones))

    def _check_reuse(self, pos, source, microphones):
        """A move within tol can still cross a wall or put a microphone at the source."""
        if not np.array_equal(pos, source) or not np.array_equal(self._mics, microphones):
            self._check_pose(pos)

    def _check_pose(self, pos):
        source = self.room._check(pos, "source")
        self.room._array_frame(source, MicArray(self._mics))

    def _sample_grid(self, grid, points, previous=(None, None, None)):
        axes = grid.x, grid.y, grid.z
        fixed = np.atleast_2d(grid.fixed)
        margin = self.room._source_tol + self.tol / 2
        near = all(np.any((axis[0] - margin <= fixed[:, i]) & (fixed[:, i] <= axis[-1] + margin))
                   for i, axis in enumerate(axes))
        if not self._oblique and not near:
            return _grid_sample(grid, points, previous)
        if not _in_grid(grid, points):
            return None
        while True:
            bounds = []
            spacing = np.zeros(len(points))
            for i, axis in enumerate(axes if near else axes[:2]):
                indices, _ = _grid_weights(axis, points[:, i], grid.method != "linear", previous[i],
                                           quintic=grid.method == "quintic")
                bounds.append(axis[indices[:, [0, -1]]])
                if near and indices.shape[1] > 1:
                    spacing = np.maximum(spacing, np.diff(axis[indices], axis=1).max(axis=1))
            safe = np.ones(len(points), bool)
            if near:
                # The inverse-distance field can also diverge just outside the grid cell.
                lo, hi = np.stack(bounds, axis=-1).transpose(1, 0, 2)
                tol = self.room._source_tol + spacing[:, None] / 2
                contains = ((lo - tol <= fixed) & (fixed <= hi + tol)).all(axis=1)
                safe &= ~contains.any() if grid.moving_source else ~contains
            if self._oblique:
                x, y = bounds[:2]
                corners = np.stack((x[:, [0, 0, 1, 1]], y[:, [0, 1, 0, 1]]), axis=-1)
                regions = self._regions(corners)
                safe &= np.all(regions == regions[:, :1], axis=(1, 2))
            if safe.all():
                return _grid_sample(grid, points, previous)
            if grid.method == "linear":
                return None
            smaller = grid._replace(method="cubic" if grid.method == "quintic" else "linear")
            if safe.any():
                other = self._sample_grid(smaller, points[~safe], previous)
                if other is None:
                    return None
                regular = _grid_sample(grid, points[safe], previous)
                if regular is None:
                    return None
                result = np.empty((len(points), grid.h.shape[-1]))
                result[safe], result[~safe] = regular, other
                return result
            grid = smaller

    def _grid_response(self, grid, pos, mics, previous=None):
        points = pos[None, :] if grid.moving_source else mics
        h = self._sample_grid(grid, points)
        token = grid.token
        if h is None and grid.progress is not None and grid.method == "quintic":
            grid = grid._replace(method="cubic")
            h = self._sample_grid(grid, points)
            token = object()
        if h is None and previous is not None and grid.progress is not None and grid.method == "cubic":
            h = self._sample_grid(grid, points, (previous.x, previous.y, previous.z))
            # Retry the centred polynomial even if the source stops here.
            token = object()
        if h is None or self.room._coincident(mics, pos).any():
            return None
        # The fixed end was validated when the grid was prepared.
        valid = self.room.is_free(pos) if grid.moving_source else self.room._free_mask(self.room.to_grid(mics)).all()
        if valid:
            h = h.reshape(len(mics), self.n_rir)
            return _Response(h, pos.copy(), mics.copy(), None, interpolated=True, grid=token)

    def _at_pose(self, source, grid, previous=None):
        pos = source["pos"]
        pattern = source["pattern"]
        exact = self._cached(self._key(pos, self._mics, pattern))
        if exact is not None:
            return exact
        if grid is not None:
            response = self._grid_response(grid, pos, self._mics, previous)
            if response is not None:
                return response
        with self._cache_lock:
            cache = [r for key, r in self._cache.items()
                     if key[0] == pattern and r.delays is not None and r.microphones.shape == self._mics.shape]
        if len(cache) < 2:
            return None
        links = source.get("segments")
        if links:
            entries = [r for r in cache if r.token in links]
            return self._segment(pos, entries, "both", links)
        entries = [r for r in cache if np.array_equal(r.source, pos)]
        response = self._segment(pos, entries, "array")
        if response is not None:
            return response
        entries = [r for r in cache if np.array_equal(r.microphones, self._mics)]
        return self._segment(pos, entries, "source")

    def _intermediate(self, grid, current, pos):
        """Use the preceding grid point on a straight move while the target is loading."""
        if grid.moving_source:
            if not np.array_equal(current.microphones, self._mics):
                return None
            start, end = current.source, pos
        else:
            if len(self._mics) != 1 or not np.array_equal(current.source, pos):
                return None
            start, end = current.microphones[0], self._mics[0]
        changed = np.flatnonzero(start != end)
        if len(changed) != 1:
            return None
        j = changed[0]
        axis = (grid.x, grid.y, grid.z)[j]
        forward = end[j] > start[j]
        i = axis.searchsorted(end[j]) - 1 if forward else axis.searchsorted(end[j], side="right")
        if not 0 <= i < len(axis) or abs(axis[i] - end[j]) > self.tol:
            return None
        if not min(start[j], end[j]) < axis[i] < max(start[j], end[j]):
            return None
        point = end.copy()
        point[j] = axis[i]
        if self._oblique and not np.array_equal(self._regions(point), self._regions(end)):
            return None
        source, mics = (point, self._mics) if grid.moving_source else (pos, point[None, :])
        response = self._grid_response(grid, source, mics)
        if response is not None and self.room.line_of_sight(start, end) and not _near_source_between(current, response):
            return response

    def _segment(self, pos, entries, moving, links=None):
        if len(entries) < 2:
            return None
        if moving == "both":
            poses = np.stack([np.vstack((r.source, r.microphones)) for r in entries])
            target = np.vstack((pos, self._mics))
        elif moving == "source":
            poses = np.stack([r.source for r in entries])[:, None, :]
            target = pos[None, :]
        else:
            poses = np.stack([r.microphones for r in entries])
            target = self._mics
        delta = poses - target
        distance = np.linalg.norm(delta, axis=2).max(axis=1)
        region = self._regions(target)
        same = np.all(self._regions(poses) == region, axis=(1, 2))
        near = np.flatnonzero(same & (distance <= self.tol + 1e-9))
        if len(near) and distance[near].min() == 0:
            return entries[near[np.argmin(distance[near])]]
        if len(near) < 2:
            return None
        near = near[np.argsort(distance[near])]
        for k, i in enumerate(near[:-1]):
            others = near[k + 1:]
            spans = distance[i] + distance[others]
            if spans[0] > self.tol + 1e-9:
                break
            weights = distance[i] / spans
            w = weights[:, None, None]
            residual = np.max(np.abs((1 - w) * delta[i] + w * delta[others]), axis=(1, 2))
            for idx in np.flatnonzero((spans <= self.tol + 1e-9) & (residual <= 1e-9)):
                j = others[idx]
                a, b = entries[i], entries[j]
                if links and b.token not in links[a.token]:
                    continue
                if not all(self.room.line_of_sight(x, y) for x, y in zip(poses[i], poses[j])):
                    continue
                if _near_source_between(a, b):
                    continue
                self._check_pose(pos)
                h = _blend(a, b, weights[idx], self.fs)
                return _Response(h, pos.copy(), self._mics.copy(), None, interpolated=True)
        return None

    def _prepare_block(self):
        # A rejected position must leave the prepared route and playback cursors intact.
        recordings = {}
        mics = None
        for name, s in self._src.items():
            if "measured" in s:
                try:
                    recordings[name] = self._recording(s)
                except ValueError as exc:
                    raise ValueError(f"source {name!r}, {exc}") from None
            elif len(self._src) > 1:
                target = s.get("target")
                if target is not None and target[0] is s["pos"] and target[1] is self._mics:
                    continue
                source = self.room._check(s["pos"], "source")
                if mics is None:
                    mics = self.room._array_frame(source, MicArray(self._mics))[0]
                elif self.room._coincident(mics, source).any():
                    raise ValueError("a microphone coincides with the source")
        return recordings

    def _recording(self, s):
        sample, token = s["measured"]
        active = s["active"]
        key = token, self._mic_precision, self._mics.tobytes()
        if active is not None and active.response.token == key:
            return active
        with self._cache_lock:
            response = self._recordings.get(key)
        if response is None:
            if self.room is not None:
                self._check_pose(s["pos"])
            if "variable_delay" in s:
                travel, offset, radius = s["variable_delay"]()
                centre = travel(self._mics) + offset
                margin = radius + _TAPS[-1]
                # Converting distances to samples can round an exact endpoint outwards.
                lo = margin - 8 * np.spacing(margin)
                hi = self.n_rir - 1 - margin + 8 * np.spacing(float(self.n_rir))
                if not np.all((centre >= lo) & (centre <= hi)):
                    raise ValueError("variable_delay needs 16 samples on each side of the arrival window. "
                                     "Reduce half_width or pad the recordings and adjust time_offset")
            plan = [] if "tracks" in s else None
            if plan is None:
                h, indices = sample(self._sample_positions)
            else:
                h, indices = sample(self._sample_positions, plan=plan)
            response = _Response(h, s["pos"], self._mics, None, interpolated=bool(np.any(indices < 0)),
                                 token=key, recording_indices=indices, weights=plan)
        return _Active(response, self._sample, self._sample)

    def _store_recordings(self, recordings):
        if not recordings or not self.cache_size:
            return
        with self._cache_lock:
            available = self.cache_size - len(self._cache)
            if not available:
                return
            for active in recordings.values():
                r = active.response
                self._recordings[r.token] = r
                self._recordings.move_to_end(r.token)
                if len(self._recordings) > available:
                    self._recordings.popitem(last=False)

    def _responses(self, s):
        """Keep completed responses available until all sources have rendered the block."""
        active = s["active"]
        distance = np.inf if active is None else self._distance(s, active.response.source, active.response.microphones)
        for slot in ("running", "pending"):
            pending = s[slot]
            if pending is None:
                continue
            fut, pos, mics, requested = pending
            if not fut.done():
                if slot == "running":
                    return active, distance, pending, s["pending"]
                if "window" in s and fut.running():
                    return active, distance, pending, None
                return active, distance, None, pending
            if not fut.cancelled():
                try:
                    result = fut.result()
                except BaseException:
                    s[slot] = None
                    raise
                error = self._distance(s, result.source, result.microphones)
                if error < distance:
                    active = _Active(result, requested, self._sample)
                    distance = error
        return active, distance, None, None

    def _update(self, s, requests, active, distance, running, pending):
        pool = self._pool
        grid = _current_grid(s, self._mics)
        loading = s.get("loading")
        if loading is not None and loading[1] and grid is not None and not _covers(grid, s["pos"], self._mics):
            grid = loading[1][0]
        if grid is not None:
            fixed = self._mics if grid.moving_source else s["pos"]
            if not np.array_equal(fixed, grid.fixed):
                grid = None
        pose_distance = distance
        if active is not None and active.response.grid is not None:
            if grid is None or active.response.grid is not grid.token:
                distance = np.inf
        elif distance == 0 and active.response.interpolated:
            # A refined route can supply an exact response while the devices are stationary.
            exact = self._cached(self._key(s["pos"], self._mics, s["pattern"]))
            if exact is not None:
                return _Active(exact, self._sample, self._sample), pending
        if self.interpolate and distance > 0:
            previous = s["grid"] if "window" in s else None
            if previous is not None and loading is not None and pending is not None:
                future, pos, mics, _ = pending
                if self._distance(s, pos, mics) > 0 and future.cancel():
                    pending = None
            response = self._at_pose(s, grid, previous)
            if response is not None:
                # A turn can bring playback back inside the prepared window.
                if previous is not None and pending is not None and pending[0].cancel():
                    pending = None
                return _Active(response, self._sample, self._sample), pending
            if (previous is not None and grid is not None and grid.progress is not None
                    and active is not None and _covers(grid, s["pos"], self._mics)):
                response = self._intermediate(grid, active.response, s["pos"])
                if response is not None:
                    return _Active(response, self._sample, self._sample), pending
                if pose_distance <= self.tol:
                    return active, pending
            if active is not None and active.response.grid is not None:
                distance = np.inf
        if pool is None:
            if distance <= self.tol:
                return active, None
            response = self._get(s["pos"].copy(), self._mics.copy(), s["pattern"])
            return _Active(response, self._sample, self._sample), None
        if pending is not None:
            fut, pos, mics, requested = pending
            offset = self._distance(s, pos, mics)
            if offset <= self.tol:
                return active, pending
            if not fut.cancel():
                if distance > self.tol:
                    cached = self._lookup(s["pos"], self._mics, s["pattern"])
                    if cached is not None:
                        return _Active(cached, self._sample, self._sample), pending
                return active, pending
        # Queue the latest pose before the worker resumes the grid after a slow response.
        if running is not None and (loading is None or "window" not in s
                                    or self._distance(s, running[1], running[2]) <= self.tol):
            return active, None
        if distance > self.tol:
            pos, mics = s["pos"].copy(), self._mics.copy()
            cached = self._lookup(pos, mics, s["pattern"])
            if cached is not None:
                return _Active(cached, self._sample, self._sample), None
            loading_grid = grid if "window" in s and grid is not None and grid.progress is not None else None
            requests.append((s, pos, mics, loading_grid))
        return active, None

    def _rir_options(self, pattern):
        options = dict(fs=self.fs, duration=self.duration, **self.rir_kw)
        if pattern.function is not None or "source_directivity" in options:
            options["source_directivity"] = pattern.function
        return options

    def _key(self, pos, mics, pattern):
        if self.interpolate:
            return pattern, pos.tobytes(), mics.tobytes()
        q = self.tol / 2
        return pattern, tuple(np.round(pos / q).astype(int)), tuple(np.round(mics / q).astype(int).ravel())

    def _lookup(self, pos, mics, pattern):
        response = self._cached(self._key(pos, mics, pattern))
        if response is None or self.interpolate:
            return response
        if self._can_reuse(pos, mics, response.source, response.microphones):
            return response

    def _cached(self, key):
        with self._cache_lock:
            response = self._cache.get(key)
            if response is not None:
                self._cache.move_to_end(key)
            return response

    def _arrival_delays(self, pos, mics, h, pattern):
        # A directional null can silence a channel even when its path exists.
        silent = ~np.any(h, axis=1)
        if silent.any() and pattern.function is None and self.rir_kw.get("receiver_directivity") is None:
            return None
        limit = self.room._rir_limit(self.duration, self.rir_kw.get("lmax"))
        delays = np.empty(len(mics))
        for i, mic in enumerate(mics):
            arrival = self.room.first_arrival(pos, mic, check_model=bool(silent[i]), lmax=limit)
            if arrival is None or (silent[i] and arrival["model_delay"] is None):
                return None
            delays[i] = arrival["delay"]
        return delays

    def _get(self, pos, mics, pattern, loading_grid=None):
        # A grid calculation may have finished while this request waited in the worker queue.
        if loading_grid is not None:
            response = self._grid_response(loading_grid, pos, mics)
            if response is not None:
                return response
        with self._lock:
            cached = self._lookup(pos, mics, pattern)
            if cached is not None:
                return cached
            options = self._rir_options(pattern)
            if self.track_paths:
                h, paths = self.room.rir(pos, MicArray(mics), return_paths=True, **options)
            else:
                h = self.room.rir(pos, MicArray(mics), **options)
                paths = None
            if not np.isfinite(h).all():
                raise FloatingPointError("response contains nonfinite samples")
            delays = self._arrival_delays(pos, mics, h, pattern) if self.interpolate else None
            response = _Response(np.asarray(h, float), pos, mics, paths, delays, token=object())
            self.computed += 1
            self._store(self._key(pos, mics, pattern), response)
            return response

    def _store(self, key, response):
        with self._cache_lock:
            self._cache[key] = response
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            while len(self._cache) + len(self._recordings) > self.cache_size:
                self._recordings.popitem(last=False)
