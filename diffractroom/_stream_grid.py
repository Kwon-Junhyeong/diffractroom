"""Interpolation of impulse responses at regular and scattered positions."""
import threading
from collections import namedtuple
from itertools import product

import numpy as np
from scipy.special import i0

from .geometry import C_SOUND
from .room import Room, _measurement, _mic_input, _positive

_Grid = namedtuple("_Grid", "x y z h token method kernel fixed moving_source progress seconds",
                   defaults=(None, 0.))
_MAX_ROUNDING = 1e-3  # Fraction of the local distance.
_POINT_NEIGHBOURS = 8  # Corners of a trilinear cell.


def _check_method(method, *, measured=False):
    choices = ("linear", "cubic", "quintic", "lanczos") if measured else ("linear", "cubic", "quintic")
    if not isinstance(method, str) or method not in choices:
        raise ValueError("method must be one of " + ", ".join(choices))


def _finite_rows(h):
    if h.size <= 1 << 22:
        return np.isfinite(h).all(axis=1)
    valid = np.empty(len(h), dtype=bool)
    batch = max(1, (1 << 22) // h.shape[1])
    for start in range(0, len(h), batch):
        valid[start:start + batch] = np.isfinite(h[start:start + batch]).all(axis=1)
    return valid


def _sample_axis(axis, precision):
    """Use grid indices when rounding the recorded positions perturbs a uniform step."""
    if len(axis) < 3:
        return axis
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    spread = np.max(np.abs(np.diff(axis) - step))
    if spread <= 1e-9 * step:
        return axis
    if precision is None:
        with np.errstate(over="ignore"):
            precision = np.float32 if np.array_equal(axis, axis.astype(np.float32)) else float
    error = 2 * np.finfo(precision).eps * np.max(np.abs(axis))
    if spread <= min(error, _MAX_ROUNDING * step):
        return np.arange(len(axis), dtype=float)
    return axis


def _sample_bounds(axis):
    """Allow two floating-point steps at a node without merging close measurements."""
    gaps = np.r_[np.inf, np.diff(axis), np.inf]
    radius = np.minimum(2 * np.spacing(np.abs(axis)), _MAX_ROUNDING * np.minimum(gaps[:-1], gaps[1:]))
    return axis - radius, axis + radius


def _snap_samples(axis, query, precision, error, recorded):
    """Match a recorded coordinate only within its rounding error and away from adjacent nodes."""
    right = axis.searchsorted(query).clip(max=len(axis) - 1)
    left = (right - 1).clip(min=0)
    i = np.where(np.abs(query - axis[left]) < np.abs(query - axis[right]), left, right)
    if recorded is not None:
        error = error + recorded[i]
    match = _same_coordinate(axis[i], query, precision, error)
    if len(axis) > 1:
        gaps = np.r_[np.inf, np.diff(axis), np.inf]
        match &= np.abs(query - axis[i]) <= _MAX_ROUNDING * np.minimum(gaps[i], gaps[i + 1])
    query[match] = axis[i[match]]


def _same_coordinate(a, b, precision, error):
    # A rounded array centre shifts the microphones before the offsets are added.
    if precision is None:
        return np.abs(a - b) <= 2 * np.spacing(np.abs(a)) + error
    equal = a.astype(precision) == b.astype(precision)
    if np.any(error):
        equal |= np.abs(a - b) <= np.spacing(np.maximum(np.abs(a), np.abs(b)).astype(precision)) * .5 + error
    return equal


def _segment_fraction(direction, target, error):
    """Closest point on the segment within the rounding bounds on all three axes."""
    moving = direction != 0
    if np.any(np.abs(target[~moving]) > error[~moving]):
        return None
    t = target[moving] / direction[moving]
    radius = error[moving] / np.abs(direction[moving])
    lo = (t - radius).max(initial=0.)
    hi = (t + radius).min(initial=1.)
    if lo <= hi:
        return np.clip((target @ direction) / (direction @ direction), lo, hi)
    return None


def _face_weights(vertices, target, error):
    """Find a point on a triangle within the coordinate rounding bounds."""
    edges = vertices[1:] - vertices[0]
    normal = np.cross(*edges)
    gap = normal @ (vertices[0] - target)
    limit = np.abs(normal) @ error
    if not limit or abs(gap) > limit:
        return None
    shift = normal * (gap / (normal @ normal))
    if np.any(np.abs(shift) > error):
        shift = (gap / limit) * np.sign(normal) * error
    uv = np.linalg.lstsq(edges.T, target - vertices[0] + shift, rcond=None)[0]
    weights = np.r_[1 - uv.sum(), uv]
    if weights.min() >= 0:
        return weights
    for a, b in ((0, 1), (1, 2), (2, 0)):
        t = _segment_fraction(vertices[b] - vertices[a], target - vertices[a], error)
        if t is not None:
            weights.fill(0.)
            weights[a], weights[b] = 1. - t, t
            return weights
    return None


def _boundary_weights(vertices, target, error, active, negative):
    """Keep a point on a shared edge if possible, then try the adjacent faces."""
    if len(active) == 2:
        a, b = vertices[active]
        t = _segment_fraction(b - a, target - a, error)
        if t is not None:
            weights = np.zeros(len(vertices))
            weights[active] = 1. - t, t
            return weights
    if len(vertices) == 3:
        return _face_weights(vertices, target, error)
    # A segment from outside to inside a tetrahedron crosses a face opposite a negative weight.
    faces = (active,) if len(active) == 3 else (np.delete(np.arange(4), i) for i in negative)
    for face in faces:
        w = _face_weights(vertices[face], target, error)
        if w is not None:
            weights = np.zeros(4)
            weights[face] = w
            return weights
    return None


class _Scattered:
    """Linear interpolation in the line, plane or volume spanned by the microphones."""

    def __init__(self, positions, precision):
        from scipy.spatial import Delaunay, QhullError, cKDTree

        order = np.lexsort(positions.T[::-1])
        p = positions[order]
        if np.any(np.all(p[1:] == p[:-1], axis=1)):
            raise ValueError("scattered positions must be distinct")
        self.tree = cKDTree(positions)
        self.origin = p[0]
        delta = p - self.origin
        self.scale = np.max(np.abs(delta)) or 1.
        scaled = delta / self.scale
        _, _, basis = np.linalg.svd(scaled, full_matrices=len(p) < 3)
        self.tol = 64 * np.finfo(float).eps
        error = self._resolution(np.max(np.abs(p), axis=0), self.scale, precision)
        axes = np.max(np.abs(scaled @ basis.T), axis=0) > self.tol + np.abs(basis) @ error
        self.basis = basis[axes].T
        self.normals = basis[~axes].T
        self.tilted = np.count_nonzero(delta.any(axis=0)) > self.basis.shape[1]
        self.residual = np.max(np.abs(scaled @ self.normals), axis=0)
        coords = scaled @ self.basis
        self.order = order
        if coords.shape[1] == 1:
            rank = np.argsort(coords[:, 0])
            self.order = order[rank]
            self.line = coords[rank, 0]
            if np.any(np.diff(self.line) <= 0):
                raise ValueError("scattered positions coincide along the measurement line")
        elif coords.shape[1] > 1:
            try:
                self.mesh = Delaunay(coords)
            except QhullError:
                raise ValueError("cannot triangulate the scattered positions") from None
            if self.mesh.coplanar.size:
                raise ValueError("some scattered positions are too close to distinguish")
            self.transform = self.mesh.transform

    def _resolution(self, magnitude, distance, precision):
        # Rounding occurs at the world coordinates, before translation to the grid origin.
        ulp = np.spacing(magnitude.astype(precision)).astype(float)
        return np.minimum(ulp, _MAX_ROUNDING * distance) / self.scale

    def neighbours(self, points, precision, offsets, recorded_error):
        distances, indices = self.tree.query(points, k=2)
        distance, second = distances.T
        closest = indices[:, 0]
        recorded = self.tree.data[closest]
        if recorded_error is not None:
            offsets = offsets + recorded_error[closest]
        snapped = distance == 0.
        match = _same_coordinate(recorded, points, precision, offsets)
        match &= np.abs(points - recorded) <= (_MAX_ROUNDING * second)[:, None]
        # Correct each axis before projecting onto a sloping face of the simplex.
        np.copyto(points, recorded, where=match)
        snapped |= match.all(axis=1)
        if snapped.all():
            return np.ascontiguousarray(closest)[:, None], np.ones((len(points), 1))

        delta = (points[~snapped] - self.origin) / self.scale
        q = delta @ self.basis
        magnitude = np.maximum(np.abs(points[~snapped]), np.abs(recorded[~snapped]))
        gap = second[~snapped, None]
        error = self._resolution(magnitude, gap, precision)
        if np.any(offsets):
            error = np.minimum(error + offsets[~snapped] / self.scale, _MAX_ROUNDING * gap / self.scale)
        tol = self.tol + self.residual + error @ np.abs(self.normals)
        if q.shape[1] == 0 or np.any(np.abs(delta @ self.normals) > tol):
            raise ValueError("positions must lie in the measured line or plane")
        if q.shape[1] == 1:
            x = q[:, 0]
            tol = self.tol + error @ np.abs(self.basis[:, 0])
            if np.any((x < self.line[0] - tol) | (x > self.line[-1] + tol)):
                raise ValueError("positions must lie within the measured interval")
            x = x.clip(self.line[0], self.line[-1])
            if self.tilted:
                direction = self.basis[:, 0]
                bounds = error + self.tol + np.abs(self.normals) @ self.residual
                length = self.line[-1] - self.line[0]
                for i in np.flatnonzero(np.any(np.abs(x[:, None] * direction - delta) > bounds, axis=1)):
                    t = _segment_fraction(length * direction, delta[i] - self.line[0] * direction, bounds[i])
                    if t is None:
                        raise ValueError("positions must lie within the measured interval")
                    x[i] = min(self.line[-1], self.line[0] + t * length)
            ids, weights = _grid_weights(self.line, x, False)
        else:
            ids, weights = self._simplex_weights(q, delta, error)
        if not snapped.any():
            return self.order[ids], weights
        rows = np.broadcast_to(closest[:, None], (len(points), ids.shape[1])).copy()
        mix = np.zeros(rows.shape)
        rows[~snapped] = self.order[ids]
        mix[~snapped] = weights
        mix[snapped, 0] = 1.
        return rows, mix

    def _barycentric(self, idx, q, target, error):
        transform = self.transform[idx]
        grad = transform[:, :-1]
        a = np.einsum("mij,mj->mi", grad, q - transform[:, -1])
        weights = np.column_stack((a, 1 - a.sum(axis=1)))
        # Each gradient scales inversely with the height above the opposite face.
        grad = np.concatenate((grad, -grad.sum(axis=1, keepdims=True)), axis=1)
        tol = self.tol + np.sum(np.abs(grad @ self.basis.T) * error[:, None, :], axis=2)
        resolved = tol.sum(axis=1) < 1.
        tol = np.minimum(tol, _MAX_ROUNDING)
        valid = (weights >= -tol).all(axis=1) & resolved
        small = weights <= tol
        # Projection and removing small weights of either sign can move a more precise coordinate.
        moved = np.any(small & (np.abs(weights) > self.tol), axis=1)
        if self.tilted:
            moved |= np.any(np.abs(q @ self.basis.T - target) > error, axis=-1)
        check = np.flatnonzero(valid & moved)
        if len(check):
            ids = self.order[self.mesh.simplices[idx[check]]]
            vertices = (self.tree.data[ids] - self.origin) / self.scale
            kept = np.where(small[check], 0., weights[check])
            centre = np.broadcast_to(target, (len(idx), 3))[check]
            delta = np.einsum("ij,ijk->ik", kept, vertices - centre[:, None, :])
            bounds = np.broadcast_to(error, (len(idx), 3))[check] + self.tol
            mismatch = np.any(np.abs(delta) > bounds * kept.sum(axis=1, keepdims=True), axis=1)
            for j in np.flatnonzero(mismatch):
                row = check[j]
                active = np.flatnonzero(kept[j])
                negative = np.flatnonzero(weights[row] < -self.tol)
                w = _boundary_weights(vertices[j], centre[j], bounds[j], active, negative)
                if w is not None:
                    weights[row] = w
                    small[row] = False
                elif len(negative) or len(weights[row]) == 3:
                    valid[row] = False
                else:
                    small[row] = weights[row] <= self.tol
        weights[small] = 0.
        return weights, valid

    def _simplex_weights(self, q, target, error):
        idx = self.mesh.find_simplex(q, tol=self.tol)
        error = error + self.tol
        weights, valid = self._barycentric(idx, q, target, error)
        missing = np.flatnonzero((idx < 0) | ~valid)
        if len(missing):
            # Rounded boundary points can form nearly flat cells next to a valid simplex.
            corners = self.mesh.points[self.mesh.simplices]
            margin = error[missing].max(axis=0) @ np.abs(self.basis)
            lo = corners.min(axis=1) - margin
            hi = corners.max(axis=1) + margin
            for i in missing:
                candidates = np.flatnonzero(np.all((q[i] >= lo) & (q[i] <= hi), axis=1))
                w, ok = self._barycentric(candidates, q[i], target[i], error[i:i + 1])
                if not ok.any():
                    raise ValueError("positions must lie within the convex hull of the measurements")
                best = np.argmax(np.where(ok, w.min(axis=1), -np.inf))
                idx[i], weights[i] = candidates[best], w[best]
        return self.mesh.simplices[idx], weights / weights.sum(axis=1, keepdims=True)


def _arrival_params(source, fs, sound_speed, room):
    source = _measurement(source, "source")
    if source.shape != (3,) or source.dtype.kind not in "fiu" or not np.isfinite(source).all():
        raise ValueError("source must contain finite (x, y, z) coordinates")
    if room is not None:
        if not isinstance(room, Room):
            raise TypeError("room must be a Room")
        room._check(source, "source")
    if sound_speed is None:
        sound_speed = C_SOUND if room is None else room.sound_speed
    return source.astype(float), _positive("fs", fs), _positive("sound_speed", sound_speed)


def _recording_alignment(source, fs, sound_speed, time_offset, half_width, room):
    source, fs, speed = _arrival_params(source, fs, sound_speed, room)
    if not isinstance(time_offset, (float, int, np.floating, np.integer)) or not np.isfinite(time_offset):
        raise ValueError("time_offset must be finite")
    radius = fs * _positive("half_width", half_width)
    travel = _travel_samples(source, fs / speed, room)
    return travel, fs * time_offset, radius


class ResponseGrid:
    """Interpolate measured or simulated impulse responses for a fixed source.

    Parameters
    ----------
    positions : array_like of shape (N, 3) or MicArray
        Microphone coordinates in metres, in any order.
    responses : array_like of shape (N, L)
        Real impulse responses in the same order, with a common sampling rate
        and time origin. The grid shares the samples with the input array.
        Keep the array unchanged while using the grid.
    layout : {"grid", "scattered"}, optional
        On a grid, supply each combination of x, y and z once. An axis may
        have one coordinate. For scattered measurements, supply distinct
        positions on a line, in a plane or in a volume. Interpolation is
        linear on segments, Delaunay triangles or tetrahedra.
    max_distance : float, optional
        Reject a query if any contributing microphone is farther than this
        distance in metres. By default there is no distance limit.
    use_numba : bool, optional
        Compile the weighted sum and arrival alignment for float32 or float64
        recordings. The first call can take longer while Numba compiles the loops.

    Notes
    -----
    Use sample for independent interpolation of each time sample or sample_aligned
    to compensate for differences in arrival times. Pass a room to account
    for paths around walls.
    """

    def __init__(self, positions, responses, *, layout="grid", max_distance=None, use_numba=False):
        points, dtype, error = _mic_input(positions)
        self._offset_error = None if error is None else np.asarray(error)
        h = _measurement(responses, "responses")
        if (points.ndim != 2 or not len(points) or points.shape[1] != 3
                or points.dtype.kind not in "fiu" or not np.isfinite(points).all()):
            raise ValueError("positions must contain finite (x, y, z) coordinates")
        if h.ndim != 2 or len(h) != len(points) or not h.shape[1] or h.dtype.kind not in "fiu":
            raise ValueError("responses must contain one real impulse response per position")
        if not isinstance(layout, str) or layout not in ("grid", "scattered"):
            raise ValueError("layout must be 'grid' or 'scattered'")
        self._limit = None if max_distance is None else _positive("max_distance", max_distance)
        if not _finite_rows(h).all():
            raise ValueError("responses must contain only finite samples")
        if not isinstance(use_numba, (bool, np.bool_)):
            raise ValueError("use_numba must be a boolean")
        self._mix = _mix_rows
        self._align_rows = _align_batch
        if use_numba:
            if h.dtype not in (np.float32, np.float64):
                raise ValueError("use_numba requires float32 or float64 responses")
            try:
                from ._numba_stream import mix_rows
            except ImportError as exc:
                raise ImportError("use_numba requires numba") from exc
            self._mix = mix_rows
            self._align_rows = _align_compiled
        self._h = h
        self._positions = points.astype(float)
        self._precision = dtype if dtype.kind == "f" and dtype.itemsize < 8 else None
        self._scattered = None
        if layout == "scattered":
            self._scattered = _Scattered(self._positions, self._precision)
            return
        axes, indices = zip(*(np.unique(v, return_inverse=True) for v in self._positions.T))
        nx, ny, nz = map(len, axes)
        if nx * ny * nz != len(points):
            raise ValueError("positions must form a complete grid with no duplicates")
        rows = np.full((nz, ny, nx), -1, dtype=np.intp)
        rows[indices[::-1]] = np.arange(len(points))
        if np.any(rows < 0):
            raise ValueError("positions must form a complete grid with no duplicates")
        self._rows = rows
        self._axes = axes
        self._axis_error = [None] * 3
        if self._offset_error is not None:
            for i, (axis, ids) in enumerate(zip(axes, indices)):
                self._axis_error[i] = np.zeros(len(axis))
                np.maximum.at(self._axis_error[i], ids, self._offset_error[:, i])
        self._bounds = [_sample_bounds(axis) for axis in axes]
        self._coords = [_sample_axis(axis, self._precision) for axis in axes]

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_grid" in state and "_h" not in state:
            # rows[z, y, x] indexes the recordings in their original order.
            x, y, z = self._axes
            rows = self._rows
            positions = np.full((rows.size, 3), np.nan, dtype=self._precision)
            positions[rows, 0] = x
            positions[rows, 1] = y[:, None]
            positions[rows, 2] = z[:, None, None]
            ResponseGrid.__init__(self, positions, self._grid.h)
            del self._grid

    def _prepare_playback(self, align):
        """Compile the playback loops even if the first position is a recording."""
        if self._mix is _mix_rows:
            return
        indices = np.empty(0, dtype=np.intp)
        values = np.empty(0)
        out = np.empty((0, self._h.shape[1]))
        self._mix(self._h, indices[:, None], values[:, None], out)
        if align:
            self._align_rows(out, self._h, indices, indices, values, values, values, 1.)

    def sample(self, positions, *, method="linear", room=None, return_indices=False):
        """Return an impulse response at each requested position.

        Parameters
        ----------
        positions : array_like of shape (3,) or (M, 3), or MicArray
            Microphone positions inside the grid, in metres.
        method : {"linear", "cubic", "quintic", "lanczos"}, optional
            On a regular grid, Lanczos interpolation uses up to eight positions
            per axis and reduces to linear interpolation at the ends.
            Scattered measurements support only linear interpolation.
        room : Room, optional
            Require a clear path between each requested position and every
            contributing microphone.
        return_indices : bool, optional
            Also report which responses came from single recordings.

        Returns
        -------
        ndarray of shape (L,) or (M, L)
            Interpolated samples, in the order requested.
        int or ndarray of shape (M,), optional
            With return_indices=True, the original row for each recording
            or -1 for each mixture of recordings.
        """
        if room is not None and not isinstance(room, Room):
            raise TypeError("room must be a Room")
        return self._sample(positions, method, room=room, return_indices=return_indices)

    def estimate_time_offset(self, source, fs, *, sound_speed=None, room=None, window=None, return_offsets=False):
        """Estimate a common recording offset from direct sound peaks.

        Use recordings in which the direct sound has the largest absolute peak
        in the search window. A stronger reflection can bias the estimate.

        Parameters
        ----------
        source : array_like of shape (3,)
            Source coordinates in the frame of the recordings, m.
        fs : float
            Sampling rate, Hz.
        sound_speed : float, optional
            Propagation speed in m/s, as in sample_aligned.
        room : Room, optional
            Exclude microphones without a direct path to the source.
        window : pair of floats, optional
            Search from the first time up to but excluding the second, in
            seconds from the start of each recording. Defaults to the full recording.
        return_offsets : bool, optional
            Also return each peak time minus its direct travel time.

        Returns
        -------
        float
            Median offset in seconds for time_offset in sample_aligned or
            Auralizer.add_measured_source. A positive value means a later peak.
        ndarray of shape (N,), optional
            Individual offsets in recording order. Silent windows and blocked
            paths have NaN offsets.

        Raises
        ------
        ValueError
            If the parameters are invalid or no direct path has a nonzero peak.
        """
        source, fs, speed = _arrival_params(source, fs, sound_speed, room)
        start, stop = 0, self._h.shape[1]
        if window is not None:
            times = _measurement(window, "window")
            if (times.shape != (2,) or times.dtype.kind not in "fiu" or not np.isfinite(times).all()
                    or not 0 <= times[0] < times[1]):
                raise ValueError("window must contain two increasing nonnegative times in seconds")

            def bound(t):
                # Compare the sample time and the stored boundary at the same precision.
                t = float(t)
                k = int(min(self._h.shape[1], t * fs))
                return k + int(k < self._h.shape[1] and k / fs < t)

            start, stop = map(bound, times)
            if stop <= start:
                raise ValueError("window contains no samples")
        points = self._positions
        valid = np.ones(len(points), bool)
        if room is not None:
            invalid = np.flatnonzero(~room._free_mask(room.to_grid(points)))
            if len(invalid):
                room._check(points[invalid[0]], "microphone")
            valid = room.line_of_sight(source, points)
        travel = np.linalg.norm(points - source, axis=1) / speed
        offsets = np.full(len(points), np.nan)
        for i in np.flatnonzero(valid):
            samples = self._h[i, start:stop].astype(float, copy=False)
            peak = np.argmax(np.abs(samples))
            if samples[peak] != 0.:
                offsets[i] = (start + peak) / fs - travel[i]
        used = offsets[np.isfinite(offsets)]
        if not len(used):
            raise ValueError("no direct path has a nonzero peak in the search window")
        median = float(np.median(used))
        return (median, offsets) if return_offsets else median

    def sample_aligned(self, positions, source, fs, *, method="linear", sound_speed=None,
                       time_offset=0., half_width=.002, room=None, return_indices=False):
        """Align the first arrivals before mixing neighbouring impulse responses.

        The recordings must share a time reference. Reflections inside the
        window also shift. Compare with sample at withheld positions.

        Parameters
        ----------
        positions : array_like of shape (3,) or (M, 3), or MicArray
            Microphone positions inside the grid, in metres.
        source : array_like of shape (3,)
            Fixed source position in the same coordinate frame, in metres.
        fs : float
            Sampling rate in Hz.
        method : {"linear", "cubic", "quintic", "lanczos"}, optional
            Spatial interpolation rule, as in sample.
        sound_speed : float, optional
            Propagation speed in metres per second. Defaults to the room's
            speed of sound if supplied, otherwise the package default.
        time_offset : float, optional
            Common delay in seconds added to the geometric arrival time.
        half_width : float, optional
            Window radius in seconds around each arrival. The aligned
            contribution fades out over the outer half of each window.
        room : Room, optional
            Use the shortest path around walls for each arrival. Without a
            room the sampler assumes clear paths. Keep separate grids across
            walls. Points unreachable from the source use ordinary interpolation
            and cannot be mixed with reachable points. Each query needs a
            clear path to every microphone used in the interpolation.
        return_indices : bool, optional
            Also report which responses came from single recordings.

        Returns
        -------
        ndarray of shape (L,) or (M, L)
            Interpolated responses. Samples outside the original and target
            windows match ordinary interpolation.
        int or ndarray of shape (M,), optional
            With return_indices=True, the original row for each recording
            or -1 for each mixture of recordings.
        """
        alignment = _recording_alignment(source, fs, sound_speed, time_offset, half_width, room)
        return self._sample(positions, method, alignment, room, return_indices)

    def _same_layout(self, other):
        return (self._precision == other._precision and self._limit == other._limit
                and (self._scattered is None) == (other._scattered is None)
                and np.array_equal(self._positions, other._positions)
                and np.array_equal(self._offset_error, other._offset_error))

    def _sample(self, positions, method, alignment=None, room=None, return_indices=False, *, group=None, plan=None):
        _check_method(method, measured=True)
        if self._scattered is not None and method != "linear":
            raise ValueError("scattered positions support only linear interpolation")
        p, dtype, offset_error = _mic_input(positions)
        points = np.atleast_2d(p)
        if (points.ndim != 2 or points.shape[1] != 3
                or p.dtype.kind not in "fiu" or not np.isfinite(p).all()):
            raise ValueError("positions must contain finite (x, y, z) coordinates")
        if return_indices:
            indices = np.full(len(points), -1, dtype=np.intp)
        if not len(points):
            out = np.empty((0, self._h.shape[-1]))
            return (out, indices) if return_indices else out
        precision = self._precision
        offsets = 0. if offset_error is None else np.asarray(offset_error)
        if dtype.kind == "f" and dtype.itemsize < (precision.itemsize if precision else 8):
            precision = dtype
        points = points.astype(float)
        requested = points.copy() if self._limit is not None or room is not None else points
        if self._scattered is not None:
            rows, weights = self._scattered.neighbours(points, precision, offsets, self._offset_error)
            batches = [(slice(None), rows, weights)]
        else:
            if precision is not None or self._offset_error is not None or offset_error is not None:
                errors = np.broadcast_to(offsets, points.shape).T
                for axis, query, error, recorded in zip(self._axes, points.T, errors, self._axis_error):
                    _snap_samples(axis, query, precision, error, recorded)
            else:
                for axis, (lo, hi), query in zip(self._axes, self._bounds, points.T):
                    i = np.minimum(hi.searchsorted(query), len(axis) - 1)
                    match = (lo[i] <= query) & (query <= hi[i])
                    query[match] = axis[i[match]]
            if not _within_axes(self._axes, points):
                raise ValueError("positions must lie within the response grid")
            batches = self._neighbours(points, method)
        if alignment is not None:
            travel, offset, radius = alignment
            if room is not None and not np.array_equal(points, requested):
                invalid = np.flatnonzero(~room._free_mask(room.to_grid(requested)))
                if len(invalid):
                    room._check(requested[invalid[0]], "microphone")
            times = travel(points)
            centres = times + offset
            if not (np.isfinite(centres[np.isfinite(times)]).all() and np.isfinite(radius) and radius > 0):
                raise ValueError("arrival times and window size must be finite")
        if plan is not None:
            out = None
        elif group is None:
            out = np.empty((len(points), self._h.shape[1]))
        else:
            # A group shares one query and one layout, with distinct recordings per channel.
            grids, out = group
            targets = tuple((grid, out[i:i + 1]) for i, grid in enumerate(grids))
        for sl, rows, weights in batches:
            if self._limit is not None or room is not None:
                i, j = np.nonzero(weights)
                a, b = requested[sl][i], self._positions[rows[i, j]]
                if self._limit is not None:
                    magnitude = np.maximum(np.abs(a), np.abs(b))
                    error = np.spacing(magnitude.astype(precision)).astype(float)
                    if offset_error is not None:
                        error += offsets[sl][i]
                    if self._offset_error is not None:
                        error += self._offset_error[rows[i, j]]
                    lower = np.maximum(np.abs(a - b) - np.minimum(error, _MAX_ROUNDING * self._limit), 0.)
                    outside = np.flatnonzero(np.linalg.norm(lower, axis=1) > self._limit)
                    if len(outside):
                        k = outside[0]
                        channel = (sl.start or 0) + i[k]
                        recording = rows[i[k], j[k]]
                        distance = np.linalg.norm(a[k] - b[k])
                        label = f"microphone {channel}" if len(points) > 1 else "position"
                        raise ValueError(f"{label} is {distance:.9g} m from recording {recording}, "
                                         f"exceeding max_distance={self._limit:.9g} m")
                if room is not None:
                    if alignment is None:
                        for coordinates in (requested[sl], b):
                            invalid = np.flatnonzero(~room._free_mask(room.to_grid(coordinates)))
                            if len(invalid):
                                room._check(coordinates[invalid[0]], "microphone")
                    visible = room.line_of_sight(a, b)
                    if not np.all(visible):
                        k = np.argmin(visible)
                        channel = (sl.start or 0) + i[k]
                        recording = rows[i[k], j[k]]
                        label = f"microphone {channel}" if len(points) > 1 else "the requested position"
                        raise ValueError(f"cannot interpolate through a wall between {label} and recording "
                                         f"{recording}. Use separate grids")
            if return_indices:
                if rows.shape[1] == 1:
                    indices[sl] = rows[:, 0]
                else:
                    single = np.flatnonzero(np.count_nonzero(weights, axis=1) == 1)
                    if len(single):
                        indices[sl][single] = rows[single, weights[single].argmax(axis=1)]
            if plan is not None:
                plan.append((sl, rows, weights))
                continue
            if group is None:
                targets = ((self, out[sl]),)
            for grid, dest in targets:
                grid._mix(grid._h, rows, weights, dest)
            if alignment is not None and rows.shape[1] > 1:
                self._align(targets, rows, weights, travel, times[sl], centres[sl], radius)
        if plan is not None:
            return None, indices
        if not _finite_rows(out).all():
            raise FloatingPointError("interpolation produced nonfinite samples")
        if return_indices:
            return (out[0], int(indices[0])) if p.ndim == 1 else (out, indices)
        return out[0] if p.ndim == 1 else out

    def _neighbours(self, points, method):
        for axis, coords, query in zip(self._axes, self._coords, points.T):
            if axis is not coords:
                query[:] = np.interp(query, axis, coords)

        def weights(axis, query):
            if method == "lanczos":
                return _lanczos_weights(axis, query)
            return _grid_weights(axis, query, method != "linear", quintic=method == "quintic")

        (i, u), (j, v), (k, w) = [weights(axis, query) for axis, query in zip(self._coords, points.T)]
        count = i.shape[1] * j.shape[1] * k.shape[1]
        batch = max(1, 4096 // count)
        for start in range(0, len(points), batch):
            sl = slice(start, start + batch)
            mix = w[sl, :, None, None] * v[sl, None, :, None] * u[sl, None, None, :]
            rows = self._rows[k[sl, :, None, None], j[sl, None, :, None], i[sl, None, None, :]]
            yield sl, rows.reshape(-1, count), mix.reshape(-1, count)

    def _align(self, targets, rows, weights, travel, target, centres, radius):
        active = np.count_nonzero(weights, axis=1) > 1
        query, slot = np.nonzero(active[:, None] & (weights != 0))
        if not len(query):
            return
        ids = rows[query, slot]
        times = travel(self._positions[ids])
        valid = np.isfinite(times)
        if np.any(valid != np.isfinite(target[query])):
            raise ValueError("cannot mix reachable and unreachable microphones. Use separate grids")
        if not valid.all():
            query, slot, ids, times = query[valid], slot[valid], ids[valid], times[valid]
        if not len(query):
            return
        shifts = times - target[query]
        gains = weights[query, slot]
        # A single remaining neighbour must have the same stride signature as a full batch.
        query = np.ascontiguousarray(query)
        width = min(self._h.shape[1], 2 * radius + 1)
        batch = max(1, int((1 << 16) / (width + len(_TAPS))))
        for start in range(0, len(query), batch):
            sl = slice(start, start + batch)
            for grid, dest in targets:
                grid._align_rows(dest, grid._h, query[sl], ids[sl], gains[sl], shifts[sl], centres, radius)


def _mix_rows(h, rows, weights, out):
    """Limit temporary storage for long recordings and dense grids."""
    if rows.shape[1] > _POINT_NEIGHBOURS and weights.size * h.shape[1] >= 4096:
        active = np.count_nonzero(weights, axis=1)
        if np.any(2 * active < rows.shape[1]):
            # Different axes can be exact for different microphones in the same batch.
            for i, count in enumerate(active):
                nz = np.flatnonzero(weights[i])
                if count == 1:
                    out[i] = h[rows[i, nz[0]]]
                else:
                    _weighted_sum(h, rows[i, nz][None], weights[i, nz][None], out[i:i + 1])
            return
    _weighted_sum(h, rows, weights, out)


def _weighted_sum(h, rows, weights, out):
    single = len(out) == 1 and 1 < rows.shape[1] <= _POINT_NEIGHBOURS and h.shape[1] > 1 and out.nbytes <= 1 << 20
    # Keep the reduction order for batches with more than two neighbours.
    if single or (rows.shape[1] == 2 and h.shape[1] >= 4096):
        temp = np.empty(min(h.shape[1], 32768))
        for y, indices, gains in zip(out, rows, weights):
            for start in range(0, len(y), len(temp)):
                cols = slice(start, start + len(temp))
                block = y[cols]
                np.multiply(h[indices[0], cols], gains[0], out=block, dtype=float)
                scratch = temp[:len(block)]
                for i, gain in zip(indices[1:], gains[1:]):
                    np.multiply(h[i, cols], gain, out=scratch, dtype=float)
                    block += scratch
        return
    width = (1 << 20) // (rows.shape[1] * h.itemsize)
    batch = max(1, width // h.shape[1])
    for start in range(0, len(out), batch):
        sl = slice(start, start + batch)
        for offset in range(0, h.shape[1], width):
            cols = slice(offset, offset + width)
            if rows.shape[1] == 1:
                out[sl, cols] = h[rows[sl, 0], cols]
            else:
                np.einsum("mi,mit->mt", weights[sl], h[rows[sl], cols], out=out[sl, cols])


def _arrival_window(t, radius):
    phase = 2 * (np.abs(t) / radius) - 1.
    return .5 + .5 * np.cos(np.pi * np.minimum(1., np.maximum(0., phase)))


def _windows(centres, radius, n):
    first = np.ceil(np.clip(centres - radius, 0, n)).astype(np.intp)
    stop = np.floor(np.clip(centres + radius, -1, n - 1)).astype(np.intp) + 1
    cols = first[:, None] + np.arange(np.max(stop - first))
    rows, offsets = np.nonzero(cols < stop[:, None])
    cols = cols[rows, offsets]
    return first, rows, offsets, cols, _arrival_window(cols - centres[rows], radius)


def _align_point(out, h, ids, weights, shifts, centre, radius):
    """Use contiguous slices for the recorded and target windows of one microphone."""
    def window(c):
        first = int(np.ceil(max(0, min(len(out), c - radius))))
        stop = int(np.floor(max(-1, min(len(out) - 1, c + radius)))) + 1
        return slice(first, stop), _arrival_window(np.arange(first, stop) - c, radius)

    for i, gain, time in zip(ids, weights, centre + shifts):
        cols, fade = window(time)
        out[cols] -= gain * fade * h[i, cols]
    cols, fade = window(centre)
    if len(fade):
        moved = _shift_rows(h, ids, weights, shifts, cols.start, len(fade))
        out[cols] += fade * np.add.reduceat(moved, [0], axis=0)[0]


def _align_batch(out, h, query, ids, weights, shifts, centres, radius):
    if len(out) == 1 and len(ids) <= _POINT_NEIGHBOURS:
        return _align_point(out[0], h, ids, weights, shifts, centres[0], radius)
    # Remove each contribution at its recorded time before adding it at the target time.
    n = h.shape[1]
    _, rows, _, cols, fade = _windows(centres[query] + shifts, radius, n)
    np.subtract.at(out, (query[rows], cols), weights[rows] * fade * h[ids[rows], cols])
    unique, first, index = np.unique(query, return_index=True, return_inverse=True)
    starts, rows, offsets, cols, fade = _windows(centres[unique], radius, n)
    if not len(rows):
        return
    moved = _shift_rows(h, ids, weights, shifts, starts[index], offsets.max() + 1)
    mixed = np.add.reduceat(moved, first, axis=0)
    out[unique[rows], cols] += fade * mixed[rows, offsets]


def _travel_samples(source, scale, room):
    """Travel times for one source and one batch. Disconnected points have infinite delay."""
    paths = {}
    if room is not None:
        start = room.to_grid(source)[:2]

    def travel(points):
        times = np.linalg.norm(points - source, axis=1) * scale
        if not np.isfinite(times).all():
            raise ValueError("arrival times must be finite")
        if room is None:
            return times
        z = points[:, 2]
        bad = np.flatnonzero((z <= 0) | (z >= room.height))
        if len(bad):
            room._check(points[bad[0]], "microphone")
        keys = list(zip(points[:, 0], points[:, 1]))
        new = {key: i for i, key in enumerate(keys) if key not in paths}
        if new:
            subset = points[list(new.values())]
            local = room.to_grid(subset)
            free = room._free_mask(local)
            if not free.all():
                room._check(subset[np.flatnonzero(~free)[0]], "microphone")
            clear = room.line_of_sight(source, subset)
            for key, p, direct in zip(new, local, clear):
                paths[key] = None if direct else room.geometry.shortest_path(
                    start, p[:2], use_numba=room.model.pf.use_numba)[0]
        for i, key in enumerate(keys):
            length = paths[key]
            if length is not None:
                times[i] = np.hypot(length, z[i] - source[2]) * scale
        return times

    return travel


_TAPS = np.arange(-16, 17)


def _delay_block(h, ids, starts, width):
    """Read one zero-extended segment per row, including both ends of the delay filter."""
    samples = starts[:, None] + np.arange(_TAPS[0], width + _TAPS[-1])
    outside = (samples < 0) | (samples >= h.shape[1])
    samples.clip(0, h.shape[1] - 1, out=samples)
    block = h[ids[:, None], samples]
    block[outside] = 0.
    return block


def _delay_kernel(weights, shifts, n, compiled=False):
    if not np.isfinite(shifts).all():
        raise ValueError("arrival times must be finite")
    limit = n + len(_TAPS)
    shifts = np.minimum(limit, np.maximum(-limit, shifts))
    if compiled:
        from ._numba_stream import delay_kernel
        return delay_kernel(weights, shifts, _TAPS[-1])
    whole = np.rint(shifts).astype(np.intp)
    distance = _TAPS - (shifts - whole)[:, None]
    inside = 1 - (distance / _TAPS[-1]) ** 2
    window = i0(8.6 * np.sqrt(np.maximum(0., inside)))
    kernel = np.where(inside > 0, np.sinc(distance) * window, 0.)
    kernel *= (weights / kernel.sum(axis=1))[:, None]
    return whole, kernel


def _align_compiled(out, h, query, ids, weights, shifts, centres, radius):
    from ._numba_stream import align_rows
    whole, kernel = _delay_kernel(weights, shifts, h.shape[1], compiled=True)
    align_rows(out, h, query, ids, weights, shifts, centres, radius, whole, kernel)


def _shift_rows(h, ids, weights, shifts, starts, width):
    """Apply fractional delays with a windowed sinc and zero extension at both ends."""
    whole, kernel = _delay_kernel(weights, shifts, h.shape[1])
    block = _delay_block(h, ids, whole + starts, width).astype(float, copy=False)
    frames = np.lib.stride_tricks.sliding_window_view(block, len(_TAPS), axis=1)
    return np.einsum("ij,ikj->ik", kernel, frames)


class _GridWindow:
    """Select overlapping subgrids along a moving source or array."""

    def __init__(self, axes, window, points):
        shape = np.asarray(window, dtype=object)
        if shape.shape != (3,) or any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
                                     or n < min(2, len(a)) for n, a in zip(shape, axes)):
            raise ValueError("window needs three integer sizes, at least two per moving axis")
        self.axes = axes
        self.shape = tuple(min(len(a), int(n)) for n, a in zip(shape, axes))
        self.target = None
        self.spare = None
        self.previous = points
        self.interval = None
        self.still = False

    def around(self, points, preferred=None):
        """Centre the window subject to including both ends of the array."""
        axes = []
        for j, (axis, size, values) in enumerate(zip(self.axes, self.shape, points.T)):
            lo = axis.searchsorted(values.min(), side="right") - 1
            hi = axis.searchsorted(values.max())
            first = max(0, hi - size + 1)
            last = min(len(axis) - size, lo)
            if first > last:
                return None
            start = (lo + hi - size + 1) // 2 if preferred is None else preferred[j]
            i = min(last, max(first, start))
            axes.append(axis[i:i + size])
        return tuple(axes)

    def advance(self, grid, points, interval):
        """Predict the first block beyond the current bounds in playback time."""
        previous, dt = self.previous, self.interval or interval
        self.previous, self.interval = points, interval
        if points is None:
            self.target = None
            return None
        delta = points - previous if previous is not None else np.zeros_like(points)
        stopped = not delta.any()
        paused, self.still = stopped and self.still, stopped
        current = (grid.x, grid.y, grid.z)
        inside = _in_grid(grid, points)
        if self.target is not None:
            if not inside and not _within_axes(self.target, points):
                self.target = self.around(points)
                return points
            reverse = any((a[0] - b[0]) * d.mean() < 0 for a, b, d in zip(self.target, current, delta.T))
            if inside and (paused or reverse):
                self.target = None
            else:
                return None
        if not inside:
            self.target = self.around(points)
            return points
        if stopped:
            return None

        crossing = np.inf
        starts = [a.searchsorted(b[0]) for a, b in zip(self.axes, current)]
        for j, (axis, sub, size) in enumerate(zip(self.axes, current, self.shape)):
            if len(axis) == size:
                continue
            v = delta[:, j]
            p = points[:, j]
            start = starts[j]
            shift = max(1, (size - 1) // 2)
            # Budget the new positions or receiver rows plus one playback block.
            if grid.moving_source:
                calls = shift * (np.prod(self.shape) // size)
            else:
                _, ny, nz = self.shape
                calls = (ny * nz, shift * nz, ny * shift)[j]
            lead = 1 + grid.seconds * calls / dt
            for sign, edge in ((1, sub[-1]), (-1, sub[0])):
                moving = sign * v > 0
                if not moving.any():
                    continue
                steps = np.min((edge - p[moving]) / v[moving])
                dest = min(len(axis) - size, max(0, start + sign * shift))
                if steps <= lead and dest != start:
                    starts[j] = dest
                    crossing = min(steps, crossing)
                    break
        if not np.isfinite(crossing):
            return None
        focus = points + (np.floor(crossing + 1e-9) + 1) * delta
        if self.spare is not None and _in_grid(self.spare, focus):
            return None
        self.target = self.around(focus, starts)
        return focus


class _GridProgress:
    """Publish completed samples. The worker never rewrites a marked response."""

    def __init__(self, shape):
        self._done = np.zeros(shape, bool)
        self._lock = threading.Lock()

    def mark(self, k, j, i):
        with self._lock:
            self._done[k, j, i] = True

    def covers(self, k, j, i):
        with self._lock:
            return self._done[k[:, :, None, None], j[:, None, :, None], i[:, None, None, :]].all()

    def needed(self, grid, points):
        """Unfinished samples for the predicted pose, grouped by height on the worker."""
        if not _in_grid(grid, points):
            return {}
        # The two outer quintic samples can wait until the cubic is ready.
        cubic = grid.method != "linear"
        axes = zip((grid.z, grid.y, grid.x), points.T[::-1])
        indices = [_grid_weights(axis, coord, cubic)[0] for axis, coord in axes]
        needed = {}
        for channel in zip(*indices):
            for k, j, i in product(*channel):
                if not self._done[k, j, i]:
                    needed.setdefault(k, set()).add((j, i))
        return needed

    def unfinished(self, k, j):
        """Select remaining work after the worker has filled the predicted pose."""
        return ~self._done[k, j]


def _within_axes(axes, points):
    x, y, z = axes
    return not (np.any(points < (x[0], y[0], z[0])) or np.any(points > (x[-1], y[-1], z[-1])))


def _in_grid(grid, points):
    return _within_axes((grid.x, grid.y, grid.z), points)


def _covers(grid, pos, mics):
    fixed, points = (mics, pos) if grid.moving_source else (pos, mics)
    return np.array_equal(fixed, grid.fixed) and _in_grid(grid, points)


def _grid_axis(values, edges, limit, allow_single=False):
    axis = np.asarray(values, float)
    if allow_single and axis.ndim <= 1 and axis.size == 1 and np.isfinite(axis).all():
        return axis.reshape(1).copy()
    if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0):
        raise ValueError("grid axes must be strictly increasing with at least two finite coordinates")
    if np.any(np.diff(axis) > limit + 1e-12):
        raise ValueError("grid spacing must not exceed tol or the room cell size")
    # Sample each side of a wall extension separately.
    cuts = edges[(edges >= axis[0]) & (edges <= axis[-1])]
    merged = np.union1d(axis, cuts)
    points = []
    for i in np.searchsorted(merged, cuts):
        for j in (i - 1, i + 1):
            if 0 <= j < len(merged):
                step = merged[j] - merged[i]
                if abs(step) > 1e-5:
                    points.extend((merged[i] + np.copysign(1e-5, step), merged[i] + step / 8, merged[i] + step / 2))
    return np.union1d(merged, points)


def _shared_indices(old, new):
    """Index of each new coordinate in the previous grid, or -1 for a new point."""
    if len(old) == len(new) and np.array_equal(old, new):
        return np.arange(len(new))
    i = np.minimum(np.searchsorted(old, new), len(old) - 1)
    return np.where(old[i] == new, i, -1)


def _near_first(old, new):
    """Visit coordinates in order of distance from the old interval."""
    if new[0] >= old[0]:
        return np.arange(len(new))
    if new[-1] <= old[-1]:
        return np.arange(len(new) - 1, -1, -1)
    distance = np.maximum(np.maximum(old[0] - new, new - old[-1]), 0.)
    return np.argsort(distance, kind="stable")


def _shared_runs(indices):
    """Matching contiguous slices on the new and old axes, including nonuniform axes."""
    if len(indices) == 1:
        if indices[0] >= 0:
            yield slice(None), slice(indices[0], indices[0] + 1)
        return
    dest = np.flatnonzero(indices >= 0)
    if not len(dest):
        return
    if dest[-1] - dest[0] == indices[dest[-1]] - indices[dest[0]] == len(dest) - 1:
        yield slice(dest[0], dest[-1] + 1), slice(indices[dest[0]], indices[dest[-1]] + 1)
        return
    cuts = np.flatnonzero((np.diff(dest) != 1) | (np.diff(indices[dest]) != 1)) + 1
    for run in np.split(dest, cuts):
        yield slice(run[0], run[-1] + 1), slice(indices[run[0]], indices[run[-1]] + 1)


def _copy_overlap(old, h, iz, iy, ix, progress):
    """Copy matching blocks before computing the first new response, without a grid-sized temporary."""
    populated = False
    for block in product(_shared_runs(iz), _shared_runs(iy), _shared_runs(ix)):
        dest, source = zip(*block)
        h[dest] = old.h[source]
        populated = populated or np.isfinite(h[dest][..., 0]).any()
        if progress is not None:
            progress.mark(*dest)
    return populated


def _lanczos_weights(axis, query):
    """Normalized Lanczos interpolation with up to four points on either side."""
    if len(axis) < 4:
        return _grid_weights(axis, query, False)
    hi = axis.searchsorted(query)
    exact = axis[hi] == query
    if exact.all():
        return hi[:, None], np.ones((len(hi), 1))
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    if np.any(np.abs(np.diff(axis) - step) > 1e-9 * step):
        raise ValueError("lanczos requires equally spaced measurements along each interpolated axis")
    lo = np.maximum(hi - 1, 0)
    radius = np.minimum(4, np.minimum(lo + 1, len(axis) - lo - 1))
    width = radius.max()
    offset = np.arange(1 - width, width + 1)
    ids = np.clip(lo[:, None] + offset, 0, len(axis) - 1)
    t = (query - axis[lo]) / (axis[lo + 1] - axis[lo])
    d = t[:, None] - offset
    u = d / radius[:, None]
    w = np.where(np.abs(u) < 1., np.sinc(d) * np.sinc(u), 0.)
    # Use the two bracketing measurements at the ends. Preserve measured samples exactly.
    edge = radius == 1
    w[edge, width - 1] = 1. - t[edge]
    w[edge, width] = t[edge]
    w[exact] = 0.
    w[exact, width - 1] = 1.
    ids[exact, width - 1] = hi[exact]
    return ids, w / w.sum(axis=1, keepdims=True)


def _grid_weights(axis, coords, cubic, previous=None, *, quintic=False):
    hi = np.searchsorted(axis, coords)
    if len(axis) == 1 or np.array_equal(axis[hi], coords):
        return hi[:, None], np.ones((len(coords), 1))
    lo = np.where(axis[hi] == coords, hi, hi - 1)
    step = axis[hi] - axis[lo]
    t = (coords - axis[lo]) / np.where(step == 0, 1., step)
    if cubic and len(axis) == 3:
        left, right = np.diff(axis)
        if abs(left - right) <= 1e-9 * min(left, right):
            u = t + (lo - 1)
            indices = np.where((hi == lo)[:, None], lo[:, None], np.arange(3))
            return indices, np.column_stack((u * (u - 1) / 2, 1 - u * u, u * (u + 1) / 2))
    if not cubic or len(axis) < 4:
        return np.column_stack((lo, hi)), np.column_stack((1 - t, t))

    # The outer interval of a growing window can use three points on the old side.
    mid = lo if previous is None else lo + (coords < previous[0]) - (coords > previous[-1])
    mid = np.clip(mid, 1, len(axis) - 3)
    regular = step > 0
    for j in (-1, 0, 1):
        regular &= np.abs(axis[mid + j + 1] - axis[mid + j] - step) <= step * 1e-9
    t += np.where(regular, lo - mid, 0)
    a = np.where(regular, -t * (1 - t) * (2 - t) / 6, 0.)
    b = np.where(regular, -t * (1 - t) * (1 + t) / 6, 0.)
    indices = np.column_stack((np.where(regular, mid - 1, lo), np.where(regular, mid, lo),
                               np.where(regular, mid + 1, hi), np.where(regular, mid + 2, hi)))
    weights = np.column_stack((a, 1 - t - 2 * a + b, t + a - 2 * b, b))
    if quintic and len(axis) >= 6:
        rows = np.flatnonzero(regular & (lo == mid) & (lo >= 2) & (hi + 2 < len(axis)))
        for j in (-2, 2):
            gap = axis[lo[rows] + j + 1] - axis[lo[rows] + j]
            rows = rows[np.abs(gap - step[rows]) <= step[rows] * 1e-9]
        if len(rows):
            # Repeat valid indices at the ends for rows that still use four samples.
            indices = np.column_stack((indices[:, 0], indices, indices[:, -1]))
            weights = np.column_stack((np.zeros(len(t)), weights, np.zeros(len(t))))
            indices[rows] = lo[rows, None] + np.arange(-2, 4)
            weights[rows] = _quintic_weights(t[rows])
    return indices, weights


def _quintic_weights(t):
    """Lagrange weights at t in [0, 1] for nodes -2 to 3."""

    def left(x):
        a = (1 - x) * (2 - x) * (3 - x)
        return a * x * (1 + x) / 120, -a * x * (2 + x) / 24, a * (1 + x) * (2 + x) / 12

    return np.column_stack((*left(t), *left(1 - t)[::-1]))


def _grid_sample(grid, points, previous=(None, None, None)):
    x, y, z, h = grid.x, grid.y, grid.z, grid.h
    if not _in_grid(grid, points):
        return None

    def sample(p, method):
        cubic, quintic = method != "linear", method == "quintic"
        i, u = _grid_weights(x, p[:, 0], cubic, previous[0], quintic=quintic)
        j, v = _grid_weights(y, p[:, 1], cubic, previous[1], quintic=quintic)
        k, w = _grid_weights(z, p[:, 2], cubic, previous[2], quintic=quintic)
        if grid.progress is not None and not grid.progress.covers(k, j, i):
            return None
        out = np.empty((len(p), h.shape[-1]))
        if grid.kernel is not None:
            grid.kernel(h, i, j, k, u, v, w, out)
            return out

        # Limit the temporary array of neighbouring responses for large microphone arrays.
        stride = i.shape[1] * j.shape[1] * k.shape[1] * h.itemsize
        width = (1 << 20) // stride
        batch = max(1, width // h.shape[-1])
        for start in range(0, len(p), batch):
            sl = slice(start, start + batch)
            weights = w[sl, :, None, None] * v[sl, None, :, None] * u[sl, None, None, :]
            index = (k[sl, :, None, None], j[sl, None, :, None], i[sl, None, None, :])
            for offset in range(0, h.shape[-1], width):
                cols = slice(offset, offset + width)
                block = h[index + (cols,)]
                np.einsum("mkji,mkjit->mt", weights, block, out=out[sl, cols])
        return out

    result = sample(points, grid.method)
    if result is None:
        return None
    missing = ~_finite_rows(result)
    if grid.method == "quintic" and missing.any():
        result[missing] = sample(points[missing], "cubic")
        missing = ~_finite_rows(result)
    if grid.method != "linear" and missing.any():
        result[missing] = sample(points[missing], "linear")
        missing = ~_finite_rows(result)
    return None if missing.any() else result
