"""Walls and convex corners of an occupancy grid.

Cell (i, j) spans [j, j + 1) along x and [i, i + 1) along y in cell units. The origin is grid vertex (0, 0).
Grid values are 1 for solid and 0 for free. Solid cells that meet at a single vertex block passage through it.
"""
import heapq
import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from . import _numba_paths
from ._numba_paths import AT_CORNER, GRAZE, ON_LINE, grazing_limit

C_SOUND = 343.0        # speed of sound (m/s)
ON_WALL = 1e-6         # Wall contact tolerance (m)


def _sound_speed(value):
    error = "sound_speed must be a finite positive number in m/s"
    if isinstance(value, (str, bytes, bool, np.bool_)) or np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(error)
    try:
        speed = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(error) from None
    if not 0 < speed < math.inf:
        raise ValueError(error)
    return speed


def _wall_distance(occ, cell, x, y, reach):
    height, width = occ.shape
    i0, j0 = math.floor(y / cell), math.floor(x / cell)
    k = max(1, math.ceil(reach / cell))
    best = math.inf
    for i in range(i0 - k, i0 + k + 1):
        for j in range(j0 - k, j0 + k + 1):
            if 0 <= i < height and 0 <= j < width and not occ[i, j]:
                continue
            dx = max(0.0, j * cell - x, x - (j + 1) * cell)
            dy = max(0.0, i * cell - y, y - (i + 1) * cell)
            best = min(best, math.hypot(dx, dy))
    return best


@dataclass
class Wall:
    """A straight wall segment on a grid line, with the unit normal pointing into the free space."""
    p0: np.ndarray
    p1: np.ndarray
    n: np.ndarray


@dataclass
class Corner:
    """A convex corner: a vertical wedge of exterior angle 1.5 pi at a grid vertex with exactly one solid cell among
    its four. The solid quadrant spans the angles a .. a + pi/2 around pos."""
    pos: np.ndarray
    a: float
    faces: set = field(default_factory=set)   # Incident wall indices

    def phi(self, x, y):
        """Angle of (x, y) from the face at a + pi/2, counter-clockwise through the free space, 0 .. 1.5 pi."""
        dx, dy = x - self.pos[0], y - self.pos[1]
        # A round trip through world coordinates can put a grazing ray just below zero.
        if abs(dx) <= ON_LINE and abs(dy) > ON_LINE:
            dx = 0.
        elif abs(dy) <= ON_LINE and abs(dx) > ON_LINE:
            dy = 0.
        angle = (math.atan2(dy, dx) - (self.a + 0.5 * math.pi)) % (2 * math.pi)
        # A grazing path may enter the solid quadrant within the clearance tolerance.
        if angle > 1.5 * math.pi:
            return 0. if angle > 1.75 * math.pi else 1.5 * math.pi
        return angle


class Geometry:
    """Walls, convex corners and line-of-sight tests of an occupancy grid, in the grid frame (module docstring).

    Parameters
    ----------
    occ : array_like, shape (Ny, Nx)
        Occupancy grid, rows along y; nonzero cells are solid.
    cell : float, optional
        Cell size, m.

    Attributes
    ----------
    occ : ndarray of uint8, shape (Ny, Nx)
        The grid, 1 = solid.
    walls : list of Wall
        Wall segments on the grid lines.
    corners : list of Corner
        Convex corners: vertical wedges of exterior angle 3 pi / 2.
    face_len : ndarray, shape (C, 2)
        Lengths of face 0 (the face at a + pi / 2) and face n (the face at a) of every corner, m.
    pinch : ndarray of bool, shape (Ny + 1, Nx + 1)
        Grid vertices (row i at y = i cell, column j at x = j cell) at which two solid cells touch only diagonally;
        cells outside the grid count as solid.

    Raises
    ------
    ValueError
        If the grid is not 2D or the cell size is not positive and finite.
    """

    def __init__(self, occ, cell=0.2):
        occ = np.asarray(occ)
        if occ.ndim != 2:
            raise ValueError("the occupancy grid must be a 2D array")
        self.occ = (occ != 0).astype(np.uint8)
        self.cell = float(cell)
        if not math.isfinite(self.cell) or self.cell <= 0:
            raise ValueError("cell size must be positive and finite")
        s = np.pad(self.occ != 0, 1, constant_values=True)
        lo_l, hi_r, lo_r, hi_l = s[:-1, :-1], s[1:, 1:], s[:-1, 1:], s[1:, :-1]
        self.pinch = (lo_l & hi_r & ~lo_r & ~hi_l) | (lo_r & hi_l & ~lo_l & ~hi_r)
        self._pinched = bool(self.pinch.any())
        self.walls, ends = self._walls()
        self.corners = self._corners(ends)
        self._cpos = np.array([cn.pos for cn in self.corners]).reshape(-1, 2)
        self._vis = {}                    # Visibility by corner index

    @staticmethod
    def _runs(occ):
        """Wall runs (line, start, stop, normal sign) in line order between successive rows."""
        tag = np.subtract(occ[:-1], occ[1:], dtype=np.int8, order="C")  # -1: free below
        if not tag.size:
            return ()
        change = tag[:, 1:] != tag[:, :-1]
        mask = tag != 0
        mask[:, 1:] &= change
        start = np.flatnonzero(mask)
        mask = tag != 0
        mask[:, :-1] &= change
        stop = np.flatnonzero(mask)
        line, a = np.divmod(start, tag.shape[1])
        b = stop % tag.shape[1] + 1
        return zip((line + 1).tolist(), a.tolist(), b.tolist(), tag.ravel()[start].tolist(), strict=True)

    def _walls(self):
        """Walls and their incident grid vertices, horizontal lines first, then vertical."""
        walls, ends, c = [], {}, self.cell

        def add(x0, y0, x1, y1, nx, ny):
            k = len(walls)
            ends.setdefault((x0, y0), []).append((k, 0))
            ends.setdefault((x1, y1), []).append((k, 1))
            walls.append(Wall(np.array([x0 * c, y0 * c]), np.array([x1 * c, y1 * c]), np.array([nx, ny], float)))

        for i, j0, j, t in self._runs(self.occ):
            add(j0, i, j, i, 0, t)
        for j, i0, i, t in self._runs(self.occ.T):
            add(j, i0, j, i, t, 0)
        return walls, ends

    def _corners(self, ends):
        """Convex corners and their face lengths, and the wall adjoining each concave end (-1 for none)."""
        occ, c = self.occ, self.cell
        solid = occ[:-1, :-1] + occ[:-1, 1:] + occ[1:, :-1] + occ[1:, 1:]  # 0 to 4 solid cells per vertex
        out = []
        rows, cols = np.nonzero(solid == 1)
        self.face_len = np.zeros((len(rows), 2))
        for i, j in zip((rows + 1).tolist(), (cols + 1).tolist()):
            if occ[i, j]:
                angle = 0.0
            elif occ[i, j - 1]:
                angle = 0.5 * math.pi
            elif occ[i - 1, j - 1]:
                angle = math.pi
            else:
                angle = 1.5 * math.pi
            cn = Corner(np.array([j * c, i * c]), angle)
            for k, side in ends[j, i]:
                cn.faces.add(k)
                w = self.walls[k]
                other = w.p0 if side else w.p1
                ang = math.atan2(other[1] - cn.pos[1], other[0] - cn.pos[0])
                # Face 0 starts at a + pi/2 and face n at a.
                d0 = abs((ang - (angle + 0.5 * math.pi) + math.pi) % (2 * math.pi) - math.pi)
                self.face_len[len(out), 0 if d0 < 1e-6 else 1] = math.dist(w.p0, w.p1)
            out.append(cn)
        self.concave = np.full((len(self.walls), 2), -1)
        rows, cols = np.nonzero(solid == 3)
        for i, j in zip((rows + 1).tolist(), (cols + 1).tolist()):
            (a, sa), (b, sb) = ends[j, i]
            self.concave[a, sa], self.concave[b, sb] = b, a
        return out

    @cached_property
    def _paired_faces(self):
        """Faces with a diffracting corner at both ends, in the same order as face_len."""
        paired = np.zeros_like(self.face_len, dtype=bool)
        ends = {}
        for i, corner in enumerate(self.corners):
            for k in corner.faces:
                wall = self.walls[k]
                other = wall.p1 if np.array_equal(corner.pos, wall.p0) else wall.p0
                side = int(corner.phi(*other) > math.pi)
                if k in ends:
                    paired[ends[k]] = paired[i, side] = True
                else:
                    ends[k] = (i, side)
        return paired

    def free(self, x, y, tol=GRAZE):
        """Free-space test of points. A point on a grid line (within tol, m) is free when a cell on either side is
        free, so that legs along a face (between two corners of the same wall, grazing) are not blocked by
        rounding. Points outside the grid are solid."""
        fx, fy = np.asarray(x, float) / self.cell, np.asarray(y, float) / self.cell
        H, W = self.occ.shape
        tol = tol / self.cell
        if fx.ndim == fy.ndim == 0:
            for v in (fy + tol, fy - tol):
                if 0 <= v < H:
                    i = math.floor(v)
                    for u in (fx + tol, fx - tol):
                        if 0 <= u < W and not self.occ[i, math.floor(u)]:
                            return np.array(True)
            return np.array(False)
        if fx.shape != fy.shape:
            fx, fy = np.broadcast_arrays(fx, fy)
        out = np.zeros(fx.shape, bool)
        for ei in (tol, -tol):
            for ej in (tol, -tol):
                i, j = np.floor(fy + ei).astype(int), np.floor(fx + ej).astype(int)
                ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
                out[ok] |= self.occ[i[ok], j[ok]] == 0
        return out

    def wall_distance(self, x, y, reach=0.0):
        """Distance (m) from the point (x, y) to the nearest solid cell within one cell of it, or within reach (m)
        when that is farther (inf when there is none); cells outside the grid are solid."""
        return _wall_distance(self.occ, self.cell, x, y, reach)

    def _wall_clearance(self, a, b):
        """Minimum distance from a closed segment with free endpoints to the walls of a bounded room."""
        lo, hi = self.arrays()[2:4]
        dx, dy = b - a
        length = math.hypot(dx, dy)
        if length:
            # An axis-aligned wall intersects the segment if their boxes overlap and
            # the wall endpoints lie on opposite sides of the line or touch it.
            overlap = ((lo <= np.maximum(a, b)) & (hi >= np.minimum(a, b))).all(axis=1)
            normal = np.array([-dy, dx]) / length
            left, right = (lo - a) @ normal, (hi - a) @ normal
            if np.any(overlap & (left * right <= 0)):
                return 0.0

        # For disjoint segments, a closest pair includes at least one endpoint.
        distance = math.inf
        for point in (a, b):
            x, y = (point - np.clip(point, lo, hi)).T
            distance = min(distance, np.hypot(x, y).min())
        if length:
            direction = (b - a) / length
            for ends, offset in ((lo, left), (hi, right)):
                along = (ends - a) @ direction
                inside = (along >= 0) & (along <= length)
                distance = min(distance, np.min(np.abs(offset), where=inside, initial=math.inf))
        return float(distance) if distance >= ON_WALL else 0.0

    def arrays(self):
        """(occ uint8, pinch, W0, W1, WN, concave, corner positions) as contiguous arrays for the compiled path
        search; pinch is empty when the grid has no such vertex."""
        if not hasattr(self, "_arr"):
            pin = self.pinch if self._pinched else np.zeros((0, 0), bool)
            self._arr = (np.ascontiguousarray(self.occ, np.uint8), np.ascontiguousarray(pin),
                         np.array([w.p0 for w in self.walls], float).reshape(-1, 2),
                         np.array([w.p1 for w in self.walls], float).reshape(-1, 2),
                         np.array([w.n for w in self.walls], float).reshape(-1, 2),
                         np.ascontiguousarray(self.concave, np.int64), np.ascontiguousarray(self._cpos, float))
        return self._arr

    def grazes(self, a, b, first=None, last=None):
        """Number of corners that the open segment a-b passes exactly through (within GRAZE): such a leg lies on
        the shadow boundary of the corner and counts 1/2, like a reflection at the end of a wall. Corners at the
        ends of the segment (within 10 GRAZE) do not count: a reflection at the end of a wall has its own 1/2."""
        if not len(self._cpos):
            return 0
        d = np.asarray(b, float) - np.asarray(a, float)
        L2 = float(d @ d)
        if L2 < 1e-12:
            return 0
        r = self._cpos - np.asarray(a, float)
        L = math.sqrt(L2)
        s = r @ d / L
        off = np.abs(r[:, 0] * d[1] - r[:, 1] * d[0]) / L
        crossed = (off <= grazing_limit(L)) & (s > 10 * GRAZE) & (s < L - 10 * GRAZE)
        # At grazing incidence the intersection can lie far along the wall from its counted end.
        for end in (first, last):
            if end is not None:
                crossed &= np.any(self._cpos != end, axis=1)
        return int(crossed.sum())

    def clear(self, a, b):
        """Test whether the open segment from a to b is clear.

        Allow a perpendicular offset up to GRAZE at a corner. A pinch vertex blocks the segment
        within 1e-6 cell if both endpoints are more than 1e-7 m away.
        """
        c = self._open(a, b)
        if c != 1:
            return c == 2
        L = math.dist(a, b)
        s = np.array([-(b[1] - a[1]), b[0] - a[0]]) * (GRAZE / L)
        a, b = np.asarray(a, float), np.asarray(b, float)
        # The shift already accounts for the full grazing tolerance.
        tol = 2 * np.finfo(float).eps * max(1., abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1]))
        return self._open(a + s, b + s, tol) == 2 or self._open(a - s, b - s, tol) == 2

    def _open(self, a, b, tol=ON_LINE):
        """2 when the open segment a-b is free, 1 when it is only with every point moved by up to GRAZE, 0 when it is
        blocked."""
        L = math.dist(a, b)
        if L < 2 * GRAZE:
            return 2
        t0, t1 = GRAZE / L, 1 - GRAZE / L
        ts = [np.array([t0, t1])]
        for ax in (0, 1):
            d = b[ax] - a[ax]
            if abs(d) > 1e-12:
                lo, hi = min(a[ax], b[ax]) / self.cell, max(a[ax], b[ax]) / self.cell
                js = np.arange(math.ceil(lo), math.floor(hi) + 1)
                tt = (js * self.cell - a[ax]) / d
                if self._pinched:
                    inner = (tt > t0) & (tt < t1)
                    o = (a[1 - ax] + tt[inner] * (b[1 - ax] - a[1 - ax])) / self.cell
                    k = np.round(o).astype(int)
                    at = np.abs(o - k) < 1e-6
                    i, j = (k[at], js[inner][at]) if ax == 0 else (js[inner][at], k[at])
                    ok = (i >= 0) & (i < self.pinch.shape[0]) & (j >= 0) & (j < self.pinch.shape[1])
                    if np.any(self.pinch[i[ok], j[ok]]):
                        return 0
                ts.append(tt[(tt > t0) & (tt < t1)])
        t = np.unique(np.concatenate(ts))
        t = 0.5 * (t[:-1] + t[1:])
        x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        return 2 if np.all(self.free(x, y, tol)) else int(np.all(self.free(x, y)))

    def clear_segments(self, a, b, use_numba, *, graze=True):
        """Test pairs of endpoints with broadcastable leading dimensions."""
        shape = np.broadcast_shapes(a.shape, b.shape)
        a = np.broadcast_to(a, shape).reshape(-1, 2)
        b = np.broadcast_to(b, shape).reshape(-1, 2)
        tol = 8 * np.finfo(float).eps * self.cell * max(self.occ.shape)
        if use_numba:
            occ, pin = self.arrays()[:2]
            result = _numba_paths.clear_segments(occ, pin, self.cell, a, b, graze, tol)
        else:
            clear = self.clear if graze else lambda p, q: self._open(p, q, tol) == 2
            result = np.fromiter((clear(p, q) for p, q in zip(a, b, strict=True)), bool, count=len(a))
        return result.reshape(shape[:-1])

    def _visibility_events(self, a, b, da, db):
        """Return crossing times and possible tangencies at convex wall vertices."""
        lo = np.minimum(np.minimum(a, a + da), np.minimum(b, b + db))
        hi = np.maximum(np.maximum(a, a + da), np.maximum(b, b + db))
        vertices = self._cpos
        vertices = vertices[((vertices >= lo) & (vertices <= hi)).all(axis=1)]
        contacts = np.empty(0)
        if not len(vertices):
            return np.empty(0), contacts

        # cross(a + t da - v, b + t db - v) is quadratic for each vertex v.
        u, v = (a - vertices).T, (b - vertices).T
        c = _cross(u, v)
        d = _cross(da, v) + _cross(u, db)
        e = _cross(da, db)
        if e == 0.:
            use = d != 0.
            times, vertices = -c[use] / d[use], vertices[use]
        else:
            disc = d * d - 4 * e * c
            use = disc > 0.
            q = -.5 * (d[use] + np.copysign(np.sqrt(disc[use]), d[use]))
            # At a double root the ray touches a vertex without crossing it.
            tangent = (disc <= 0.) & (disc >= -4 * abs(e) * GRAZE * np.linalg.norm(hi - lo))
            with np.errstate(over="ignore"):
                times = np.r_[q / e, c[use] / q]
                contacts = -.5 * d[tangent] / e
            vertices = np.tile(vertices[use], (2, 1))
        inside = (times > 0.) & (times < 1.)
        times, vertices = times[inside], vertices[inside]
        x = a - vertices + times[:, None] * da
        y = b - vertices + times[:, None] * db
        return np.unique(times[(x * y).sum(axis=1) < 0.]), contacts

    def _visible_intervals(self, a, b, use_numba):
        """Classify the open intervals between successive corner alignments."""
        da, db = a[1] - a[0], b[1] - b[0]
        events, contacts = self._visibility_events(a[0], b[0], da, db)
        t = np.r_[0., events, 1.]
        mid = .5 * (t[1:] + t[:-1])[:, None]
        # Sample away from isolated contacts and near misses within each interval.
        for i in np.unique(np.searchsorted(t, contacts[(contacts > 0.) & (contacts < 1.)]) - 1):
            cuts = np.sort(np.r_[t[i], contacts[(contacts > t[i]) & (contacts < t[i + 1])], t[i + 1]])
            j = np.argmax(np.diff(cuts))
            mid[i, 0] = .5 * (cuts[j] + cuts[j + 1])
        clear = self.clear_segments(a[0] + mid * da, b[0] + mid * db, use_numba, graze=False)
        edges = np.flatnonzero(np.diff(clear, prepend=False, append=False))
        return t[edges].reshape(-1, 2)

    def _clear_fn(self, use_numba=True):
        """Choose a segment test for the duration of a search."""
        if use_numba and _numba_paths.AVAILABLE:
            occ, pin = self.arrays()[:2]
            return lambda a, b: bool(_numba_paths.clear_seg(occ, pin, self.cell, float(a[0]), float(a[1]),
                                                            float(b[0]), float(b[1])))
        return self.clear

    def _visible_from(self, point, skip=-1, use_numba=True):
        if use_numba and _numba_paths.AVAILABLE:
            occ, pin = self.arrays()[:2]
            return _numba_paths.visible_corners(occ, pin, self.cell, self._cpos, float(point[0]),
                                                float(point[1]), skip).tolist()
        return [j for j, corner in enumerate(self._cpos) if j != skip and self.clear(point, corner)]

    def _visible(self, i, use_numba=True):
        """Corners in sight of corner i (kept for later calls)."""
        vis = self._vis.get(i)
        if vis is None:
            vis = self._vis[i] = self._visible_from(self._cpos[i], i, use_numba)
        return vis

    def corner_distances(self, p, *, use_numba=True):
        """Length (m) of the shortest free path from point p to every corner [n] (inf where none), Dijkstra over the
        corners. Set use_numba=False to test visibility in Python."""
        return self._corner_distances(p, use_numba)

    def _corner_distances(self, p, use_numba, counts=None):
        p = np.asarray(p, float)[:2]
        P, n = self._cpos, len(self._cpos)
        D = np.full(n, math.inf)
        heap = []
        for i in self._visible_from(p, use_numba=use_numba):
            D[i] = math.dist(p, P[i])
            if counts is not None:
                counts[i] = 1
            heapq.heappush(heap, (D[i], i))
        done = np.zeros(n, bool)
        while heap:
            d, i = heapq.heappop(heap)
            if done[i]:
                continue
            done[i] = True
            for j in self._visible(i, use_numba):
                e = d + math.dist(P[i], P[j])
                if e < D[j] - 1e-12:
                    D[j] = e
                    if counts is not None:
                        counts[j] = counts[i] + 1 if counts[i] >= 0 else -1
                    heapq.heappush(heap, (e, j))
                elif counts is not None and abs(e - D[j]) <= 1e-12 and counts[j] != counts[i] + 1:
                    counts[j] = -1
        return D

    def _path_filter(self, source, lower, upper, limit, use_numba):
        """Test many receiver positions against one source and one set of path bounds."""
        clear = self._clear_fn(use_numba)
        P = self._cpos
        distances = counts = None
        queries = 0

        def accept(point):
            nonlocal distances, counts, queries
            if clear(source, point):
                return lower == 0 and math.dist(source, point) <= limit
            if upper == 0 or not len(P):
                return False
            queries += 1
            # Avoid building the full visibility graph for a few receivers.
            if queries == 32:
                counts = np.zeros(len(P), dtype=int)
                distances = self._corner_distances(source, use_numba, counts)
            if distances is not None:
                costs = distances + np.hypot(P[:, 0] - point[0], P[:, 1] - point[1])
                order = np.argsort(costs)
                for rank, i in enumerate(order):
                    if not math.isfinite(costs[i]) or costs[i] > limit:
                        return False
                    if not clear(P[i], point):
                        continue
                    if counts[i] < 0 or (rank + 1 < len(P) and costs[order[rank + 1]] <= costs[i] + 1e-12):
                        break
                    return lower <= counts[i] <= upper
                else:
                    return False
            # A* selects the same route as first_arrival when shortest paths tie.
            length, chain = self.shortest_path(source, point, use_numba=use_numba)
            return chain is not None and length <= limit and lower <= len(chain) <= upper

        return accept

    def shortest_path(self, a, b, *, use_numba=True):
        """Return distance (m) and ordered corners, or (inf, None) if unreachable.

        Set use_numba=False to test visibility in Python.
        """
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        clear = self._clear_fn(use_numba)
        if clear(a, b):
            return math.dist(a, b), []
        P, n = self._cpos, len(self._cpos)
        if not n:
            return math.inf, None
        h = np.hypot(P[:, 0] - b[0], P[:, 1] - b[1])
        g = np.full(n, math.inf)
        prev = np.full(n, -1)
        heap = []
        for i in self._visible_from(a, use_numba=use_numba):
            g[i] = math.dist(a, P[i])
            heapq.heappush(heap, (g[i] + h[i], i))
        done = np.zeros(n, bool)
        while heap:
            f, i = heapq.heappop(heap)
            if done[i] or f > g[i] + h[i] + 1e-12:
                continue
            done[i] = True
            if clear(P[i], b):
                chain = [int(i)]
                while prev[chain[-1]] >= 0:
                    chain.append(int(prev[chain[-1]]))
                return float(f), chain[::-1]
            for j in self._visible(i, use_numba):
                d = g[i] + math.dist(P[i], P[j])
                if d < g[j] - 1e-12:
                    g[j], prev[j] = d, i
                    heapq.heappush(heap, (d + h[j], j))
        return math.inf, None


def reflect(p, w):
    """Mirror image of point p in the line of wall w, in the arithmetic of the compiled search."""
    d = (p[0] - w.p0[0]) * w.n[0] + (p[1] - w.p0[1]) * w.n[1]
    return p - 2 * d * w.n


def hit(a, b, w, concave=(-1, -1)):
    """Intersection of the line a -> b with wall w: (point, ok, end), where ok means inside both segments and end is
    the end of the wall (0 or 1) that the line passes within GRAZE (-1: neither). At a concave corner (concave: the
    wall met at each end, -1 for none) the line must run into the corner itself (within AT_CORNER)."""
    d, e = b - a, w.p1 - w.p0
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-14:
        return None, False, -1
    r = w.p0 - a
    t = (r[0] * e[1] - r[1] * e[0]) / den
    u = (r[0] * d[1] - r[1] * d[0]) / den
    end = 0 if abs(u) < abs(u - 1) else 1
    span = math.hypot(d[0], d[1])
    out = (u - end if end else -u) * abs(den) / span
    if not _numba_paths.at_wall_end(out, span, concave[end] >= 0):
        end = -1
    return a + t * d, (0 < t < 1 - 1e-9) and (0 <= u <= 1 or end >= 0), end


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def clip_to_beam(o, ap, s0, s1):
    """Part of segment s0-s1 inside the beam from point o through the aperture segment ap = (p0, p1), beyond the
    aperture: (q0, q1) or None. Each condition is affine along the segment, so the part is one interval."""
    p0, p1 = ap
    if _cross(p0 - o, p1 - o) < 0:
        p0, p1 = p1, p0
    side_o = _cross(p1 - p0, o - p0)
    conds = (lambda x: _cross(p0 - o, x - o), lambda x: _cross(x - o, p1 - o),
             lambda x: -np.sign(side_o) * _cross(p1 - p0, x - p0))
    lo, hi = 0.0, 1.0
    for fn in conds:
        f0, f1 = fn(s0), fn(s1)
        if f0 < -1e-12 and f1 < -1e-12:
            return None
        if f0 < -1e-12:
            lo = max(lo, f0 / (f0 - f1))
        elif f1 < -1e-12:
            hi = min(hi, f0 / (f0 - f1))
    if hi - lo < 1e-9:
        return None
    return s0 + lo * (s1 - s0), s0 + hi * (s1 - s0)
