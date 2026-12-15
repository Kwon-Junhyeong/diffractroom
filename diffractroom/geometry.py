"""Walls and convex corners of a 2D occupancy grid.

Grid frame: ``occ[i, j]`` is the cell with rows along y and columns along x, ``occ == 1`` solid, ``0`` free. Cell
(i, j) covers ``j * cell <= x < (j + 1) * cell`` and ``i * cell <= y < (i + 1) * cell``; the grid corner (0, 0) is
the origin. Walls are vertical and run from the floor (z = 0) to the ceiling (z = H). Two solid cells that touch only
at a vertex (a pinch vertex, as along a rasterized oblique wall) close the free space there: no path passes through
it.
"""
import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from . import _numba_paths
from ._numba_paths import AT_CORNER, GRAZE, ON_LINE

C_SOUND = 343.0        # speed of sound (m/s)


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
    faces: set = field(default_factory=set)   # indices of the walls ending at the corner

    def phi(self, x, y):
        """Angle of (x, y) from the face at a + pi/2, counter-clockwise through the free space, 0 .. 1.5 pi."""
        return (math.atan2(y - self.pos[1], x - self.pos[0]) - (self.a + 0.5 * math.pi)) % (2 * math.pi)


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
        If the grid is not 2D.
    """

    def __init__(self, occ, cell=0.2):
        occ = np.asarray(occ)
        if occ.ndim != 2:
            raise ValueError("the occupancy grid must be a 2D array")
        self.occ = (occ != 0).astype(np.uint8)
        self.cell = float(cell)
        s = np.pad(self.occ != 0, 1, constant_values=True)
        lo_l, hi_r, lo_r, hi_l = s[:-1, :-1], s[1:, 1:], s[:-1, 1:], s[1:, :-1]
        self.pinch = (lo_l & hi_r & ~lo_r & ~hi_l) | (lo_r & hi_l & ~lo_l & ~hi_r)
        self._pinched = bool(self.pinch.any())
        self.walls = self._walls()
        self.corners = self._corners()
        self._cpos = np.array([cn.pos for cn in self.corners]).reshape(-1, 2)
        self._vis = {}                    # corners in sight of each corner, filled by _visible
        # lengths of face 0 (the face at a + pi/2) and face n (the face at a) of every corner
        self.face_len = np.zeros((len(self.corners), 2))
        for ci, cn in enumerate(self.corners):
            for k in cn.faces:
                w = self.walls[k]
                other = w.p1 if np.allclose(w.p0, cn.pos) else w.p0
                ang = math.atan2(other[1] - cn.pos[1], other[0] - cn.pos[0])
                d0 = abs((ang - (cn.a + 0.5 * math.pi) + math.pi) % (2 * math.pi) - math.pi)
                self.face_len[ci, 0 if d0 < 1e-6 else 1] = math.dist(w.p0, w.p1)

    @staticmethod
    def _runs(tag):
        """(start, stop, value) of the runs of equal nonzero values of a 1D array."""
        if not len(tag):
            return []
        cut = np.flatnonzero(np.diff(tag)) + 1
        starts, stops = np.concatenate([[0], cut]), np.concatenate([cut, [len(tag)]])
        return [(int(a), int(b), int(tag[a])) for a, b in zip(starts, stops) if tag[a] != 0]

    def _walls(self):
        occ, c = self.occ, self.cell
        H, W = occ.shape
        walls = []
        for i in range(1, H):                                   # horizontal lines y = i c
            tag = np.where(occ[i - 1] == occ[i], 0, np.where(occ[i - 1] == 0, -1, 1))   # -1: free below
            for j0, j, t in self._runs(tag):
                walls.append(Wall(np.array([j0 * c, i * c]), np.array([j * c, i * c]), np.array([0.0, float(t)])))
        for j in range(1, W):                                   # vertical lines x = j c
            tag = np.where(occ[:, j - 1] == occ[:, j], 0, np.where(occ[:, j - 1] == 0, -1, 1))  # -1: free left
            for i0, i, t in self._runs(tag):
                walls.append(Wall(np.array([j * c, i0 * c]), np.array([j * c, i * c]), np.array([float(t), 0.0])))
        return walls

    def _corners(self):
        """Convex corners; fills concave [W, 2]: the wall met at a concave corner at each end of a wall (-1: none)."""
        occ, c = self.occ, self.cell
        quad = {(1, 1): 0.0, (1, 0): 0.5 * math.pi, (0, 0): math.pi, (0, 1): 1.5 * math.pi}   # (row, col) offsets
        ends = {}                                               # grid vertex (column, row) -> walls ending there
        for k, w in enumerate(self.walls):
            for p in (w.p0, w.p1):
                ends.setdefault((int(round(p[0] / c)), int(round(p[1] / c))), []).append(k)
        o = occ.astype(np.int32)
        solid = o[:-1, :-1] + o[:-1, 1:] + o[1:, :-1] + o[1:, 1:]          # solid cells around each inner vertex
        out = []
        for i0, j0 in zip(*np.nonzero(solid == 1)):
            i, j = int(i0) + 1, int(j0) + 1
            r, s = np.argwhere(occ[i - 1:i + 1, j - 1:j + 1] == 1)[0]
            cn = Corner(np.array([j * c, i * c]), quad[(int(r), int(s))])
            cn.faces.update(ends.get((j, i), ()))
            out.append(cn)
        self.concave = np.full((len(self.walls), 2), -1)
        for i0, j0 in zip(*np.nonzero(solid == 3)):
            v = (int(j0) + 1, int(i0) + 1)
            ks = ends.get(v, ())
            for k, other in (ks, ks[::-1]) if len(ks) == 2 else ():
                p = self.walls[k].p0 / c
                self.concave[k, 0 if (int(round(p[0])), int(round(p[1]))) == v else 1] = other
        return out

    def free(self, x, y, tol=GRAZE):
        """Free-space test of points. A point on a grid line (within tol, m) is free when a cell on either side is
        free, so that legs along a face (between two corners of the same wall, grazing) are not blocked by
        rounding. Points outside the grid are solid."""
        fx, fy = np.asarray(x, float) / self.cell, np.asarray(y, float) / self.cell
        H, W = self.occ.shape
        out = np.zeros(np.shape(fx), bool)
        tol = tol / self.cell
        for ei in (tol, -tol):
            for ej in (tol, -tol):
                i, j = np.floor(fy + ei).astype(int), np.floor(fx + ej).astype(int)
                ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
                out[ok] |= self.occ[i[ok], j[ok]] == 0
        return out

    def wall_distance(self, x, y, reach=0.0):
        """Distance (m) from the point (x, y) to the nearest solid cell within one cell of it, or within reach (m)
        when that is farther (inf when there is none); cells outside the grid are solid."""
        c = self.cell
        H, W = self.occ.shape
        i0, j0 = int(math.floor(y / c)), int(math.floor(x / c))
        k = max(1, math.ceil(reach / c))
        best = math.inf
        for i in range(i0 - k, i0 + k + 1):
            for j in range(j0 - k, j0 + k + 1):
                if 0 <= i < H and 0 <= j < W and not self.occ[i, j]:
                    continue
                best = min(best, math.hypot(max(0.0, j * c - x, x - (j + 1) * c), max(0.0, i * c - y, y - (i + 1) * c)))
        return best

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

    def grazes(self, a, b):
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
        return int(np.sum((off < GRAZE) & (s > 10 * GRAZE) & (s < L - 10 * GRAZE)))

    def clear(self, a, b):
        """Is the open segment a-b inside the free space? Exact grid traversal: the segment is cut where it crosses
        the grid lines and the midpoint of every piece (one point inside each cell it passes through) is tested with
        free(). A segment that cuts a corner by less than GRAZE, measured at right angles to the segment, is clear.
        A segment through a pinch vertex (within 1e-6 cell, and more than 1e-7 m from both ends) is blocked: it would
        pass between two solid cells that touch there."""
        c = self._open(a, b)
        if c != 1:
            return c == 2
        L = math.dist(a, b)
        s = np.array([-(b[1] - a[1]), b[0] - a[0]]) * (GRAZE / L)
        a, b = np.asarray(a, float), np.asarray(b, float)
        return self._open(a + s, b + s) == 2 or self._open(a - s, b - s) == 2

    def _open(self, a, b):
        """2 when the open segment a-b is free, 1 when it is only with every point moved by up to GRAZE, 0 when it is
        blocked."""
        L = math.dist(a, b)
        if L < 2 * GRAZE:
            return 2
        t0, t1 = GRAZE / L, 1 - GRAZE / L                # the open segment
        ts = [np.array([t0, t1])]
        for ax in (0, 1):
            d = b[ax] - a[ax]
            if abs(d) > 1e-12:
                lo, hi = min(a[ax], b[ax]) / self.cell, max(a[ax], b[ax]) / self.cell
                js = np.arange(math.ceil(lo), math.floor(hi) + 1)
                tt = (js * self.cell - a[ax]) / d
                if self._pinched:
                    inner = (tt > t0) & (tt < t1)
                    o = (a[1 - ax] + tt[inner] * (b[1 - ax] - a[1 - ax])) / self.cell     # the other coordinate
                    k = np.round(o).astype(int)
                    at = np.abs(o - k) < 1e-6                                         # crossings at a grid vertex
                    i, j = (k[at], js[inner][at]) if ax == 0 else (js[inner][at], k[at])
                    ok = (i >= 0) & (i < self.pinch.shape[0]) & (j >= 0) & (j < self.pinch.shape[1])
                    if np.any(self.pinch[i[ok], j[ok]]):
                        return 0
                ts.append(tt[(tt > t0) & (tt < t1)])
        t = np.unique(np.concatenate(ts))
        t = 0.5 * (t[:-1] + t[1:])
        x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        return 2 if np.all(self.free(x, y, ON_LINE)) else int(np.all(self.free(x, y)))

    def _clear_fn(self):
        """clear(a, b), compiled when numba is installed (same rule)."""
        if _numba_paths.AVAILABLE:
            occ, pin = self.arrays()[:2]
            return lambda a, b: bool(_numba_paths.clear_seg(occ, pin, self.cell, float(a[0]), float(a[1]),
                                                            float(b[0]), float(b[1])))
        return self.clear

    def _visible(self, i):
        """Corners in sight of corner i (kept for later calls)."""
        vis = self._vis.get(i)
        if vis is None:
            clear, P = self._clear_fn(), self._cpos
            vis = self._vis[i] = [j for j in range(len(P)) if j != i and clear(P[i], P[j])]
        return vis

    def corner_distances(self, p):
        """Length (m) of the shortest free path from point p to every corner [n] (inf where none), Dijkstra over the
        corners."""
        p = np.asarray(p, float)[:2]
        clear, P, n = self._clear_fn(), self._cpos, len(self._cpos)
        D = np.full(n, math.inf)
        heap = []
        for i in range(n):
            if clear(p, P[i]):
                D[i] = math.dist(p, P[i])
                heapq.heappush(heap, (D[i], i))
        done = np.zeros(n, bool)
        while heap:
            d, i = heapq.heappop(heap)
            if done[i]:
                continue
            done[i] = True
            for j in self._visible(i):
                e = d + math.dist(P[i], P[j])
                if e < D[j] - 1e-12:
                    D[j] = e
                    heapq.heappush(heap, (e, j))
        return D

    def shortest_path(self, a, b):
        """Shortest free path in the plan from a to b (m): (length, indices of the corners it bends at, in order), or
        (inf, None) when b cannot be reached. It is the taut string around the walls and bends only at convex corners
        (A* search over the corners, with the corner-to-corner visibility kept for later calls). With walls from the
        floor to the ceiling it is also the shortest path in 3D once unfolded: the first sound to arrive."""
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        clear = self._clear_fn()
        if clear(a, b):
            return math.dist(a, b), []
        P, n = self._cpos, len(self._cpos)
        if not n:
            return math.inf, None
        visible = self._visible
        h = np.hypot(P[:, 0] - b[0], P[:, 1] - b[1])
        g = np.full(n, math.inf)
        prev = np.full(n, -1)
        heap = []
        for i in range(n):
            if clear(a, P[i]):
                g[i] = math.dist(a, P[i])
                heapq.heappush(heap, (g[i] + h[i], i))
        done = np.zeros(n, bool)
        while heap:
            f, i = heapq.heappop(heap)
            if done[i] or f > g[i] + h[i] + 1e-12:
                continue
            done[i] = True
            if clear(P[i], b):            # f = g + the straight last leg: the heap order makes it the shortest
                chain = [int(i)]
                while prev[chain[-1]] >= 0:
                    chain.append(int(prev[chain[-1]]))
                return float(f), chain[::-1]
            for j in visible(i):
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
    out = (u - end if end else -u) * abs(den) / math.hypot(d[0], d[1])
    if abs(out) >= (AT_CORNER if concave[end] >= 0 else GRAZE):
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
