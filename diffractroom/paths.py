"""Image-source search of the reflection legs between two points of the plan.

All legs are straight in the plan once unfolded by the image method; walls are vertical, so the height is not
affected and the floor and ceiling are handled later as z-images. A leg runs from point A to point B with up to
``max_order`` wall reflections. The search uses the compiled kernels of ``_numba_paths`` when numba is installed
(same legs, same order) and pure Python otherwise.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import _numba_paths
from ._numba_paths import GRAZE
from .geometry import _cross, clip_to_beam, hit, reflect


@dataclass
class Leg:
    walls: tuple           # reflection walls in the order met from A to B
    virt_a: np.ndarray     # image of A seen from B (the unfolded start)
    virt_b: np.ndarray     # image of B seen from A (the unfolded end)
    length: float          # unfolded plan length
    cos_in: tuple = ()     # in-plane cosine of the incidence angle at each reflection
    weight: float = 1.0    # 1/2 per reflection exactly at the end of a wall and per corner the leg passes through


def _dist(p, q):
    """Plan distance in the arithmetic of the compiled search, so that both keep the same legs at the length limit."""
    dx, dy = p[0] - q[0], p[1] - q[1]
    return math.sqrt(dx * dx + dy * dy)


def _cosines(pts, normals):
    """In-plane cosines of the incidence angles at the reflection points pts[1:-1]. The second of two reflections at
    the same point, a concave corner, has that of the piece after it."""
    out = []
    for i, n in enumerate(normals):
        d = pts[i + 1] - pts[i]
        if not d.any():
            d = pts[i + 2] - pts[i + 1]
        out.append(abs(float(np.dot(d / max(np.linalg.norm(d), 1e-12), n))))
    return tuple(out)


def numba_available():
    """Whether the compiled path search can be used.

    Returns
    -------
    bool
        True when numba can be imported.
    """
    return _numba_paths.AVAILABLE


class PathFinder:
    """Reflection legs between points of a Geometry, with image trees shared by nearby receivers."""

    def __init__(self, geo, max_order=6, max_len=20.0, use_numba=None):
        self.g, self.max_order, self.max_len = geo, max_order, max_len
        self._img, self._img_near = {}, None   # image trees around one receiver point 'near' (see legs)
        if use_numba and not _numba_paths.AVAILABLE:
            raise ImportError("use_numba=True needs numba: pip install numba")
        self.use_numba = _numba_paths.AVAILABLE if use_numba is None else bool(use_numba)

    def images(self, a, near, max_order, slack=0.0, max_len=None):
        """Image sequences of point a: list of (walls tuple, image). Pruned: the image must be behind each wall
        (the previous image in front), within max_len (default self.max_len) + slack of the point 'near', and the
        wall must meet the beam of the previous image (the cone from that image through the part of the previous wall
        it can reach); the exact validity is checked later by _trace."""
        lim = self.max_len if max_len is None else max_len
        out = [((), a)]
        frontier = [((), a, None)]
        for _ in range(max_order):
            nxt = []
            for ws, p, ap in frontier:
                for k, w in enumerate(self.g.walls):
                    if ws and ws[-1] == k:
                        continue
                    if np.dot(p - w.p0, w.n) <= 1e-9:            # the image must lie in front of the wall
                        continue
                    q = reflect(p, w)
                    if _dist(q, near) > lim + slack:
                        continue
                    seg = (w.p0, w.p1) if ap is None else clip_to_beam(p, ap, w.p0, w.p1)
                    if seg is None:
                        continue
                    nxt.append((ws + (k,), q, seg))
            out += [(ws, q) for ws, q, _ in nxt]
            frontier = nxt
        return out

    def legs(self, a, b, max_order=None, exclude_first=(), exclude_last=(), near=None, slack=0.1, max_len=None):
        """All valid legs from a to b with up to max_order reflections. exclude_first / exclude_last: walls that the
        first / last reflection may not use (the faces of a corner at a or b, whose reflections the wedge
        diffraction coefficient already holds). With 'near' (a point within slack of b, e.g. the centre of a
        microphone array) the image tree of a is pruned around 'near' and kept for the next b near the same point,
        so the microphones of one array share it. max_len: the longest leg (m), default self.max_len."""
        mo = self.max_order if max_order is None else max_order
        lim = self.max_len if max_len is None else float(max_len)
        if self.use_numba:
            return self._legs_fast(a, b, mo, exclude_first, exclude_last, near, slack, lim)
        if near is None:
            imgs = self.images(a, b, mo, max_len=lim)
        else:
            if math.dist(near, b) > slack + 1e-9:
                raise ValueError("the receiver is farther than slack (%g m) from near" % slack)
            nk = (float(near[0]), float(near[1]), slack, lim)
            if nk != self._img_near:
                self._img, self._img_near = {}, nk
            key = (float(a[0]), float(a[1]), mo)
            if key not in self._img:
                self._img[key] = self.images(a, near, mo, slack, max_len=lim)
            imgs = self._img[key]
        out = []
        for ws, img in imgs:
            if len(ws) > mo:
                continue
            if ws and (ws[0] in exclude_first or ws[-1] in exclude_last):
                continue
            L = _dist(img, b)
            if L > lim:
                continue
            ok, pts, wgt = self._trace(a, b, ws, img)
            if not ok:
                continue
            vb = b.copy()                                       # image of b seen from a
            for k in reversed(ws):
                vb = reflect(vb, self.g.walls[k])
            cos_in = _cosines(pts, [self.g.walls[k].n for k in ws])
            out.append(Leg(ws, img, vb, L, cos_in, wgt))
        return out

    def _legs_fast(self, a, b, mo, exclude_first, exclude_last, near, slack, lim):
        """legs() with the compiled image tree and back-trace; same legs in the same order."""
        g = self.g
        occ, pin, W0, W1, WN, CV, CP = g.arrays()
        a, b = np.asarray(a, float), np.asarray(b, float)
        if near is None:
            tree = _numba_paths.images(W0, W1, WN, a[0], a[1], b[0], b[1], mo, lim)
        else:
            if math.dist(near, b) > slack + 1e-9:
                raise ValueError("the receiver is farther than slack (%g m) from near" % slack)
            nk = (float(near[0]), float(near[1]), slack, lim)
            if nk != self._img_near:
                self._img, self._img_near = {}, nk
            key = (float(a[0]), float(a[1]), mo, "nb")
            if key not in self._img:
                self._img[key] = _numba_paths.images(W0, W1, WN, a[0], a[1], float(near[0]), float(near[1]), mo,
                                                     lim + slack)
            tree = self._img[key]
        ws, cnt, px, py = tree
        sel = cnt <= mo
        has = cnt > 0
        if exclude_first:
            sel &= ~(has & np.isin(ws[:, 0], list(exclude_first)))
        if exclude_last:
            last = ws[np.arange(len(cnt)), np.maximum(cnt - 1, 0)]
            sel &= ~(has & np.isin(last, list(exclude_last)))
        dx, dy = px - b[0], py - b[1]
        L = np.sqrt(dx * dx + dy * dy)
        sel &= L <= lim
        idx = np.nonzero(sel)[0]
        if not len(idx):
            return []
        okv, wv, pts = _numba_paths.trace_batch(occ, pin, g.cell, W0, W1, WN, CV, CP, a[0], a[1], b[0], b[1], ws,
                                                 cnt, idx)
        out = []
        for r in np.nonzero(okv)[0]:
            e = idx[r]
            n = int(cnt[e])
            walls = tuple(int(x) for x in ws[e, :n])
            vb = b.copy()
            for k in reversed(walls):
                vb = reflect(vb, g.walls[k])
            P = pts[r, :n + 2]
            cos_in = _cosines(P, WN[list(walls)])
            out.append(Leg(walls, np.array([px[e], py[e]]), vb, float(L[e]), cos_in, float(wv[r])))
        return out

    def _trace(self, a, b, ws, img):
        """Back-trace b -> image -> ... -> a; checks the reflection points and the clearance of every piece.
        Returns (ok, points a .. b, weight): a reflection at the end of a wall counts 1/2 (the edge term
        completes it). A line through a concave corner reflects there on both walls, at the corner. The two orders
        correspond to lines on either side of the corner. At the corner, keep the order on the left.
        A line along the other wall counts as an ordinary reflection at the end of the first wall."""
        g = self.g
        if not ws:
            return g.clear(a, b), [a, b], 0.5 ** g.grazes(a, b)
        pts = [b]
        cur = b
        images = [a]
        wgt = 1.0
        for k in ws:
            images.append(reflect(images[-1], g.walls[k]))
        idx = len(ws) - 1
        while idx >= 0:
            w = g.walls[ws[idx]]
            if np.dot(cur - w.p0, w.n) <= 1e-12:                # cur must be in front of the wall
                return False, None, 0.0
            tgt = images[idx + 1]
            off = lambda c, p: abs(np.dot(p - g.walls[c].p0, g.walls[c].n)) > GRAZE
            cc = [c if c >= 0 and (off(c, cur) or off(c, tgt)) else -1 for c in g.concave[ws[idx]]]
            q, ok, end = hit(cur, tgt, w, cc)
            if not ok:
                return False, None, 0.0
            pair = end >= 0 and cc[end] >= 0
            if pair:
                if idx == 0 or ws[idx - 1] != cc[end]:
                    return False, None, 0.0
                q, far = (w.p1, w.p0) if end else (w.p0, w.p1)
                if _cross(q - cur, far - q) * (-1) ** (len(ws) - 1 - idx) <= 0:
                    return False, None, 0.0
            if not g.clear(cur, q):
                return False, None, 0.0
            if end >= 0 and not pair:
                wgt *= 0.5
            wgt *= 0.5 ** g.grazes(cur, q)
            pts += [q, q] if pair else [q]
            cur = q
            idx -= 2 if pair else 1
        if not g.clear(cur, a):
            return False, None, 0.0
        wgt *= 0.5 ** g.grazes(cur, a)
        pts.append(a)
        return True, pts[::-1], wgt
