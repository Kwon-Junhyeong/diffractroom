"""Compiled kernels of the path search (numba, optional).

The image tree, the back-trace of every candidate image and the grid traversal of the line-of-sight test run
compiled; Python only builds the Leg objects of the valid legs. Without numba the pure Python search of
``paths.PathFinder`` gives the same legs in the same order. The rules are those of ``geometry.Geometry``: a point on
a grid line (within GRAZE) is free when a cell on either side is; the line-of-sight test cuts the segment at the
grid lines, tests the midpoint of every piece, lets a cut of a corner by less than GRAZE pass and blocks a segment
through a pinch vertex (within 1e-6 cell, more than 1e-7 m from both ends); a reflection at the end of a wall and a
leg through a corner (within GRAZE) count 1/2; of the two orders of the reflections in a concave corner one counts.
"""
import math

import numpy as np

try:
    import numba as nb
    AVAILABLE = True
except ImportError:                       # pragma: no cover
    nb = None
    AVAILABLE = False

GRAZE = 1e-7                              # m: a line closer than this to a corner or wall end passes through it
ON_LINE = 1e-9                            # m: a point closer than this to a grid line lies on it (rounding)
AT_CORNER = 1e-11                         # m: a line closer than this to a concave corner runs into it (rounding)

if AVAILABLE:
    @nb.njit(cache=True)
    def free_pt(occ, cell, x, y, tol):
        H, W = occ.shape
        fx, fy = x / cell, y / cell
        tol = tol / cell
        for ei in (tol, -tol):
            for ej in (tol, -tol):
                i = int(math.floor(fy + ei))
                j = int(math.floor(fx + ej))
                if 0 <= i < H and 0 <= j < W and occ[i, j] == 0:
                    return True
        return False

    @nb.njit(cache=True)
    def _open(occ, pin, cell, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        L = math.sqrt(dx * dx + dy * dy)
        if L < 2 * GRAZE:
            return 2
        t0, t1 = GRAZE / L, 1.0 - GRAZE / L                  # the open segment
        ts = np.empty(2 * int(L / cell) + 12)
        n = 2
        ts[0], ts[1] = t0, t1
        for axis in range(2):
            a_, d_ = (ax, dx) if axis == 0 else (ay, dy)
            o_, e_ = (ay, dy) if axis == 0 else (ax, dx)
            if abs(d_) > 1e-12:
                lo, hi = min(a_, a_ + d_) / cell, max(a_, a_ + d_) / cell
                for j in range(int(math.ceil(lo)), int(math.floor(hi)) + 1):
                    t = (j * cell - a_) / d_
                    if pin.shape[0] > 0 and t0 < t < t1:     # a crossing at a pinch vertex blocks the segment
                        o = (o_ + t * e_) / cell
                        k = int(math.floor(o + 0.5))
                        if abs(o - k) < 1e-6:
                            pi, pj = (k, j) if axis == 0 else (j, k)
                            if 0 <= pi < pin.shape[0] and 0 <= pj < pin.shape[1] and pin[pi, pj]:
                                return 0
                    if t0 < t < t1:
                        ts[n] = t
                        n += 1
        tt = np.sort(ts[:n])
        free = 2
        for i in range(n - 1):
            if tt[i + 1] <= tt[i]:
                continue
            m = 0.5 * (tt[i] + tt[i + 1])
            x, y = ax + m * dx, ay + m * dy
            if not free_pt(occ, cell, x, y, ON_LINE):
                if not free_pt(occ, cell, x, y, GRAZE):
                    return 0
                free = 1
        return free

    @nb.njit(cache=True)
    def clear_seg(occ, pin, cell, ax, ay, bx, by):
        c = _open(occ, pin, cell, ax, ay, bx, by)
        if c != 1:
            return c == 2
        dx, dy = bx - ax, by - ay
        s = GRAZE / math.sqrt(dx * dx + dy * dy)
        sx, sy = -dy * s, dx * s
        return (_open(occ, pin, cell, ax + sx, ay + sy, bx + sx, by + sy) == 2
                or _open(occ, pin, cell, ax - sx, ay - sy, bx - sx, by - sy) == 2)

    @nb.njit(cache=True)
    def grazes(CP, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 < 1e-12:
            return 0
        L = math.sqrt(L2)
        c = 0
        for i in range(CP.shape[0]):
            rx, ry = CP[i, 0] - ax, CP[i, 1] - ay
            s = (rx * dx + ry * dy) / L
            if abs(rx * dy - ry * dx) / L < GRAZE and 10 * GRAZE < s < L - 10 * GRAZE:
                c += 1
        return c

    @nb.njit(cache=True)
    def _cross(ax, ay, bx, by):
        return ax * by - ay * bx

    @nb.njit(cache=True)
    def clip_to_beam(ox, oy, p0x, p0y, p1x, p1y, s0x, s0y, s1x, s1y):
        if _cross(p0x - ox, p0y - oy, p1x - ox, p1y - oy) < 0:
            p0x, p0y, p1x, p1y = p1x, p1y, p0x, p0y
        side = _cross(p1x - p0x, p1y - p0y, ox - p0x, oy - p0y)
        sg = 1.0 if side > 0 else (-1.0 if side < 0 else 0.0)
        lo, hi = 0.0, 1.0
        for c in range(3):
            if c == 0:
                f0 = _cross(p0x - ox, p0y - oy, s0x - ox, s0y - oy)
                f1 = _cross(p0x - ox, p0y - oy, s1x - ox, s1y - oy)
            elif c == 1:
                f0 = _cross(s0x - ox, s0y - oy, p1x - ox, p1y - oy)
                f1 = _cross(s1x - ox, s1y - oy, p1x - ox, p1y - oy)
            else:
                f0 = -sg * _cross(p1x - p0x, p1y - p0y, s0x - p0x, s0y - p0y)
                f1 = -sg * _cross(p1x - p0x, p1y - p0y, s1x - p0x, s1y - p0y)
            if f0 < -1e-12 and f1 < -1e-12:
                return False, 0.0, 0.0, 0.0, 0.0
            if f0 < -1e-12:
                lo = max(lo, f0 / (f0 - f1))
            elif f1 < -1e-12:
                hi = min(hi, f0 / (f0 - f1))
        if hi - lo < 1e-9:
            return False, 0.0, 0.0, 0.0, 0.0
        return (True, s0x + lo * (s1x - s0x), s0y + lo * (s1y - s0y), s0x + hi * (s1x - s0x),
                s0y + hi * (s1y - s0y))

    @nb.njit(cache=True)
    def images(W0, W1, WN, ax, ay, nx, ny, max_order, lim):
        """Image tree of (ax, ay) as in PathFinder.images: (walls [n, max_order] -1 padded, count [n], x [n], y [n])."""
        nw = W0.shape[0]
        mo = max(max_order, 1)
        cap = 1024
        ws = np.full((cap, mo), -1, np.int32)
        cnt = np.zeros(cap, np.int32)
        px = np.empty(cap)
        py = np.empty(cap)
        ap = np.empty((cap, 4))
        hasap = np.zeros(cap, np.bool_)
        px[0], py[0] = ax, ay
        n = 1
        f0, f1 = 0, 1
        for _ in range(max_order):
            for e in range(f0, f1):
                for k in range(nw):
                    if cnt[e] > 0 and ws[e, cnt[e] - 1] == k:
                        continue
                    d = (px[e] - W0[k, 0]) * WN[k, 0] + (py[e] - W0[k, 1]) * WN[k, 1]
                    if d <= 1e-9:
                        continue
                    qx, qy = px[e] - 2 * d * WN[k, 0], py[e] - 2 * d * WN[k, 1]
                    if math.sqrt((qx - nx) * (qx - nx) + (qy - ny) * (qy - ny)) > lim:
                        continue
                    if hasap[e]:
                        ok, s0x, s0y, s1x, s1y = clip_to_beam(px[e], py[e], ap[e, 0], ap[e, 1], ap[e, 2], ap[e, 3],
                                                              W0[k, 0], W0[k, 1], W1[k, 0], W1[k, 1])
                        if not ok:
                            continue
                    else:
                        s0x, s0y, s1x, s1y = W0[k, 0], W0[k, 1], W1[k, 0], W1[k, 1]
                    if n == cap:                                  # grow the buffers
                        cap *= 2
                        ws2 = np.full((cap, mo), -1, np.int32)
                        ws2[:n] = ws[:n]
                        ws = ws2
                        cnt2 = np.zeros(cap, np.int32)
                        cnt2[:n] = cnt[:n]
                        cnt = cnt2
                        px2, py2 = np.empty(cap), np.empty(cap)
                        px2[:n], py2[:n] = px[:n], py[:n]
                        px, py = px2, py2
                        ap2 = np.empty((cap, 4))
                        ap2[:n] = ap[:n]
                        ap = ap2
                        ha2 = np.zeros(cap, np.bool_)
                        ha2[:n] = hasap[:n]
                        hasap = ha2
                    ws[n, :cnt[e]] = ws[e, :cnt[e]]
                    ws[n, cnt[e]] = k
                    cnt[n] = cnt[e] + 1
                    px[n], py[n] = qx, qy
                    ap[n, 0], ap[n, 1], ap[n, 2], ap[n, 3] = s0x, s0y, s1x, s1y
                    hasap[n] = True
                    n += 1
            f0, f1 = f1, n
        return ws[:n], cnt[:n], px[:n], py[:n]

    @nb.njit(cache=True)
    def trace_batch(occ, pin, cell, W0, W1, WN, CV, CP, ax, ay, bx, by, ws, cnt, idx):
        """Back-trace b -> image -> ... -> a for the candidate images idx (as PathFinder._trace): (ok [m],
        weight [m], points [m, max_order + 2, 2] from a to b)."""
        m = idx.shape[0]
        mo = ws.shape[1]
        okv = np.zeros(m, np.bool_)
        wv = np.zeros(m)
        pts = np.zeros((m, mo + 2, 2))
        imx = np.empty(mo + 1)
        imy = np.empty(mo + 1)
        rev = np.empty((mo + 2, 2))
        for r in range(m):
            e = idx[r]
            nws = cnt[e]
            if nws == 0:
                if clear_seg(occ, pin, cell, ax, ay, bx, by):
                    okv[r] = True
                    wv[r] = 0.5 ** grazes(CP, ax, ay, bx, by)
                    pts[r, 0, 0], pts[r, 0, 1], pts[r, 1, 0], pts[r, 1, 1] = ax, ay, bx, by
                continue
            imx[0], imy[0] = ax, ay
            for i in range(nws):
                k = ws[e, i]
                d = (imx[i] - W0[k, 0]) * WN[k, 0] + (imy[i] - W0[k, 1]) * WN[k, 1]
                imx[i + 1], imy[i + 1] = imx[i] - 2 * d * WN[k, 0], imy[i] - 2 * d * WN[k, 1]
            cx, cy = bx, by
            wgt = 1.0
            rev[0, 0], rev[0, 1] = bx, by
            nr = 1
            good = True
            j = nws - 1
            while j >= 0:
                k = ws[e, j]
                if (cx - W0[k, 0]) * WN[k, 0] + (cy - W0[k, 1]) * WN[k, 1] <= 1e-12:
                    good = False
                    break
                dx, dy = imx[j + 1] - cx, imy[j + 1] - cy
                ex, ey = W1[k, 0] - W0[k, 0], W1[k, 1] - W0[k, 1]
                den = dx * ey - dy * ex
                if abs(den) < 1e-14:
                    good = False
                    break
                rx, ry = W0[k, 0] - cx, W0[k, 1] - cy
                t = (rx * ey - ry * ex) / den
                u = (rx * dy - ry * dx) / den
                end = 0 if abs(u) < abs(u - 1) else 1
                out = (u - 1.0 if end else -u) * abs(den) / math.sqrt(dx * dx + dy * dy)
                c = CV[k, end]                               # the other wall of a concave corner, unless the line
                if c >= 0:                                   # runs along it
                    d0 = (cx - W0[c, 0]) * WN[c, 0] + (cy - W0[c, 1]) * WN[c, 1]
                    if abs(d0) <= GRAZE and abs(d0 + dx * WN[c, 0] + dy * WN[c, 1]) <= GRAZE:
                        c = -1
                if abs(out) >= (AT_CORNER if c >= 0 else GRAZE):
                    end = -1
                if not (0 < t < 1 - 1e-9 and (0 <= u <= 1 or end >= 0)):
                    good = False
                    break
                qx, qy = cx + t * dx, cy + t * dy
                pair = end >= 0 and c >= 0                   # both walls of a concave corner, at the corner
                if pair:
                    if j == 0 or ws[e, j - 1] != c:
                        good = False
                        break
                    sg = (1 - 2 * end) * (1 - 2 * ((nws - 1 - j) % 2))
                    qx, qy = (W1[k, 0], W1[k, 1]) if end else (W0[k, 0], W0[k, 1])
                    if ((qx - cx) * ey - (qy - cy) * ex) * sg <= 0:
                        good = False
                        break
                if not clear_seg(occ, pin, cell, cx, cy, qx, qy):
                    good = False
                    break
                if end >= 0 and not pair:
                    wgt *= 0.5
                wgt *= 0.5 ** grazes(CP, cx, cy, qx, qy)
                for _ in range(2 if pair else 1):
                    rev[nr, 0], rev[nr, 1] = qx, qy
                    nr += 1
                cx, cy = qx, qy
                j -= 2 if pair else 1
            if not good or not clear_seg(occ, pin, cell, cx, cy, ax, ay):
                continue
            wgt *= 0.5 ** grazes(CP, cx, cy, ax, ay)
            rev[nr, 0], rev[nr, 1] = ax, ay
            nr += 1
            okv[r] = True
            wv[r] = wgt
            for i in range(nr):
                pts[r, i, 0], pts[r, i, 1] = rev[nr - 1 - i, 0], rev[nr - 1 - i, 1]
        return okv, wv, pts
