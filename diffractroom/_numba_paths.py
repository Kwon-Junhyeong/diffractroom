"""Compiled image search, reflection tracing and grid traversal for PathFinder."""
import math

import numpy as np

try:
    import numba as nb
    AVAILABLE = True
except ImportError:                       # pragma: no cover
    nb = None
    AVAILABLE = False

GRAZE = 1e-7                              # Corner and wall-end tolerance (m)
ON_LINE = 1e-9                            # Grid alignment tolerance (m)
AT_CORNER = 1e-11                         # Concave corner tolerance (m)


def grazing_limit(length):
    """Allowance for roundoff in a projected distance at the grazing threshold."""
    return GRAZE + 8 * np.finfo(np.float64).eps * np.maximum(1., length)


def at_wall_end(offset, length, concave):
    if concave:
        return abs(offset) < AT_CORNER
    return abs(offset) <= grazing_limit(length)


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def clip_to_beam(ox, oy, p0x, p0y, p1x, p1y, s0x, s0y, s1x, s1y):
    # Two wall ends can leave a single reflected ray in the aperture.
    if p0x == p1x and p0y == p1y:
        dx, dy = p0x - ox, p0y - oy
        wx, wy = s1x - s0x, s1y - s0y
        den = _cross(dx, dy, wx, wy)
        if abs(den) < 1e-14:
            return False, 0., 0., 0., 0.
        ax, ay = s0x - ox, s0y - oy
        t = _cross(ax, ay, wx, wy) / den
        u = _cross(ax, ay, dx, dy) / den
        if t < 1 - 1e-12 or u < -1e-12 or u > 1 + 1e-12:
            return False, 0., 0., 0., 0.
        u = min(1., max(0., u))
        x, y = s0x + u * wx, s0y + u * wy
        return True, x, y, x, y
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
    if hi < lo - 1e-12:
        return False, 0., 0., 0., 0.
    if hi < lo:
        lo = hi = min(1., max(0., (hi + lo) * .5))
    return (True, s0x + lo * (s1x - s0x), s0y + lo * (s1y - s0y), s0x + hi * (s1x - s0x),
            s0y + hi * (s1y - s0y))


if AVAILABLE:
    nb.extending.register_jitable(_cross)
    nb.extending.register_jitable(clip_to_beam)
    nb.extending.register_jitable(grazing_limit)
    nb.extending.register_jitable(at_wall_end)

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
    def _first_crossing(a, d, cell, start):
        if abs(d) <= 1e-12:
            return 0, 0, math.inf
        step = 1 if d > 0 else -1
        j = int(math.ceil(a / cell)) if d > 0 else int(math.floor(a / cell))
        t = (j * cell - a) / d
        while t <= start:
            j += step
            t = (j * cell - a) / d
        return j, step, t

    @nb.njit(cache=True)
    def _at_pinch(pin, j, other, vertical):
        k = int(math.floor(other + 0.5))
        if abs(other - k) >= 1e-6:
            return False
        row, col = (k, j) if vertical else (j, k)
        return 0 <= row < pin.shape[0] and 0 <= col < pin.shape[1] and pin[row, col]

    @nb.njit(cache=True)
    def _open(occ, pin, cell, ax, ay, bx, by, tol=ON_LINE):
        dx, dy = bx - ax, by - ay
        L = math.sqrt(dx * dx + dy * dy)
        if L < 2 * GRAZE:
            return 2
        start, end = GRAZE / L, 1.0 - GRAZE / L
        ix, sx, tx = _first_crossing(ax, dx, cell, start)
        iy, sy, ty = _first_crossing(ay, dy, cell, start)
        free = 2
        while start < end:
            stop = min(tx, ty, end)
            m = 0.5 * (start + stop)
            x, y = ax + m * dx, ay + m * dy
            if not free_pt(occ, cell, x, y, tol):
                if not free_pt(occ, cell, x, y, GRAZE):
                    return 0
                free = 1
            if stop >= end:
                break
            # At a grid vertex both indices advance. Use the integer grid
            # coordinates for each crossing to avoid drift on long segments.
            if tx == stop:
                if pin.shape[0] and _at_pinch(pin, ix, (ay + tx * dy) / cell, True):
                    return 0
                ix += sx
                tx = (ix * cell - ax) / dx
            if ty == stop:
                if pin.shape[0] and _at_pinch(pin, iy, (ax + ty * dx) / cell, False):
                    return 0
                iy += sy
                ty = (iy * cell - ay) / dy
            start = stop
        return free

    @nb.njit(cache=True)
    def clear_seg(occ, pin, cell, ax, ay, bx, by):
        c = _open(occ, pin, cell, ax, ay, bx, by)
        if c != 1:
            return c == 2
        dx, dy = bx - ax, by - ay
        s = GRAZE / math.sqrt(dx * dx + dy * dy)
        sx, sy = -dy * s, dx * s
        tol = 2 * np.finfo(np.float64).eps * max(1., abs(ax), abs(ay), abs(bx), abs(by))
        return (_open(occ, pin, cell, ax + sx, ay + sy, bx + sx, by + sy, tol) == 2
                or _open(occ, pin, cell, ax - sx, ay - sy, bx - sx, by - sy, tol) == 2)

    @nb.njit(cache=True)
    def clear_segments(occ, pin, cell, a, b, graze, tol):
        result = np.empty(len(a), np.bool_)
        for i in range(len(a)):
            if graze:
                result[i] = clear_seg(occ, pin, cell, a[i, 0], a[i, 1], b[i, 0], b[i, 1])
            else:
                result[i] = _open(occ, pin, cell, a[i, 0], a[i, 1], b[i, 0], b[i, 1], tol) == 2
        return result

    @nb.njit(cache=True)
    def visible_corners(occ, pin, cell, points, ax, ay, skip):
        indices = np.empty(len(points), np.int64)
        count = 0
        for j in range(len(points)):
            if j != skip and clear_seg(occ, pin, cell, ax, ay, points[j, 0], points[j, 1]):
                indices[count] = j
                count += 1
        return indices[:count]

    @nb.njit(cache=True)
    def grazes(CP, ax, ay, bx, by, x0=np.nan, y0=np.nan, x1=np.nan, y1=np.nan):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 < 1e-12:
            return 0
        L = math.sqrt(L2)
        limit = grazing_limit(L)
        c = 0
        for i in range(CP.shape[0]):
            rx, ry = CP[i, 0] - ax, CP[i, 1] - ay
            s = (rx * dx + ry * dy) / L
            if abs(rx * dy - ry * dx) / L <= limit and 10 * GRAZE < s < L - 10 * GRAZE:
                x, y = CP[i, 0], CP[i, 1]
                if (x == x0 and y == y0) or (x == x1 and y == y1):
                    continue
                c += 1
        return c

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
                    if n == cap:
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
            prev_x, prev_y = np.nan, np.nan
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
                span = math.sqrt(dx * dx + dy * dy)
                out = (u - 1.0 if end else -u) * abs(den) / span
                c = CV[k, end]                               # Adjacent wall at a concave corner
                if c >= 0:
                    d0 = (cx - W0[c, 0]) * WN[c, 0] + (cy - W0[c, 1]) * WN[c, 1]
                    if abs(d0) <= GRAZE and abs(d0 + dx * WN[c, 0] + dy * WN[c, 1]) <= GRAZE:
                        c = -1
                if not at_wall_end(out, span, c >= 0):
                    end = -1
                if not (0 < t < 1 - 1e-9 and (0 <= u <= 1 or end >= 0)):
                    good = False
                    break
                qx, qy = cx + t * dx, cy + t * dy
                pair = end >= 0 and c >= 0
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
                end_x, end_y = np.nan, np.nan
                if end >= 0 and not pair:
                    end_x, end_y = (W1[k, 0], W1[k, 1]) if end else (W0[k, 0], W0[k, 1])
                    wgt *= 0.5
                wgt *= 0.5 ** grazes(CP, cx, cy, qx, qy, prev_x, prev_y, end_x, end_y)
                prev_x, prev_y = end_x, end_y
                for _ in range(2 if pair else 1):
                    rev[nr, 0], rev[nr, 1] = qx, qy
                    nr += 1
                cx, cy = qx, qy
                j -= 2 if pair else 1
            if not good or not clear_seg(occ, pin, cell, cx, cy, ax, ay):
                continue
            wgt *= 0.5 ** grazes(CP, cx, cy, ax, ay, prev_x, prev_y)
            rev[nr, 0], rev[nr, 1] = ax, ay
            nr += 1
            okv[r] = True
            wv[r] = wgt
            for i in range(nr):
                pts[r, i, 0], pts[r, i, 1] = rev[nr - 1 - i, 0], rev[nr - 1 - i, 1]
        return okv, wv, pts
