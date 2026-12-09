"""Procedural floor plans: corridors with rooms behind 0.2 m walls, connected through doors.

The generator draws on a grid of 0.2 m cells (``occ == 1`` solid): a main corridor, two to four branches, an optional
loop, and rooms attached to the corridor sides through doors 0.8-1.2 m wide (four to six cells). ``random_floorplan``
cuts a window out of such a plan, keeps its largest connected free region and closes it with a solid ring; these are
the plans the engine was validated on.
"""
import numpy as np
from scipy import ndimage

CELL = 0.2


def _whole(v):
    """Whether v is a whole number (a bool or a string is not)."""
    if isinstance(v, (bool, np.bool_, str, bytes)):
        return False
    try:
        return float(v).is_integer()
    except (TypeError, ValueError):
        return False


def generate(rng, n=128, wmax=None):
    """Corridor-and-room floor plan: uint8 occ[n, n] (1 solid). Corridors are 8 to 12 cells wide (1.6 to 2.4 m);
    wmax (cells) widens the range to 8..wmax. Randomly transposed and flipped at the end; retried until the free
    share is between 0.18 and 0.60. rng: numpy Generator."""
    for _ in range(50):
        occ = np.ones((n, n), np.uint8)
        m = 3
        rects = []  # corridor rects (y0, y1, x0, x1, orient)

        wc = int(rng.integers(8, 13 if wmax is None else wmax + 1))
        y0 = int(rng.integers(32, n - 32 - wc))
        xa, xb = int(rng.integers(m, 18)), int(rng.integers(n - 18, n - m))
        occ[y0:y0 + wc, xa:xb] = 0
        rects.append((y0, y0 + wc, xa, xb, "h"))

        nb = int(rng.integers(2, 5))
        xs = []
        for _ in range(40):
            x = int(rng.integers(xa + 4, xb - (16 if wmax is None else wmax + 4)))
            if all(abs(x - q) >= (22 if wmax is None else wmax + 10) for q in xs):
                xs.append(x)
            if len(xs) == nb:
                break
        ends = []
        for x in xs:
            w = int(rng.integers(8, 12 if wmax is None else wmax + 1))
            kind = rng.choice(["up", "down", "both"], p=[0.3, 0.3, 0.4])
            yt, yb = y0, y0 + wc
            if kind in ("up", "both"):
                yt = int(rng.integers(m, max(m + 1, y0 - 16)))
            if kind in ("down", "both"):
                yb = int(rng.integers(min(n - m - 1, y0 + wc + 16), n - m))
            occ[yt:yb, x:x + w] = 0
            rects.append((yt, yb, x, x + w, "v"))
            ends.append((yt, yb, x, w))

        # optional secondary corridor joining two branches (makes a loop)
        if len(ends) >= 2 and rng.random() < 0.5:
            i, j = sorted(rng.choice(len(ends), 2, replace=False))
            a, b = ends[i], ends[j]
            w = int(rng.integers(8, 11 if wmax is None else wmax))
            cand = []
            if a[0] < y0 - 12 and b[0] < y0 - 12:
                cand.append(max(a[0], b[0]))
            if a[1] > y0 + wc + 12 and b[1] > y0 + wc + 12:
                cand.append(min(a[1], b[1]) - w)
            if cand:
                yy = int(rng.choice(cand))
                occ[yy:yy + w, a[2]:b[2] + b[3]] = 0
                rects.append((yy, yy + w, a[2], b[2] + b[3], "h"))

        # rooms attached to corridor sides through a door
        for _ in range(60):
            y0r, y1r, x0r, x1r, orient = rects[int(rng.integers(len(rects)))]
            rw, rd = int(rng.integers(14, 30)), int(rng.integers(14, 28))  # along, depth
            dw = int(rng.integers(4, 7))
            side = int(rng.integers(2))
            if orient == "h":
                if x1r - x0r < rw + 2:
                    continue
                xs0 = int(rng.integers(x0r, x1r - rw))
                ys0 = y0r - 1 - rd if side == 0 else y1r + 1
                box = (ys0, ys0 + rd, xs0, xs0 + rw)
                dpos = int(rng.integers(xs0 + 1, xs0 + rw - dw))
                door = (y0r - 1, y0r, dpos, dpos + dw) if side == 0 else (y1r, y1r + 1, dpos, dpos + dw)
            else:
                if y1r - y0r < rw + 2:
                    continue
                ys0 = int(rng.integers(y0r, y1r - rw))
                xs0 = x0r - 1 - rd if side == 0 else x1r + 1
                box = (ys0, ys0 + rw, xs0, xs0 + rd)
                dpos = int(rng.integers(ys0 + 1, ys0 + rw - dw))
                door = (dpos, dpos + dw, x0r - 1, x0r) if side == 0 else (dpos, dpos + dw, x1r, x1r + 1)
            a, b, c, d = box
            if a < m or c < m or b > n - m or d > n - m:
                continue
            if not occ[a - 1:b + 1, c - 1:d + 1].all():
                continue
            occ[a:b, c:d] = 0
            if rng.random() < 0.85:
                occ[door[0]:door[1], door[2]:door[3]] = 0

        # keep the largest connected free region
        lab, k = ndimage.label(occ == 0)
        if k == 0:
            continue
        sizes = ndimage.sum(occ == 0, lab, index=np.arange(1, k + 1))
        occ = np.where(lab == (1 + int(np.argmax(sizes))), 0, 1).astype(np.uint8)
        if rng.random() < 0.5:
            occ = occ.T.copy()
        if rng.random() < 0.5:
            occ = occ[::-1].copy()
        if rng.random() < 0.5:
            occ = occ[:, ::-1].copy()
        if 0.18 < (occ == 0).mean() < 0.60:
            return occ
    raise RuntimeError("floor plan generation failed")


def crop(occ, rng, size=60, tries=200):
    """A size x size window of occ with a free share of 0.35-0.70, reduced to its largest connected free region
    (at least 30 % of the window) and closed by a solid ring: ((size + 2) x (size + 2) grid, window origin (row,
    col) in occ)."""
    n = occ.shape[0]
    for _ in range(tries):
        i, j = (int(v) for v in rng.integers(0, n - size, 2))
        win = occ[i:i + size, j:j + size].copy()
        free = win == 0
        if not 0.35 <= free.mean() <= 0.70:
            continue
        lab, k = ndimage.label(free)
        if k == 0:
            continue
        sizes = ndimage.sum(free, lab, index=np.arange(1, k + 1))
        keep = lab == 1 + int(np.argmax(sizes))
        if keep.mean() < 0.30:
            continue
        out = np.ones((size + 2, size + 2), np.uint8)
        out[1:-1, 1:-1] = np.where(keep, 0, 1)
        return out, (i, j)
    raise RuntimeError("no suitable window")


def random_floorplan(seed, size=60, n=128, wmax=None):
    """Occupancy grid of a random floor plan of corridors and rooms, cells of 0.2 m.

    Parameters
    ----------
    seed : int or numpy.random.Generator
        Seed or generator.
    size : int or None, optional
        Side of the window cut out of the plan, in cells; the window is closed by a solid ring, so the grid has
        size + 2 cells per side (60: the 12 m plans of the validation). None returns the whole plan.
    n : int, optional
        Side of the whole plan, in cells.
    wmax : int, optional
        Widest corridor, in cells; default 12.

    Returns
    -------
    ndarray of uint8
        Occupancy grid, rows along y, 1 = solid.

    Raises
    ------
    ValueError
        If n is not a positive whole number, or size a whole number smaller than n.
    RuntimeError
        If no plan or no window with enough free space is found after the retries.
    """
    if not _whole(n) or n < 1:
        raise ValueError("n must be a positive whole number of cells")
    if size is not None and (not _whole(size) or not 0 < size < n):
        raise ValueError("size must be a positive whole number of cells smaller than n = %d" % n)
    n, size = int(n), None if size is None else int(size)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    full = generate(rng, n=n, wmax=wmax)
    if size is None:
        return full
    return crop(full, rng, size=size)[0]
