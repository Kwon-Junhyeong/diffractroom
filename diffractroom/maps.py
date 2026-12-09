"""Floor plans from files and drawings: ROS occupancy-grid maps and lists of wall segments.

Both return an occupancy grid (``occ == 1`` solid, rows along y) and the world position (x, y) of its grid corner
(0, 0); see ``geometry`` for the grid frame.
"""
import math
import os
import re

import numpy as np
from scipy import ndimage


def _parse_map_yaml(path):
    """The top-level keys of a ROS map_server YAML file ('key: value' lines, origin as a [x, y, yaw] list or as a block
    list of '- value' lines). Lists of other keys are kept as text; nested keys are skipped."""
    out, block = {}, None
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = re.split(r"(?:^|\s)#", line, maxsplit=1)[0].rstrip()
            text = line.strip()
            if not text or text in ("---", "..."):
                continue
            if block is not None and text.startswith("-"):
                if block == "origin":
                    out[block].append(_number(path, block, text[1:]))
                continue
            if line[0] in " \t" or ":" not in text:
                continue
            key, val = (s.strip() for s in text.split(":", 1))
            val = val.strip("'\"")
            block = None
            if not val:
                block = key
                if key == "origin":
                    out[key] = []
            elif key == "origin" and val.startswith("["):
                if not val.endswith("]") or "[" in val[1:-1] or "]" in val[1:-1]:
                    raise ValueError("%s: '%s' must be one flat list [a, b, ...]" % (path, key))
                items = val[1:-1].split(",")
                if not items[-1].strip():                      # "[]" or a comma after the last item
                    items = items[:-1]
                out[key] = [_number(path, key, v) for v in items]
            elif key in ("image", "mode") or val.startswith("["):
                out[key] = val
            else:
                try:
                    out[key] = float(val)
                except ValueError:
                    out[key] = val
    for key in ("image", "resolution", "origin"):
        if key not in out:
            raise ValueError("%s: missing '%s'" % (path, key))
    org = out["origin"]
    if not isinstance(org, list) or len(org) not in (2, 3) or not all(math.isfinite(v) for v in org):
        raise ValueError("%s: origin must be a list [x, y, yaw] of finite numbers" % path)
    return out


def _number(path, key, text):
    """An item of a list in the map YAML as a float, or a ValueError naming the file and the key."""
    try:
        return float(text.strip().strip("'\""))
    except ValueError:
        raise ValueError("%s: '%s' must be a list of numbers, not '%s'" % (path, key, text.strip())) from None


def _read_pgm(path):
    """Binary (P5) or ASCII (P2) PGM image as a float array of values 0..255 (16-bit images are scaled)."""
    with open(path, "rb") as fh:
        data = fh.read()
    tokens, pos = [], 0
    while len(tokens) < 4:                                   # magic, width, height, maxval; '#' starts a comment
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic == b"P5":
        pos += 1                                             # a single whitespace byte ends the header
        dtype = np.dtype(">u2") if maxval > 255 else np.uint8
        img = np.frombuffer(data, dtype=dtype, count=w * h, offset=pos).reshape(h, w)
    elif magic == b"P2":
        img = np.array(data[pos:].split()[:w * h], dtype=float).reshape(h, w)
    else:
        raise ValueError("%s: not a PGM image (P2 or P5)" % path)
    return img.astype(float) * (255.0 / maxval)


def _read_image(path):
    if path.lower().endswith(".pgm"):
        return _read_pgm(path)
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("reading %s needs Pillow: pip install pillow (PGM maps need nothing)" % path) from exc
    img = np.asarray(Image.open(path).convert("L"), float)
    return img


def load_ros_map(yaml_path, unknown="solid"):
    """Read a ROS map (a map_server YAML file and its PGM or PNG image).

    Parameters
    ----------
    yaml_path : str
        Path of the YAML file.
    unknown : {"solid", "free"}, optional
        How the pixels of unknown occupancy are read.

    Returns
    -------
    occ : ndarray of uint8, shape (Ny, Nx)
        Occupancy grid, rows along y, 1 = solid. The image's top row is the largest y, so it is flipped.
    cell : float
        Resolution of the map, m.
    origin : (float, float)
        World position of the lower-left corner of the lower-left pixel (the YAML origin), m.

    Raises
    ------
    ValueError
        If the YAML file has no image, resolution or origin, if the origin is not [x, y] or [x, y, yaw] of finite
        numbers or is rotated (yaw != 0), if a .pgm image is not a PGM (P2 or P5), or if unknown is neither "solid"
        nor "free".
    ImportError
        If the image is not a PGM and Pillow is not installed.
    OSError
        If a file cannot be read.

    Notes
    -----
    The pixel values are converted like the trinary mode of map_server: p = (255 - v) / 255 (v / 255 with
    negate: 1), occupied if p > occupied_thresh, free if p < free_thresh, unknown otherwise; mode "raw" takes
    v / 100 as p, and values above 100 are unknown.
    """
    meta = _parse_map_yaml(yaml_path)
    origin = meta["origin"]
    if len(origin) > 2 and abs(origin[2]) > 1e-9:
        raise ValueError("%s: rotated map origins (yaw %.3g) are not supported" % (yaml_path, origin[2]))
    img_path = meta["image"]
    if not os.path.isabs(img_path):
        img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
    v = _read_image(img_path)
    occ_t, free_t = float(meta.get("occupied_thresh", 0.65)), float(meta.get("free_thresh", 0.196))
    if str(meta.get("mode", "trinary")) == "raw":
        p = v / 100.0
        known = v <= 100
    else:
        p = v / 255.0 if int(meta.get("negate", 0)) else (255.0 - v) / 255.0
        known = np.ones(v.shape, bool)
    occupied = known & (p > occ_t)
    free = known & (p < free_t)
    if unknown not in ("solid", "free"):
        raise ValueError("unknown must be 'solid' or 'free'")
    occ = ~free if unknown == "solid" else occupied
    return occ[::-1].astype(np.uint8), float(meta["resolution"]), (float(origin[0]), float(origin[1]))


def coarsen(occ, cell, new_cell):
    """Resample an occupancy grid to a coarser cell.

    A coarse cell is solid when any of its fine cells is, so that walls stay closed. The grid corner stays in place:
    the grid is padded with solid cells to a multiple of the factor at the top and right.

    Parameters
    ----------
    occ : array_like, shape (Ny, Nx)
        Occupancy grid, 1 = solid.
    cell : float
        Cell size of occ, m.
    new_cell : float
        Coarser cell size, m, an integer multiple of cell.

    Returns
    -------
    occ : ndarray of uint8
        The coarse grid.
    new_cell : float
        Its cell size, m.

    Raises
    ------
    ValueError
        If new_cell is not an integer multiple of cell.
    """
    occ = np.asarray(occ)
    f = new_cell / cell
    fi = int(round(f))
    if fi < 1 or abs(f - fi) > 1e-6:
        raise ValueError("the new cell (%g m) must be an integer multiple of the map cell (%g m)" % (new_cell, cell))
    if fi == 1:
        return np.asarray(occ, np.uint8), cell
    H, W = occ.shape
    Hp, Wp = -(-H // fi) * fi, -(-W // fi) * fi
    pad = np.ones((Hp, Wp), np.uint8)
    pad[:H, :W] = occ
    out = pad.reshape(Hp // fi, fi, Wp // fi, fi).max(axis=(1, 3))
    return out.astype(np.uint8), fi * cell


def rasterize_segments(segments, cell=0.2, thickness=0.2, margin=0.4, fill_outside=True):
    """Occupancy grid of straight walls.

    Parameters
    ----------
    segments : array_like, shape (W, 4) or (W, 5)
        Walls (x0, y0, x1, y1) or (x0, y0, x1, y1, thickness), world frame, m.
    cell : float, optional
        Cell size, m. The grid corner lies on a multiple of the cell.
    thickness : float, optional
        Thickness of the walls given without one, m.
    margin : float, optional
        Space around the walls in the grid, m.
    fill_outside : bool, optional
        Make the free space connected to the grid border (outside the building) solid, so that only the enclosed
        rooms remain.

    Returns
    -------
    occ : ndarray of uint8, shape (Ny, Nx)
        Occupancy grid, rows along y, 1 = solid.
    origin : (float, float)
        World (x, y) of the grid corner, m.

    Raises
    ------
    ValueError
        If the segments have the wrong shape, or with fill_outside if the walls enclose no free space.

    Notes
    -----
    A cell is solid when its centre lies inside the wall rectangle: the segment widened to the thickness (at least
    one cell) and extended by half of that at both ends, so that walls meeting at a corner close. The intervals are
    half-open, so a centre on the edge of the rectangle counts on one side only; how many rows a wall covers depends
    on where it lies against the grid. The end points are first put in a fixed order (increasing x; decreasing y for a
    wall along y), so the grid does not depend on the order in which they are given: a wall one cell thick on a grid
    line covers the row below it or the column left of it. Walls are thus snapped to the grid: oblique walls become
    staircases with a convex corner at every step, which the engine treats as diffracting edges.
    """
    seg = np.atleast_2d(np.asarray(segments, float))
    if seg.shape[1] == 4:
        seg = np.hstack([seg, np.full((len(seg), 1), thickness)])
    if seg.shape[1] != 5:
        raise ValueError("segments must be rows (x0, y0, x1, y1) or (x0, y0, x1, y1, thickness)")
    ext = np.max(np.maximum(seg[:, 4], cell)) / 2 + margin
    lo = np.floor((np.minimum(seg[:, [0, 1]], seg[:, [2, 3]]).min(0) - ext) / cell) * cell
    hi = np.ceil((np.maximum(seg[:, [0, 1]], seg[:, [2, 3]]).max(0) + ext) / cell) * cell
    nx, ny = int(round((hi[0] - lo[0]) / cell)), int(round((hi[1] - lo[1]) / cell))
    xc = lo[0] + (np.arange(nx) + 0.5) * cell
    yc = lo[1] + (np.arange(ny) + 0.5) * cell
    X, Y = np.meshgrid(xc, yc)
    occ = np.zeros((ny, nx), bool)
    eps = 1e-9
    for x0, y0, x1, y1, t in seg:
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-12:
            continue
        dx = x1 - x0                                   # exactly -dx for the other order
        if dx < -1e-12 or (abs(dx) <= 1e-12 and y1 > y0):
            x0, y0, x1, y1 = x1, y1, x0, y0
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        half = max(t, cell) / 2
        along = (X - x0) * ux + (Y - y0) * uy
        perp = (X - x0) * -uy + (Y - y0) * ux
        occ |= ((along >= -half - eps) & (along < L + half - eps) & (perp >= -half - eps) & (perp < half - eps))
    occ = occ.astype(np.uint8)
    if fill_outside:
        lab, _ = ndimage.label(occ == 0)
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        occ[np.isin(lab, border[border > 0])] = 1
        if not np.any(occ == 0):
            raise ValueError("no enclosed free space: the walls do not close a room (use fill_outside=False)")
    return occ, (float(lo[0]), float(lo[1]))
