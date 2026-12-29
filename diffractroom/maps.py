"""Floor plans from images, ROS maps, triangle meshes and wall segments."""
import math
import os
import re
from bisect import bisect_left
from itertools import combinations, islice

import numpy as np
from scipy import ndimage

from .geometry import Geometry, ON_WALL, _wall_distance


_QUOTED = r"""("(?:\\.|[^"\\])*"|'(?:''|[^'])*')"""


def _map_lines(fh):
    """Yield top-level fields from block or flow style ROS map metadata."""
    rows = []
    for line in fh:
        line = re.sub(_QUOTED + r"|(?<!\S)#.*", r"\1", line).rstrip()
        if line and line.strip() not in ("---", "..."):
            rows.append(line)
    if not rows or not rows[0].lstrip().startswith("{"):
        lines = iter(rows)
        for line in lines:
            if re.match(r"""^['"]?origin['"]?\s*:\s*\[""", line) and "]" not in line:
                parts = [line]
                for part in lines:
                    parts.append(part.strip())
                    if "]" in part:
                        break
                line = " ".join(parts)
            yield line
        return

    text = " ".join(rows).strip()
    if not text.endswith("}"):
        raise ValueError(f"{fh.name}: unterminated map metadata")
    body = text[1:-1]
    start, stack = 0, []
    for match in re.finditer(_QUOTED + r"|[][{},]", body):
        token = match[0]
        if token in ("[", "{"):
            stack.append("]" if token == "[" else "}")
        elif token in ("]", "}"):
            if not stack or token != stack.pop():
                raise ValueError(f"{fh.name}: unexpected '{token}' in map metadata")
        elif token == "," and not stack:
            yield body[start:match.start()].strip()
            start = match.end()
    if stack:
        raise ValueError(f"{fh.name}: missing '{stack[-1]}' in map metadata")
    yield body[start:].strip()


def _parse_map_yaml(path):
    """Read ROS map fields and the origin as a flow sequence or block list."""
    out, block = {}, None
    with open(path, encoding="utf-8-sig") as fh:
        for line in _map_lines(fh):
            text = line.strip()
            if not text:
                continue
            if block is not None and text.startswith("-"):
                if block == "origin":
                    out[block].append(_number(path, block, text[1:]))
                continue
            if line[0] in " \t" or ":" not in text:
                continue
            key, val = (s.strip() for s in text.split(":", 1))
            key = key.strip("'\"")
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
                if not items[-1].strip():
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


def _size(name, value, *, allow_zero=False):
    """A finite length in metres."""
    value = float(value)
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError("%s must be finite and %s" % (name, "nonnegative" if allow_zero else "positive"))
    return value


def _read_pgm(path):
    """Binary (P5) or ASCII (P2) PGM samples and the maximum value declared in the header."""
    with open(path, "rb") as fh:
        data = fh.read()
    tokens = (m for m in re.finditer(rb"#[^\r\n]*|[^\s#]+", data) if not m[0].startswith(b"#"))
    header = list(islice(tokens, 4))
    if len(header) != 4 or not all(m[0].isdigit() for m in header[1:]):
        raise ValueError("%s: invalid or incomplete PGM header" % path)
    magic, pos = header[0][0], header[-1].end()
    w, h, maxval = (int(m[0]) for m in header[1:])
    if not w or not h or not 1 <= maxval <= 65535:
        raise ValueError("%s: invalid PGM dimensions or maximum value" % path)
    if magic == b"P5":
        # Only the separator belongs to the header. The first pixel may itself be whitespace or '#'.
        if not data[pos:pos + 1].isspace():
            raise ValueError("%s: missing PGM raster separator" % path)
        pos += 2 if data.startswith(b"\r\n", pos) else 1
        dtype = np.dtype(">u2" if maxval > 255 else "u1")
        if len(data) - pos < w * h * dtype.itemsize:
            raise ValueError("%s: incomplete PGM raster" % path)
        img = np.frombuffer(data, dtype=dtype, count=w * h, offset=pos).reshape(h, w)
    elif magic == b"P2":
        pixels = re.sub(rb"#[^\r\n]*", b"", data[pos:]).split()
        if len(pixels) != w * h or not all(p.isdigit() for p in pixels):
            raise ValueError("%s: invalid PGM raster" % path)
        img = np.asarray(pixels, float).reshape(h, w)
    else:
        raise ValueError("%s: not a PGM image (P2 or P5)" % path)
    if img.max() > maxval:
        raise ValueError("%s: PGM pixel exceeds the maximum value" % path)
    return img, maxval


def _read_image(path, *, with_alpha=False):
    """Grayscale samples, full scale and optional opacity in [0, 1], in image row order."""
    if os.fsdecode(path).lower().endswith(".pgm"):
        pixels, maximum = _read_pgm(path)
        return pixels, maximum, None
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("reading %s needs Pillow: pip install pillow (PGM maps need nothing)" % path) from exc
    with Image.open(path) as image:
        alpha = None
        if image.format == "PNG" and image.mode in ("I", "I;16"):
            pixels = np.asarray(image)
            if with_alpha and "transparency" in image.info:
                alpha = pixels != image.info["transparency"]
            return pixels, 65535, alpha
        if with_alpha and ("A" in image.getbands() or "transparency" in image.info):
            image = image.convert("RGBA")
            alpha = np.asarray(image.getchannel("A")) / 255.0
        return np.asarray(image.convert("L")), 255, alpha


def load_floorplan_image(path, *, threshold=0.5, invert=False):
    """Convert a floor-plan image to an occupancy grid, with dark walls on a light floor by default.

    Parameters
    ----------
    path : str or path-like
        PNG or PGM (P2 or P5) image. Grayscale samples can be up to 16 bits.
    threshold : float, optional
        Brightness cutoff in [0, 1], from black to white. Values strictly below the cutoff are walls.
    invert : bool, optional
        Reverse brightness before thresholding, for light walls on a dark floor.

    Returns
    -------
    occ : ndarray of uint8, shape (Ny, Nx)
        One cell per pixel, 1 for walls and 0 for free space. Row zero is the bottom image row.

    Raises
    ------
    ValueError
        If threshold is outside [0, 1] or nonfinite, invert is not boolean or the PGM is malformed.
    ImportError
        If a non-PGM image needs Pillow and it is not installed.
    OSError
        If the file cannot be read.

    Notes
    -----
    Color images use Pillow's grayscale conversion. Transparent pixels are free space.
    Partial opacity blends the pixel with the floor color before thresholding.
    """
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("threshold must be a number between 0 and 1") from None
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be a number between 0 and 1")
    if not isinstance(invert, (bool, np.bool_)):
        raise ValueError("invert must be True or False")
    pixels, maximum, alpha = _read_image(path, with_alpha=True)
    brightness = (maximum - pixels if invert else pixels) / maximum
    if alpha is not None:
        brightness = (1.0 - alpha) + alpha * brightness
    return (brightness[::-1] < threshold).astype(np.uint8)


def load_ros_map(yaml_path, unknown="solid", *, return_yaw=False):
    """Read a ROS map (a map_server YAML file and its PGM or PNG image).

    Parameters
    ----------
    yaml_path : str
        Path of the YAML file.
    unknown : {"solid", "free"}, optional
        How the pixels of unknown occupancy are read.
    return_yaw : bool, optional
        Return the map rotation as a fourth value. Required for rotated maps.

    Returns
    -------
    occ : ndarray of uint8, shape (Ny, Nx)
        Occupancy grid, rows along y, 1 = solid. The image's top row is the largest y, so it is flipped.
    cell : float
        Resolution of the map, m.
    origin : (float, float)
        World position of the lower-left corner of the lower-left pixel (the YAML origin), m.
    yaw : float
        Counterclockwise angle in radians from world +x to grid +x, if requested.

    Raises
    ------
    ValueError
        If the YAML file has no image, resolution or origin, if the origin is not [x, y] or [x, y, yaw] of finite
        numbers or is rotated without return_yaw, if the resolution is not positive and finite, the occupancy thresholds
        do not satisfy 0 <= free < occupied <= 1, negate is invalid, the PGM is malformed or unknown is neither
        "solid" nor "free".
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
    if unknown not in ("solid", "free"):
        raise ValueError("unknown must be 'solid' or 'free'")
    meta = _parse_map_yaml(yaml_path)
    cell = _size("resolution", meta["resolution"])
    occ_t, free_t = float(meta.get("occupied_thresh", 0.65)), float(meta.get("free_thresh", 0.196))
    if not 0 <= free_t < occ_t <= 1:
        raise ValueError("%s: expected 0 <= free_thresh < occupied_thresh <= 1" % yaml_path)
    negate = meta.get("negate", 0)
    if isinstance(negate, str):
        negate = {"true": 1, "false": 0}.get(negate.lower())
    if negate not in (0, 1):
        raise ValueError("%s: negate must be 0 or 1" % yaml_path)
    origin = meta["origin"]
    yaw = float(origin[2]) if len(origin) > 2 else 0.
    if not isinstance(return_yaw, (bool, np.bool_)):
        raise ValueError("return_yaw must be True or False")
    if not return_yaw and abs(yaw) > 1e-9:
        raise ValueError(f"{yaml_path}: rotated map origins require return_yaw=True")
    img_path = meta["image"]
    if not os.path.isabs(img_path):
        img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
    pixels, maximum, _ = _read_image(img_path)
    v = pixels * (255.0 / maximum)
    if str(meta.get("mode", "trinary")) == "raw":
        p = v / 100.0
        known = v <= 100
    else:
        p = v / 255.0 if negate else (255.0 - v) / 255.0
        known = np.ones(v.shape, bool)
    occupied = known & (p > occ_t)
    free = known & (p < free_t)
    occ = ~free if unknown == "solid" else occupied
    result = occ[::-1].astype(np.uint8), cell, (float(origin[0]), float(origin[1]))
    return (*result, yaw) if return_yaw else result


def _occupancy(occ):
    grid = np.asarray(occ)
    if grid.ndim != 2 or not grid.size or grid.dtype.kind not in "buif" or not np.isfinite(grid).all():
        raise ValueError("occ must be a nonempty 2D grid of finite numbers")
    return grid


def _cell_step(cell, new_cell):
    new_cell = _size("new_cell", new_cell)
    ratio = new_cell / cell
    step = round(ratio) if math.isfinite(ratio) else 0
    if step < 1 or abs(ratio - step) > 1e-6:
        raise ValueError("the new cell (%g m) must be an integer multiple of the map cell (%g m)" % (new_cell, cell))
    return step


def coarsen(occ, cell, new_cell):
    """Resample an occupancy grid to a coarser cell.

    A coarse cell is solid when any of its fine cells is, so that walls stay closed. The grid corner stays in place:
    the grid is padded with solid cells to a multiple of the factor at the top and right.

    Parameters
    ----------
    occ : array_like, shape (Ny, Nx)
        Occupancy grid, nonzero = solid.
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
        If the grid is empty, nonfinite or not two-dimensional, either size is not positive and finite,
        or new_cell is not an integer multiple of cell.
    """
    occ = _occupancy(occ)
    cell = _size("cell", cell)
    fi = _cell_step(cell, new_cell)
    if fi == 1:
        return (occ != 0).astype(np.uint8), cell
    H, W = occ.shape
    h, w = H // fi, W // fi
    # Partial blocks touch the solid padding. Only complete blocks need reducing.
    out = np.ones((-(-H // fi), -(-W // fi)), np.uint8)
    if h and w:
        out[:h, :w] = occ[:h * fi, :w * fi].reshape(h, fi, w, fi).any(axis=(1, 3))
    return out, fi * cell


def _region_changes(original, coarse, step, row=0, col=0):
    """Count original floor regions split or removed by fixed-grid coarsening."""
    before, count = ndimage.label(original == 0)
    after, remaining = ndimage.label(coarse == 0)
    # Each free block lies wholly inside a single original region.
    parent = np.zeros(remaining + 1, np.intp)
    parent[after] = before[row::step, col::step]
    pieces = np.bincount(parent[1:], minlength=count + 1)[1:]
    return np.count_nonzero(pieces > 1), np.count_nonzero(pieces == 0)


def _block_hits(mask, step, outside):
    """All grid alignments, indexed by block row, row offset, block column and column offset."""
    h, w = mask.shape
    # Include partial blocks below and to the left when testing the image boundary.
    padded = np.pad(mask, ((step, -h % step), (step, -w % step)), constant_values=outside)
    hits = ndimage.maximum_filter(padded, step, origin=-(step // 2), mode="constant", cval=outside)
    return hits.reshape(hits.shape[0] // step, step, -1, step)


def _positions(points, name):
    message = f"{name} needs at least two finite (x, y) positions"
    try:
        if np.iscomplexobj(points):
            raise ValueError
        points = np.asarray(points, float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError(message)
    return points


def _routes(route, radius):
    """Accept one polyline or a sequence of polylines with different lengths."""
    try:
        single = np.ndim(route[0]) == 1
    except (TypeError, IndexError, KeyError, ValueError):
        raise ValueError("keep_route needs at least one route of (x, y) positions") from None
    paths = [_positions(p, "keep_route") for p in ((route,) if single else route)]
    try:
        if np.iscomplexobj(radius):
            raise ValueError
        radii = np.asarray(radius, float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("route_radius must be a number or one number per route") from None
    if radii.ndim == 0:
        radii = np.full(len(paths), float(radii))
    if radii.shape != (len(paths),):
        raise ValueError("route_radius must be a scalar or contain one radius per route")
    if not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("route_radius must be finite and nonnegative")
    return paths, radii


def _route_mask(shape, cell, origin, route, radius, required=None):
    """Mark every closed pixel touched by a disc swept along the route."""
    xy = (_positions(route, "keep_route") - origin) / cell
    # Include tangencies when subtracting a large world origin loses precision.
    tol = 8 * np.finfo(float).eps * max(max(shape), np.max(np.abs(origin)) / cell)
    r = max(radius, ON_WALL) / cell + tol
    if np.any(xy <= r) or np.any(xy >= np.array(shape[::-1]) - r):
        raise ValueError("keep_route touches or leaves the input map boundary")
    if required is None:
        required = np.zeros(shape, bool)
    for a, b in zip(xy, xy[1:]):
        if a[1] > b[1]:
            a, b = b, a
        rows = np.arange(math.ceil(a[1] - r - 1), math.floor(b[1] + r) + 1)
        left, right = np.full(len(rows), np.inf), np.full(len(rows), -np.inf)
        # In each row, the swept interval ends on an end cap or a parallel side.
        for x, y in (a, b):
            gap = np.maximum(0., np.maximum(rows - y, y - rows - 1))
            inside = gap <= r
            width = np.sqrt(np.maximum(0., r * r - gap * gap))
            left[inside] = np.minimum(left[inside], x - width[inside])
            right[inside] = np.maximum(right[inside], x + width[inside])
        dx, dy = b - a
        if dy:
            normal = np.array([-dy, dx]) * (r / math.hypot(dx, dy))
            for x, y in (a + normal, a - normal):
                inside = (rows <= y + dy) & (rows + 1 >= y)
                ends = np.array([rows[inside], rows[inside] + 1])
                xx = x + dx * np.clip((ends - y) / dy, 0., 1.)
                left[inside] = np.minimum(left[inside], xx.min(axis=0))
                right[inside] = np.maximum(right[inside], xx.max(axis=0))
        for y, lo, hi in zip(rows, left, right, strict=True):
            required[y, math.ceil(lo - 1):math.floor(hi) + 1] = True
    return required


def _detour_check(wall, cell, origin, points, tolerance):
    """Compare horizontal shortest paths against the input map for each pair."""
    original = Geometry(wall, cell)
    positions = np.unique(points, axis=0)
    xy = positions - origin
    limits = {}

    def accepts(candidate, spacing, corner):
        fitted = Geometry(candidate, spacing)
        uv = positions - corner
        for i, j in combinations(range(len(positions)), 2):
            if (i, j) not in limits:
                distance, _ = original.shortest_path(xy[i], xy[j])
                if not math.isfinite(distance):
                    raise ValueError("no path between keep_connected positions on the input map")
                limits[i, j] = distance + tolerance
            distance, _ = fitted.shortest_path(uv[i], uv[j])
            if distance > limits[i, j] + 1e-9:
                return False
        return True

    return accepts


def _connected_blocks(occ, cell, step, origin, points, route=None, radius=0., max_detour=None):
    """First conservative alignment preserving the requested connections and straight moves."""
    return _aligned_grid(occ, cell, [step], origin, points, route, radius, max_detour)[:3]


def _candidate_steps(cell, sizes):
    sizes = np.asarray(sizes)
    if sizes.ndim != 1 or not len(sizes) or sizes.dtype.kind not in "iuf":
        raise ValueError("cell must be a nonempty sequence of positive cell sizes")
    return sorted({_cell_step(cell, size) for size in sizes}, reverse=True)


def _aligned_grid(occ, cell, steps, origin, points, route, radius, max_detour):
    """Try each spacing in order, sharing the input map constraints across alignments."""
    if points is not None:
        points = _positions(points, "keep_connected")
    endpoints = points
    required = None
    if route is not None:
        paths, radii = _routes(route, radius)
        for path, r in zip(paths, radii, strict=True):
            required = _route_mask(occ.shape, cell, origin, path, r, required)
        if np.any(required & (occ != 0)):
            raise ValueError("keep_route intersects a wall in the input map")
        if points is not None:
            points = np.vstack((points, [path[0] for path in paths]))

    def connected(wall, spacing, corner):
        if points is None:
            return True
        xy = points - corner
        if not np.all((xy >= 0) & (xy < np.array(wall.shape[::-1]) * spacing)):
            return False
        if any(_wall_distance(wall, spacing, x, y, ON_WALL) < ON_WALL for x, y in xy):
            return False
        x, y = np.floor(xy / spacing).astype(int).T
        labels, _ = ndimage.label(~wall)
        ids = labels[y, x]
        return ids[0] != 0 and np.all(ids == ids[0])

    wall = occ != 0
    if not connected(wall, cell, origin):
        raise ValueError("keep_connected positions must lie in one free region of the input map")
    check = None
    for step in steps:
        if step == 1:
            return occ, 0, 0, step
        if step > min(wall.shape):
            continue
        blocked = _block_hits(wall, step, True)
        available = (~blocked).any(axis=(0, 2))
        if required is not None:
            available &= ~(blocked & _block_hits(required, step, False)).any(axis=(0, 2))
        for row, col in np.argwhere(available):
            h = (wall.shape[0] - row + step - 1) // step
            w = (wall.shape[1] - col + step - 1) // step
            candidate = blocked[1:1 + h, row, 1:1 + w, col]
            corner = np.asarray(origin) + cell * np.array([col, row])
            if not connected(candidate, step * cell, corner):
                continue
            if max_detour is not None and check is None:
                check = _detour_check(wall, cell, origin, endpoints, max_detour)
            if check is None or check(candidate, step * cell, corner):
                return candidate.astype(np.uint8), int(row), int(col), step
    goal = "preserves the route" if required is not None else "keeps the positions connected"
    if max_detour is not None:
        goal += f" and meets max_detour={max_detour:g} m"
    sizes = " or ".join(f"{s * cell:g} m" for s in steps)
    raise ValueError(f"no alignment at {sizes} {goal}. Use a finer grid.")


def _wall_count(occ):
    """Diagonally touching solids belong to the same barrier, including the exterior."""
    return ndimage.label(np.pad(occ, 1, constant_values=True), np.ones((3, 3), bool))[1]


def _corner_offsets(wall):
    """Vertex coordinates and directions in which the adjacent solid cell expands."""
    occ = wall.view(np.uint8)
    solid = occ[:-1, :-1] + occ[:-1, 1:] + occ[1:, :-1] + occ[1:, 1:]
    i, j = np.nonzero(solid == 1)
    return ((i + 1, wall[i, j] | wall[i, j + 1]), (j + 1, wall[i, j] | wall[i + 1, j]))


def _corner_cost(vertices, positive, step):
    """Sum squared shifts to the next outward grid line for each possible offset."""
    offsets = np.arange(step)
    cost = np.zeros(step)
    for sign, select in ((1, positive), (-1, ~positive)):
        counts = np.bincount(vertices[select] % step)
        for start in np.flatnonzero(counts):
            cost += counts[start] * ((sign * (offsets - start)) % step) ** 2
    return cost


def _fit_blocks(wall, labels, regions, barriers, corners, step):
    blocked = _block_hits(wall, step, True)
    area = (~blocked).sum(axis=(0, 2))
    if step > 2:
        # Retain the interior of every open square wider than a block.
        radius = step // 2
        interior = ~ndimage.maximum_filter(wall, 2 * radius + 1, mode="constant", cval=True)
        lost = (blocked & _block_hits(interior, step, False)).any(axis=(0, 2))
        area[lost] = 0
    offsets = np.flatnonzero(area >= regions)
    if not len(offsets):
        return None
    rows, cols = divmod(offsets, step)
    displacement = _corner_cost(*corners[0], step)[rows] + _corner_cost(*corners[1], step)[cols]
    for index in offsets[np.lexsort((-area.ravel()[offsets], displacement))]:
        i, j = divmod(int(index), step)
        original = labels[i::step, j::step]
        h, w = original.shape
        candidate = blocked[1:1 + h, i, 1:1 + w, j]
        if ndimage.label(~candidate)[1] != regions:
            continue
        # A split in one room can otherwise hide the disappearance of another.
        if regions > 1 and np.unique(original[~candidate]).size != regions:
            continue
        if barriers == 1 or _wall_count(candidate) == barriers:
            return candidate.astype(np.uint8), i, j
    return None


def _exact_blocks(wall, limit):
    """Every wall coordinate on an axis must have the same remainder modulo the step."""
    padded = np.pad(wall, 1, constant_values=True)
    rows = np.flatnonzero(np.any(padded[1:] != padded[:-1], axis=1))
    cols = np.flatnonzero(np.any(padded[:, 1:] != padded[:, :-1], axis=0))
    period = math.gcd(np.gcd.reduce(np.diff(rows)), np.gcd.reduce(np.diff(cols)))
    step = min(period, limit)
    while period % step:
        step -= 1
    i, j = int(rows[0]) % step, int(cols[0]) % step
    return wall[i::step, j::step].astype(np.uint8), step, i, j


def fit_grid(occ, cell, max_cell, *, origin=(0., 0.), allow_shrink=False):
    """Fit the coarsest square grid that preserves the wall coordinates up to max_cell.

    Parameters
    ----------
    occ : array_like, shape (Ny, Nx)
        Nonzero cells are solid. Row zero is at the bottom.
    cell : float
        Input pixel size in metres.
    max_cell : float
        Upper bound on the output cell size in metres, at least the input size.
    origin : array_like, shape (2,), optional
        World coordinates of the lower left grid corner in metres.
    allow_shrink : bool, optional
        Allow walls to expand into free space. This can change visibility and sound pressure.

    Returns
    -------
    grid, size, origin : ndarray, float, tuple
        Occupancy, actual cell size and lower left corner in world coordinates.
        The grid lines can shift. Use all three values together.

    Notes
    -----
    By default, every wall stays on its original grid line in world coordinates.
    The input resolution is retained if no coarser grid can represent all walls.

    With allow_shrink=True, a free block must contain only free pixels. Each connected
    floor region must stay connected and separate walls must stay separate. The fit
    protects pixels farther than half a block from walls and the image boundary in
    chessboard distance. It favours small shifts of convex corners, breaking ties by
    free area. If no alignment fits, it halves the block size, rounding up, until it
    finds a fit or reaches the original pixels. Check positions at the final scale.
    """
    cell, max_cell = _size("cell", cell), _size("max_cell", max_cell)
    origin = np.asarray(origin, float)
    if origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("origin must be two finite coordinates in metres")
    if max_cell < cell:
        raise ValueError("max_cell must be at least the input cell size")
    if not isinstance(allow_shrink, (bool, np.bool_)):
        raise ValueError("allow_shrink must be True or False")
    grid = _occupancy(occ)
    wall = grid != 0
    if wall.all():
        raise ValueError("the grid contains no free cells")
    x, y = map(float, origin)
    ratio = min(min(grid.shape), max_cell / cell)
    step = math.floor(math.nextafter(ratio, math.inf))
    if step > 1:
        if not allow_shrink:
            candidate, step, i, j = _exact_blocks(wall, step)
            return candidate, step * cell, (x + j * cell, y + i * cell)
        labels, regions = ndimage.label(~wall)
        barriers = _wall_count(wall)
        corners = _corner_offsets(wall)
        while step > 1:
            match = _fit_blocks(wall, labels, regions, barriers, corners, step)
            if match is not None:
                candidate, i, j = match
                return candidate, step * cell, (x + j * cell, y + i * cell)
            step = (step + 1) // 2
    return wall.astype(np.uint8), cell, (x, y)


def _mesh_arrays(vertices, faces):
    if np.iscomplexobj(vertices):
        raise ValueError("vertices must have real coordinates")
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices must be finite rows of (x, y, z)")
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValueError("faces must be rows of three integer vertex indices")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("face index outside the vertex array")
    return vertices, faces


def _triangle_hits(tri, origin, delta, tol):
    """First segment parameter in each triangle, including coplanar contact."""
    # Form the normal from the two shorter edges of a thin triangle.
    edges = np.roll(tri, -1, axis=1) - tri
    squared = np.einsum("ijk,ijk->ij", edges, edges)
    longest = np.argmax(squared, axis=1)
    rows = np.arange(len(tri))
    normal = np.cross(edges[rows, (longest + 1) % 3], edges[rows, (longest + 2) % 3])
    scale = np.linalg.norm(normal, axis=1)
    tri = tri - origin
    base = tri[rows, (longest + 2) % 3]

    def side(p, v, direction, limit):
        value = np.einsum("ij,ij->i", p - v, direction)
        return np.where(np.abs(value) <= limit, 0., value)

    sa = side(0., base, normal, tol * scale)
    sb = side(delta, base, normal, tol * scale)
    valid = scale > 16 * np.finfo(float).eps * squared[rows, longest]
    valid &= ((sa <= 0) | (sb <= 0)) & ((sa >= 0) | (sb >= 0))
    in_plane = (sa == 0) & (sb == 0)
    t = np.divide(sa, sa - sb, out=np.zeros_like(sa), where=valid & ~in_plane)
    p = t[:, None] * delta
    # A transverse crossing leaves one point. A coplanar segment still needs
    # clipping against all three edges.
    q = np.where(in_plane[:, None], delta, p)
    start = t
    stop = np.where(in_plane, 1., t)
    for k in range(3):
        v = tri[:, k]
        inward = np.cross(normal, edges[:, k])
        limit = tol * np.linalg.norm(inward, axis=1)
        u = side(p, v, inward, limit)
        w = side(q, v, inward, limit)
        valid &= (u >= 0) | (w >= 0)
        edge = np.divide(u, u - w, out=np.zeros_like(u), where=(u < 0) != (w < 0))
        start = np.where(u < 0, np.maximum(start, edge), start)
        stop = np.where(w < 0, np.minimum(stop, edge), stop)
    return np.where(valid & (start <= stop + 16 * np.finfo(float).eps), start, np.inf)


def _mesh_boxes(vertices, faces, scale):
    """Group adjacent triangle boxes in Morton order, then merge neighbouring groups."""
    count = len(faces)
    low = np.empty((count, 3))
    high = np.empty_like(low)
    centres = np.empty_like(low)
    for i in range(0, count, 65536):
        s = slice(i, i + 65536)
        tri = vertices[faces[s]]
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        centres[s] = lo + .5 * (hi - lo)
        # Expanding each side by the contact tolerance scales the triangle about its incentre.
        # Diameter / inradius is bounded by 3 * diagonal**2 / (2 * area).
        a = tri[:, 1] - tri[:, 0]
        b = tri[:, 2] - tri[:, 0]
        twice_area = np.linalg.norm(np.cross(a, b), axis=1)
        span = np.sum((hi - lo) ** 2, axis=1)
        ratio = np.divide(span, twice_area, out=np.zeros_like(span), where=twice_area > 0.)
        pad = 128 * np.finfo(float).eps * scale * (1 + 3 * ratio)
        low[s], high[s] = lo - pad[:, None], hi + pad[:, None]

    def spread(x):
        """Leave two bits between successive bits of a ten-bit coordinate."""
        x = (x | x << 16) & 0x030000ff
        x = (x | x << 8) & 0x0300f00f
        x = (x | x << 4) & 0x030c30c3
        return (x | x << 2) & 0x09249249

    centres -= centres.min(axis=0)
    size = centres.max(axis=0)
    centres /= np.where(size > 0, size, 1.)
    x, y, z = (1023 * centres).astype(np.uint32).T
    order = np.argsort(spread(x) | spread(y) << 1 | spread(z) << 2, kind="stable")
    start = np.arange(0, count, 4)
    low = np.minimum.reduceat(low[order], start, axis=0)
    high = np.maximum.reduceat(high[order], start, axis=0)
    levels = [(low, high)]
    while len(low) > 1:
        start = np.arange(0, len(low), 2)
        low = np.minimum.reduceat(low, start, axis=0)
        high = np.maximum.reduceat(high, start, axis=0)
        levels.append((low, high))
    return order, levels[::-1]


def _box_hits(low, high, start, delta):
    """Clip the segment parameter to the three slabs, including parallel contact."""
    near, far = 0., 1.
    with np.errstate(over="ignore"):
        for j in range(3):
            u, v, d = low[:, j] - start[:, j], high[:, j] - start[:, j], delta[:, j]
            a = np.divide(u, d, out=np.where(u <= 0, -np.inf, np.inf), where=d != 0)
            b = np.divide(v, d, out=np.where(v >= 0, np.inf, -np.inf), where=d != 0)
            near = np.maximum(near, np.where(d < 0, b, a))
            far = np.minimum(far, np.where(d < 0, a, b))
    return near <= far


def _mesh_candidates(order, levels, start, delta):
    """Return segment and face indices, or None to retry with fewer segments."""
    rays = np.arange(len(start))
    nodes = np.zeros(len(start), np.intp)
    for i, (low, high) in enumerate(levels):
        if i:
            rays = rays.repeat(2)
            nodes = (2 * nodes[:, None] + np.arange(2)).ravel()
            if len(low) % 2:
                valid = nodes < len(low)
                rays, nodes = rays[valid], nodes[valid]
        hit = _box_hits(low[nodes], high[nodes], start[rays], delta[rays])
        rays, nodes = rays[hit], nodes[hit]
        if not len(nodes):
            break
        if len(nodes) > 16384:
            return None
    ids = (4 * nodes[:, None] + np.arange(4)).ravel()
    keep = ids < len(order)
    return rays.repeat(4)[keep], order[ids[keep]]


def _mesh_batch(vertices, faces, start, end):
    scale = max(1., *(np.abs(x).max() for x in (vertices, start, end)))
    order, levels = _mesh_boxes(vertices, faces, scale)
    delta = end - start
    length = np.fromiter((np.linalg.norm(v) for v in delta), float, count=len(delta))
    tol = 32 * np.finfo(float).eps * np.maximum(1., length)
    lower = np.minimum(start, end) - tol[:, None]
    upper = np.maximum(start, end) + tol[:, None]
    distance = np.full(len(start), np.inf)
    face = np.full(len(start), len(faces), dtype=np.intp)
    i, size = 0, 2048
    while i < len(start):
        stop = min(i + size, len(start))
        pairs = _mesh_candidates(order, levels, start[i:stop], delta[i:stop])
        if pairs is None:
            if stop - i > 1:
                size = (stop - i) // 2
                continue
            # A single segment exceeds the batch limit. Scan the remaining segments directly.
            distance[i:], face[i:] = _mesh_scan(vertices, faces, start[i:], end[i:])
            break
        else:
            r, ids = pairs
            r += i
            tri = vertices[faces[ids]]
            keep = ((tri.max(axis=1) >= lower[r]) & (tri.min(axis=1) <= upper[r])).all(axis=1)
            if keep.any():
                r, ids = r[keep], ids[keep]
                t = _triangle_hits(tri[keep], start[r, None, :], delta[r], tol[r])
                np.minimum.at(distance, r, t)
                tie = np.isfinite(t) & (t <= distance[r] + tol[r] / np.maximum(length[r], tol[r]))
                np.minimum.at(face, r[tie], ids[tie])
                hit = np.flatnonzero(np.isfinite(distance[i:stop])) + i
                distance[hit] *= length[hit]
        i, size = stop, min(2048, 2 * size)

    face[face == len(faces)] = -1
    return distance, face


def mesh_first_hit(vertices, faces, start, end):
    """Locate the first contact of each 3D segment with a triangle mesh.

    Parameters
    ----------
    vertices : array_like, shape (V, 3)
        Vertex coordinates in metres.
    faces : array_like of int, shape (F, 3)
        Zero-based vertex indices of each triangle.
    start, end : array_like, shape (..., 3)
        Segment endpoints in the same coordinates as the mesh. Leading
        dimensions broadcast, so one source can be paired with many receivers.

    Returns
    -------
    distance : float or ndarray
        Distance in metres from start to the first surface, or infinity for no hit.
    face : int or ndarray
        Index into faces, or -1 for no hit. Ties use the first face in input order.

    Notes
    -----
    Both sides of a triangle, its edges and the segment endpoints count.
    Zero-area triangles are ignored. The test detects surface contact only.
    It does not change the paths or pressure computed by a Room.
    """
    vertices, faces = _mesh_arrays(vertices, faces)
    if np.iscomplexobj(start) or np.iscomplexobj(end):
        raise ValueError("start and end must have real coordinates")
    a, b = np.asarray(start, float), np.asarray(end, float)
    if any(p.shape[-1:] != (3,) or not np.isfinite(p).all() for p in (a, b)):
        raise ValueError("start and end must be finite positions with three coordinates")
    a, b = np.broadcast_arrays(a, b)
    shape = a.shape[:-1]
    if len(faces) >= 2048 and a.size >= 3 * 32:
        length, face = _mesh_batch(vertices, faces, a.reshape(-1, 3), b.reshape(-1, 3))
        return length.reshape(shape), face.reshape(shape)
    return _mesh_scan(vertices, faces, a, b)


def _mesh_scan(vertices, faces, a, b):
    shape = a.shape[:-1]
    length = np.full(shape, np.inf)
    face = np.full(shape, -1, dtype=np.intp)
    tri = vertices[faces]
    low, high = tri.min(axis=1), tri.max(axis=1)
    for j, (p, q) in enumerate(zip(a.reshape(-1, 3), b.reshape(-1, 3), strict=True)):
        delta = q - p
        distance = np.linalg.norm(delta)
        tol = 32 * np.finfo(float).eps * max(1., distance)
        overlap = (high >= np.minimum(p, q) - tol) & (low <= np.maximum(p, q) + tol)
        ids = np.flatnonzero(overlap.all(axis=1))
        if len(ids):
            # Work relative to the start so a map offset cannot change the contact tolerance.
            t = _triangle_hits(tri[ids], p, delta, tol)
            first = t.min()
            if np.isfinite(first):
                length.flat[j] = first * distance
                face.flat[j] = ids[np.argmax(t <= first + tol / max(distance, tol))]
    return (length, face) if shape else (float(length), int(face))


def slice_mesh(vertices, faces, *, z):
    """Intersect a triangle mesh with a horizontal plane.

    Parameters
    ----------
    vertices : array_like, shape (V, 3)
        Vertex coordinates (x, y, z) in metres, with z pointing up.
    faces : array_like of int, shape (F, 3)
        Zero-based vertex indices of each triangle.
    z : float
        Height of the section in the same coordinates as the vertices.

    Returns
    -------
    ndarray, shape (N, 4)
        Segments (x0, y0, x1, y1) in metres for `Room.from_segments`. The
        result is empty if no triangle crosses the plane.

    Notes
    -----
    Each triangle contributes from its lowest vertex up to but excluding
    its highest vertex. Horizontal faces and isolated points are omitted.
    For a closed wall solid, pass its section to `Room.from_wall_outlines`.
    For a mesh of single wall surfaces, use `Room.from_segments` to give
    the walls a thickness. Both constructors extend walls to the ceiling.
    """
    vertices, faces = _mesh_arrays(vertices, faces)
    if np.ndim(z) != 0:
        raise ValueError("z must be a finite height")
    try:
        z = float(z)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("z must be a finite height") from None
    if not math.isfinite(z):
        raise ValueError("z must be a finite height")
    above = vertices[:, 2][faces] > z
    cut = above.any(axis=1) & ~above.all(axis=1)
    faces, above = faces[cut], above[cut]
    # Two triangles rising from the same horizontal edge touch the plane
    # without crossing it. Count each face once, regardless of winding.
    on = vertices[:, 2][faces] == z
    level = np.flatnonzero(on.sum(axis=1) == 2)
    if len(level):
        edge = vertices[faces[level][on[level]], :2].reshape(-1, 2, 2)
        opposite = vertices[faces[level][~on[level]]]
        a, b = edge[:, 0], edge[:, 1]
        swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
        edge[swap] = edge[swap, ::-1]
        pair = edge.reshape(-1, 4)
        _, first = np.unique(np.column_stack((pair, opposite)), axis=0, return_index=True)
        _, group, count = np.unique(pair[first], axis=0, return_inverse=True, return_counts=True)
        keep = np.ones(len(faces), bool)
        keep[level] = False
        keep[level[first[count[group.ravel()] == 1]]] = True
        faces, above = faces[keep], above[keep]
    # Each cut triangle has two crossing edges. Interpolate from the lower
    # vertex so shared edges give identical points for either winding.
    rows, cols = np.nonzero(above != np.roll(above, -1, axis=1))
    a, b = faces[rows, cols], faces[rows, (cols + 1) % 3]
    reverse = above[rows, cols]
    lo, hi = vertices[np.where(reverse, b, a)], vertices[np.where(reverse, a, b)]
    t = (z - lo[:, 2]) / (hi[:, 2] - lo[:, 2])
    points = lo[:, :2] + t[:, None] * (hi[:, :2] - lo[:, :2])
    p, q = points[::2], points[1::2]
    swap = (p[:, 0] > q[:, 0]) | ((p[:, 0] == q[:, 0]) & (p[:, 1] > q[:, 1]))
    p[swap], q[swap] = q[swap], p[swap]
    segments = points.reshape(-1, 4)
    return np.unique(segments[np.any(p != q, axis=1)], axis=0)


def _wall_yaw(segments):
    """Minimize the sum of the shorter axis projections of the walls."""
    delta = segments[:, 2:4] - segments[:, :2]
    length = np.hypot(*delta.T)
    keep = length > 0
    if not np.isfinite(length).all() or not keep.any():
        raise ValueError("automatic yaw requires finite segments with at least one nonzero length")
    # Between successive wall directions each projection is concave, so a
    # minimum occurs at a wall direction. Perpendicular walls share an axis.
    period = np.pi / 2
    angle = np.arctan2(delta[keep, 1], delta[keep, 0])
    angle = (angle + period / 2) % period - period / 2
    order = np.argsort(angle)
    angle = angle[order]
    length = length[keep][order]
    n = len(angle)
    # Each candidate sees one copy of every segment within a quarter turn
    # centred on that candidate. Sum |sin(angle - yaw)| on either side.
    extended = np.concatenate((angle - period, angle, angle + period))
    start = np.searchsorted(extended, angle - period / 2)
    middle = np.arange(n, 2 * n)
    weights = np.tile(length, 3)

    def difference(values):
        sums = np.r_[0., np.cumsum(weights * values)]
        return (sums[start + n] - sums[middle]) - (sums[middle] - sums[start])

    cost = np.cos(angle) * difference(np.sin(extended)) - np.sin(angle) * difference(np.cos(extended))
    tied = angle[cost <= cost.min() + 32 * np.finfo(float).eps * length.sum()]
    return float(tied[np.argmin(np.abs(tied))])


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
        If the segments have the wrong shape, are empty or nonfinite, cell or thickness is not positive and finite,
        margin is negative or nonfinite, or with fill_outside if the walls enclose no free space.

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
    return _rasterize_segments(segments, cell, thickness, margin, fill_outside, 0.)


def _grid_centres(seg, cell, ext, origin_scale):
    points = seg[:, :4].reshape(-1, 2)
    # Subtracting a distant origin can change which side owns a cell on a wall boundary.
    scale = max(origin_scale, np.abs(points).max(), ext)
    tol = 8 * np.finfo(float).eps * scale
    eps = max(min(1e-9, cell * 1e-6), tol)
    lo = np.floor((points.min(0) - ext + tol) / cell) * cell
    hi = np.ceil((points.max(0) + ext - tol) / cell) * cell
    nx, ny = np.rint((hi - lo) / cell).astype(int)
    xc = lo[0] + (np.arange(nx) + 0.5) * cell
    yc = lo[1] + (np.arange(ny) + 0.5) * cell
    return lo, xc, yc, eps


def _split_wall_angle(xy, uncertainty, noise):
    """Estimate a common direction from segments consistent with one pair of axes."""
    dx, dy = (xy[1::2] - xy[::2]).T
    horizontal = np.abs(dx) >= np.abs(dy)
    along = np.where(horizontal, dx, dy)
    across = np.sign(along) * np.where(horizontal, dy, -dx)
    along = np.abs(along)
    use = (along > 0.) & (np.abs(across) <= noise + uncertainty * along)
    if not use.any():
        return 0.
    # Orient pieces consistently so the shared vertices cancel in the sum.
    # Keep genuinely different wall directions separate.
    slope = across[use].sum() / along[use].sum()
    if abs(slope) > uncertainty or np.any(np.abs(across[use] - slope * along[use]) > noise):
        return 0.
    seen = set()
    for i in np.flatnonzero(use):
        for x, y in xy[2 * i:2 * i + 2]:
            key = horizontal[i], x, y
            if key in seen:
                return math.atan(slope)
            seen.add(key)
    return 0.  # No shared endpoint along the same axis.


def _grid_angle_offset(xy, cell, origin_scale):
    """Refine an inferred grid angle within the uncertainty of the wall coordinates."""
    cell = _size("cell", cell)
    eps = np.finfo(float).eps
    radius = np.hypot(*xy.T).max()
    # Automatic yaw came from a wall direction. Estimate the angular uncertainty
    # from endpoint roundoff on the longest edge parallel to a chosen axis.
    delta = np.abs(xy[1::2] - xy[::2])
    parallel = delta.min(axis=1) <= 8 * eps * radius
    length = delta[parallel].max(initial=0.)
    if not length:
        return 0.
    noise = 2 * eps * origin_scale
    bound = min(noise / length, ON_WALL / radius)
    tol = 8 * eps * max(origin_scale, radius)
    if bound * radius <= tol:
        return 0.

    # Subdivision can make a single edge too short to determine yaw. Refit
    # the direction before applying the bounded correction to grid lines.
    base = 0.
    if noise / length > bound:
        base = _split_wall_angle(xy, noise / length, noise)
        if base:
            c, s = math.cos(base), math.sin(base)
            xy = xy @ [[c, -s], [s, c]]

    # For a small change of yaw, dx = y dtheta and dy = -x dtheta. Use one
    # correction for the whole plan to preserve the separation of close faces.
    derivative = xy[:, ::-1] * [1., -1.]
    gap = np.rint(xy / cell) * cell - xy
    reach = np.abs(derivative) * bound
    near = (reach > tol) & (np.abs(gap) <= reach)
    if not near.any():
        return base
    # The weighted median minimizes the sum of absolute distances to grid lines.
    offsets = gap[near] / derivative[near]
    order = np.argsort(offsets)
    weights = np.cumsum(np.abs(derivative[near][order]))
    return base + float(offsets[order[np.searchsorted(weights, .5 * weights[-1])]])


def _odd_spans(lines, active, low, high, tol):
    """Cancel coincident edges between two vertex heights, including split copies."""
    spans = []
    for index in active:
        x, y, slope = lines[index]
        # Height errors move a shallow edge's intersection by |dx/dy| times as much.
        limit = tol * (1. + abs(slope))
        spans.append((x + slope * (low - y), x + slope * (high - y), limit, index))
    if len(spans) == 2:
        (a, b, u, i), (c, d, v, j) = spans
        return [] if max(abs(a - c), abs(b - d)) <= max(u, v) else [lines[i], lines[j]]
    spans.sort()
    width = max(s[2] for s in spans)
    remaining = []
    for a, b, limit, index in spans:
        # The same line evaluated from different endpoints can differ by a few ulps.
        for j in range(bisect_left(remaining, (a - width,)), len(remaining)):
            c, d, error, _ = remaining[j]
            if max(a - c, abs(b - d)) <= max(limit, error):
                remaining.pop(j)
                break
        else:
            remaining.append((a, b, limit, index))
    return [lines[index] for _, _, _, index in remaining]


def _cover_outline(occ, edges, lo, cell, origin_scale):
    """Fill the cells with a positive area inside one solid, including nested loops."""
    # Work in cell units. Rotation or subtracting the world origin can move
    # an edge on a grid line a few ulps into a neighbouring cell.
    scale = max(origin_scale, *np.abs(lo), cell * max(occ.shape))
    tol = 8 * np.finfo(float).eps * scale / cell

    def snap(x, limit=tol):
        nearest = round(x)
        return nearest if abs(x - nearest) <= limit else x

    points = (edges.reshape(-1, 2) - lo) / cell
    lines = []
    events = {}
    for x0, y0, x1, y1 in points.reshape(-1, 4).tolist():
        x0, y0, x1, y1 = snap(x0), snap(y0), snap(x1), snap(y1)
        if y0 == y1:
            continue
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        events.setdefault(y0, []).append(len(lines))
        events.setdefault(y1, []).append(len(lines))
        lines.append((x0, y0, (x1 - x0) / (y1 - y0)))

    # The active edges change at vertex heights.
    levels = sorted(events)
    active = set()
    filled = False
    for low, high in zip(levels, levels[1:]):
        active.symmetric_difference_update(events[low])
        # Roundoff can split one horizontal boundary into several vertex heights.
        if not active or high - low <= tol:
            continue
        first, stop = math.floor(low), math.ceil(high)
        if not any(lines[i][2] for i in active):
            # Vertical edges give the same intervals in every row of the strip.
            xs = sorted(lines[i][0] for i in active)
            for a, b in zip(xs[::2], xs[1::2], strict=True):
                if a < b:
                    occ[first:stop, math.floor(a):math.ceil(b)] = 1
                    filled = True
            continue
        spans = _odd_spans(lines, active, low, high, tol)
        if not spans:
            continue
        for row in range(first, stop):
            bottom, top = max(row, low), min(row + 1, high)
            crossings = []
            for x, y, slope in spans:
                limit = tol * (1. + abs(slope))
                crossings.append((snap(x + slope * (bottom - y), limit), snap(x + slope * (top - y), limit)))
            # Pair crossings at mid-height for the interior. The projection
            # of each edge also bounds solid area, even if edges cross in the row.
            pairs = sorted(crossings, key=sum)
            for (a, b), (c, d) in zip(pairs[::2], pairs[1::2], strict=True):
                left = math.floor(min(a, b, c, d))
                right = math.ceil(max(a, b, c, d))
                if left < right:
                    occ[row, left:right] = 1
                    filled = True
    return filled


def _rasterize_outlines(seg, sizes, cell, margin, fill_outside, origin_scale, conservative=False):
    cell = _size("cell", cell)
    margin = _size("margin", margin, allow_zero=True)
    lo, xc, yc, eps = _grid_centres(seg, cell, margin, origin_scale)
    xc += eps
    yc += eps
    occ = np.zeros((len(yc), len(xc)), np.uint8)
    offset = 0
    for index, size in enumerate(sizes):
        edges = seg[offset:offset + size]
        offset += size
        points = edges.reshape(-1, 2)
        _, degrees = np.unique(points, axis=0, return_counts=True)
        if (degrees % 2).any():
            raise ValueError(f"wall outline {index} is open: segment endpoints must coincide")
        if conservative:
            if not _cover_outline(occ, edges, lo, cell, origin_scale):
                raise ValueError(f"wall outline {index} has no interior area")
            continue
        x, y = points.T
        i, j = np.searchsorted(xc, [x.min(), x.max()])
        k, stop = np.searchsorted(yc, [y.min(), y.max()])
        crosses = np.zeros((stop - k, j - i + 1), np.uint8)
        for x0, y0, x1, y1 in edges:
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            a, b = np.searchsorted(yc, [y0, y1])
            if a == b:
                continue
            hit = x0 + (x1 - x0) * ((yc[a:b] - y0) / (y1 - y0))
            crosses[np.arange(a - k, b - k), np.searchsorted(xc[i:j], hit)] ^= 1
        # Pair crossings within one solid. Overlapping solids combine by union.
        inside = np.bitwise_xor.accumulate(crosses[:, :-1], axis=1)
        if not inside.any():
            raise ValueError(f"wall outline {index} contains no cell centres: use a smaller cell")
        occ[k:stop, i:j] |= inside
    return _finish_grid(occ, lo, fill_outside)


def _rasterize_segments(segments, cell, thickness, margin, fill_outside, origin_scale):
    cell = _size("cell", cell)
    margin = _size("margin", margin, allow_zero=True)
    seg = np.atleast_2d(np.asarray(segments, float))
    if seg.ndim != 2 or not len(seg) or seg.shape[1] not in (4, 5):
        raise ValueError("segments must be rows (x0, y0, x1, y1) or (x0, y0, x1, y1, thickness)")
    if not np.isfinite(seg).all():
        raise ValueError("segments must be finite")
    if seg.shape[1] == 4:
        seg = np.hstack([seg, np.full((len(seg), 1), _size("thickness", thickness))])
    elif np.any(seg[:, 4] <= 0):
        raise ValueError("segment thickness must be positive")
    halves = np.maximum(seg[:, 4], cell) / 2
    ext = np.max(halves) + margin
    lower = np.minimum(seg[:, :2], seg[:, 2:4])
    upper = np.maximum(seg[:, :2], seg[:, 2:4])
    lo, xc, yc, eps = _grid_centres(seg, cell, ext, origin_scale)
    occ = np.zeros((len(yc), len(xc)), np.uint8)
    # The diagonal of a square end cap bounds its reach at any wall angle.
    pad = math.sqrt(2) * (halves + 2 * eps)
    cols = np.searchsorted(xc, [lower[:, 0] - pad, upper[:, 0] + pad]).T
    rows = np.searchsorted(yc, [lower[:, 1] - pad, upper[:, 1] + pad]).T
    for (x0, y0, x1, y1), half, (i, j), (k, end) in zip(seg[:, :4], halves, cols, rows):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-12:
            continue
        dx = x1 - x0
        vertical = abs(dx) <= min(eps, L / 2)
        if (vertical and y1 > y0) or (not vertical and dx < 0):
            x0, y0, x1, y1 = x1, y1, x0, y0
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        X, Y = xc[None, i:j], yc[k:end, None]
        along = (X - x0) * ux + (Y - y0) * uy
        perp = (X - x0) * -uy + (Y - y0) * ux
        occ[k:end, i:j] |= ((along >= -half - eps) & (along < L + half - eps) &
                             (perp >= -half - eps) & (perp < half - eps))
    return _finish_grid(occ, lo, fill_outside)


def _finish_grid(occ, lo, fill_outside):
    if fill_outside:
        lab, _ = ndimage.label(occ == 0)
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        occ[np.isin(lab, border[border > 0])] = 1
        if not np.any(occ == 0):
            raise ValueError("no enclosed free space: the walls do not close a room (use fill_outside=False)")
    return occ, (float(lo[0]), float(lo[1]))
