"""Sound fields and path geometry in world coordinates."""

from bisect import bisect_left, bisect_right, insort
from collections.abc import Mapping
from graphlib import TopologicalSorter
from math import remainder

import numpy as np

from .model import _has_mask
from .room import MicArray


def _plan_positions(points, name):
    """Return the horizontal coordinates of one or more world positions."""
    p = np.asarray(points)
    if p.dtype.kind not in "iuf" or p.ndim not in (1, 2) or not p.size or p.shape[-1] not in (2, 3):
        raise ValueError(f"Expected {name} positions with two or three coordinates")
    if not np.isfinite(p).all():
        raise ValueError(f"Expected finite {name} coordinates")
    return np.atleast_2d(p)[:, :2]


def plot_floorplan(room, *, source=None, microphones=None, arrivals=(), focus=None, ax=None):
    """Show the occupancy grid, positions and shortest paths in world coordinates.

    Parameters
    ----------
    room : Room
        Supplies the grid, cell size, origin and orientation.
    source : array_like, optional
        One (x, y) or (x, y, z) position in metres or a row per source.
    microphones : MicArray or array_like, optional
        One position or a row per microphone, as for source.
    arrivals : iterable, optional
        Results of Room.first_arrival with return_path=True. Draw the geometric paths
        even if synthesis omits them. Unreachable pairs (None) are skipped.
    focus : float, optional
        Frame the positions and paths with this much space around them in metres.
        Omit to show the whole floor plan.
    ax : matplotlib.axes.Axes, optional
        Destination axes. Omit to create a figure.

    Returns
    -------
    matplotlib.axes.Axes
        Plan in metres. Heights are ignored. Positions inside walls or
        outside the grid remain visible.

    Raises
    ------
    ValueError
        If positions have the wrong shape or contain nonfinite coordinates.
    """
    from matplotlib import patheffects
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.transforms import Affine2D

    if source is not None:
        source = _plan_positions(source, "source")
    if isinstance(microphones, MicArray):
        microphones = microphones.positions
    if microphones is not None:
        microphones = _plan_positions(microphones, "microphone")
    paths = []
    for a in arrivals:
        if a is not None:
            if not isinstance(a, dict) or "points" not in a:
                raise ValueError("Use room.first_arrival(..., return_path=True) for each arrival")
            paths.append(_plan_positions(a["points"], "path"))
    if focus is not None:
        pad = np.asarray(focus)
        if pad.ndim or pad.dtype.kind not in "iuf" or not np.isfinite(pad) or pad <= 0:
            raise ValueError("focus must be a positive distance in metres")
        points = [p for p in (source, microphones, *paths) if p is not None]
        if not points:
            raise ValueError("focus requires a source, a microphone or a path")
        xy = np.vstack(points).astype(float, copy=False)
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        margin = max(float(pad), .03 * (hi - lo).max())
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots(layout="constrained")

    grid = room.geometry.occ
    x, y = room.origin
    rows, cols = grid.shape
    width, height = cols * room.cell, rows * room.cell
    extent = (x, x + width, y, y + height)
    transform = ax.transData
    if room.yaw:
        previous = ax.dataLim.frozen()
        extent = (0., width, 0., height)
        frame = room.to_world([[0., 0.], [width, 0.], [0., height], [width, height]])
        u, v = (frame[1] - frame[0]) / width, (frame[2] - frame[0]) / height
        transform = Affine2D.from_values(*u, *v, x, y) + ax.transData
    image = ax.imshow(grid, origin="lower", extent=extent, interpolation="nearest", aspect="equal",
                      transform=transform, cmap=ListedColormap(["#fafaf8", "#465461"]), vmin=0, vmax=1)
    if room.yaw:
        # imshow adds the unrotated extent to the axes limits.
        ax.dataLim.set(previous)
        ax.update_datalim(frame)
        image.sticky_edges.x[:] = [frame[:, 0].min(), frame[:, 0].max()]
        image.sticky_edges.y[:] = [frame[:, 1].min(), frame[:, 1].max()]
    markers = []
    if source is not None:
        name = "Source" if len(source) == 1 else f"Sources ({len(source)})"
        markers.append(ax.scatter(*source.T, marker="D", s=84, color="#c14b0a", edgecolors="white",
                                  linewidths=.9, label=name))
    if microphones is not None:
        name = "Microphone" if len(microphones) == 1 else f"Microphones ({len(microphones)})"
        markers.append(ax.scatter(*microphones.T, s=24, color="#126995", edgecolors="white",
                                  linewidths=.6, label=name))
    if paths:
        lines = LineCollection(paths, colors="#283747", linewidths=1.5, zorder=.8,
                               label="Shortest path" if len(paths) == 1 else "Shortest paths")
        lines.set_path_effects([patheffects.withStroke(linewidth=3.5, foreground="white")])
        markers.append(ax.add_collection(lines))
    if markers:
        # A margin based only on a narrow corridor's width can clip markers.
        image.sticky_edges.x.clear()
        image.sticky_edges.y.clear()
        width, height = ax.dataLim.size
        ax.margins(x=max(.05, .03 * height / width), y=max(.05, .03 * width / height))
        ax.legend(handles=markers, loc="lower center", bbox_to_anchor=(.5, 1), ncol=len(markers), frameon=False,
                  borderaxespad=0, handletextpad=.4, columnspacing=1.2)
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.spines[:].set_visible(False)
    if focus is None:
        ax.autoscale()
    else:
        ax.set_xlim(lo[0] - margin, hi[0] + margin)
        ax.set_ylim(lo[1] - margin, hi[1] + margin)
    return ax


def _map_axis(values, name):
    if _has_mask(values):
        raise ValueError(f"{name} contains masked coordinates")
    axis = np.asarray(values)
    if axis.ndim != 1 or not axis.size or axis.dtype.kind not in "iuf" or not np.isfinite(axis).all():
        raise ValueError(f"{name} must be a nonempty 1D array of finite coordinates")
    axis = axis.astype(float)
    step = np.diff(axis)
    if not (np.all(step > 0) or np.all(step < 0)):
        raise ValueError(f"{name} must be strictly increasing or decreasing")
    return axis


class OrderMaps:
    """Cumulative sound levels by diffraction order from one horizontal grid.

    Parameters
    ----------
    x, y : array_like, shape (W,), (H,)
        Column and row centres in world coordinates (m), each in strictly increasing or decreasing order.
    components : dict
        Complex pressures from Room.transfer_grid(..., components=True). Each grid has shape (H, W, F).
        Include "spec" followed by consecutive orders "d1" up to at most "d5". Key order does not matter.

    Attributes
    ----------
    levels : ndarray, shape (orders, H, W)
        Level in dB relative to free field at 1 m. Order 0 is the image source method alone.
        Order n includes all paths through n diffractions. Invalid positions are NaN and silence is -inf.

    Raises
    ------
    ValueError
        If either axis is invalid or components have missing orders, incompatible shapes or inconsistent masks.

    Notes
    -----
    Sum the complex pressures at each frequency before averaging their squared magnitudes.
    Each supplied frequency has equal weight. Only the levels and coordinates are retained.
    """

    def __init__(self, x, y, components):
        self.x, self.y = _map_axis(x, "x"), _map_axis(y, "y")
        keys = ("spec", "d1", "d2", "d3", "d4", "d5")
        if not isinstance(components, Mapping) or not components or set(components) != set(keys[:len(components)]):
            raise ValueError("Expected spec and consecutive orders from transfer_grid(..., components=True)")
        shape = (len(self.y), len(self.x))
        self.levels = np.empty((len(components), *shape))
        for order, key in enumerate(keys[:len(components)]):
            if _has_mask(components[key]):
                raise ValueError(f"{key} contains masked pressures. Use NaN at invalid positions.")
            p = np.asarray(components[key])
            if p.ndim != 3 or p.shape[:2] != shape or not p.shape[2] or p.dtype.kind not in "iufc":
                raise ValueError(f"{key} must contain pressures of shape (len(y), len(x), frequencies)")
            if order == 0:
                total = np.zeros(p.shape, complex)
                mask = np.isnan(p[..., :1])
            if p.shape != total.shape or np.isinf(p).any() or np.any(np.isnan(p) != mask):
                raise ValueError(f"{key} must match the frequency count and NaN mask of spec and contain no infinities")
            with np.errstate(over="raise"):
                total += p
            # Scale before squaring so small finite pressures stay distinct from silence.
            peak = np.max(np.maximum(np.abs(total.real), np.abs(total.imag)), axis=-1)
            scale = np.where(peak > 0, peak, 1.)
            power = (total.real / scale[..., None]) ** 2 + (total.imag / scale[..., None]) ** 2
            with np.errstate(divide="ignore"):
                self.levels[order] = 20 * np.log10(scale) + 10 * np.log10(np.mean(power, axis=-1))

    def _check_order(self, order, minimum):
        if (isinstance(order, bool) or not isinstance(order, (int, np.integer))
                or not minimum <= order < len(self.levels)):
            raise ValueError(f"Expected an available integer order of at least {minimum}")

    def change(self, order):
        """Subtract the preceding cumulative level from the selected level.

        Parameters
        ----------
        order : int
            Diffraction order to add, starting at 1.

        Returns
        -------
        ndarray, shape (H, W)
            Signed change in dB. Leaving silence gives +inf, entering silence gives -inf and
            remaining silent gives zero. Invalid positions stay NaN.

        Raises
        ------
        ValueError
            If the selected order or the preceding one is unavailable.
        """
        self._check_order(order, 1)
        after, before = self.levels[order], self.levels[int(order) - 1]
        return np.subtract(after, before, out=np.zeros_like(after), where=after != before)

    def plot(self, order, *, change=False, ax=None):
        """Draw a level or its change from the preceding order on a fixed colour scale.

        Parameters
        ----------
        order : int
            Cumulative diffraction order, starting at 0 for image sources alone.
        change : bool, optional
            Show the signed change (±4 dB) instead of the cumulative level (−60 to 0 dB).
        ax : matplotlib.axes.Axes, optional
            Destination axes. Omit to create a figure.

        Returns
        -------
        matplotlib.axes.Axes
            Map in metres with a colour bar in dB.

        Raises
        ------
        ValueError
            If the order is unavailable, change is requested for order 0 or either axis has fewer than two points.
        """
        from matplotlib.colors import LinearSegmentedColormap

        if min(len(self.x), len(self.y)) < 2:
            raise ValueError("Plotting requires at least two coordinates on each axis")
        if change:
            values = self.change(order)
            limits = (-4, 4)
            colours = ["#153f8b", "#78a9df", "white", "#ffac64", "#bd3909"]
            title, label = f"Adding order {order}", "Change (dB)"
        else:
            self._check_order(order, 0)
            values = self.levels[order]
            limits = (-60, 0)
            colours = ["white", "#ffceb4", "#f45616", "#b93403"]
            title = f"Through order {order}" if order else "ISM"
            label = "Level relative to free field at 1 m (dB)"
        if ax is None:
            import matplotlib.pyplot as plt
            _, ax = plt.subplots(layout="constrained")
        cmap = LinearSegmentedColormap.from_list("orders", colours, N=257).with_extremes(bad="#465461")
        # Matplotlib masks infinities by default. Keep silent samples distinct from walls.
        mesh = ax.pcolormesh(self.x, self.y, np.clip(values, *limits), shading="nearest", cmap=cmap,
                             vmin=limits[0], vmax=limits[1], rasterized=True)
        ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
        ax.set_title(title, loc="left")
        ax.spines[:].set_visible(False)
        ax.figure.colorbar(mesh, ax=ax, location="bottom", label=label)
        return ax


def _roundoff(walls):
    return 16 * np.finfo(float).eps * max(1., np.abs(walls).max(initial=0.))


def _snap_equal(values, tol):
    """Restore shared coordinates after a rotation or projection."""
    order = np.argsort(values, axis=None)
    sorted_values = values.flat[order]
    first = np.r_[True, np.diff(sorted_values) > tol]
    values.flat[order] = sorted_values[first][np.cumsum(first) - 1]


def _check_walls(walls):
    """Allow shared endpoints, but reject overlapping or crossing grid walls."""
    if walls.ndim != 3 or walls.shape[1:] != (2, 2) or not np.isfinite(walls).all():
        raise ValueError("Expected finite wall endpoints of shape (W, 2, 2)")
    delta = walls[:, 1] - walls[:, 0]
    if np.any((delta != 0.).all(axis=1)):
        # Saved views store world coordinates. The longest wall defines one grid axis.
        lengths = np.hypot(*delta.T)
        i = lengths.argmax()
        c, s = delta[i] / lengths[i]
        local = (walls - walls[i, 0]) @ np.array([[c, -s], [s, c]])
        tol = _roundoff(walls) * (1. + np.abs(local).max() / lengths[i])
        for axis in range(2):
            _snap_equal(local[..., axis], tol)
        walls = local
    lo, hi = walls.min(axis=1), walls.max(axis=1)
    if not np.all(np.sum(lo != hi, axis=1) == 1):
        raise ValueError("Walls must have positive length and follow the grid axes")
    events = []
    ends = {}
    for (x, y), (u, v) in sorted(zip(lo.tolist(), hi.tolist())):
        key = (0, x) if x == u else (1, y)
        start, end = (y, v) if x == u else (x, u)
        if start < ends.get(key, start):
            raise ValueError("Overlapping walls")
        ends[key] = end
        if x == u:
            events.append((x, 1, y, v))
        else:
            events.extend(((x, 2, y, y), (u, 0, y, y)))
    active = []
    for _, kind, y, v in sorted(events):
        if kind == 0:
            active.pop(bisect_left(active, y))
        elif kind == 2:
            insort(active, y)
        elif bisect_right(active, y) < bisect_left(active, v):
            raise ValueError("Split crossing walls at their intersection")


def _basis(yaw, elevation):
    """Rows point right, up and toward the observer."""
    angles = np.asarray(yaw), np.asarray(elevation)
    if any(a.ndim or a.dtype.kind not in "iuf" for a in angles):
        raise ValueError("Expected two real angles")
    yaw, elevation = map(float, angles)
    if not np.isfinite(yaw) or not 0 < elevation <= 90:
        raise ValueError("Expected finite yaw and elevation in (0, 90]")
    yaw = remainder(yaw, 360.)
    a, b = np.deg2rad([yaw, elevation])
    x, y = np.cos(a), np.sin(a)
    # Exactly parallel sight lines must not clip a path against a wall.
    if yaw % 90 == 0:
        x, y = round(x), round(y)
    u, v = (1., 0.) if elevation == 90 else (np.sin(b), np.cos(b))
    return np.array([[x, y, 0], [-y*u, x*u, v], [y*v, -x*v, u]])


def _check_channel(channel, count):
    if isinstance(channel, bool) or not isinstance(channel, (int, np.integer)) or not 0 <= channel < count:
        raise ValueError("Invalid microphone index")


def project(points, *, yaw=0., elevation=90.):
    """Project world positions onto the axes used by PathView.draw.

    Parameters
    ----------
    points : array_like, shape (..., 3)
        World coordinates in metres.
    yaw, elevation : float, optional
        View angles in degrees. Elevation lies in (0, 90].

    Returns
    -------
    ndarray, shape (..., 2)
        Axes coordinates in metres, without visibility clipping.

    Raises
    ------
    ValueError
        If the last dimension is not three or the angles are invalid.
    """
    xyz = np.asarray(points, float)
    if xyz.shape[-1:] != (3,):
        raise ValueError("Expected three coordinates per point")
    return xyz @ _basis(yaw, elevation)[:2].T


def _face_order(walls, basis):
    """Sweep across the projection, recording depth constraints between neighbours."""
    if not len(walls):
        return []
    screen = (walls - walls[0, 0]) @ basis[[0, 2], :2].T
    x, z = screen[..., 0], screen[..., 1]
    _snap_equal(x, _roundoff(walls))
    left, right = x.min(axis=1), x.max(axis=1)
    graph = TopologicalSorter({i: () for i in range(len(walls))})
    active = []
    ends = []
    for i in np.flatnonzero(right - left > 1e-12):
        ends.extend(((left[i], 1, i), (right[i], 0, i)))

    def depth(j, mid):
        t = (mid - x[j, 0]) / (x[j, 1] - x[j, 0])
        return z[j, 0] + t * (z[j, 1] - z[j, 0])

    def nearer(j):
        mid = (start + min(right[j], right[i])) * .5
        return depth(j, mid) > depth(i, mid)

    for start, entering, i in sorted(ends):
        if not entering:
            active.remove(i)
            continue
        pos = bisect_left(active, True, key=nearer)
        if pos:
            graph.add(i, active[pos - 1])
        if pos < len(active):
            graph.add(active[pos], i)
        active.insert(pos, i)
    return list(graph.static_order())


def _visible_segments(points, walls, tops, eye):
    """Clip each segment against all vertical faces along parallel sight lines."""
    lines = np.stack((points[:-1], points[1:]), axis=1)
    a, edge = walls[:, 0], walls[:, 1] - walls[:, 0]
    det = eye[0]*edge[:, 1] - eye[1]*edge[:, 0]
    tol = _roundoff(walls)
    valid = (abs(det) > max(1e-12, tol)) & (tops > 0)
    if not valid.any():
        return lines
    a, edge, det, tops = a[valid], edge[valid], det[valid], tops[valid]
    delta = a - points[:, None, :2]
    # The sight ray hits the wall at distance s and fraction u along its base.
    s = (delta[..., 0]*edge[:, 1] - delta[..., 1]*edge[:, 0]) / det
    u = (delta[..., 0]*eye[1] - delta[..., 1]*eye[0]) / det
    pad = tol / np.abs(det)
    u = np.where(np.abs(u) <= pad, 0., np.where(np.abs(1 - u) <= pad, 1., u))
    z = points[:, None, 2] + s*eye[2]
    planes = np.stack([s-1e-8, u, 1-u, z, tops-z], axis=-1)
    slope = np.diff(planes, axis=0)
    start = planes[:-1]
    root = np.divide(-start, slope, out=np.zeros_like(slope), where=abs(slope) > 1e-12)
    lower = np.maximum(0, np.where(slope > 1e-12, root, 0).max(axis=-1))
    upper = np.minimum(1, np.where(slope < -1e-12, root, 1).min(axis=-1))
    hit = (lower < upper) & ~((abs(slope) <= 1e-12) & (start < 0)).any(axis=-1)
    result = []
    for (p, q), lo, hi, keep in zip(lines, lower, upper, hit):
        t = 0.
        for l, h in sorted(zip(lo[keep], hi[keep])):
            if l > t + 1e-9:
                result.append([p + t*(q-p), p + l*(q-p)])
            t = max(t, h)
        if t < 1 - 1e-9:
            result.append([p + t*(q-p), q])
    return np.asarray(result).reshape(-1, 2, 3)


class PathView:
    """Wall geometry and one plan path, independent of the solver.

    Parameters
    ----------
    room : Room
        Supplies walls, corner indices and height in world coordinates.
    path : dict or None, optional
        One result from path_geometry, array_paths, path_transfers or first_arrival with return_path=True.
        Omit it for a wall-only view.

    Attributes
    ----------
    points : ndarray, shape (M, N, 3)
        Polyline per microphone in metres. Missing channels contain NaN.
    present : ndarray, shape (M,)
        Channels on which the path exists, in input order.
    events : tuple
        Ordered (kind, index) pairs indexing walls or corners.
    walls, corners : ndarray
        World coordinates in metres, in the order returned by the room.
    height : float
        Ceiling height in metres.

    Notes
    -----
    Only the shortest height profile of the selected plan path is stored.
    The drawing omits floor and ceiling images and carries no pressure data.
    """

    def __init__(self, room, path=None):
        if path is None:
            path = dict(points=np.full((1, 2, 3), np.nan), present=[False], events=())
        points = np.asarray(path["points"])
        if points.ndim == 2:
            points = points[None, ...]
        kinds = [k for k, _ in path["events"]]
        indices = [i for _, i in path["events"]]
        self._init(room.walls, room.corners, room.height, points, path.get("present", [True]),
                   np.asarray(kinds, dtype=str), np.asarray(indices) if indices else np.empty(0, dtype=int))

    def _init(self, walls, corners, height, points, present, kinds, indices):
        self.walls = np.array(walls, dtype=float)
        self.corners = np.array(corners, dtype=float)
        self.points = np.array(points, dtype=float)
        self.present = np.array(present)
        _check_walls(self.walls)
        if self.corners.ndim != 2 or self.corners.shape[1] != 2 or not np.isfinite(self.corners).all():
            raise ValueError("Expected finite corner coordinates of shape (C, 2)")
        if np.ndim(height) or not np.isfinite(height) or height <= 0:
            raise ValueError("Expected a positive room height")
        self.height = float(height)
        if kinds.ndim != 1 or indices.shape != kinds.shape or indices.dtype.kind not in "iu":
            raise ValueError("Invalid path events")
        if self.present.ndim != 1 or self.present.dtype.kind != "b" or not self.present.size:
            raise ValueError("Expected a boolean channel mask")
        if self.points.shape != (len(self.present), len(kinds) + 2, 3):
            raise ValueError("Point count must match the events and microphone mask")
        valid = self.points[self.present]
        if not np.isfinite(valid).all() or not np.isnan(self.points[~self.present]).all():
            raise ValueError("Path coordinates disagree with the microphone mask")
        if np.any((valid[..., 2] < -1e-8) | (valid[..., 2] > self.height + 1e-8)):
            raise ValueError("Path outside the room height")
        self.events = tuple(zip(kinds.tolist(), indices.tolist()))
        for j, (kind, i) in enumerate(self.events, 1):
            xy = valid[:, j, :2]
            if kind == "corner" and 0 <= i < len(self.corners):
                nearest = self.corners[i]
            elif kind == "wall" and 0 <= i < len(self.walls):
                a, b = self.walls[i]
                edge = b - a
                t = np.clip(((xy - a) @ edge) / (edge @ edge), 0., 1.)
                nearest = a + t[:, None] * edge
            else:
                raise ValueError("Unknown path event or index")
            if np.any(np.linalg.norm(xy - nearest, axis=1) > 1e-7):
                raise ValueError("Event coordinates disagree with the room geometry")
        for a in (self.walls, self.corners, self.points, self.present):
            a.setflags(write=False)

    @classmethod
    def from_array(cls, room, source, array, *, channel=0, lmax=None):
        """Select the first path in array order present on one microphone.

        Parameters
        ----------
        room : Room
            Room in which to search.
        source : array_like, shape (3,)
            Source position in world coordinates, m.
        array : MicArray or array_like, shape (M, 3)
            Microphone positions in world coordinates, m.
        channel : int, optional
            Zero-based microphone index for path selection.
        lmax : float, optional
            Maximum path length in metres, as in Room.array_paths.

        Returns
        -------
        PathView
            The selected path across all microphones. If none reaches the
            requested channel, all channels show only the walls.

        Raises
        ------
        ValueError
            If the channel or path search parameters are invalid.

        Notes
        -----
        Array order uses the minimum length over all channels. Use
        Room.path_geometry for the shortest path to one microphone.
        """
        _check_channel(channel, len(array))
        return cls.from_prepared(room.prepare(source, array, lmax=lmax), channel=channel)

    @classmethod
    def from_prepared(cls, prepared, *, channel=0):
        """Select a path from an existing search, in the same order as from_array.

        Parameters
        ----------
        prepared : PreparedPaths
            Paths returned by Room.prepare or Room.rir.
        channel : int, optional
            Zero-based microphone index for path selection.

        Returns
        -------
        PathView
            The first path present on the channel or a wall-only view.

        Raises
        ------
        ValueError
            If the channel is outside the array.
        """
        count = len(prepared._mics)
        _check_channel(channel, count)
        for limit in (2, None):
            paths = prepared.array_paths(limit=limit)
            for path in paths:
                if path["present"][channel]:
                    return cls(prepared._room, path)
            if limit is None or len(paths) < limit:
                break
        return cls(prepared._room, dict(points=np.full((count, 2, 3), np.nan),
                                       present=np.zeros(count, dtype=bool), events=()))

    def save(self, file):
        """Write a NumPy archive in world coordinates, in metres.

        Parameters
        ----------
        file : path or binary stream
            Destination for the NPZ archive.

        Returns
        -------
        None
        """
        np.savez(file, version=1, walls=self.walls, corners=self.corners, height=self.height,
                 points=self.points, present=self.present, kinds=np.asarray([k for k, _ in self.events], dtype=str),
                 indices=np.asarray([i for _, i in self.events], dtype=np.int64))

    @classmethod
    def load(cls, file):
        """Read a saved path without rebuilding the room.

        Parameters
        ----------
        file : path or binary stream
            NPZ archive written by save.

        Returns
        -------
        PathView
            A view with the original wall, event and microphone order.

        Raises
        ------
        ValueError
            If the format version or geometry is invalid.
        """
        view = cls.__new__(cls)
        with np.load(file, allow_pickle=False) as data:
            fields = ("walls", "corners", "height", "points", "present", "kinds", "indices")
            if set(data.files) != {"version", *fields} or not np.array_equal(data["version"], 1):
                raise ValueError("Invalid path archive or unsupported version")
            view._init(*(data[name] for name in fields))
        return view

    def draw(self, ax, *, channel=0, yaw=0., elevation=90., cut=None):
        """Draw a plan or orthographic cutaway on a Matplotlib axes.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Destination axes. Set limits after drawing to crop the view.
        channel : int, optional
            Zero-based microphone index. An absent channel shows only the walls.
        yaw, elevation : float, optional
            Angles in degrees. At zero yaw the horizontal axis points along x.
            Elevation lies in (0, 90], with 90 for a plan.
        cut : float or array_like, shape (W,), optional
            Display height in metres for all walls or for each wall in room order.
            A cut leaves the original wall footprint in the plan.

        Returns
        -------
        ndarray, shape (S, 2, 3)
            Visible path segments in world coordinates, m.

        Raises
        ------
        ValueError
            If the channel, view angles or cut heights are invalid.
        """
        from matplotlib.collections import LineCollection, PolyCollection

        _check_channel(channel, len(self.present))
        tops = np.asarray(self.height if cut is None else cut)
        if tops.dtype.kind not in "iuf":
            raise ValueError("Expected one real cut height or one per wall")
        tops = tops.astype(float, copy=False)
        if not np.all((tops >= 0) & (tops <= self.height)):
            raise ValueError("Cut height outside the room")
        tops = np.broadcast_to(tops, (len(self.walls),))
        basis = _basis(yaw, elevation)
        proj, eye = basis[:2].T, basis[2]
        base = np.pad(self.walls, ((0, 0), (0, 0), (0, 1)))
        if elevation < 90:
            roof = base.copy()
            roof[..., 2] = tops[:, None]
            faces = np.concatenate([base, roof[:, ::-1]], axis=1)
            order = _face_order(self.walls, basis)
            colours = np.where(tops < self.height, "#f4efe6", "#ded8cf")
            widths = np.where(tops < self.height, .9, .5)
            ax.add_collection(PolyCollection(faces[order] @ proj, facecolors=colours[order],
                                             edgecolors="#565b60", linewidths=widths[order]))
        else:
            ax.add_collection(LineCollection(base @ proj, colors="#373d43", linewidths=1.2))
        segments = np.empty((0, 2, 3))
        if self.present[channel]:
            segments = _visible_segments(self.points[channel], self.walls, tops, eye)
            if len(segments):
                ax.add_collection(LineCollection(segments @ proj, colors="#c14b0a", linewidths=1.55))
        ax.autoscale_view()
        ax.set_aspect("equal")
        return segments
