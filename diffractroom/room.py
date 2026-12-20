"""Rooms, microphone arrays, transfer functions and impulse responses.

World coordinates are in metres. The grid starts at origin, with z measured upwards from the floor.
For time dependence exp(j omega t), a direct path of length L gives exp(-j k L) / L relative to the field at 1 m.
"""
import math
import threading
import warnings
from time import perf_counter

import numpy as np
from scipy import ndimage

from . import presets as _presets
from .diffraction import _BinCache, _kernel_counts, torch
from .floorplan import random_floorplan
from .geometry import C_SOUND, Geometry
from .maps import coarsen, load_ros_map, rasterize_segments
from .model import Model
from .tail import tail_ir

ON_WALL = 1e-6          # Wall contact tolerance (m)


class MicArray:
    """The microphones of an array.

    Parameters
    ----------
    positions : array_like, shape (M, 3) or (3,)
        Microphone positions (x, y, z), world frame, m; one position gives an array of one microphone.

    Attributes
    ----------
    positions : ndarray, shape (M, 3)
        The positions as given.

    Raises
    ------
    ValueError
        If the positions are not an (M, 3) array with M >= 1 or a single (x, y, z).
    """

    def __init__(self, positions):
        p = np.atleast_2d(np.asarray(positions, float))
        if p.ndim != 2 or p.shape[1] != 3 or not len(p):
            raise ValueError("microphone positions must be an [M, 3] array of (x, y, z) in metres, M >= 1")
        self.positions = p

    @classmethod
    def square(cls, centre, side=0.0667, height=None):
        """Four microphones on the corners of a horizontal square.

        Parameters
        ----------
        centre : array_like
            Centre (x, y) or (x, y, z) of the square, m.
        side : float, optional
            Side of the square, m.
        height : float, optional
            Height z of the microphones, m; needed when centre has no z.

        Returns
        -------
        MicArray
            Four microphones at (-, -), (+, -), (-, +), (+, +) half a side from the centre in x and y.

        Raises
        ------
        ValueError
            If neither centre nor height gives the height.
        """
        c = np.asarray(centre, float)
        z = c[2] if len(c) > 2 else height
        if z is None:
            raise ValueError("give the height as centre[2] or height=")
        h = side / 2
        return cls([(c[0] + dx, c[1] + dy, z) for dx, dy in ((-h, -h), (h, -h), (-h, h), (h, h))])

    @classmethod
    def circle(cls, centre, radius, n, height=None, start_deg=0.0):
        """Microphones evenly spaced on a horizontal circle.

        Parameters
        ----------
        centre : array_like
            Centre (x, y) or (x, y, z) of the circle, m.
        radius : float
            Radius, m.
        n : int
            Number of microphones.
        height : float, optional
            Height z of the microphones, m; needed when centre has no z.
        start_deg : float, optional
            Angle of the first microphone, degrees counterclockwise from +x.

        Returns
        -------
        MicArray
            n microphones, counterclockwise.

        Raises
        ------
        ValueError
            If neither centre nor height gives the height.
        """
        c = np.asarray(centre, float)
        z = c[2] if len(c) > 2 else height
        if z is None:
            raise ValueError("give the height as centre[2] or height=")
        a = np.radians(start_deg) + 2 * np.pi * np.arange(n) / n
        return cls(np.stack([c[0] + radius * np.cos(a), c[1] + radius * np.sin(a), np.full(n, float(z))], 1))

    @property
    def centre(self):
        """Plan centre (x, y) of the array, ndarray of shape (2,)."""
        return self.positions[:, :2].mean(0)

    def __len__(self):
        return len(self.positions)


def _positive(name, v, inf=False):
    """v as a float, or a ValueError naming it unless it is a positive number, finite unless inf is allowed."""
    if isinstance(v, (str, bytes)):
        raise ValueError("%s must be a number" % name)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number" % name) from None
    if not (0 < v < math.inf or inf and v == math.inf):
        raise ValueError("%s must be a %s number" % (name, "positive" if inf else "finite positive"))
    return v


def _as_arrays(arrays):
    """(list of MicArray, whether a single array was given)."""
    if isinstance(arrays, MicArray):
        return [arrays], True
    if isinstance(arrays, (list, tuple)) and arrays and isinstance(arrays[0], MicArray):
        return list(arrays), False
    return [MicArray(arrays)], True


class Room:
    """A room of vertical walls given by an occupancy grid, with the floor at z = 0 and the ceiling at z = height.

    Parameters
    ----------
    occupancy : array_like, shape (Ny, Nx)
        Occupancy grid, rows along y; nonzero cells are solid. A grid whose border has free cells is closed with a
        ring of solid cells.
    cell : float, optional
        Cell size, m.
    height : float, optional
        Height of the ceiling above the floor, m.
    xi : float or None, optional
        Real specific impedance Z / (rho c) of walls, floor and ceiling; None for rigid surfaces.
        `xi_from_absorption` converts a random-incidence absorption coefficient.
    origin : (float, float), optional
        World (x, y) of the grid corner (0, 0), m.
    preset : {"fast", "quick", "accurate"}, optional
        Named setting of the path search (`PRESETS`).
    device : str or torch.device, optional
        Torch device of the transfer functions; default cuda when available.
    backend : {"torch", "numpy"}, optional
        Default "torch" when PyTorch is installed. "numpy" computes UTD diffraction only
        (``double_diffraction="utd"``).
    use_numba : bool, optional
        Compiled path search; default when numba is installed.
    btm_kernel : {"torch", "numba", "triton"}, optional
        Second-order edge integral. The default is "torch". "numba" runs on the CPU in float64 and "triton"
        on CUDA in float32. PyTorch handles float32 on the CPU and float64 on CUDA.
    **params
        Parameters that override the preset (`PARAMETERS`).

    Attributes
    ----------
    geometry : Geometry
        Walls and convex corners of the grid (grid frame).
    model : Model
        Path search and transfer functions.
    params : dict
        The parameters in use.

    Raises
    ------
    ValueError
        If the grid is not 2D or has no free cell, if the height is not positive, if the preset, a parameter or the
        backend is unknown or a parameter has an invalid value, or if the numpy backend is asked for with a setting
        that needs BTM.
    ImportError
        If the preset needs the edge-source integrals (BTM) or the torch backend is asked for and PyTorch is not
        installed, or if use_numba=True and numba is not installed.

    See Also
    --------
    Room.from_ros_map, Room.from_segments, Room.random
    """

    def __init__(self, occupancy, cell=0.2, height=2.5, xi=None, origin=(0.0, 0.0), preset="fast", device=None,
                 backend=None, use_numba=None, btm_kernel="torch", **params):
        occ = (np.asarray(occupancy) != 0).astype(np.uint8)
        if occ.ndim != 2 or not occ.size:
            raise ValueError("the occupancy grid must be 2D and not empty")
        cell, height = _positive("cell", cell), _positive("height", height)
        if xi is not None:
            xi = _positive("xi", xi)
        origin = np.asarray(origin, float)
        if origin.shape != (2,) or not np.all(np.isfinite(origin)):
            raise ValueError("origin must be two finite numbers (x, y)")
        if not (occ[0].all() and occ[-1].all() and occ[:, 0].all() and occ[:, -1].all()):
            occ = np.pad(occ, 1, constant_values=1)
            origin = origin - cell
        if not np.any(occ == 0):
            raise ValueError("the occupancy grid has no free cell")
        self.cell, self.height, self.xi, self.origin = cell, height, xi, origin
        self.preset = preset
        self.params = _presets.resolve(preset, **params)
        self.geometry = Geometry(occ, cell)
        if len(self.geometry.corners) > 1000:
            warnings.warn("%d corners: the path search grows with their number; a coarser or cleaned grid (cell=0.2 "
                          "in Room.from_ros_map) keeps it fast" % len(self.geometry.corners), stacklevel=2)
        self.model = Model(self.geometry, height, xi=xi, device=device, backend=backend, use_numba=use_numba,
                           btm_kernel=btm_kernel, **_presets.model_kwargs(self.params))
        self._lock = threading.RLock()

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.RLock()

    @classmethod
    def from_ros_map(cls, yaml_path, cell=None, unknown="solid", **kwargs):
        """Room from a ROS map (a YAML file and its PGM or PNG image).

        Parameters
        ----------
        yaml_path : str
            Path of the YAML file.
        cell : float, optional
            Coarser cell size, m, an integer multiple of the map resolution; a cell is solid when any of its pixels
            is. None keeps the resolution of the map.
        unknown : {"solid", "free"}, optional
            How the pixels of unknown occupancy are read.
        **kwargs
            Arguments of `Room` (height, xi, preset, ...).

        Returns
        -------
        Room

        Notes
        -----
        Each convex grid vertex adds a diffraction edge. Coarser cells reduce spurious edges in noisy maps.
        """
        occ, res, origin = load_ros_map(yaml_path, unknown=unknown)
        if cell is not None:
            occ, res = coarsen(occ, res, cell)
        return cls(occ, cell=res, origin=origin, **kwargs)

    @classmethod
    def from_segments(cls, segments, cell=0.2, thickness=0.2, margin=0.4, fill_outside=True, **kwargs):
        """Room from straight walls, rasterized on a grid (`rasterize_segments`).

        Parameters
        ----------
        segments : array_like, shape (W, 4) or (W, 5)
            Walls (x0, y0, x1, y1) or (x0, y0, x1, y1, thickness), m.
        cell : float, optional
            Cell size, m.
        thickness : float, optional
            Thickness of the walls given without one, m.
        margin : float, optional
            Space around the walls in the grid, m.
        fill_outside : bool, optional
            Make the free space outside the building solid, so that only the enclosed rooms remain.
        **kwargs
            Arguments of `Room` (height, xi, preset, ...).

        Returns
        -------
        Room
        """
        occ, origin = rasterize_segments(segments, cell=cell, thickness=thickness, margin=margin,
                                         fill_outside=fill_outside)
        return cls(occ, cell=cell, origin=origin, **kwargs)

    @classmethod
    def random(cls, seed, size=60, **kwargs):
        """Room from the procedural floor-plan generator (`random_floorplan`, cells of 0.2 m).

        Parameters
        ----------
        seed : int or numpy.random.Generator
            Seed of the generator.
        size : int, optional
            Side of the window cut out of the plan, in cells (60: 12 m); None for the whole plan.
        **kwargs
            Arguments of `Room` (height, xi, preset, ...).

        Returns
        -------
        Room
        """
        return cls(random_floorplan(seed, size=size), cell=0.2, **kwargs)

    def to_grid(self, p):
        """Position in the grid frame.

        Parameters
        ----------
        p : array_like, shape (..., 2) or (..., 3)
            Positions (x, y[, z]), world frame, m.

        Returns
        -------
        ndarray
            The positions with x and y relative to the grid corner (0, 0); z is unchanged.
        """
        p = np.array(p, float)
        p[..., :2] -= self.origin
        return p

    @property
    def walls(self):
        """Wall segments, ndarray of shape (W, 2, 2): the two end points (x, y) of each wall, world frame, m."""
        return np.array([[w.p0, w.p1] for w in self.geometry.walls]).reshape(-1, 2, 2) + self.origin

    @property
    def corners(self):
        """Convex corners (diffracting vertical edges), ndarray of shape (C, 2), world frame, m."""
        return np.array([cn.pos for cn in self.geometry.corners]).reshape(-1, 2) + self.origin

    def is_free(self, p):
        """Whether a point lies in the free space.

        Parameters
        ----------
        p : array_like, shape (2,) or (3,)
            Point (x, y[, z]), world frame, m. With z, the point must also lie between floor and ceiling.

        Returns
        -------
        bool
            False also on a wall face or corner (within 1e-6 m of a solid cell), where the image sources and the
            diffraction angles are not defined.
        """
        q = self.to_grid(p)
        ok = bool(self.geometry.free(q[0], q[1])) and self.geometry.wall_distance(q[0], q[1], ON_WALL) >= ON_WALL
        if len(q) > 2:
            ok = ok and 0.0 < q[2] < self.height
        return ok

    def _clear_cells(self, clearance):
        """World plan centres [K, 2] of the free cells at least clearance (m) from the nearest solid cell centre."""
        g = self.geometry
        dist = ndimage.distance_transform_edt(g.occ == 0) * g.cell
        c = np.argwhere((g.occ == 0) & (dist >= clearance))
        return np.stack([(c[:, 1] + 0.5) * g.cell, (c[:, 0] + 0.5) * g.cell], 1) + self.origin

    def random_source(self, rng=None, clearance=0.7, z=1.4):
        """A random source position at the centre of a free cell.

        Parameters
        ----------
        rng : int or numpy.random.Generator, optional
            Seed or generator.
        clearance : float, optional
            Smallest distance from the centre of the nearest solid cell, m.
        z : float, optional
            Height of the source, m.

        Returns
        -------
        ndarray, shape (3,)
            Source position (x, y, z), world frame, m.

        Raises
        ------
        ValueError
            If no free cell is clearance from the walls or z is not between floor and ceiling.
        """
        rng = np.random.default_rng(rng)
        pts = self._clear_cells(clearance)
        if not len(pts):
            raise ValueError("no free cell is %.2f m from the walls" % clearance)
        if not 0.0 < z < self.height:
            raise ValueError("z must lie between the floor (0) and the ceiling (%g)" % self.height)
        p = pts[int(rng.integers(len(pts)))]
        return np.array([p[0], p[1], z])

    def random_points(self, source, n, rng=None, clearance=0.5, min_dist=2.0, max_dist=9.0, spacing=1.0,
                      line_of_sight=None, z=0.2):
        """Random positions for arrays at the centres of free cells.

        Parameters
        ----------
        source : array_like, shape (2,) or (3,)
            Source position, world frame, m.
        n : int
            Number of positions wanted.
        rng : None, int or numpy.random.Generator, optional
            Seed or generator.
        clearance : float, optional
            Smallest distance from the centre of the nearest solid cell, m.
        min_dist, max_dist : float, optional
            Range of the plan distance from the source, m.
        spacing : float, optional
            Smallest distance between two positions, m.
        line_of_sight : bool or None, optional
            True or False keeps only positions in or out of sight of the source; None keeps both.
        z : float, optional
            Height of the positions, m.

        Returns
        -------
        ndarray, shape (k, 3)
            Positions (x, y, z), world frame, m; k < n when the plan has fewer.

        Raises
        ------
        ValueError
            If n is not a whole number or z is not between floor and ceiling.
        """
        rng = np.random.default_rng(rng)
        if not 0.0 < z < self.height:
            raise ValueError("z must lie between the floor (0) and the ceiling (%g)" % self.height)
        if not float(n).is_integer():
            raise ValueError("n must be a whole number")
        n = int(n)
        if n < 1:
            return np.zeros((0, 3))
        pts = self._clear_cells(clearance)
        d = np.linalg.norm(pts - np.asarray(source, float)[:2], axis=1)
        pts = pts[(d >= min_dist) & (d <= max_dist)]
        rng.shuffle(pts)
        out = []
        for p in pts:
            if any(np.linalg.norm(p - q) < spacing for q in out):
                continue
            if line_of_sight is not None and self.line_of_sight(source, p) != line_of_sight:
                continue
            out.append(p)
            if len(out) == n:
                break
        return np.array([(p[0], p[1], z) for p in out]).reshape(-1, 3)

    def line_of_sight(self, a, b):
        """Whether the plan segment between two points is free of walls, 1 mm at each end left out.

        Parameters
        ----------
        a, b : array_like, shape (2,) or (3,)
            Points, world frame, m; z is ignored.

        Returns
        -------
        bool
        """
        return self.geometry.clear(self.to_grid(np.asarray(a, float)[:2]), self.to_grid(np.asarray(b, float)[:2]))

    def _check(self, p, what):
        p = np.asarray(p, float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError("%s must be (x, y, z), three finite numbers in metres" % what)
        q = self.to_grid(p)
        if not self.is_free(p):
            if self.geometry.free(q[0], q[1]) and 0.0 < q[2] < self.height:
                raise ValueError("%s (%.3f, %.3f, %.3f) lies on a wall face or corner: move it into the room"
                                 % ((what,) + tuple(p)))
            raise ValueError("%s (%.3f, %.3f, %.3f) is not in the free space between floor (0) and ceiling (%g)"
                             % ((what,) + tuple(p) + (self.height,)))
        return q

    def paths(self, source, mic, near=None, slack=0.1):
        """Plan paths between a source and one microphone.

        Parameters
        ----------
        source, mic : array_like, shape (3,)
            Positions, world frame, m.
        near : array_like, shape (2,), optional
            A point within slack of the microphone, e.g. the centre of its array, around which the image trees are
            pruned, so that the microphones of one array share them.
        slack : float, optional
            Distance, m.

        Returns
        -------
        dict
            Lists of path descriptions in the grid frame by kind: "spec", "d1", "d2", and "d3" and "d4" when the
            setting has third- and fourth-order paths (`Model.paths`).

        Raises
        ------
        ValueError
            If the source or the microphone is not in the free space (`is_free`), if the microphone coincides with the
            source, or if near is farther than slack from the microphone.
        """
        s, m = self._check(source, "source"), self._check(mic, "microphone")
        if math.dist(s, m) == 0.0:
            raise ValueError("the microphone coincides with the source")
        nr = None if near is None else self.to_grid(np.asarray(near, float)[:2])
        with self._lock:
            return self.model.paths(s[:2], m[:2], near=nr, slack=slack)

    def path_geometry(self, source, mic, *, lmax=None, limit=None):
        """Trace the shortest 3D polyline for each plan path between two positions.

        Parameters
        ----------
        source, mic : array_like, shape (3,)
            Source and microphone positions in world coordinates, m.
        lmax : float, optional
            Maximum 3D path length in metres. Defaults to the room's max_length.
            Infinity removes the 3D cut but retains the room's plan search radius.
        limit : int, optional
            Return at most this many paths, shortest first. The search still considers all candidates.

        Returns
        -------
        list of dict
            Paths ordered by length, then by events. An empty list means no path met the search criteria.
            Each dict has a kind ("spec" for direct and reflected paths or "d1" through "d4" for diffraction),
            length in metres, delay in seconds and a points array of shape (N, 3) in world coordinates, m.
            The events tuple describes points[1:-1] in order. Each pair is ("wall", i) for a reflection on
            room.walls[i] or ("corner", i) for diffraction at room.corners[i].

        Raises
        ------
        ValueError
            If either position is outside free space, the positions coincide, lmax is not positive or limit
            is not a positive integer.

        Notes
        -----
        The polyline omits floor and ceiling images. Diffraction also contributes at other heights
        along each edge, so path length alone does not determine amplitude.
        """
        lm = self._path_limits(lmax, limit)
        s, m = self._check(source, "source"), self._check(mic, "microphone")
        if math.dist(s, m) == 0.0:
            raise ValueError("the microphone coincides with the source")
        paths = self._search(s, m, lm)
        candidates = [(length, self._path_events(corners, legs), kind, corners, legs)
                      for length, kind, corners, legs, _ in self._routes(paths, m[2] - s[2], lm)]
        candidates.sort(key=lambda item: item[:2])
        result = []
        for length, events, kind, corners, legs in candidates[:limit]:
            points = self._path_points(s, m, corners, legs)
            result.append(dict(kind=kind, length=length, delay=length / C_SOUND, points=points, events=events))
        return result

    def array_paths(self, source, array, *, lmax=None, limit=None):
        """Match plan paths across microphones by their ordered wall and corner indices.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source in world coordinates, m.
        array : MicArray or array_like, shape (M, 3)
            Microphone positions in world coordinates, m.
        lmax : float, optional
            Maximum 3D path length per microphone, m. Defaults to the room's max_length.
        limit : int, optional
            Return at most this many paths after matching all channels.

        Returns
        -------
        list of dict
            Paths ordered by the shortest length across the array, then by events. Each dict has kind and
            events as in `path_geometry`, a boolean present mask of shape (M,), length (m) and delay (s)
            vectors of shape (M,), and points of shape (M, N, 3) in world coordinates, m. Channel order
            follows the input. Missing channels have NaN coordinates, lengths and delays.

        Raises
        ------
        ValueError
            If the array is empty or malformed, a position is outside free space, a microphone coincides
            with the source, lmax is not positive or limit is not a positive integer.

        Notes
        -----
        The mask records which paths the search found. Walls, length limits and search settings
        can exclude a path.
        """
        lm = self._path_limits(lmax, limit)
        return self.prepare(source, array, lmax=lm)._group(limit)

    def path_transfers(self, source, array, freqs, *, lmax=None, limit=None, dtype=None):
        """Resolve the complex transfer function of one array into individual paths.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source in world coordinates, m.
        array : MicArray or array_like, shape (M, 3)
            Microphone positions in world coordinates, m.
        freqs : array_like, shape (F,)
            Frequencies in Hz. Values below 1 Hz give zero.
        lmax : float, optional
            Maximum 3D path length per microphone, m. Defaults to the room's max_length.
        limit : int, optional
            Keep at most this many paths in the order returned by `array_paths`.
        dtype : torch.dtype, optional
            Computation precision as in `transfer`.

        Returns
        -------
        list of dict
            Each entry from `array_paths` gains a complex transfer array of shape (M, F), relative to the
            free field at 1 m. Missing channels have zero response. The present mask records visibility.

        Raises
        ------
        ValueError
            If a position is outside free space, a microphone coincides with the source, freqs is empty,
            nonfinite or multidimensional, lmax is not positive, limit is not a positive integer or the torch
            backend does not support dtype.

        Notes
        -----
        Each path includes floor and ceiling images within lmax. On the same frequency grid,
        the sum over all paths matches transfer up to rounding. The highest frequency sets the
        quadrature spacing. The limit reduces output storage only.
        """
        f, lm = self._transfer_params(freqs, lmax, dtype)
        self._check_limit(limit)
        return self.prepare(source, array, lmax=lm)._group(limit, f, dtype)

    def prepare(self, source, array, *, lmax=None):
        """Find paths once for repeated frequency sweeps.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position in world coordinates, m.
        array : MicArray or array_like, shape (M, 3)
            Microphone positions in world coordinates, m.
        lmax : float, optional
            Maximum path length in metres. Defaults to the room's max_length.

        Returns
        -------
        PreparedPaths
            Paths for a fixed room, source, array and length limit. Positions are copied.
            Prepare again after changing the scene.

        Raises
        ------
        ValueError
            If a position is outside free space, a microphone coincides with the source
            or lmax is not positive.
        """
        start = perf_counter()
        lm = self._path_limits(lmax, None)
        s = self._check(source, "source")
        arr = array if isinstance(array, MicArray) else MicArray(array)
        mics, centre, slack = self._array_frame(s, arr)
        paths = [self._search(s, m, lm, centre, slack) for m in mics]
        return PreparedPaths(self, s, mics, paths, lm, perf_counter() - start)

    def _group_paths(self, s, mics, paths_by_mic, lm, limit, f, dtype):
        groups = {}
        plans = []
        for i, (m, paths) in enumerate(zip(mics, paths_by_mic, strict=True)):
            if f is not None:
                plans.append((m, paths, {}))
            for length, kind, corners, legs, row in self._routes(paths, m[2] - s[2], lm):
                events = self._path_events(corners, legs)
                group = groups.setdefault((kind, events), {})
                if i in group:
                    raise RuntimeError("duplicate event sequence at one microphone")
                group[i] = (length, corners, legs, row)

        def rank(key):
            return min(row[0] for row in groups[key].values()), key[1]

        result = []
        for kind, events in sorted(groups, key=rank)[:limit]:
            length = np.full(len(mics), np.nan)
            points = np.full((len(mics), len(events) + 2, 3), np.nan)
            if f is not None:
                response = np.zeros((len(mics), len(f)), complex)
            for i, (distance, corners, legs, row) in groups[kind, events].items():
                length[i] = distance
                points[i] = self._path_points(s, mics[i], corners, legs)
                if f is not None:
                    plans[i][2][id(row)] = response[i]
            result.append(dict(kind=kind, events=events, present=np.isfinite(length), length=length,
                               delay=length / C_SOUND, points=points))
            if f is not None:
                result[-1]["transfer"] = response
        for m, paths, targets in plans:
            if not targets:
                continue

            def collect(row, values):
                dest = targets.get(id(row))
                if dest is not None:
                    dest += values

            with self._lock:
                self.model.transfer(f, s, m, paths, lmax=lm, dtype=dtype, collect=collect)
            for dest in targets.values():
                dest[f < 1] = 0
        return result

    def _path_limits(self, lmax, limit):
        self._check_limit(limit)
        return self.params["max_length"] if lmax is None else _positive("lmax", lmax, inf=True)

    @staticmethod
    def _check_limit(limit):
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 1:
                raise ValueError("limit must be a positive integer")

    def _search(self, s, m, lm, near=None, slack=.1):
        cut = lm if math.isfinite(lm) else None
        with self._lock:
            return self.model.paths(s[:2], m[:2], near=near, slack=slack, lmax=cut, max_len=cut)

    @staticmethod
    def _routes(paths, dz, lm):
        for kind, rows in paths.items():
            for row in rows:
                if kind == "spec":
                    corners, legs = (), (row,)
                elif kind in ("d1", "d2"):
                    n = int(kind[1])
                    corners, legs = row[:n], row[n:]
                else:
                    _, corners, legs = row
                length = float(np.hypot(sum(leg.length for leg in legs), dz))
                if length <= lm:
                    yield length, kind, corners, legs, row

    @staticmethod
    def _path_events(corners, legs):
        events = []
        for i, leg in enumerate(legs):
            events.extend(("wall", int(k)) for k in leg.walls)
            if i < len(corners):
                events.append(("corner", int(corners[i])))
        return tuple(events)

    def _path_points(self, s, m, corners, legs):
        """Recover reflection points in the grid frame and return world coordinates."""
        nodes = [s[:2], *(self.geometry.corners[i].pos for i in corners), m[:2]]
        points = [nodes[0]]
        for i, leg in enumerate(legs):
            if leg.walls:
                ok, hits, _ = self.model.pf._trace(nodes[i], nodes[i + 1], leg.walls, leg.virt_a)
                if not ok or len(hits) != len(leg.walls) + 2:
                    raise RuntimeError("could not reconstruct the reflection points")
                points.extend(hits[1:-1])
            points.append(nodes[i + 1])
        xy = np.asarray(points)
        # Height varies linearly with cumulative distance in the unfolded plan.
        d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        z = s[2] + (m[2] - s[2]) * d / d[-1] if d[-1] else np.linspace(s[2], m[2], len(xy))
        return np.column_stack((xy + self.origin, z))

    def first_arrival(self, source, point, check_model=True):
        """Find the first arrival from the shortest unobstructed path around walls.

        The search is independent of the reflection and diffraction orders used for synthesis.

        Parameters
        ----------
        source, point : array_like, shape (3,)
            Positions, world frame, m; point is e.g. the centre of an array.
        check_model : bool, optional
            Also say whether the engine's path set holds this path.

        Returns
        -------
        dict or None
            None when the point cannot be reached. Keys: "length" (3D, m), "delay" (s), "azimuth" (degrees
            counterclockwise from +x: the plan direction the sound comes from, seen from the point; nan straight above
            or below the source), "corners" (the
            number of corners it bends at, 0 in sight), "kind" ("spec" for the direct sound, "d1", "d2", ... for 1,
            2, ... corners) and, with check_model, "modelled". The engine holds third-order paths only through a close
            corner pair and a corner at least third_order_far away (or, with close_triples, three close corners),
            fourth-order ones only with fourth_order and none around more corners; where it does not hold the path,
            its first arrival comes later or it has none.

        Raises
        ------
        ValueError
            If the source, or with check_model the point, is not in the free space, or if the point is not (x, y, z)
            or coincides with the source.
        """
        s, p = self._check(source, "source"), np.asarray(point, float)
        if p.shape != (3,):
            raise ValueError("point must be (x, y, z) in metres")
        p = self._check(p, "point") if check_model else self.to_grid(p)
        if math.dist(s, p) == 0.0:
            raise ValueError("the point coincides with the source")
        L, chain = self.geometry.shortest_path(s[:2], p[:2])
        if chain is None:
            return None
        frm = s[:2] if not chain else self.geometry.corners[chain[-1]].pos
        v = np.asarray(frm, float) - p[:2]
        az = math.degrees(math.atan2(v[1], v[0])) if math.hypot(v[0], v[1]) > 1e-9 else math.nan
        L3 = math.hypot(L, float(s[2]) - float(p[2]))
        out = dict(length=L3, delay=L3 / C_SOUND, azimuth=az, corners=len(chain),
                   kind="spec" if not chain else "d%d" % len(chain))
        if check_model:
            Lm = self.model.first_length(s, p, self.paths(source, point))
            out["modelled"] = bool(Lm <= L3 + 1e-6)
        return out

    def _array_frame(self, s, arr):
        """Validate the microphones and find the centre and radius for pruning image trees."""
        mics = [self._check(p, "microphone") for p in arr.positions]
        if any(math.dist(m, s) == 0.0 for m in mics):
            raise ValueError("a microphone coincides with the source")
        centre = self.to_grid(arr.centre)
        radius = max(math.dist(m[:2], centre) for m in mics)
        return mics, centre, max(0.1, radius + 1e-9)

    def _array_transfer(self, s, arr, freqs, lmax, dtype):
        mics, centre, slack = self._array_frame(s, arr)
        cut = lmax if math.isfinite(lmax) else None
        out = []
        with self._lock:
            for m in mics:
                pth = self.model.paths(s[:2], m[:2], near=centre, slack=slack, lmax=cut, max_len=cut)
                out.append(self.model.transfer(freqs, s, m, pth, lmax=lmax, dtype=dtype))
        return {k: np.stack([o[k] for o in out]) for k in out[0]}

    def transfer(self, source, arrays, freqs, lmax=None, components=False, dtype=None):
        """Transfer functions from the source to the microphones of one or more arrays.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position, world frame, m.
        arrays : MicArray, array_like of shape (M, 3), or list of MicArray
            The microphones. With a list, the legs from the source are computed once for all arrays.
        freqs : array_like, shape (F,)
            Frequencies, Hz; the response is 0 below 1 Hz. The BTM terms are summed on an edge grid set by
            the highest of them (btm_ppw points per wavelength), so a frequency asked for with higher ones differs
            slightly (of the order of 1e-3 relative) from the same frequency asked for alone.
        lmax : float, optional
            Paths longer than this (3D, m) are left out, and the plan path search stops there; default
            max_length. With inf no path is left out for its length and the search stops at max_length.
        components : bool, optional
            Return the parts by path kind instead of their sum.
        dtype : torch.dtype, optional
            torch.float32 or torch.float64. The default is float64 on the CPU and float32 on a GPU.
            The numpy backend always computes in float64.

        Returns
        -------
        ndarray of shape (M, F), dict, or list
            Complex transfer functions relative to the free field 1 m from the source, time convention e^{j w t}.
            With components, a dict of such arrays: "spec" (image sources), "d1", "d2", "d3", "d4" (single, double,
            third- and fourth-order diffraction; "d4" is zero unless fourth_order is on). For a list of arrays, a
            list of results.

        Raises
        ------
        ValueError
            If the source or a microphone is not in the free space (`is_free`) or a microphone coincides with the
            source, freqs is not a 1D array of finite numbers, lmax is not positive or the torch backend
            does not support dtype.
        """
        arrs, single = _as_arrays(arrays)
        s = self._check(source, "source")
        f, lm = self._transfer_params(freqs, lmax, dtype)
        res = []
        for arr in arrs:
            parts = self._array_transfer(s, arr, f, lm, dtype)
            res.append(parts if components else sum(parts.values()))
        return res[0] if single else res

    def _transfer_params(self, freqs, lmax, dtype):
        self.model._check_dtype(dtype)
        f = np.asarray(freqs, float)
        if f.ndim > 1 or not f.size or not np.all(np.isfinite(f)):
            raise ValueError("freqs must be a 1D array of finite frequencies, Hz")
        f = np.atleast_1d(f)
        lm = self.params["max_length"] if lmax is None else _positive("lmax", lmax, inf=True)
        return f, lm

    def transfer_grid(self, source, x, y, z, freqs, *, lmax=None, components=False, dtype=None):
        """Sample the complex transfer function on a horizontal grid.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position in world coordinates, m.
        x, y : array_like, shape (W,), (H,)
            Column and row coordinates in the world frame, m. Both retain their input order.
        z : float
            Receiver height above the floor, m.
        freqs : array_like, shape (F,)
            Frequencies in Hz, evaluated together as in `transfer`.
        lmax : float, optional
            Maximum path length, m. Defaults to the room's max_length.
        components : bool, optional
            Return a separate grid for each path kind.
        dtype : torch.dtype, optional
            Precision of the torch backend, as in `transfer`.

        Returns
        -------
        ndarray of shape (H, W, F) or dict
            Complex pressure relative to free field at 1 m. Entry [j, i] corresponds to (x[i], y[j], z).
            With components, the keys are "spec", "d1", "d2", "d3" and "d4". Samples outside free space
            and at the source are NaN. A valid sample with no paths has zero pressure.

        Raises
        ------
        ValueError
            If the source is outside free space, either axis or the frequency vector is empty, nonfinite or
            not one-dimensional, the height is outside the room, lmax is not positive or the torch backend
            does not support dtype.
        """
        s = self._check(source, "source")
        f, lm = self._transfer_params(freqs, lmax, dtype)
        x, y = np.asarray(x, float), np.asarray(y, float)
        if any(a.ndim != 1 or not a.size or not np.all(np.isfinite(a)) for a in (x, y)):
            raise ValueError("x and y must be nonempty 1D arrays of finite coordinates")
        if np.ndim(z) or _positive("z", z) >= self.height:
            raise ValueError("z must lie between the floor and the ceiling")
        shape = (len(y), len(x), len(f))
        keys = ("spec", "d1", "d2", "d3", "d4") if components else ("total",)
        grids = {k: np.full(shape, complex(np.nan, np.nan)) for k in keys}
        for j, row in enumerate(y):
            pts = np.column_stack((x, np.full(len(x), row), np.full(len(x), float(z))))
            valid = np.array([self.is_free(p) and not np.array_equal(self.to_grid(p), s) for p in pts])
            if not valid.any():
                continue
            parts = self._array_transfer(s, MicArray(pts[valid]), f, lm, dtype)
            if components:
                for k in keys:
                    grids[k][j, valid] = parts[k]
            else:
                grids["total"][j, valid] = sum(parts.values())
        return grids if components else grids["total"]

    def rir(self, source, arrays, fs=16000, duration=0.1, fmax=None, fmin=100.0, tail=False, t_join=None,
            fade=0.01, seed=None, lmax=None, components=False, dtype=None):
        """Impulse responses from the source to the microphones of one or more arrays.

        The deterministic early part holds the paths up to lmax, computed up to fmax with a raised-cosine roll-off
        over the top 10 % of the band, on a frequency grid of twice the length so that arrivals up to twice the
        duration do not wrap around. Below fmin a raised-cosine high-pass rising from 0 Hz removes the DC step and the
        growth of the UTD coefficients as k -> 0, which would otherwise leave an offset and slow tails over the whole
        response. Both tapers are zero-phase, and the DC bin is always left out.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position, world frame, m.
        arrays : MicArray, array_like of shape (M, 3), or list of MicArray
            The microphones, as in `transfer`.
        fs : float, optional
            Sampling rate, Hz.
        duration : float, optional
            Length of the responses, s.
        fmax : float, optional
            Highest frequency computed, Hz; default fs / 2, and a higher value (inf included) is taken as fs / 2. Left
            to a default above 4 kHz while the BTM terms run on the CPU, it gives a warning.
        fmin : float, optional
            Corner of the high-pass, Hz, below fmax; 0 turns it off.
        tail : bool, optional
            Add the diffuse tail (needs xi).
        t_join : float, optional
            Start of the fade-in of the tail, s; default lmax / c (to be given with lmax inf).
        fade : float, optional
            Length of the fade-in, s; 0 gives a step at t_join.
        seed : None, int or numpy.random.Generator, optional
            Seed of the noise of the tail. None draws new noise at every call; equal seeds give equal noise, so a
            data set needs a seed per response or one Generator for all.
        lmax : float, optional
            Paths longer than this (3D, m) are left out, and the plan path search stops there; default the
            shorter of max_length and c * duration. inf as in `transfer`.
        components : bool, optional
            Return the parts by path kind ("spec", "d1", "d2", "d3", "d4", and "tail" with tail) instead of their sum.
        dtype : torch.dtype, optional
            Precision of the torch backend, as in `transfer`.

        Returns
        -------
        ndarray of shape (M, n), dict, or list
            Impulse responses, n = round(duration * fs); a dict of parts with components; a list for a list of
            arrays.

        Raises
        ------
        ValueError
            If fs or duration is not a finite positive number, fmax or lmax is not a positive number or fmin is not
            in [0, fmax), if round(duration * fs) is below 2, if the source or a microphone is not in the free space
            (`is_free`) or a microphone coincides with the source, or if tail is asked for without xi, with lmax inf
            and no t_join, or with a t_join that is not finite or a fade that is not a finite length of at least 0.
            Also raised if the torch backend does not support dtype.

        Notes
        -----
        The BTM grid spacing depends on fmax. Increasing lmax can add corner pairs and height images.
        """
        arrs, single = _as_arrays(arrays)
        s = self._check(source, "source")
        self.model._check_dtype(dtype)
        _positive("fs", fs), _positive("duration", duration)
        n = int(round(duration * fs))
        if n < 2:
            raise ValueError("duration * fs must be at least 2 samples")
        if tail and self.xi is None:
            raise ValueError("the diffuse tail needs absorbing surfaces (xi); rigid rooms do not decay")
        if fmax is None and fs / 2 > 4000.0 and self.model.btm and str(self.model.device).startswith("cpu"):
            warnings.warn("fmax defaults to fs / 2 = %g Hz; on the CPU the BTM terms cost time with the square of "
                          "fmax: pass a lower fmax or use a GPU" % (fs / 2), stacklevel=2)
        fmax = fs / 2 if fmax is None else min(_positive("fmax", fmax, inf=True), fs / 2)
        if not 0 <= fmin < fmax:
            raise ValueError("fmin (%g Hz; 100 by default, 0 turns the high-pass off) must lie in [0, fmax) with fmax "
                             "%g Hz" % (fmin, fmax))
        lm = min(self.params["max_length"], C_SOUND * duration) if lmax is None else _positive("lmax", lmax, inf=True)
        nfft = 2 * n
        f = np.fft.rfftfreq(nfft, 1 / fs)
        band = np.nonzero((f > 0) & (f <= fmax))[0]
        fb = f[band]
        roll = 0.5 + 0.5 * np.cos(np.pi * np.clip((fb - 0.9 * fmax) / (0.1 * fmax), 0, 1))
        if fmin > 0:
            roll = roll * (0.5 - 0.5 * np.cos(np.pi * np.clip(fb / fmin, 0, 1)))
        out = []
        for arr in arrs:
            parts = self._array_transfer(s, arr, fb, lm, dtype)
            ir = {}
            for key, Gp in parts.items():
                G = np.zeros((len(arr), len(f)), complex)
                G[:, band] = Gp * roll
                ir[key] = np.fft.irfft(G, nfft, axis=1)[:, :n]
            out.append(ir)
        if tail:
            for ir, t in zip(out, self._tails(s, arrs, fs, n, lm, t_join, fade, seed)):
                ir["tail"] = t
        if not components:
            out = [sum(ir.values()) for ir in out]
        return out[0] if single else out

    def _tails(self, s, arrs, fs, n, lm, t_join, fade, seed, at_mics=False):
        """Diffuse tails [M_a, n] of the arrays for the source s (grid frame), as in rir."""
        if t_join is None and not math.isfinite(lm):
            raise ValueError("with lmax inf the tail needs t_join (by default lmax / c)")
        tj = lm / C_SOUND if t_join is None else float(t_join)
        return tail_ir(self.geometry.occ, self.cell, self.height, s[:2],
                       [np.array([self.to_grid(p) for p in a.positions]) for a in arrs], self.xi, fs, n,
                       t_join=tj, fade=fade, seed=seed, at_mics=at_mics)

    def rirs(self, sources, receivers, fs=16000, duration=0.1, **kwargs):
        """Impulse responses from each of several sources to each of several receivers, in the layout of gpuRIR.

        Parameters
        ----------
        sources : array_like, shape (S, 3)
            Source positions, world frame, m.
        receivers : array_like, shape (R, 3)
            Receiver positions, world frame, m. They are treated as one array (image trees shared around their
            centre), but the tail of each follows the diffusion envelope at its own position.
        fs : float, optional
            Sampling rate, Hz.
        duration : float, optional
            Length of the responses, s.
        **kwargs
            Arguments of `rir` (tail, fmax, lmax, ...) but components. With an int seed each source draws the
            noise of its tails from its own stream (``numpy.random.SeedSequence(seed).spawn``).

        Returns
        -------
        ndarray, shape (S, R, n)
            The array layout of ``gpuRIR.simulateRIR``, so that data pipelines written for it can take these.

        Raises
        ------
        ValueError
            If components is given, sources is not [S, 3] with S >= 1, or as `rir`.
        """
        if kwargs.get("components"):
            raise ValueError("rirs returns the sum of the parts; rir gives them with components=True")
        tail, seed = kwargs.pop("tail", False), kwargs.pop("seed", None)
        t_join, fade = kwargs.pop("t_join", None), kwargs.pop("fade", 0.01)
        if tail and self.xi is None:
            raise ValueError("the diffuse tail needs absorbing surfaces (xi); rigid rooms do not decay")
        src = np.atleast_2d(np.asarray(sources, float))
        if src.ndim != 2 or src.shape[1] != 3 or not len(src):
            raise ValueError("source positions must be an [S, 3] array of (x, y, z) in metres, S >= 1")
        for s in src:
            self._check(s, "source")
        arr = MicArray(receivers)
        _positive("fs", fs), _positive("duration", duration)
        n = int(round(duration * fs))
        if n < 2:
            raise ValueError("duration * fs must be at least 2 samples")
        lmax = kwargs.get("lmax")
        lm = min(self.params["max_length"], C_SOUND * duration) if lmax is None else _positive("lmax", lmax, inf=True)
        seeds = [seed] * len(src)
        if tail and not (seed is None or isinstance(seed, np.random.Generator)):
            ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            seeds = ss.spawn(len(src))
        out = np.zeros((len(src), len(arr), n))
        for i, s in enumerate(src):
            out[i] = self.rir(s, arr, fs=fs, duration=duration, **kwargs)
            if tail:
                out[i] += self._tails(self._check(s, "source"), [arr], fs, n, lm, t_join, fade, seeds[i],
                                      at_mics=True)[0]
        return out


class PreparedPaths:
    """Paths for a fixed source and array, returned by Room.prepare."""

    def __init__(self, room, source, mics, paths, lmax, seconds):
        self._room = room
        self._source = source
        self._mics = mics
        self._paths = paths
        self._lmax = lmax
        self._seconds = seconds

    def _group(self, limit, f=None, dtype=None):
        return self._room._group_paths(self._source, self._mics, self._paths, self._lmax, limit, f, dtype)

    def path_transfers(self, freqs, *, limit=None, dtype=None):
        """Resolve a frequency sweep into paths as in Room.path_transfers.

        Parameters
        ----------
        freqs : array_like, shape (F,)
            Frequencies in Hz.
        limit : int, optional
            Maximum number of paths to return.
        dtype : torch.dtype, optional
            Computation precision as in Room.transfer.

        Returns
        -------
        list of dict
            Path geometry and complex responses of shape (M, F).

        Raises
        ------
        ValueError
            If freqs is empty, multidimensional or nonfinite, limit is not a positive integer or the torch
            backend does not support dtype.
        """
        f, _ = self._room._transfer_params(freqs, self._lmax, dtype)
        self._room._check_limit(limit)
        return self._group(limit, f, dtype)

    def transfer(self, freqs, *, components=False, dtype=None, block_size=None, profile=False, cache_bytes=32 << 20):
        """Evaluate the stored paths at new frequencies.

        Parameters
        ----------
        freqs : array_like, shape (F,)
            Frequencies in Hz. Values below 1 Hz give zero.
        components : bool, optional
            Return separate responses by path kind.
        dtype : torch.dtype, optional
            Computation precision as in Room.transfer.
        block_size : int, optional
            Number of output frequencies per block. The highest frequency of the full
            sweep sets the edge grid for every block.
        profile : bool, optional
            Return the response and execution statistics as a pair.
        cache_bytes : int, optional
            Byte limit for binned edge responses and geometry keys shared across blocks
            of one microphone. Defaults to 32 MiB. Zero disables reuse.

        Returns
        -------
        ndarray or dict, optionally paired with a dict
            Complex pressure of shape (M, F) or one such array per path kind.
            Statistics include preparation and evaluation times in seconds, output bytes,
            device, precision, second-order integral counts, cache hits and peak cache bytes.

        Raises
        ------
        ValueError
            If freqs is empty, multidimensional or nonfinite, block_size is invalid, cache_bytes is not a
            nonnegative integer or the torch backend does not support dtype.
        """
        f, _ = self._room._transfer_params(freqs, self._lmax, dtype)
        if block_size is None:
            block_size = len(f)
        if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, (int, np.integer)) or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        cache = None
        if block_size < len(f) and cache_bytes and self._room.model.btm:
            cache = _BinCache(int(cache_bytes))
        if profile:
            counts = dict(torch=0, numba=0, triton=0)
            token = _kernel_counts.set(counts)
            start = perf_counter()
        try:
            result = self._evaluate(f, components, dtype, int(block_size), cache)
        finally:
            if profile:
                _kernel_counts.reset(token)
        if not profile:
            return result
        elapsed = perf_counter() - start
        model = self._room.model
        precision = "float64"
        if model.backend == "torch":
            cpu = torch.device(model.device).type == "cpu"
            precision = str(dtype or (torch.float64 if cpu else torch.float32)).split(".")[-1]
        fallback = None
        if counts["torch"] and model.btm_kernel != "torch":
            native = "float64" if model.btm_kernel == "numba" else "float32"
            fallback = "precision" if precision != native else "grid size"
        size = sum(v.nbytes for v in result.values()) if components else result.nbytes
        return result, dict(prepare_seconds=self._seconds, transfer_seconds=elapsed, output_bytes=size,
                            backend=model.backend, device=str(model.device), precision=precision,
                            search="numba" if model.pf.use_numba else "python", btm_kernel=model.btm_kernel,
                            btm_blocks=counts, fallback=fallback, cache_hits=cache.hits if cache else 0,
                            peak_cache_bytes=cache.peak if cache else 0)

    def _evaluate(self, f, components, dtype, block_size, cache):
        shape = (len(self._mics), len(f))
        keys = ("spec", "d1", "d2", "d3", "d4")
        result = {k: np.empty(shape, complex) for k in keys} if components else np.empty(shape, complex)
        peak = f.max()
        for i, (mic, paths) in enumerate(zip(self._mics, self._paths, strict=True)):
            if cache is not None:
                cache.clear()
            for start in range(0, len(f), block_size):
                sl = slice(start, start + block_size)
                block = f[sl]
                n = len(block)
                if self._room.model.btm and block.max() < peak:
                    block = np.append(block, peak)
                with self._room._lock:
                    parts = self._room.model.transfer(block, self._source, mic, paths, lmax=self._lmax,
                                                      dtype=dtype, cache=cache)
                if components:
                    for k in keys:
                        result[k][i, sl] = parts[k][:n]
                else:
                    result[i, sl] = sum(parts.values())[:n]
        return result
