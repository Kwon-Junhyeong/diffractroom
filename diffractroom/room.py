"""Rooms, microphone arrays, transfer functions and impulse responses.

World coordinates are in metres. The grid starts at origin, with z measured upwards from the floor.
For time dependence exp(j omega t), a direct path of length L gives exp(-j k L) / L relative to the field at 1 m.
"""
import copy
import math
import threading
import warnings
from collections.abc import Mapping
from functools import cached_property
from time import perf_counter
from typing import NamedTuple

import numpy as np
from scipy import ndimage

from . import presets as _presets
from .diffraction import _BinCache, _integration_stats, _IntegrationStats, require_torch
from .floorplan import CELL, _whole, random_floorplan
from .geometry import C_SOUND, GRAZE, ON_WALL, Geometry
from .maps import (_aligned_grid, _candidate_steps, _cell_step, _connected_blocks, _grid_angle_offset,
                   _positions, _rasterize_outlines, _rasterize_segments, _region_changes, _routes, _wall_yaw,
                   coarsen, fit_grid, load_floorplan_image, load_ros_map)
from .model import (Model, _frequencies, _grid_axis, _measurement, _path_legs, _plane_hits, _plane_impedance,
                    _real_numbers, _ReceiverLegs, z_images)
from .tail import _band_taper, tail_ir


_ARRIVAL_DTYPE = np.dtype([
    ("status", "U16"), ("delay", "f8"), ("model_delay", "f8"), ("model_in_window", "?"),
    ("time_margin", "f8"), ("azimuth", "f8"), ("corners", "i4"), ("early_peak", "f8"), ("tail_peak", "f8"),
])


def _check_arrivals(enabled):
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError("return_arrivals must be a boolean")


def _rotation(yaw):
    if not isinstance(yaw, (float, int, np.integer, np.floating)) or not math.isfinite(yaw):
        raise ValueError("yaw must be a finite angle in radians")
    if not yaw:
        return None
    c, s = math.cos(yaw), math.sin(yaw)
    if math.remainder(yaw, math.pi / 2) == 0:
        c, s = round(c), round(s)
    return np.array([[c, -s], [s, c]])


def _rotate_xy(points, rotation):
    # Coincident microphones must keep identical coordinates in every batch.
    x, y = points[..., 0], points[..., 1]
    points[..., 0], points[..., 1] = (x * rotation[0, 0] + y * rotation[1, 0],
                                      x * rotation[0, 1] + y * rotation[1, 1])


def _check_directivity(pattern):
    if pattern is not None and not callable(pattern):
        raise ValueError("source_directivity must be callable")


def _receiver_patterns(pattern, count):
    if pattern is None or callable(pattern):
        return (pattern,) * count
    if (not isinstance(pattern, (tuple, list)) or len(pattern) != count
            or any(p is not None and not callable(p) for p in pattern)):
        raise ValueError("receiver_directivity must be callable or give one callable or None per microphone")
    return tuple(pattern)


def _position_groups(mics):
    groups = {}
    for i, mic in enumerate(mics):
        groups.setdefault(tuple(mic), []).append(i)
    return list(groups.values())


def _shared_pattern(patterns):
    return all(pattern is patterns[0] for pattern in patterns)


def _array_scalar(value, name):
    a = _measurement(value, name)
    if a.ndim or a.dtype.kind not in "fiu" or not np.isfinite(a):
        raise ValueError(f"{name} must be a finite number")
    return float(a)


def cardioid(axis, *, alpha=0.5):
    """Make a first-order pressure pattern for a microphone or source.

    Parameters
    ----------
    axis : array_like, shape (3,)
        Forward direction in world coordinates. The vector need not be normalized.
    alpha : float, optional
        Omnidirectional fraction, from 0 (figure eight) through 0.5 (cardioid)
        to 1 (omnidirectional).

    Returns
    -------
    callable
        Signed pressure gain as a function of unit directions and frequencies.
    """
    raw = _measurement(axis, "axis")
    if not _real_numbers(axis, raw):
        raise ValueError("axis must contain real coordinates")
    try:
        v = np.asarray(raw, float)
    except OverflowError:
        raise ValueError("axis coordinates exceed the floating-point range") from None
    if v.shape != (3,) or not np.isfinite(v).all() or not np.any(v):
        raise ValueError("axis must be a nonzero finite vector with three coordinates")
    v = v / np.max(np.abs(v))
    v /= np.linalg.norm(v)
    a = _array_scalar(alpha, "alpha")
    if not 0 <= a <= 1:
        raise ValueError("alpha must be between 0 and 1")

    def pattern(directions, freqs):
        return a + (1. - a) * np.clip(directions @ v, -1., 1.)

    return pattern


def _half_step(value):
    a = np.asarray(value)
    if a.dtype.kind == "f" and a.itemsize < 8:
        info = np.finfo(a.dtype)
        exponent = math.frexp(max(float(info.tiny), abs(float(a))))[1]
        return math.ldexp(.5, exponent - info.nmant - 1)
    return 0.


def _array_centre(centre, height):
    raw = _measurement(centre, "centre")
    c = np.asarray(raw, float)
    if c.shape not in ((2,), (3,)):
        raise ValueError("centre must be (x, y) or (x, y, z)")
    values = centre if isinstance(centre, (list, tuple)) else raw
    z = values[2] if len(c) == 3 else height
    if z is None:
        raise ValueError("give the height as centre[2] or height=")
    error = np.array([_half_step(values[0]), _half_step(values[1]), _half_step(z)])
    return c[0], c[1], _array_scalar(z, "height"), error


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
        If the positions are not finite triples or the array is empty.
    """

    def __init__(self, positions):
        raw = _measurement(positions, "microphone positions")
        p = np.atleast_2d(np.asarray(raw, float))
        if p.ndim != 2 or p.shape[1] != 3 or not len(p):
            raise ValueError("microphone positions must be an [M, 3] array of (x, y, z) in metres, M >= 1")
        if not np.isfinite(p).all():
            raise ValueError("microphone coordinates must be finite")
        self.positions = p
        self._set_precision(raw.dtype)

    def _set_precision(self, dtype, error=None):
        if error is not None:
            error = tuple(map(tuple, np.broadcast_to(error, self.positions.shape))) if np.any(error) else None
        if error is not None or (dtype.kind == "f" and dtype.itemsize < 8):
            self._original = self.positions.tobytes(), dtype, error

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
            If the centre has the wrong shape, the height is missing or any coordinate is nonfinite.
        """
        x, y, z, error = _array_centre(centre, height)
        h = _array_scalar(side, "side") / 2
        error[:2] += _half_step(side) / 2
        array = cls([(x + dx, y + dy, z) for dx, dy in ((-h, -h), (h, -h), (-h, h), (h, h))])
        array._set_precision(array.positions.dtype, error)
        return array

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
            If n is not a positive integer, the centre has the wrong shape, the height
            is missing or any coordinate is nonfinite.
        """
        x, y, z, error = _array_centre(centre, height)
        if not _whole(n) or n < 1:
            raise ValueError("n must be a positive integer")
        n = int(n)
        dr = _half_step(radius)
        radius = _array_scalar(radius, "radius")
        a = np.radians(_array_scalar(start_deg, "start_deg")) + 2 * np.pi * np.arange(n) / n
        direction = np.column_stack((np.cos(a), np.sin(a)))
        da = min(np.pi, np.radians(_half_step(start_deg)))
        error = np.tile(error, (n, 1))
        error[:, :2] += dr * np.abs(direction)
        error[:, :2] += (abs(radius) + dr) * (da * np.abs(direction[:, ::-1]) + .5 * da ** 2)
        array = cls(np.column_stack((np.array([x, y]) + radius * direction, np.full(n, z))))
        array._set_precision(array.positions.dtype, error)
        return array

    @property
    def centre(self):
        """Plan centre (x, y) of the array, ndarray of shape (2,)."""
        return self.positions[:, :2].mean(0)

    @property
    def centre_xyz(self):
        """Array centre (x, y, z) in metres, ndarray of shape (3,)."""
        return self.positions.mean(0)

    def __len__(self):
        return len(self.positions)


def _mic_input(positions):
    if isinstance(positions, MicArray):
        raw = _measurement(positions.positions, "microphone positions")
        original = getattr(positions, "_original", None)
        if original is not None and raw.dtype == float and raw.nbytes == len(original[0]):
            if raw.tobytes() == original[0]:
                return raw, original[1], original[2]
            if raw.ndim == 2 and raw.shape[1] == 3:
                saved = np.frombuffer(original[0], float).reshape(raw.shape)
                if original[2] is None:
                    error = .5 * np.spacing(np.abs(saved).astype(original[1])).astype(float)
                else:
                    error = np.array(original[2])
                error[raw != saved] = 0.
                if error.any():
                    return raw, raw.dtype, tuple(map(tuple, error))
    else:
        raw = _measurement(positions, "microphone positions")
    return raw, raw.dtype, None


def _batch_size(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("channel_batch must be a positive integer")
    return int(value)


def _channel_groups(mics, size):
    """Paths carry the horizontal geometry. Height images share the receiver z."""
    start = 0
    while start < len(mics):
        stop = start + 1
        while stop < min(start + size, len(mics)) and mics[stop][2] == mics[start][2]:
            stop += 1
        yield slice(start, stop)
        start = stop


def _positive(name, v, inf=False):
    """v as a float, or a ValueError naming it unless it is a positive number, finite unless inf is allowed."""
    if isinstance(v, (str, bytes)) or np.iscomplexobj(v) or np.ma.is_masked(v):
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


class _RIRPlan(NamedTuple):
    """Sampling and frequency grid for a group of impulse responses."""

    fs: float
    n: int
    lmax: float
    fmin: float
    fmax: float
    nfft: int
    freqs: np.ndarray
    taper: np.ndarray
    dtype: object
    channel_batch: int
    source_directivity: object
    receiver_directivity: object = None

    @staticmethod
    def band(nfft, fs, fmin, fmax):
        f = np.fft.rfftfreq(nfft, 1 / fs)
        band = f[1:np.searchsorted(f, fmax, side="right")].copy()
        return band, _band_taper(band, fmin, fmax)

    def with_padding(self, nfft):
        if nfft == self.nfft:
            return self
        freqs, taper = self.band(nfft, self.fs, self.fmin, self.fmax)
        return self._replace(nfft=nfft, freqs=freqs, taper=taper)

    def inverse(self, values):
        spectrum = np.zeros((len(values), self.nfft // 2 + 1), complex)
        spectrum[:, 1:len(self.freqs) + 1] = values * self.taper
        return np.fft.irfft(spectrum, self.nfft, axis=1)[:, :self.n].copy()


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
    floor_xi, ceiling_xi : float or None, optional
        Override xi for the floor or ceiling. Use a positive normalized impedance or
        np.inf for a rigid surface. None inherits xi.
    tail_sampling : {"cell", "bilinear"}, optional
        Place the diffuse source and sample its energy in the containing cell
        or interpolate between neighbouring free cell centres. Defaults to "cell".
    wall_reflection : {"plane", "spherical"}, optional
        For vertical walls, use plane or spherical reflection coefficients on specular paths
        and paths with one or two UTD edges. The default is "plane". BTM integrals,
        higher orders and floor and ceiling images retain their usual coefficients.
    match_reflection_order : bool, optional
        For one or two edges, use max_reflections for the whole path. Each
        reflected term at an edge counts as one additional reflection. Higher
        orders retain the per-leg limit. By default all orders use per-leg limits.
    reflected_triples : bool, optional
        Include third-order diffraction at two ends of a wall face when a reflection
        returns to one of the edges. Both links must be shorter than third_order_far.
        Requires third-order BTM and at least one permitted reflection per leg.
    origin : (float, float), optional
        World (x, y) of the grid corner (0, 0), m.
    yaw : float, optional
        Counterclockwise angle in radians from world +x to grid +x.
    preset : {"fast", "quick", "accurate"}, optional
        Named setting of the path search (`PRESETS`).
    device : str or torch.device, optional
        Torch device of the transfer functions; default cuda when available.
    backend : {"torch", "numpy"}, optional
        Default "torch" when PyTorch is installed. "numpy" computes UTD diffraction only
        (``double_diffraction="utd"``).
    use_numba : bool, optional
        Compiled path search and response grid interpolation. Enabled by default when Numba is installed.
    shortest_only : bool, optional
        Use one shortest path in the floor plan per microphone. This skips wall
        reflections and other routes. Floor and ceiling images still follow
        floor_ceiling_order. A route outside the chosen diffraction model gives
        no early signal. Check first_arrivals before using the response.
    blend_shadow_boundaries : bool, optional
        In hybrid mode, use UTD near a shadow boundary to reduce abrupt changes
        as a single diffraction path appears or disappears. Default False.
    btm_grid_hz : float, optional
        Set a common BTM integration grid for separate frequency sweeps. The grid uses
        the higher of this value and the highest frequency in each sweep.
    btm_kernel : {"torch", "numba", "triton"}, optional
        Second- and third-order edge integrals. The default is "torch". "numba" runs on the CPU in float64
        and "triton" on CUDA in float32. PyTorch handles float32 on the CPU and float64 on CUDA.
    sound_speed : float, optional
        Uniform speed of sound in m/s, default 343. The impedance xi remains normalized by rho c.
    **params
        Parameters that override the preset (`PARAMETERS`).

    Attributes
    ----------
    geometry : Geometry
        Walls and convex corners of the grid (grid frame).
    floor_area : float
        Total area of free cells in square metres, including disconnected regions.
    input_floor_area : float
        Free area before reducing an image or ROS map. Otherwise equal to floor_area.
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
    Room.from_image, Room.from_ros_map, Room.from_segments, Room.from_wall_outlines, Room.random
    """

    tail_sampling = "cell"

    def __init__(self, occupancy, cell=0.2, height=2.5, xi=None, origin=(0.0, 0.0), preset="fast", device=None,
                 backend=None, use_numba=None, btm_kernel="torch", sound_speed=C_SOUND, yaw=0.,
                 wall_reflection="plane", match_reflection_order=False, reflected_triples=False, btm_grid_hz=None,
                 blend_shadow_boundaries=False, floor_xi=None, ceiling_xi=None, tail_sampling="cell",
                 shortest_only=False, **params):
        if not isinstance(tail_sampling, str) or tail_sampling not in ("cell", "bilinear"):
            raise ValueError("tail_sampling must be 'cell' or 'bilinear'")
        self.tail_sampling = tail_sampling
        occ = (np.asarray(occupancy) != 0).astype(np.uint8)
        if occ.ndim != 2 or not occ.size:
            raise ValueError("the occupancy grid must be 2D and not empty")
        cell, height = _positive("cell", cell), _positive("height", height)
        if xi is not None:
            xi = _positive("xi", xi)
        origin = np.array(origin, float, copy=True)
        if origin.shape != (2,) or not np.all(np.isfinite(origin)):
            raise ValueError("origin must be two finite numbers (x, y)")
        self._rotation = _rotation(yaw)
        self.yaw = float(yaw)
        if not (occ[0].all() and occ[-1].all() and occ[:, 0].all() and occ[:, -1].all()):
            occ = np.pad(occ, 1, constant_values=1)
            origin = origin - (cell if self._rotation is None else self._rotation @ [cell, cell])
        free = occ.size - np.count_nonzero(occ)
        if not free:
            raise ValueError("the occupancy grid has no free cell")
        self.input_floor_area = self.floor_area = free * cell * cell
        self.cell, self.height, self.xi, self.origin = cell, height, xi, origin
        scale = max(1., height, cell * max(occ.shape), *np.abs(origin))
        self._coord_tol = 8 * math.ulp(scale)
        self._source_tol = GRAZE + self._coord_tol
        self.preset = preset
        self.params = _presets.resolve(preset, **params)
        if not isinstance(blend_shadow_boundaries, (bool, np.bool_)):
            raise ValueError("blend_shadow_boundaries must be a boolean")
        if blend_shadow_boundaries and self.params["double_diffraction"] != "hybrid":
            raise ValueError("blend_shadow_boundaries requires double_diffraction='hybrid'")
        self.geometry = Geometry(occ, cell)
        if len(self.geometry.corners) > 1000:
            warnings.warn(f"Path search may be slow with {len(self.geometry.corners)} diffraction edges. "
                          "Check narrow passages before reducing the grid resolution.", stacklevel=2)
        self.model = Model(self.geometry, height, xi=xi, device=device, backend=backend, use_numba=use_numba,
                           floor_xi=floor_xi, ceiling_xi=ceiling_xi, shortest_only=shortest_only,
                           btm_kernel=btm_kernel, sound_speed=sound_speed, wall_reflection=wall_reflection,
                           match_reflection_order=match_reflection_order, reflected_triples=reflected_triples,
                           btm_grid_hz=btm_grid_hz, blend_shadow_boundaries=blend_shadow_boundaries,
                           **_presets.model_kwargs(self.params))
        self._lock = threading.RLock()

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "yaw" not in state:
            self.yaw, self._rotation = 0., None
        self._lock = threading.RLock()

    @classmethod
    def from_image(cls, path, cell=None, *, width=None, origin=(0., 0.), threshold=0.5, invert=False,
                   max_cell=None, allow_shrink=False, **kwargs):
        """Read a floor plan with dark walls on a light background.

        Parameters
        ----------
        path : str or path-like
            PNG or PGM file. PNG requires Pillow.
        cell : float, optional
            Width of one square pixel in metres. Supply either cell or width.
        width : float, optional
            Width of the entire image in metres, including wall thickness and margins.
        origin : array_like, shape (2,), optional
            World coordinates of the lower left image corner in metres.
        yaw : float, optional
            Image rotation in radians counterclockwise from world +x.
        threshold : float, optional
            Pixels with brightness below this value on a scale of 0 to 1 are walls.
        invert : bool, optional
            Reverse the brightness scale for light walls on a dark background.
        max_cell : float, optional
            Reduce the grid with fit_grid up to this cell size in metres. Omit to keep every pixel.
        allow_shrink : bool, optional
            Let fit_grid reduce free space. By default it preserves wall coordinates.
        **kwargs
            Arguments of Room.

        Returns
        -------
        Room

        Raises
        ------
        ValueError
            If the scale is missing or ambiguous, or an image or room setting is invalid.

        Notes
        -----
        The bottom row of pixels lies at the lowest grid y coordinates. Transparent
        pixels are free space. Remove labels and furniture before loading the plan.
        """
        if (width is None) == (cell is None):
            raise ValueError("provide either width in metres or cell in metres per pixel")
        grid = load_floorplan_image(path, threshold=threshold, invert=invert)
        if width is not None:
            cell = _positive("width", width) / grid.shape[1]
        return cls._from_map(grid, cell, origin, None, max_cell, allow_shrink, **kwargs)

    @classmethod
    def from_ros_map(cls, yaml_path, cell=None, unknown="solid", *, max_cell=None, allow_shrink=False,
                     keep_connected=None, keep_route=None, route_radius=0., max_detour=None, **kwargs):
        """Room from a ROS map (a YAML file and its PGM or PNG image).

        Parameters
        ----------
        yaml_path : str
            Path of the YAML file.
        cell : float or sequence of float, optional
            Cell size in metres, a positive integer multiple of the map resolution.
            With keep_connected or keep_route, a sequence selects the largest listed
            size that satisfies all constraints. None keeps the map resolution.
        unknown : {"solid", "free"}, optional
            How the pixels of unknown occupancy are read.
        keep_connected : array_like, shape (N, 2), optional
            Keep these world positions (x, y) in one floor region. Other regions may shrink or split.
        max_detour : float, optional
            Maximum increase in horizontal shortest path length in metres for every pair
            of keep_connected positions, relative to the input map. Each candidate grid
            may require a path search for every pair.
        keep_route : array_like of shape (N, 2) or sequence of such arrays, optional
            Preserve straight moves between consecutive (x, y) positions in each route.
            Routes can differ in length. If keep_connected is
            supplied, its points and all routes must share a floor region.
        route_radius : float or sequence of float, optional
            One horizontal radius in metres for all routes or one per route. Touching a
            wall or map boundary is a collision. The default checks the centre lines.
        max_cell : float, optional
            Fit a grid up to this cell size in metres while preserving connectivity.
            Use instead of cell to let fit_grid choose the alignment.
        allow_shrink : bool, optional
            Let fit_grid reduce free space. By default it preserves wall coordinates.
        **kwargs
            Arguments of `Room` (height, xi, preset, ...).

        Returns
        -------
        Room

        Notes
        -----
        The YAML origin sets the position and yaw of the grid. Supply all positions in world coordinates.
        Each convex grid vertex adds a diffraction edge. Coarser cells reduce spurious edges in noisy maps.
        With keep_connected or keep_route, specify cell. For each distinct size, the loader tries whole-pixel
        shifts of the lower left corner in row order, starting with the original alignment. If none works,
        the loader raises ValueError. A coarse cell containing any solid pixel stays solid.
        Connectivity does not guarantee the same path lengths or lines of sight.
        """
        if "yaw" in kwargs:
            raise ValueError("the ROS map origin already specifies yaw")
        occ, res, origin, yaw = load_ros_map(yaml_path, unknown=unknown, return_yaw=True)
        return cls._from_map(occ, res, origin, cell, max_cell, allow_shrink, yaw=yaw, keep_connected=keep_connected,
                             keep_route=keep_route, route_radius=route_radius, max_detour=max_detour, **kwargs)

    @classmethod
    def _from_map(cls, occ, res, origin, cell, max_cell, allow_shrink, *, keep_connected=None, keep_route=None,
                  route_radius=0., max_detour=None, yaw=0., **kwargs):
        if keep_connected is not None and cell is None:
            raise ValueError("keep_connected requires a fixed cell size on a ROS map")
        if max_detour is not None:
            if keep_connected is None:
                raise ValueError("max_detour requires keep_connected")
            max_detour = float(max_detour)
            if not math.isfinite(max_detour) or max_detour < 0:
                raise ValueError("max_detour must be finite and nonnegative")
        if keep_route is not None and cell is None:
            raise ValueError("keep_route requires a fixed cell size on a ROS map")
        if keep_route is None and (np.ndim(route_radius) or route_radius != 0.):
            raise ValueError("route_radius requires keep_route")
        rotation = _rotation(yaw)
        if rotation is not None:
            anchor = np.asarray(origin, float)
            if anchor.shape != (2,) or not np.isfinite(anchor).all():
                raise ValueError("origin must be two finite numbers (x, y)")
            if keep_connected is not None:
                keep_connected = (_positions(keep_connected, "keep_connected") - anchor) @ rotation
            if keep_route is not None:
                paths, route_radius = _routes(keep_route, route_radius)
                keep_route = [(path - anchor) @ rotation for path in paths]
                # Subtracting the world origin can round a tangent route away from a wall.
                uncertainty = 8 * np.finfo(float).eps * np.max(np.abs(anchor))
                route_radius = np.maximum(route_radius, ON_WALL) + uncertainty
            origin = (0., 0.)
        input_area = None
        if max_cell is not None or cell is not None:
            resolution = float(res)
            input_area = (occ.size - np.count_nonzero(occ)) * resolution * resolution
        if max_cell is not None:
            if cell is not None:
                raise ValueError("choose either cell or max_cell for a ROS map")
            occ, res, origin = fit_grid(occ, res, max_cell, origin=origin, allow_shrink=allow_shrink)
        elif allow_shrink:
            raise ValueError("allow_shrink requires max_cell")
        elif cell is not None:
            original = occ
            row = col = 0
            constrained = keep_connected is not None or keep_route is not None
            if np.ndim(cell):
                if not constrained:
                    raise ValueError("multiple cell sizes require keep_route or keep_connected")
                steps = _candidate_steps(resolution, cell)
                occ, row, col, step = _aligned_grid(original, resolution, steps, origin, keep_connected,
                                                   keep_route, route_radius, max_detour)
                res = step * resolution
            elif constrained:
                step = _cell_step(resolution, cell)
                occ, row, col = _connected_blocks(original, resolution, step, origin, keep_connected,
                                                  keep_route, route_radius, max_detour)
                res = step * resolution
            else:
                occ, res = coarsen(occ, res, cell)
                step = round(res / resolution)
            origin = (origin[0] + col * resolution, origin[1] + row * resolution)
            if res > resolution and not occ.all():
                split, lost = _region_changes(original, occ, step, row, col)
                if split or lost:
                    changes = []
                    if split:
                        changes.append(f"split {split} floor region" + ("s" if split > 1 else ""))
                    if lost:
                        changes.append(f"removed {lost} floor region" + ("s" if lost > 1 else ""))
                    warnings.warn(f"Coarsening to {res:g} m {' and '.join(changes)}. "
                                  "Use max_cell in Python or --max-cell on the command line to preserve connectivity.",
                                  stacklevel=3)
        if rotation is not None:
            origin = anchor + rotation @ origin
        room = cls(occ, cell=res, origin=origin, yaw=yaw, **kwargs)
        if input_area is not None:
            room.input_floor_area = input_area
        return room

    @classmethod
    def from_segments(cls, segments, cell=0.2, thickness=0.2, margin=0.4, fill_outside=True, *,
                      yaw=0., origin=(0., 0.), **kwargs):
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
        yaw : float or "auto", optional
            Grid rotation in radians counterclockwise from world +x. With
            "auto", choose a wall direction to minimize the total length
            of the shorter projections of the segments onto the grid axes.
        origin : (float, float), optional
            World position of a grid vertex, in metres. The grid extends far
            enough on each side to contain all the walls and the margin.
        **kwargs
            Arguments of `Room` (height, xi, preset, ...).

        Returns
        -------
        Room
        """
        return cls._from_lines(segments, None, cell, thickness, margin, fill_outside, yaw, origin, kwargs)

    @classmethod
    def from_wall_outlines(cls, outlines, cell=0.2, margin=0.4, fill_outside=True, *,
                           yaw=0., origin=(0., 0.), conservative=False, **kwargs):
        """Fill closed wall sections without adding thickness to their faces.

        Parameters
        ----------
        outlines : iterable of arrays of shape (N, 4)
            One array of segments (x0, y0, x1, y1) in metres per solid wall.
            Each array must form closed loops with matching endpoints. Segment
            order and direction do not matter. A point inside an odd number of
            loops in one array is solid, so nested loops form holes. Use
            separate arrays for solids whose overlap should remain solid.
        cell : float, optional
            Grid spacing in metres.
        margin : float, optional
            Space around the walls in metres.
        fill_outside : bool, optional
            Fill free space connected to the edge of the grid.
        yaw : float or "auto", optional
            Grid angle in radians counterclockwise from world +x, or infer
            it from the wall edges as in `Room.from_segments`.
        origin : (float, float), optional
            World position of a grid vertex in metres.
        conservative : bool, optional
            By default a cell is solid if its centre is inside the wall. A thin
            section can disappear between cell centres. With True, mark every
            cell that overlaps the wall interior by a positive area. Contact
            along a grid line or at a vertex alone does not count. This can
            narrow or close a doorway. Check the resulting clearance.
        **kwargs
            Arguments of `Room`.

        Returns
        -------
        Room
            Solid cells extend from floor to ceiling.

        Raises
        ------
        ValueError
            If an outline is open, covers no cells under the chosen rule or has invalid
            coordinates, or if `fill_outside` leaves no enclosed space.
        """
        if not isinstance(conservative, (bool, np.bool_)):
            raise ValueError("conservative must be a boolean")
        groups = [np.asarray(w, float) for w in outlines]
        if not groups or any(w.ndim != 2 or not len(w) or w.shape[1] != 4 for w in groups):
            raise ValueError("supply a nonempty (N, 4) segment array for each wall outline")
        lines = np.concatenate(groups)
        if not np.isfinite(lines).all():
            raise ValueError("wall outlines must be finite")
        sizes = [len(w) for w in groups]
        return cls._from_lines(lines, sizes, cell, None, margin, fill_outside, yaw, origin, kwargs,
                               conservative=conservative)

    @classmethod
    def _from_lines(cls, segments, sizes, cell, thickness, margin, fill_outside, yaw, origin, kwargs, *,
                    conservative=False):
        auto = isinstance(yaw, str) and yaw == "auto"
        rotation = None if auto else _rotation(yaw)
        anchor = np.asarray(origin, float)
        if anchor.shape != (2,) or not np.isfinite(anchor).all():
            raise ValueError("origin must be two finite numbers (x, y)")
        if auto or rotation is not None or anchor.any():
            segments = np.atleast_2d(np.array(segments, dtype=float, copy=True))
            if segments.ndim != 2 or segments.shape[1] not in (4, 5):
                raise ValueError("segments must be rows (x0, y0, x1, y1) or (x0, y0, x1, y1, thickness)")
            if auto:
                yaw = _wall_yaw(segments)
                rotation = _rotation(yaw)
            relative = segments[:, :4].reshape(-1, 2) - anchor
            xy = relative if rotation is None else relative @ rotation
            if auto and conservative and rotation is not None and anchor.any():
                offset = _grid_angle_offset(xy, cell, np.abs(anchor).max())
                if offset:
                    yaw += offset
                    rotation = _rotation(yaw)
                    xy = relative if rotation is None else relative @ rotation
            segments[:, :4] = xy.reshape(-1, 4)
        scale = np.abs(anchor).max()
        if sizes is None:
            occ, corner = _rasterize_segments(segments, cell, thickness, margin, fill_outside, scale)
        else:
            occ, corner = _rasterize_outlines(segments, sizes, cell, margin, fill_outside, scale, conservative)
        origin = anchor + (corner if rotation is None else rotation @ corner)
        return cls(occ, cell=cell, origin=origin, yaw=yaw, **kwargs)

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
        return cls(random_floorplan(seed, size=size), cell=CELL, **kwargs)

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
        if not p.ndim or p.shape[-1] not in (2, 3):
            raise ValueError("positions must have two or three coordinates")
        p[..., :2] -= self.origin
        if self._rotation is not None:
            _rotate_xy(p, self._rotation)
        # Preserve grid lines after subtracting a distant world origin.
        xy = p[..., :2]
        aligned = np.rint(xy / self.cell) * self.cell
        np.copyto(xy, aligned, where=np.abs(xy - aligned) <= self._coord_tol)
        return p

    def to_world(self, p):
        """Convert positions from the grid frame to the world frame.

        Parameters
        ----------
        p : array_like, shape (..., 2) or (..., 3)
            Positions along the grid axes in metres from the grid corner.

        Returns
        -------
        ndarray
            World positions in metres with the same shape and heights as `p`.
        """
        p = np.array(p, float)
        if not p.ndim or p.shape[-1] not in (2, 3):
            raise ValueError("positions must have two or three coordinates")
        if self._rotation is not None:
            _rotate_xy(p, self._rotation.T)
        p[..., :2] += self.origin
        return p

    def _grid_pattern(self, pattern):
        """Evaluate the pattern in world coordinates while tracing in the grid frame."""
        if pattern is None or self._rotation is None:
            return pattern

        def rotated(directions, freqs):
            world = directions.copy()
            _rotate_xy(world, self._rotation.T)
            return pattern(world, freqs)

        return rotated

    @property
    def sound_speed(self):
        """Speed of sound in this room, m/s."""
        return self.model.sound_speed

    @property
    def walls(self):
        """Wall segments, ndarray of shape (W, 2, 2): the two end points (x, y) of each wall, world frame, m."""
        return self.to_world(np.array([[w.p0, w.p1] for w in self.geometry.walls]).reshape(-1, 2, 2))

    @property
    def wall_impedances(self):
        """Normalized impedance in Room.walls order. Infinity denotes a rigid wall."""
        values = self.model._wall_xi
        if values is None:
            return np.full(len(self.geometry.walls), np.inf if self.xi is None else self.xi)
        return np.where(np.isnan(values), np.inf, values)

    def with_wall_impedances(self, values):
        """Return a separate room with new impedances on selected wall segments.

        Parameters
        ----------
        values : mapping
            Map zero-based indices in Room.walls to positive normalized impedances.
            Infinity makes a wall rigid. None restores the room default.

        Returns
        -------
        Room
            The geometry, floor and ceiling are unchanged. Prepare paths on this
            room to use the new materials.

        Raises
        ------
        ValueError
            For invalid indices or impedances, spherical reflection with different
            materials, or different materials on the two faces of a diffracting edge.
            Diffracting edges must retain the default rigid or finite boundary type.
        """
        if not isinstance(values, Mapping):
            raise ValueError("wall impedances must map wall indices to impedances")
        walls = self.wall_impedances
        for i, value in values.items():
            if (isinstance(i, bool) or not isinstance(i, (int, np.integer))
                    or not 0 <= i < len(walls)):
                raise ValueError(f"invalid wall index {i!r}")
            xi = _plane_impedance(value, self.xi, f"wall {i} impedance")
            walls[i] = np.inf if xi is None else xi
        default = np.inf if self.xi is None else self.xi
        changed = np.any(walls != default)
        if changed and self.model.wall_reflection != "plane":
            raise ValueError("wall overrides require plane reflection")
        corners = []
        for c in self.geometry.corners:
            i, j = sorted(c.faces)
            if walls[i] != walls[j]:
                raise ValueError(f"walls {i} and {j} meet at a diffracting edge and need the same impedance")
            if np.isinf(walls[i]) != (self.xi is None):
                raise ValueError(f"walls {i} and {j} must keep the default boundary type at a diffracting edge")
            corners.append(walls[i])
        with self._lock:
            room = copy.deepcopy(self)
        room.model._wall_xi = np.where(np.isinf(walls), np.nan, walls) if changed else None
        room.model._corner_xi = np.asarray(corners) if changed and self.xi is not None else None
        return room

    @property
    def corners(self):
        """Convex corners (diffracting vertical edges), ndarray of shape (C, 2), world frame, m."""
        return self.to_world(self.geometry._cpos)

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
        p = np.asarray(p, float)
        if p.shape not in ((2,), (3,)) or not np.isfinite(p).all():
            return False
        q = self.to_grid(p)
        ok = bool(self.geometry.free(q[0], q[1])) and self.geometry.wall_distance(q[0], q[1], ON_WALL) >= ON_WALL
        if len(q) > 2:
            ok = ok and 0.0 < q[2] < self.height
        return ok

    def route_clearance(self, positions):
        """Minimum clearance in metres along each straight segment of a trajectory.

        Parameters
        ----------
        positions : array_like, shape (N, 2), (N, 3) or (N, M, 3)
            World coordinates of a moving point or M microphones at N successive poses.
            With heights, clearance includes the floor and ceiling.

        Returns
        -------
        ndarray of shape (N-1,) or (N-1, M)
            Distance to the nearest surface between each pair of consecutive poses.
            Zero indicates an invalid endpoint, a crossing or contact. The wall contact
            tolerance is 1e-6 m. Each microphone follows its own straight segment.

        Raises
        ------
        ValueError
            If the coordinates are not finite, the shape is invalid or there are fewer than two poses.
        """
        points = np.asarray(positions, float)
        single = points.ndim == 2 and points.shape[-1] in (2, 3)
        array = points.ndim == 3 and points.shape[-1] == 3 and points.shape[1] > 0
        if not (single or array):
            raise ValueError("positions must have shape (N, 2), (N, 3) or (N, M, 3)")
        if len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("route clearance requires at least two finite poses")
        points = self.to_grid(points)
        xy = points[..., :2]
        valid = self.geometry.free(xy[..., 0], xy[..., 1], tol=0.)
        if points.shape[-1] == 3:
            z = points[..., 2]
            vertical = np.minimum(z, self.height - z)
            valid &= vertical > 0.
            vertical = np.minimum(vertical[:-1], vertical[1:])
        clearance = np.zeros_like(valid[:-1], dtype=float)
        for i in np.ndindex(clearance.shape):
            if valid[:-1][i] and valid[1:][i]:
                gap = self.geometry._wall_clearance(xy[:-1][i], xy[1:][i])
                clearance[i] = gap if points.shape[-1] == 2 else min(gap, vertical[i])
        return clearance

    def _free_mask(self, points):
        """Free microphones in grid coordinates, with the same wall clearance as is_free."""
        x, y, z = points.T
        ok = self.geometry.free(x, y) & (z > 0) & (z < self.height)
        for i in np.flatnonzero(ok):
            ok[i] = self.geometry.wall_distance(x[i], y[i], ON_WALL) >= ON_WALL
        return ok

    def _clear_cells(self, clearance):
        """World plan centres [K, 2] of the free cells at least clearance (m) from the nearest solid cell centre."""
        g = self.geometry
        dist = ndimage.distance_transform_edt(g.occ == 0) * g.cell
        c = np.argwhere((g.occ == 0) & (dist >= clearance))
        return self.to_world((c[:, ::-1] + 0.5) * g.cell)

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
                      line_of_sight=None, z=0.2, *, min_corners=None, max_corners=None, max_path_length=None):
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
        min_corners, max_corners : int, optional
            Inclusive bounds on the number of corners along a shortest path
            from the source to the array centre. A clear path has zero corners.
        max_path_length : float, optional
            Maximum length of that path in the floor plan, m. Unlike max_dist,
            this includes detours around walls. Any path filter excludes
            unreachable points, independently of the diffraction settings.

        Returns
        -------
        ndarray, shape (k, 3)
            Positions (x, y, z), world frame, m. The sample can be smaller
            than requested if the filters or spacing rule exclude candidates.

        Raises
        ------
        ValueError
            If n is not a whole number, z is outside the room, or a path
            filter is invalid or requires a source outside free space.
        """
        rng = np.random.default_rng(rng)
        if not 0.0 < z < self.height:
            raise ValueError("z must lie between the floor (0) and the ceiling (%g)" % self.height)
        if not float(n).is_integer():
            raise ValueError("n must be a whole number")
        filter_path = any(v is not None for v in (min_corners, max_corners, max_path_length))
        if filter_path:
            if not self.is_free(source):
                raise ValueError("path filters require a source in free space")
            start = self.to_grid(source)[:2]
            for key, value in (("min_corners", min_corners), ("max_corners", max_corners)):
                if value is not None and (np.ndim(value) or not _whole(value) or float(value) < 0):
                    raise ValueError(f"{key} must be a nonnegative integer")
            lower = 0 if min_corners is None else int(min_corners)
            upper = math.inf if max_corners is None else int(max_corners)
            if lower > upper:
                raise ValueError("min_corners cannot exceed max_corners")
            limit = math.inf
            if max_path_length is not None:
                if np.ndim(max_path_length) or isinstance(max_path_length, (bool, np.bool_)):
                    raise ValueError("max_path_length must be a finite positive number")
                limit = self._inclusive_limit(_positive("max_path_length", max_path_length))
            accept = self.geometry._path_filter(start, lower, upper, limit, self.model.pf.use_numba)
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
            if filter_path and not accept(self.to_grid(p)):
                continue
            out.append(p)
            if len(out) == n:
                break
        return np.array([(p[0], p[1], z) for p in out]).reshape(-1, 3)

    def line_of_sight(self, a, b):
        """Check whether the open segments between paired positions are clear of walls.

        Parameters
        ----------
        a, b : array_like, shape (..., 2) or (..., 3)
            World positions in metres. Only x and y are used. Leading dimensions
            broadcast, so two trajectories of length N give N pairs.

        Returns
        -------
        bool or ndarray of bool
            A single result for two points, otherwise one result per pair.

        Raises
        ------
        ValueError
            If the shapes are incompatible or an x or y coordinate is nonfinite.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        if any(not p.ndim or p.shape[-1] not in (2, 3) or not np.isfinite(p[..., :2]).all() for p in (a, b)):
            raise ValueError("each point must have finite x and y coordinates and an optional height")
        a, b = self.to_grid(a[..., :2]), self.to_grid(b[..., :2])
        if a.ndim == b.ndim == 1:
            return self.geometry.clear(a, b)
        return self.geometry.clear_segments(a, b, self.model.pf.use_numba)

    def visibility_intervals(self, source, microphone, *, times=None):
        """Find intervals of direct sound as a source and microphone move along straight segments.

        Parameters
        ----------
        source, microphone : array_like of shape (N, 2), (N, 3), (2,) or (3,)
            World coordinates in metres. A single point stays fixed. Two trajectories
            must use the same times. Each device moves at constant velocity between
            successive positions. Heights must stay between the floor and ceiling.
        times : array_like of shape (N,), optional
            Strictly increasing times in seconds. By default the poses are equally
            spaced from 0 to 1. Two fixed points use the endpoints 0 and 1.

        Returns
        -------
        ndarray of shape (K, 2)
            Start and end times of the intervals with a clear direct path. Isolated
            instants of contact or visibility do not split or add an interval.

        Raises
        ------
        ValueError
            If the times or positions are invalid, or either trajectory touches a wall.
        """
        paths = []
        size = None
        for name, points in (("source", source), ("microphone", microphone)):
            if np.iscomplexobj(points):
                raise ValueError(f"{name} must have real coordinates")
            points = np.asarray(points, float)
            if points.ndim == 1 and points.size in (2, 3):
                route = np.stack((points, points))
            elif points.ndim == 2 and len(points) >= 2 and points.shape[1] in (2, 3):
                if size is not None and size != len(points):
                    raise ValueError("source and microphone must have the same number of poses")
                size = len(points)
                route = points
            else:
                raise ValueError(f"{name} must be a point or a trajectory with at least two poses")
            if not np.all(self.route_clearance(route) > 0.):
                raise ValueError(f"{name} trajectory must stay in free space without touching a wall")
            paths.append(self.to_grid(points[..., :2]))
        size = size or 2
        if times is None:
            times = np.linspace(0., 1., size)
        else:
            if np.iscomplexobj(times):
                raise ValueError("times must be real")
            times = np.asarray(times, float)
            if times.shape != (size,) or not np.isfinite(times).all() or np.any(times[1:] <= times[:-1]):
                raise ValueError("times must be finite and strictly increasing, one per pose")
            if not math.isfinite(float(times[-1]) - float(times[0])):
                raise ValueError("times must span a finite duration")
        a, b = (np.broadcast_to(path, (size, 2)) for path in paths)
        intervals = []
        for i, (start, stop) in enumerate(zip(times, times[1:])):
            if np.array_equal(a[i], a[i + 1]) and np.array_equal(b[i], b[i + 1]):
                visible = [(0., 1.)] if self.geometry.clear(a[i], b[i]) else []
            else:
                visible = self.geometry._visible_intervals(a[i:i + 2], b[i:i + 2], self.model.pf.use_numba)
            for low, high in visible:
                left = start if low == 0. else start + low * (stop - start)
                right = stop if high == 1. else start + high * (stop - start)
                if right <= left:
                    continue
                if intervals and intervals[-1][1] == left:
                    intervals[-1][1] = right
                else:
                    intervals.append([left, right])
        return np.asarray(intervals, float).reshape(-1, 2)

    def _check(self, p, what):
        p = np.asarray(p, float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError("%s must be (x, y, z), three finite numbers in metres" % what)
        q = self.to_grid(p)
        if not self.is_free(p):
            label = f"{what} at ({p[0]:.12g}, {p[1]:.12g}, {p[2]:.12g}) m"
            if not 0.0 < p[2] < self.height:
                raise ValueError(f"{label} requires a height strictly between 0 and {self.height:.12g} m")
            if self.geometry.free(q[0], q[1]):
                raise ValueError(f"{label} lies on a wall face or corner")
            walls = self.walls
            lo, hi = walls.min(axis=(0, 1)), walls.max(axis=(0, 1))
            if np.any(p[:2] < lo) or np.any(p[:2] > hi):
                raise ValueError(f"{label} is outside the room bounds "
                                 f"(x from {lo[0]:.12g} to {hi[0]:.12g} m, y from {lo[1]:.12g} to {hi[1]:.12g} m)")
            raise ValueError(f"{label} lies inside a wall")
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
            Lists of paths by kind in the grid frame. "spec" covers image sources.
            "d1" to "d5" group paths by the enabled diffraction orders (`Model.paths`).

        Raises
        ------
        ValueError
            If the source or the microphone is not in the free space (`is_free`), if the microphone coincides with the
            source, or if near is farther than slack from the microphone.
        """
        s, m = self._check(source, "source"), self._check(mic, "microphone")
        if math.dist(s, m) <= self._source_tol:
            raise ValueError("the microphone coincides with the source")
        nr = None if near is None else self.to_grid(np.asarray(near, float)[:2])
        with self._lock:
            limit = self._inclusive_limit(self.params["max_length"])
            return self.model.paths(s[:2], m[:2], near=nr, slack=slack, max_len=limit)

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
            Each dict has a kind ("spec" for direct and reflected paths or "d1" through "d5" for diffraction),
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
        if math.dist(s, m) <= self._source_tol:
            raise ValueError("the microphone coincides with the source")
        paths = self._search(s, m, lm)
        candidates = [(length, self._path_events(corners, legs), kind, corners, legs)
                      for length, kind, corners, legs, _ in self._routes(paths, m[2] - s[2], lm)]
        candidates.sort(key=lambda item: item[:2])
        result = []
        for length, events, kind, corners, legs in candidates[:limit]:
            points = self._path_points(s, m, corners, legs)
            result.append(dict(kind=kind, length=length, delay=length / self.sound_speed, points=points, events=events))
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
        self._check_limit(limit)
        return self.prepare(source, array, lmax=lmax)._group(limit)

    def path_transfers(self, source, array, freqs, *, lmax=None, limit=None, dtype=None, source_directivity=None,
                       receiver_directivity=None):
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
        source_directivity : callable, optional
            Directional pressure gain as in `transfer`.
        receiver_directivity : callable or sequence, optional
            Microphone gains as in `transfer`.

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
        _check_directivity(source_directivity)
        return self.prepare(source, array, lmax=lm)._group(limit, f, dtype, source_directivity, receiver_directivity)

    def prepare(self, source, array, *, lmax=None, reuse=False):
        """Find paths once for repeated frequency sweeps.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position in world coordinates, m.
        array : MicArray or array_like, shape (M, 3)
            Microphone positions in world coordinates, m.
        lmax : float, optional
            Maximum path length in metres. Defaults to the room's max_length.
        reuse : bool, optional
            Keep binned diffraction responses and wall factors across transfer calls.
            Set btm_grid_hz on the room to use the same integration grid for different
            frequency bands. The transfer cache_bytes limit applies to all channels together.

        Returns
        -------
        PreparedPaths
            Paths for a fixed room, source, array and length limit. Positions are copied.
            Coincident microphones share the path search and edge integrals.
            Prepare again after changing the scene.

        Raises
        ------
        ValueError
            If a position is outside free space, a microphone coincides with the source
            or lmax is not positive.
        """
        start = perf_counter()
        if not isinstance(reuse, (bool, np.bool_)):
            raise ValueError("reuse must be a boolean")
        lm = self._path_limits(lmax, None)
        s = self._check(source, "source")
        arr = array if isinstance(array, MicArray) else MicArray(array)
        mics, centre, slack = self._array_frame(s, arr)
        found = {}
        paths = []
        for m in mics:
            key = tuple(m)
            if key not in found:
                found[key] = self._search(s, m, lm, centre, slack)
            paths.append(found[key])
        prepared = PreparedPaths(self, s, mics, paths, lm, perf_counter() - start)
        prepared._reuse = bool(reuse)
        return prepared

    def _group_paths(self, s, mics, paths_by_mic, lm, limit, f, dtype, source_directivity, receiver_directivity):
        source_directivity = self._grid_pattern(source_directivity)
        patterns = _receiver_patterns(receiver_directivity, len(mics))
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
                               delay=length / self.sound_speed, points=points))
            if f is not None:
                result[-1]["transfer"] = response
        for i, (m, paths, targets) in enumerate(plans):
            if not targets:
                continue

            def collect(row, values):
                dest = targets.get(id(row))
                if dest is not None:
                    dest += values

            with self._lock:
                self.model.transfer(f, s, m, paths, lmax=lm, dtype=dtype, collect=collect,
                                    source_directivity=source_directivity,
                                    receiver_directivity=self._grid_pattern(patterns[i]))
            for dest in targets.values():
                dest[f < 1] = 0
        return result

    def _path_limits(self, lmax, limit):
        self._check_limit(limit)
        lm = self.params["max_length"] if lmax is None else _positive("lmax", lmax, inf=True)
        return self._inclusive_limit(lm)

    def _inclusive_limit(self, length):
        # Grid translation and the scalar and vector norms can round in opposite directions.
        return length + max(self._coord_tol, 8 * math.ulp(length))

    def _coincident(self, a, b):
        return np.linalg.norm(a - b, axis=-1) <= self._source_tol

    @staticmethod
    def _check_limit(limit):
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 1:
                raise ValueError("limit must be a positive integer")

    def _search(self, s, m, lm, near=None, slack=.1):
        cut = lm if math.isfinite(lm) else None
        with self._lock:
            return self.model.paths(s[:2], m[:2], near=near, slack=slack, lmax=cut, max_len=cut)

    def _specular_paths(self, source, microphones, limit):
        """Wall sequences and grazing weights for the direct sound and wall reflections."""
        s = self.to_grid(source)
        limit = self._inclusive_limit(limit)
        cut = limit if math.isfinite(limit) else None
        with self._lock:
            return tuple(tuple((leg.walls, leg.weight)
                               for leg in self.model.pf.legs(s[:2], m[:2], max_len=cut,
                                                            max_order=0 if self.model.shortest_only else None)
                               if np.hypot(leg.length, m[2] - s[2]) <= limit)
                         for m in self.to_grid(microphones))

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
                ok, hits, _ = self.model.pf._trace(nodes[i], nodes[i + 1], leg.walls)
                if not ok or len(hits) != len(leg.walls) + 2:
                    raise RuntimeError("could not reconstruct the reflection points")
                points.extend(hits[1:-1])
            points.append(nodes[i + 1])
        return self._world_path(points, s[2], m[2])

    def _world_path(self, points, start_z, end_z):
        xy = np.asarray(points)
        # Height varies linearly with cumulative distance in the unfolded plan.
        d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        z = start_z + (end_z - start_z) * d / d[-1] if d[-1] else np.linspace(start_z, end_z, len(xy))
        return np.column_stack((self.to_world(xy), z))

    def first_arrival(self, source, point, check_model=True, *, lmax=None, return_path=False):
        """Find the first arrival from the shortest unobstructed path around walls.

        The search is independent of the reflection and diffraction orders used for synthesis.

        Parameters
        ----------
        source, point : array_like, shape (3,)
            Positions, world frame, m; point is e.g. the centre of an array.
        check_model : bool, optional
            Report whether the first arrival is in the path set within lmax.
        lmax : float, optional
            3D length limit in metres for model coverage, as in transfer. The geometric
            arrival is independent of this limit. Use the same limit as in synthesis.
        return_path : bool, optional
            Include the shortest path even if the synthesis model omits it.

        Returns
        -------
        dict or None
            None if no path reaches the point. Otherwise returns length in metres, delay in seconds,
            azimuth in degrees counterclockwise from +x toward the incoming sound (NaN for vertical
            paths), corners (number of bends) and kind ("spec" for direct sound, "d1" for one bend, etc.).
            With check_model, modelled indicates whether synthesis includes this arrival.
            model_length and model_delay give the shortest path in the model in metres
            and seconds. Both are None if no model path fits within lmax.
            With return_path, points contains the source, bends and receiver in world coordinates
            as an (N, 3) array. Each entry in events is ("corner", i) for a bend at room.corners[i].

        Raises
        ------
        ValueError
            If the source, or with check_model the point, is not in the free space, or if the point is not (x, y, z)
            or coincides with the source, or if lmax is not positive.
        """
        if isinstance(point, MicArray):
            raise ValueError("use first_arrivals for a MicArray or pass a single point")
        s, p = self._check(source, "source"), np.asarray(_measurement(point, "point"), float)
        lm = self._path_limits(lmax, None)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("point must be three finite coordinates (x, y, z) in metres")
        p = self._check(p, "point") if check_model else self.to_grid(p)
        if math.dist(s, p) <= self._source_tol:
            raise ValueError("the point coincides with the source")
        route = self.geometry.shortest_path(s[:2], p[:2], use_numba=self.model.pf.use_numba)
        out = self._geometric_arrival(s, p, route, return_path)
        if out is None or not check_model:
            return out
        length = math.inf
        if out["length"] <= lm + self._coord_tol:
            with self._lock:
                limit = lm if math.isfinite(lm) else self.model.pf.max_len
                direct = self.model.shortest_paths(s[:2], p[:2], limit, route)
                length = self.model.first_length(s, p, direct)
                if not self.model.shortest_only and not math.isfinite(length):
                    length = self.model.first_length(s, p, self._search(s, p, lm))
        return self._model_arrival(out, length, lm)

    def _geometric_arrival(self, s, p, route, return_path=False):
        """Describe a route between grid positions, with direction and optional points in world coordinates."""
        L, chain = route
        if chain is None:
            return None
        frm = s[:2] if not chain else self.geometry.corners[chain[-1]].pos
        v = np.asarray(frm, float) - p[:2]
        if self._rotation is not None:
            v = self._rotation @ v
        az = math.degrees(math.atan2(v[1], v[0])) if math.hypot(v[0], v[1]) > 1e-9 else math.nan
        L3 = float(np.hypot(L, float(s[2]) - float(p[2])))
        out = dict(length=L3, delay=L3 / self.sound_speed, azimuth=az, corners=len(chain),
                   kind="spec" if not chain else "d%d" % len(chain))
        if return_path:
            nodes = [s[:2], *(self.geometry.corners[i].pos for i in chain), p[:2]]
            out["points"] = self._world_path(nodes, s[2], p[2])
            out["events"] = tuple(("corner", i) for i in chain)
        return out

    def _model_arrival(self, out, length, limit):
        """Compare the shortest model path to the geometric arrival."""
        out.update(modelled=False, model_length=None, model_delay=None)
        if math.isfinite(length) and length <= limit:
            out.update(modelled=bool(length <= out["length"] + 1e-6), model_length=float(length),
                       model_delay=float(length / self.sound_speed))
        return out

    def first_arrivals(self, source, array, *, duration=0.1, lmax=None, return_path=False):
        """Check the first arrival at each microphone before synthesizing a response.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position in metres.
        array : MicArray or array_like, shape (M, 3)
            Microphone positions in metres, in channel order.
        duration : float, optional
            Response duration in seconds. The end of the window is excluded.
        lmax : float, optional
            Path length limit in metres, with the same default as rir.
        return_path : bool, optional
            Include the points and events of the shortest geometric path.

        Returns
        -------
        list of dict or None
            Each entry contains the fields of first_arrival, or None if there
            is no route. The status is "outside_window", "beyond_limit",
            "included", "no_model_path" or "later". The flag model_in_window
            indicates whether any model path arrives before the end of the
            window, irrespective of its pressure gain. time_margin is the time
            in seconds from the first geometric arrival to the earlier of
            the duration and path length limits. A negative value gives the
            shortfall, and zero means the arrival is on the boundary.
        """
        duration = _positive("duration", duration)
        limit = self._rir_limit(duration, lmax)
        arr = array if isinstance(array, MicArray) else MicArray(array)
        return [self._arrival_in_window(source, p, duration, limit, return_path) for p in arr.positions]

    def _arrival_in_window(self, source, point, duration, limit, return_path):
        a = self.first_arrival(source, point, lmax=limit, return_path=return_path)
        if a is None:
            return None
        return self._arrival_status(a, duration, limit)

    def _arrival_status(self, a, duration, limit):
        """Classify coverage in a half-open response window."""
        end = self.sound_speed * duration
        margin = min(duration, limit / self.sound_speed) - a["delay"]
        boundary = min(end, limit)
        if boundary <= self._inclusive_limit(a["length"]) and a["length"] <= self._inclusive_limit(boundary):
            margin = 0.
        a["time_margin"] = margin
        a["model_in_window"] = a["model_length"] is not None and self._inclusive_limit(a["model_length"]) < end
        if self._inclusive_limit(a["length"]) >= end:
            a["status"] = "outside_window"
        elif a["modelled"]:
            a["status"] = "included"
        elif a["length"] > self._inclusive_limit(limit):
            a["status"] = "beyond_limit"
        elif a["model_delay"] is None:
            a["status"] = "no_model_path"
        else:
            a["status"] = "later"
        return a

    def _arrival_table(self, s, arr, duration, limit, lengths, response):
        """Match the paths used for synthesis to the peak of each channel before adding the tail."""
        table = np.empty(len(arr), dtype=_ARRIVAL_DTYPE)
        lm = self._inclusive_limit(limit)
        for i, p in enumerate(self.to_grid(arr.positions)):
            route = self.geometry.shortest_path(s[:2], p[:2], use_numba=self.model.pf.use_numba)
            a = self._geometric_arrival(s, p, route)
            if a is None:
                table[i] = ("unreachable", np.nan, np.nan, False, np.nan, np.nan, -1, 0., 0.)
                continue
            self._model_arrival(a, lengths[i], lm)
            self._arrival_status(a, duration, limit)
            table[i] = (a["status"], a["delay"], a["model_delay"], a["model_in_window"], a["time_margin"],
                        a["azimuth"], a["corners"], 0., 0.)
        early = sum(response.values()) if isinstance(response, dict) else response
        table["early_peak"] = np.max(np.abs(early), axis=-1)
        return table

    def _array_frame(self, s, arr):
        """Validate the microphones and find the centre and radius for pruning image trees."""
        mics = self.to_grid(arr.positions)
        if not np.isfinite(mics).all():
            raise ValueError("microphone coordinates must be finite")
        invalid = np.flatnonzero(~self._free_mask(mics))
        if invalid.size:
            self._check(arr.positions[invalid[0]], "microphone")
        if self._coincident(mics, s).any():
            raise ValueError("a microphone coincides with the source")
        centre = self.to_grid(arr.centre)
        radius = max(math.dist(m[:2], centre) for m in mics)
        return mics, centre, max(0.1, radius + 1e-9)

    def _array_transfer(self, s, arr, freqs, lmax, dtype, channel_batch=1, source_directivity=None,
                        receiver_legs=None, receiver_directivity=None, lengths=None):
        lmax = self._inclusive_limit(lmax)
        source_directivity = self._grid_pattern(source_directivity)
        mics, centre, slack = self._array_frame(s, arr)
        cut = lmax if math.isfinite(lmax) else None
        out = {k: np.empty((len(arr), len(freqs)), complex) for k in self.model.components}
        patterns = _receiver_patterns(receiver_directivity, len(mics)) if receiver_directivity is not None else None
        groups = _position_groups(mics) if patterns is not None else None
        with self._lock:
            if patterns is not None and (len(groups) < len(mics) or not _shared_pattern(patterns)):
                for rows in groups:
                    mic = mics[rows[0]]
                    paths = self.model.paths(s[:2], mic[:2], near=centre, slack=slack, lmax=cut, max_len=cut,
                                             receiver_legs=receiver_legs)
                    receiver = mic, tuple(self._grid_pattern(patterns[j]) for j in rows)
                    if lengths is not None:
                        lengths[rows] = self.model.first_length(s, mic, paths)
                    parts = self.model._transfer_channels(freqs, s, mic[2], (paths,), lmax, dtype,
                                                          source_directivity=source_directivity, receiver=receiver)
                    del paths
                    for k in out:
                        out[k][rows] = parts[k]
                return out
            pattern = self._grid_pattern(patterns[0]) if patterns is not None else None
            for sl in _channel_groups(mics, channel_batch):
                paths = tuple(self.model.paths(s[:2], m[:2], near=centre, slack=slack, lmax=cut, max_len=cut,
                                               receiver_legs=receiver_legs)
                              for m in mics[sl])
                points = mics[sl] if len(paths) > 1 else mics[sl.start]
                if lengths is not None:
                    lengths[sl] = [self.model.first_length(s, m, group)
                                   for m, group in zip(mics[sl], paths, strict=True)]
                receiver = None if pattern is None else (points, (pattern,))
                parts = self.model._transfer_channels(freqs, s, mics[sl.start][2], paths, lmax, dtype,
                                                      source_directivity=source_directivity, receiver=receiver)
                del paths
                for k in out:
                    out[k][sl] = parts[k]
        return out

    def transfer(self, source, arrays, freqs, lmax=None, components=False, dtype=None, *, channel_batch=1,
                 source_directivity=None, receiver_directivity=None):
        """Transfer functions from the source to the microphones of one or more arrays.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position, world frame, m.
        arrays : MicArray, array_like of shape (M, 3), or list of MicArray
            The microphones. With a list, the legs from the source are computed once for all arrays.
        freqs : array_like, shape (F,)
            Finite real frequencies in Hz, in the desired output order.
            The response is zero below 1 Hz. The highest frequency
            sets the BTM grid. Set btm_grid_hz when creating the room to use the same
            grid for separate sweeps up to that frequency.
        lmax : float, optional
            Paths longer than this (3D, m) are left out, and the plan path search stops there; default
            max_length. With inf no path is left out for its length and the search stops at max_length.
        components : bool, optional
            Return the parts by path kind instead of their sum.
        dtype : torch.dtype, optional
            torch.float32 or torch.float64. The default is float64 on the CPU and float32 on a GPU.
            The numpy backend always computes in float64.
        channel_batch : int, optional
            Maximum consecutive microphones at the same height to evaluate together.
            Larger batches can reduce GPU transfers at the cost of more working memory.
        source_directivity : callable, optional
            Called with NumPy arrays of outgoing unit vectors (N, 3) in world axes and
            frequencies (F,) of at least 1 Hz. Return finite real or complex pressure gains, either
            a scalar, one value per direction (N,) or an array of shape (N, 1), (1, F)
            or (N, F). The default is omnidirectional. Each floor and ceiling image has
            its own direction. Edge integrals use the stationary path direction.
        receiver_directivity : callable or sequence, optional
            Same gain convention, with directions pointing from the microphone
            toward the last interaction or source. Pass one pattern for the array
            or one callable or None per channel. The same order applies to each
            array. A shared pattern allows batching at distinct positions.
            Coincident channels share the edge integrals even with different patterns.

        Returns
        -------
        ndarray of shape (M, F), dict, or list
            Complex transfer functions relative to the free field 1 m from the source, time convention e^{j w t}.
            With components, a dict of such arrays: "spec" (image sources) and "d1" through "d4"
            (diffraction by order). With shortest_fifth=True, "d5" contains the contribution from
            the shortest path if it has five bends. For a list of arrays, a list of results.

        Raises
        ------
        ValueError
            If the source or a microphone is not in the free space (`is_free`) or a microphone coincides with the
            source, freqs is not a 1D array of finite numbers, lmax is not positive, channel_batch is not a
            positive integer or the torch backend does not support dtype.
        """
        arrs, single = _as_arrays(arrays)
        s = self._check(source, "source")
        f, lm = self._transfer_params(freqs, lmax, dtype)
        channel_batch = _batch_size(channel_batch)
        _check_directivity(source_directivity)
        res = []
        for arr in arrs:
            parts = self._array_transfer(s, arr, f, lm, dtype, channel_batch, source_directivity,
                                         receiver_directivity=receiver_directivity)
            res.append(parts if components else sum(parts.values()))
        return res[0] if single else res

    def _transfer_params(self, freqs, lmax, dtype):
        self.model._check_dtype(dtype)
        f = _frequencies(freqs)
        if not len(f):
            raise ValueError("freqs must contain at least one frequency")
        lm = self.params["max_length"] if lmax is None else _positive("lmax", lmax, inf=True)
        return f, lm

    def transfer_grid(self, source, x, y, z, freqs, *, lmax=None, components=False, dtype=None, channel_batch=1,
                      source_directivity=None, receiver_directivity=None):
        """Sample the complex transfer function on a horizontal grid.

        Parameters
        ----------
        source : array_like, shape (3,)
            Source position in world coordinates, m.
        x, y : array_like, shape (W,), (H,)
            Real column and row coordinates in the world frame, m. Both retain their input order.
            Use strictly increasing or decreasing coordinates for OrderMaps.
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
        channel_batch : int, optional
            Maximum valid points from one grid row to evaluate together.
        source_directivity : callable, optional
            Directional pressure gain as in `transfer`.
        receiver_directivity : callable, optional
            A single microphone pattern shared by all points.

        Returns
        -------
        ndarray of shape (H, W, F) or dict
            Complex pressure relative to free field at 1 m. Entry [j, i] corresponds to (x[i], y[j], z).
            Component keys match `transfer`, including "d5" with shortest_fifth=True. Samples outside free space
            and at the source are NaN. A valid sample with no paths has zero pressure.

        Raises
        ------
        ValueError
            If the source is outside free space, either axis or the frequency vector is empty, nonfinite or
            not one-dimensional, the height is outside the room, lmax is not positive, channel_batch is not a
            positive integer or the torch backend does not support dtype.
        """
        shape, keys, rows = self._grid_rows(source, x, y, z, freqs, lmax, components, dtype, channel_batch,
                                            source_directivity, receiver_directivity)
        grids = {k: np.empty(shape, complex) for k in keys}
        for j, row in enumerate(rows):
            for k in keys:
                grids[k][j] = row[k]
        return grids if components else grids["total"]

    def iter_transfer_grid(self, source, x, y, z, freqs, *, lmax=None, components=False, dtype=None, channel_batch=1,
                           source_directivity=None, receiver_directivity=None):
        """Compute one row of a horizontal sound field at a time.

        Parameters
        ----------
        source, x, y, z, freqs
            Source position, grid axes, height and frequencies as in `transfer_grid`.
        lmax, components, dtype, channel_batch, source_directivity, receiver_directivity
            Same options as `transfer_grid`.

        Returns
        -------
        iterator of ndarray or dict
            Each row corresponds to one y coordinate in input order and has its own storage.
            A row has shape (len(x), number of frequencies), or one such array per path kind
            when components=True. Points outside free space and at the source are NaN.

        Raises
        ------
        ValueError
            For invalid inputs as in `transfer_grid`. Errors in individual rows occur during iteration.
        """
        _, _, rows = self._grid_rows(source, x, y, z, freqs, lmax, components, dtype, channel_batch,
                                     source_directivity, receiver_directivity)
        return rows if components else (row["total"] for row in rows)

    def _grid_rows(self, source, x, y, z, freqs, lmax, components, dtype, channel_batch,
                   source_directivity, receiver_directivity):
        s = self._check(source, "source").copy()
        f, lm = self._transfer_params(freqs, lmax, dtype)
        f = f.copy()
        channel_batch = _batch_size(channel_batch)
        _check_directivity(source_directivity)
        if receiver_directivity is not None and not callable(receiver_directivity):
            raise ValueError("receiver_directivity must be callable for a grid")
        x, y = _grid_axis(x, "x"), _grid_axis(y, "y")
        if np.ndim(z) or not _real_numbers(z, np.asarray(z)) or _positive("z", z) >= self.height:
            raise ValueError("z must lie between the floor and the ceiling")
        shape = (len(y), len(x), len(f))
        keys = self.model.components if components else ("total",)
        pts = np.empty((len(x), 3))
        pts[:, 0], pts[:, 2] = x, float(z)

        def rows():
            for coordinate in y:
                pts[:, 1] = coordinate
                grid = self.to_grid(pts)
                valid = self._free_mask(grid) & ~self._coincident(grid, s)
                row = {k: np.full(shape[1:], complex(np.nan, np.nan)) for k in keys}
                if valid.any():
                    parts = self._array_transfer(s, MicArray(pts[valid]), f, lm, dtype, channel_batch,
                                                 source_directivity, receiver_directivity=receiver_directivity)
                    if components:
                        for k in keys:
                            row[k][valid] = parts[k]
                    else:
                        row["total"][valid] = sum(parts.values())
                    del parts
                yield row

        return shape, keys, rows()

    def _rir_nfft(self, n, fs, lm, dz=0.):
        # A path leg lies within the room diagonal between consecutive reflections.
        model = self.model
        diagonal = math.hypot(*self.geometry.occ.shape) * self.cell
        segments = max(int(self.params["max_reflections"]) + 1, 5 * (max(model.mod, model.mod3) + 1))
        plan = diagonal * segments if math.isfinite(lm) else float(self.params["max_length"])
        vertical = min(dz, self.height) if model.mz is None else (2 * model.mz + 2) * self.height
        distance = min(lm, math.hypot(plan, vertical))
        if model.btm and self.geometry.corners:
            # Each integrated edge can lengthen both adjacent legs by at most one span.
            span = model.btm_span
            extra = 4 * span if model.order4 else 0.
            distance += min(8 * span, model.btm_margin + extra) if math.isfinite(lm) else 8 * span
        return max(2 * n, n + math.ceil(distance * fs / self.sound_speed))

    def rir(self, source, arrays, fs=16000, duration=0.1, fmax=None, fmin=100.0, tail=False, t_join=None,
            fade=0.01, seed=None, lmax=None, components=False, dtype=None, *, return_paths=False, channel_batch=1,
            source_directivity=None, receiver_directivity=None, return_arrivals=False):
        """Impulse responses from the source to the microphones of one or more arrays.

        The deterministic early part holds the paths up to lmax, computed up to fmax with a raised-cosine roll-off
        over the top 10 % of the band. The FFT includes padding for late arrivals.
        Below fmin a raised-cosine high-pass rising from 0 Hz removes the DC step and the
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
            If the band contains no frequency with nonzero gain, the early response is silent
            and a warning gives the frequency of the first positive FFT bin.
        fmin : float, optional
            Corner of the high-pass, Hz, below fmax; 0 turns it off.
        tail : bool, optional
            Add the diffuse tail (needs absorption). The same frequency tapers apply to the
            diffuse field before the time envelope and fade.
        t_join : float, optional
            Earliest start of the tail in seconds. Defaults to lmax / c and is required
            for infinite lmax. Each microphone waits for its first geometric arrival.
        fade : float, optional
            Length of the fade-in in seconds. Zero gives a step.
        seed : None, int or numpy.random.Generator, optional
            Seed of the noise of the tail. None draws new noise at every call; equal seeds give equal noise, so a
            data set needs a seed per response or one Generator for all.
        lmax : float, optional
            Paths longer than this (3D, m) are left out, and the plan path search stops there; default the
            shorter of max_length and c * duration. inf as in `transfer`.
        components : bool, optional
            Return the parts by path kind as in `transfer`, plus "tail" when enabled.
        dtype : torch.dtype, optional
            Precision of the torch backend, as in `transfer`.
        return_paths : bool, optional
            Keep the plan paths used to synthesize the early response.
        return_arrivals : bool, optional
            Report first arrivals and the early and diffuse peaks at each microphone.
        channel_batch : int, optional
            Maximum consecutive microphones at the same height per batch, as in Room.transfer.
        source_directivity : callable, optional
            Directional pressure gain as in Room.transfer. Applies to early paths only.
        receiver_directivity : callable or sequence, optional
            Microphone gains as in Room.transfer. The diffuse tail is omnidirectional.
            The diffuse tail is unchanged.

        Returns
        -------
        ndarray of shape (M, n), dict, list or tuple
            Impulse responses, n = round(duration * fs); a dict of parts with components; a list for a list of
            arrays. With return_paths, a pair of the responses and the corresponding PreparedPaths
            object or list of objects in array order. The diffuse tail has no path geometry.
            With return_arrivals, append a structured array of shape (M,) or a list of these arrays
            to the result, after the paths if requested. See `rirs` for the fields.

        Raises
        ------
        ValueError
            If fs or duration is not a finite positive number, fmax or lmax is not a positive number or fmin is not
            in [0, fmax), if round(duration * fs) is below 2, if the source or a microphone is not in the free space
            (`is_free`) or a microphone coincides with the source. For a diffuse tail, at least one surface must absorb
            sound. Supply a finite t_join if lmax is infinite. The fade must be finite and nonnegative.
            Also raised if channel_batch is not a positive integer or the torch backend does not support dtype.

        Notes
        -----
        Lowering fmax reduces the number of frequencies. The BTM grid uses the higher of the
        top frequency in the band and btm_grid_hz. Lowering fmax below btm_grid_hz leaves the
        grid unchanged. Increasing lmax can add corner pairs and height images.
        """
        _check_arrivals(return_arrivals)
        arrs, single = _as_arrays(arrays)
        s = self._check(source, "source")
        plan = self._rir_plan(fs, duration, tail, fmin=fmin, fmax=fmax, lmax=lmax, dtype=dtype,
                              channel_batch=channel_batch, source_directivity=source_directivity,
                              receiver_directivity=receiver_directivity)
        out, prepared, arrivals = [], [], []
        for arr in arrs:
            paths = self.prepare(source, arr, lmax=plan.lmax) if return_paths else None
            if return_paths:
                prepared.append(paths)
            lengths = np.empty(len(arr)) if return_arrivals else None
            out.append(self._early(s, arr, plan, components, paths, lengths=lengths))
            if return_arrivals:
                arrivals.append(self._arrival_table(s, arr, duration, plan.lmax, lengths, out[-1]))
        if tail:
            for i, t in enumerate(self._tails(s, arrs, plan, t_join, fade, seed)):
                if return_arrivals:
                    arrivals[i]["tail_peak"] = np.max(np.abs(t), axis=-1)
                if components:
                    out[i]["tail"] = t
                else:
                    out[i] += t
        results = [out[0] if single else out]
        if return_paths:
            results.append(prepared[0] if single else prepared)
        if return_arrivals:
            results.append(arrivals[0] if single else arrivals)
        return tuple(results) if len(results) > 1 else results[0]

    def _rir_limit(self, duration, lmax):
        if lmax is None:
            return min(self.params["max_length"], self.sound_speed * duration)
        return _positive("lmax", lmax, inf=True)

    def _rir_plan(self, fs, duration, tail, *, fmax=None, fmin=100., lmax=None, dtype=None, channel_batch=1,
                  source_directivity=None, receiver_directivity=None):
        _check_directivity(source_directivity)
        self.model._check_dtype(dtype)
        _positive("fs", fs)
        _positive("duration", duration)
        # Preserve the input precision when rounding half a sample.
        samples = duration * fs
        if not math.isfinite(samples):
            raise ValueError("duration * fs must be finite")
        n = int(round(samples))
        if n < 2:
            raise ValueError("duration * fs must be at least 2 samples")
        if (tail and self.model.floor_xi is None and self.model.ceiling_xi is None
                and not np.isfinite(self.wall_impedances).any()):
            raise ValueError("the diffuse tail needs absorbing surfaces (xi); rigid rooms do not decay")
        if fmax is None and fs / 2 > 4000.0 and self.model.btm and str(self.model.device).startswith("cpu"):
            advice = "A lower fmax can reduce the cost of BTM integrals on the CPU."
            if self.model.btm_grid_hz is not None:
                advice = (f"Lowering fmax below btm_grid_hz ({self.model.btm_grid_hz:g} Hz) reduces the "
                          "bandwidth but leaves the BTM grid unchanged.")
            warnings.warn(f"fmax defaults to fs / 2 = {fs / 2:g} Hz. {advice}", stacklevel=3)
        fmax = fs / 2 if fmax is None else min(_positive("fmax", fmax, inf=True), fs / 2)
        if not 0 <= fmin < fmax:
            raise ValueError("fmin (%g Hz; 100 by default, 0 turns the high-pass off) must lie in [0, fmax) with fmax "
                             "%g Hz" % (fmin, fmax))
        lm = self._rir_limit(duration, lmax)
        channel_batch = _batch_size(channel_batch)
        nfft = self._rir_nfft(n, fs, lm)
        fb, roll = _RIRPlan.band(nfft, fs, fmin, fmax)
        return _RIRPlan(fs, n, lm, fmin, fmax, nfft, fb, roll, dtype, channel_batch, source_directivity,
                        receiver_directivity)

    def _early(self, s, arr, plan, components=False, paths=None, receiver_legs=None, lengths=None):
        if plan.receiver_directivity is not None:
            plan = plan._replace(receiver_directivity=_receiver_patterns(plan.receiver_directivity, len(arr)))
        if self.model.mz is not None or self._rir_nfft(plan.n, plan.fs, plan.lmax, self.height) == plan.nfft:
            return self._early_block(s, arr, plan, components, paths, receiver_legs, lengths)

        # A distant microphone must not change the frequency grid of the other channels.
        sizes = [self._rir_nfft(plan.n, plan.fs, plan.lmax, abs(z - s[2])) for z in arr.positions[:, 2]]
        if min(sizes) == max(sizes):
            return self._early_block(s, arr, plan.with_padding(sizes[0]), components, paths, receiver_legs, lengths)
        blocks = []
        cuts = [0, *(np.flatnonzero(np.diff(sizes)) + 1), len(arr)]
        for start, stop in zip(cuts, cuts[1:]):
            sl = slice(start, stop)
            subset = None
            if paths is not None:
                subset = PreparedPaths(self, s, paths._mics[sl], paths._paths[sl], paths._lmax, paths._seconds)
            group = plan.with_padding(sizes[start])
            if group.receiver_directivity is not None:
                group = group._replace(receiver_directivity=group.receiver_directivity[sl])
            first = None if lengths is None else lengths[sl]
            microphones = MicArray(arr.positions[sl])
            blocks.append(self._early_block(s, microphones, group, components, subset, receiver_legs, first))
        if components:
            return {k: np.concatenate([b[k] for b in blocks]) for k in self.model.components}
        return np.concatenate(blocks)

    def _early_block(self, s, arr, plan, components, paths, receiver_legs=None, lengths=None):
        if not np.any(plan.taper):
            warnings.warn("No frequency below fmax has nonzero gain. The early response is silent. "
                          f"Increase duration or set fmax above {plan.fs / plan.nfft:.8g} Hz.", stacklevel=4)
        if paths is not None and lengths is not None:
            lengths[:] = [self.model.first_length(s, m, rows)
                          for m, rows in zip(paths._mics, paths._paths, strict=True)]
        if paths is None:
            parts = self._array_transfer(s, arr, plan.freqs, plan.lmax, plan.dtype, plan.channel_batch,
                                         plan.source_directivity, receiver_legs, plan.receiver_directivity, lengths)
        elif len(plan.freqs):
            parts = paths.transfer(plan.freqs, components=True, dtype=plan.dtype, channel_batch=plan.channel_batch,
                                   source_directivity=plan.source_directivity,
                                   receiver_directivity=plan.receiver_directivity)
        else:
            parts = {key: np.empty((len(arr), 0), complex) for key in self.model.components}
        if components:
            return {key: plan.inverse(values) for key, values in parts.items()}
        return plan.inverse(sum(parts.values()))

    def _tails(self, s, arrs, plan, t_join, fade, seed, at_mics=False):
        if t_join is None and not math.isfinite(plan.lmax):
            raise ValueError("with lmax inf the tail needs t_join (by default lmax / c)")
        tj = plan.lmax / self.sound_speed if t_join is None else float(t_join)
        arrays = [self.to_grid(a.positions) for a in arrs]

        def arrival(p):
            length, _ = self.geometry.shortest_path(s[:2], p[:2], use_numba=self.model.pf.use_numba)
            return np.hypot(length, s[2] - p[2]) / self.sound_speed

        times = [[arrival(p) for p in mics] for mics in arrays]
        return tail_ir(self.geometry.occ, self.cell, self.height, s[:2], arrays, self.xi, plan.fs, plan.n,
                       t_join=tj, fade=fade, seed=seed, at_mics=at_mics, band=(plan.fmin, plan.fmax),
                       sound_speed=self.sound_speed, arrival_times=times,
                       planes=(self.model.floor_xi, self.model.ceiling_xi),
                       bilinear=self.tail_sampling == "bilinear",
                       walls=None if self.model._wall_xi is None else (self.geometry.walls, self.wall_impedances))

    def rirs(self, sources, receivers, fs=16000, duration=0.1, *, return_arrivals=False, **kwargs):
        """Impulse responses from each of several sources to each of several receivers, in the layout of gpuRIR.

        Parameters
        ----------
        sources : array_like, shape (S, 3)
            Source positions, world frame, m.
        receivers : MicArray or array_like, shape (3,) or (R, 3)
            Receiver positions, world frame, m. They are treated as one array (image trees shared around their
            centre), but the tail of each follows the diffusion envelope at its own position.
        fs : float, optional
            Sampling rate, Hz.
        duration : float, optional
            Length of the responses, s.
        return_arrivals : bool, optional
            Include a per-source, per-receiver record of path coverage and signal peaks.
        **kwargs
            Arguments of `rir` except components and return_paths. With an int seed each source draws the
            noise of its tails from its own stream (``numpy.random.SeedSequence(seed).spawn``).

        Returns
        -------
        ndarray, shape (S, R, n)
            The array layout of ``gpuRIR.simulateRIR``, so that data pipelines written for it can take these.
        structured ndarray, shape (S, R), optional
            With return_arrivals, return (responses, arrivals). Each record contains the geometric
            delay, model_delay and time_margin in seconds, azimuth in degrees, corners, status and
            model_in_window as in `first_arrivals`. No route gives status "unreachable" and corners -1.
            Missing times and undefined azimuths are NaN. early_peak and tail_peak are the maximum absolute samples
            of the two parts before addition. A path may be present even if its gain is zero.

        Raises
        ------
        ValueError
            If components or return_paths is requested, sources is not [S, 3] with S >= 1, or as `rir`.
        """
        shape, responses = self._rir_sources(sources, receivers, fs, duration, return_arrivals, **kwargs)
        out = np.empty(shape)
        if return_arrivals:
            arrivals = np.empty(shape[:2], dtype=_ARRIVAL_DTYPE)
            for i in range(len(out)):
                out[i], arrivals[i] = next(responses)
            return out, arrivals
        for i in range(len(out)):
            out[i] = next(responses)
        return out

    _default_rirs = rirs

    def iter_rirs(self, sources, receivers, fs=16000, duration=0.1, *, return_arrivals=False, **kwargs):
        """Compute impulse responses one source at a time, in input order.

        Parameters
        ----------
        sources : array_like, shape (3,) or (S, 3)
            Source positions in metres.
        receivers : MicArray or array_like, shape (3,) or (R, 3)
            Receiver positions in metres.
        fs : float, optional
            Sampling rate, Hz.
        duration : float, optional
            Length of each response, s.
        return_arrivals : bool, optional
            Include the arrival records for the current source, as in `rirs`.
        **kwargs
            Options for `rirs`. For tails, a SeedSequence spawns all source seeds at
            construction. A Generator advances as each response is computed.

        Returns
        -------
        iterator of ndarray, shape (R, n)
            Each array contains all receiver channels for one source and has its own storage.
            With return_arrivals each item is (response, arrivals) with one record per receiver.

        Raises
        ------
        ValueError
            For invalid inputs as in `rirs`. Errors in individual responses occur during iteration.
        """
        _, responses = self._rir_sources(sources, receivers, fs, duration, return_arrivals, **kwargs)
        return responses

    def _rir_sources(self, sources, receivers, fs, duration, return_arrivals=False, **kwargs):
        _check_arrivals(return_arrivals)
        if kwargs.pop("return_paths", False):
            raise ValueError("use Room.rir to retain paths for a single source")
        if kwargs.pop("components", False):
            raise ValueError("rirs returns the sum of the parts; rir gives them with components=True")
        tail, seed = kwargs.pop("tail", False), kwargs.pop("seed", None)
        t_join, fade = kwargs.pop("t_join", None), kwargs.pop("fade", 0.01)
        src = np.atleast_2d(_measurement(sources, "source positions"))
        if src.ndim != 2 or src.shape[1] != 3 or not len(src):
            raise ValueError("source positions must be an [S, 3] array of (x, y, z) in metres, S >= 1")
        positions = [self._check(s, "source") for s in src]
        arr = MicArray(receivers.positions if isinstance(receivers, MicArray) else receivers)
        arr.positions = arr.positions.copy()
        plan = self._rir_plan(fs, duration, tail, **kwargs)
        if plan.receiver_directivity is not None:
            plan = plan._replace(receiver_directivity=_receiver_patterns(plan.receiver_directivity, len(arr)))
        seeds = [seed] * len(src)
        if tail and not (seed is None or isinstance(seed, np.random.Generator)):
            ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            seeds = ss.spawn(len(src))

        legs = _ReceiverLegs() if len(src) > 1 else None

        def response(s, child):
            lengths = np.empty(len(arr)) if return_arrivals else None
            h = self._early(s, arr, plan, receiver_legs=legs, lengths=lengths)
            if return_arrivals:
                arrivals = self._arrival_table(s, arr, duration, plan.lmax, lengths, h)
            if tail:
                diffuse = self._tails(s, [arr], plan, t_join, fade, child, at_mics=True)[0]
                if return_arrivals:
                    arrivals["tail_peak"] = np.max(np.abs(diffuse), axis=-1)
                h += diffuse
            return (h, arrivals) if return_arrivals else h

        return (len(src), len(arr), plan.n), (response(s, child) for s, child in zip(positions, seeds))

    def render(self, sources, receivers, signals, fs, duration=0.1, **kwargs):
        """Convolve each stationary source signal with its room responses and mix at the microphones.

        Parameters
        ----------
        sources : array_like, shape (3,) or (S, 3)
            Source positions (x, y, z) in metres.
        receivers : MicArray or array_like, shape (3,) or (M, 3)
            Microphone positions in metres.
        signals : array_like, shape (N,) or (S, N), or sequence of 1D arrays
            One real mono signal per source, in source order. All signals start at sample zero.
            Lengths may differ. N is the length of the longest signal in samples.
        fs : float
            Sampling rate of the signals and responses, Hz.
        duration : float, optional
            Length of each impulse response, s.
        **kwargs
            Options for `rirs`, including fmax, tail and seed.

        Returns
        -------
        ndarray, shape (M, N + round(duration * fs) - 1)
            Float64 microphone signals including the full decay, without normalization.

        Raises
        ------
        ValueError
            If signals are empty, nonfinite or not real, their shape does not match the sources,
            or positions or response options are invalid as in `rirs`.
        FloatingPointError
            If the mixed samples are outside the finite range.
        """
        from scipy.signal import oaconvolve

        src = np.atleast_2d(_measurement(sources, "source positions"))
        if isinstance(signals, (list, tuple)) and signals and np.ndim(signals[0]) > 0:
            tracks = [_measurement(signal, "signals") for signal in signals]
        else:
            x = _measurement(signals, "signals")
            tracks = x if x.ndim == 2 else [x]
        if not len(tracks) or len(tracks) != len(src) or any(x.ndim != 1 or not x.size for x in tracks):
            raise ValueError("signals must contain one nonempty mono signal per source")
        if any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in tracks):
            raise ValueError("signals must contain finite real samples")
        positions = receivers.positions if isinstance(receivers, MicArray) else receivers
        if kwargs.pop("return_arrivals", False):
            raise ValueError("use Room.rirs to report arrivals before mixing")
        custom_rirs = getattr(self.rirs, "__func__", None) is not Room._default_rirs
        if custom_rirs or any(kwargs.get(k) is not None for k in ("source_directivity", "receiver_directivity")):
            # Keep callback evaluation and custom rirs implementations ahead of mixing.
            h = self.rirs(src, positions, fs=fs, duration=duration, **kwargs)
            if len(h) != len(tracks):
                raise ValueError("rirs must return one response per source")
            shape, responses = h.shape, iter(h)
        else:
            shape, responses = self._rir_sources(src, positions, fs, duration, **kwargs)
        out = np.zeros((shape[1], max(map(len, tracks)) + shape[2] - 1))

        @np.errstate(over="raise", invalid="raise")
        def mix(signal, impulse):
            signal = np.asarray(signal, float)
            # Leave headroom for the FFT and restore the input scale after convolution.
            peak = max(abs(signal.min()), abs(signal.max()))
            shift = math.frexp(peak)[1] if peak > math.sqrt(np.finfo(float).max) else 0
            if shift:
                signal = np.ldexp(signal, -shift)
            for channel, response in zip(out, impulse, strict=True):
                samples = oaconvolve(signal, response)
                if shift:
                    np.ldexp(samples, shift, out=samples)
                channel[:len(samples)] += samples

        for signal in tracks:
            mix(signal, next(responses))
        if not np.isfinite(out).all():
            raise FloatingPointError("mixed samples exceed the finite range")
        return out


class PathOrder(NamedTuple):
    """Diffraction and specular reflection counts for a group of paths."""

    diffractions: int
    walls: int
    floor: int
    ceiling: int


class PreparedPaths:
    """Paths for a fixed source and array, returned by Room.prepare or Room.rir."""

    _reuse = False
    _cache = None

    def __getstate__(self):
        state = vars(self).copy()
        state.pop("_cache", None)
        return state

    def clear_cache(self):
        """Release the retained edge responses and wall factors without discarding paths."""
        with self._room._lock:
            self._cache = None

    def __init__(self, room, source, mics, paths, lmax, seconds):
        self._room = room
        self._source = source
        self._mics = mics
        self._paths = paths
        self._lmax = lmax
        self._seconds = seconds

    def _group(self, limit, f=None, dtype=None, source_directivity=None, receiver_directivity=None):
        return self._room._group_paths(self._source, self._mics, self._paths, self._lmax, limit, f, dtype,
                                       source_directivity, receiver_directivity)

    def array_paths(self, *, limit=None):
        """Recover array geometry without repeating the path search.

        Parameters
        ----------
        limit : int, optional
            Maximum number of paths after matching microphones.

        Returns
        -------
        list of dict
            Events, channel masks and 3D points in the order used by Room.array_paths.

        Raises
        ------
        ValueError
            If limit is not a positive integer.
        """
        self._room._check_limit(limit)
        return self._group(limit)

    def path_transfers(self, freqs, *, limit=None, dtype=None, source_directivity=None, receiver_directivity=None):
        """Resolve a frequency sweep into paths as in Room.path_transfers.

        Parameters
        ----------
        freqs : array_like, shape (F,)
            Frequencies in Hz.
        limit : int, optional
            Maximum number of paths to return.
        dtype : torch.dtype, optional
            Computation precision as in Room.transfer.
        source_directivity : callable, optional
            Directional pressure gain as in Room.transfer.
        receiver_directivity : callable or sequence, optional
            Microphone gains as in Room.transfer.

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
        _check_directivity(source_directivity)
        return self._group(limit, f, dtype, source_directivity, receiver_directivity)

    def transfer_by_order(self, freqs, *, dtype=None, source_directivity=None, receiver_directivity=None):
        """Group complex pressure by diffraction and reflection counts.

        Sum the complex arrays before taking the magnitude to include interference.
        Only specular reflections along the geometric path count as reflections.
        The reflection factors in a wedge coefficient do not add to the wall count.

        Parameters
        ----------
        freqs : array_like, shape (F,)
            Frequencies in Hz.
        dtype : torch.dtype, optional
            Computation precision as in Room.transfer.
        source_directivity : callable, optional
            Directional pressure gain as in Room.transfer.
        receiver_directivity : callable or sequence, optional
            Microphone gains as in Room.transfer.

        Returns
        -------
        dict of PathOrder to ndarray
            Each key counts diffractions and reflections at walls, the floor and the ceiling.
            Each complex array has shape (M, F), with zeros for microphones missing that order.
            The dictionary is empty if there are no paths or all frequencies are below 1 Hz.
        """
        room = self._room
        f, _ = room._transfer_params(freqs, self._lmax, dtype)
        _check_directivity(source_directivity)
        pattern = room._grid_pattern(source_directivity)
        mics = self._mics
        receivers = _receiver_patterns(receiver_directivity, len(mics))
        response = {}
        planes = [_plane_hits(float(z), count) for z, count in z_images(self._source[2], room.height, room.model.mz)]

        def collect(kind, paths, indices, images, values):
            order = 0 if kind == "spec" else int(kind[1:])
            for i, j, row in zip(indices, images, values, strict=True):
                walls = sum(len(leg.walls) for leg in _path_legs(paths[i]))
                key = PathOrder(order, walls, *planes[j])
                if key not in response:
                    response[key] = np.zeros((len(mics), len(f)), complex)
                response[key][channel] += row

        duplicates = self._distinct if source_directivity is None and receiver_directivity is None else None
        groups = duplicates[1] if duplicates else [[i] for i in range(len(mics))]
        for channel, *copies in groups:
            mic, paths, receiver = mics[channel], self._paths[channel], receivers[channel]
            rec = None if receiver is None else (mic, (room._grid_pattern(receiver),))
            with room._lock:
                room.model._transfer_channels(f, self._source, mic[2], (paths,), self._lmax, dtype,
                                              collect=collect, source_directivity=pattern, receiver=rec)
            if copies:
                for values in response.values():
                    values[copies] = values[channel]
        for values in response.values():
            values[:, f < 1.] = 0.
        return response

    @cached_property
    def _distinct(self):
        """Group channels at identical positions without changing the array centre used for path search."""
        if len(self._mics) == 1:
            return None
        groups = _position_groups(self._mics)
        if len(groups) == len(self._mics):
            return None
        first = [rows[0] for rows in groups]
        unique = PreparedPaths(self._room, self._source, self._mics[first], [self._paths[i] for i in first],
                               self._lmax, self._seconds)
        return unique, groups

    def _preview(self, group, peak, dtype, stats):
        stats.bin_bytes = 0
        token = _integration_stats.set(stats)
        try:
            with self._room._lock:
                self._room.model._transfer_channels([peak], self._source, self._mics[group.start, 2],
                                                    tuple(self._paths[group]), self._lmax, dtype)
        finally:
            _integration_stats.reset(token)
        return stats.bin_bytes

    def estimate(self, freqs, *, components=False, channel_batch=1, dtype=None):
        """Count integration points, binned responses and output bytes for one frequency sweep.

        Parameters
        ----------
        freqs : array_like, shape (F,)
            Frequencies in Hz. The edge grid also respects the room's btm_grid_hz setting.
        components : bool, optional
            Include one output array per path kind.
        channel_batch : int, optional
            Maximum number of microphones processed together, as in transfer.
        dtype : torch.dtype, optional
            Precision of the binned responses, as in transfer.

        Returns
        -------
        dict
            max_frequency is the highest requested frequency. grid_hz sets the BTM
            resolution, or is None when BTM is disabled or all frequencies are below 1 Hz.
            output_bytes counts the returned arrays. bin_cache_bytes estimates the
            largest batch of binned edge responses and their geometry keys, before
            reuse or splitting. It excludes cached wall factors. integration gives rows,
            points and max_block_points for two- and three-edge integrals. A row
            is one integral for one height image. Points include candidates
            outside the path length limit. The largest block counts grid points
            processed together, before any filtering.

        Notes
        -----
        Uses the stored paths and computes the grid sizes on the CPU without
        evaluating the integrals. Coincident microphones share integrals but
        retain separate output channels. With frequency blocks, cache reuse
        and repeated integrals can change the counts. Pass profile=True to
        transfer to measure the actual work.
        """
        f, _ = self._room._transfer_params(freqs, self._lmax, dtype)
        channel_batch = _batch_size(channel_batch)
        model = self._room.model
        peak = float(f.max())
        size = len(self._mics) * len(f) * np.dtype(complex).itemsize
        stats = _IntegrationStats(preview=True, device=model.device, frequencies=len(f))
        bin_bytes = 0
        if model.btm and peak >= 1.:
            unique, _ = self._distinct or (self, None)
            for group in _channel_groups(unique._mics, channel_batch):
                bin_bytes = max(bin_bytes, unique._preview(group, peak, dtype, stats))
        if components:
            size *= len(model.components)
        return dict(frequencies=len(f), max_frequency=peak, grid_hz=model._grid_frequency(peak),
                    output_bytes=size, integration=stats.grids, bin_cache_bytes=bin_bytes)

    def transfer(self, freqs, *, components=False, dtype=None, block_size=None, profile=False, cache_bytes=32 << 20,
                 channel_batch=1, source_directivity=None, receiver_directivity=None):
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
            Maximum number of frequencies per block. All blocks share the BTM grid
            set by the full sweep and the room's btm_grid_hz setting.
        profile : bool, optional
            Return the response and execution statistics as a pair.
        cache_bytes : int, optional
            Byte limit for binned edge responses, wall factors and their geometry keys
            within a microphone batch. Defaults to 32 MiB. When a frequency sweep
            spans several blocks, large batches may split to keep the binned responses
            in the cache. With prepare(reuse=True) the limit covers all batches
            across calls. Changing the limit releases retained entries. Zero disables
            reuse and splitting. The limit excludes Python object overhead.
        channel_batch : int, optional
            Maximum consecutive microphones at the same height per batch, as in Room.transfer.
        source_directivity : callable, optional
            Directional pressure gain as in Room.transfer. The pattern may change between sweeps.
        receiver_directivity : callable or sequence, optional
            Microphone gains as in Room.transfer. Changing the patterns preserves cached integrals.

        Returns
        -------
        ndarray or dict, optionally paired with a dict
            Complex pressure of shape (M, F) or one such array per path kind.
            Statistics include preparation and evaluation times in seconds, output bytes,
            device, precision and block counts. cache_hits counts reused impulse responses.
            face_cache_hits counts reused wall factors. peak_cache_bytes includes both and their keys.
            transforms counts direct, blocked and zoom FFT evaluations of binned edge responses.
            channel_batches counts microphone batches after splitting.

        Raises
        ------
        ValueError
            If freqs is empty, multidimensional or nonfinite, block_size or channel_batch is invalid,
            cache_bytes is not a nonnegative integer or the torch backend does not support dtype.
        """
        f, _ = self._room._transfer_params(freqs, self._lmax, dtype)
        _check_directivity(source_directivity)
        patterns = None
        if receiver_directivity is not None:
            raw = _receiver_patterns(receiver_directivity, len(self._mics))
            patterns = tuple(self._room._grid_pattern(p) for p in (raw[:1] if _shared_pattern(raw) else raw))
        channel_batch = _batch_size(channel_batch)
        if block_size is None:
            block_size = len(f)
        if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, (int, np.integer)) or cache_bytes < 0:
            raise ValueError("cache_bytes must be a nonnegative integer")
        if self._reuse:
            with self._room._lock:
                if self._cache is not None and self._cache.limit != cache_bytes:
                    self._cache = None
                if cache_bytes and self._cache is None:
                    self._cache = _BinCache(int(cache_bytes))
                cache = self._cache
                if cache is not None:
                    cache.hits = cache.face_hits = 0
                    cache.peak = cache.size
                return self._sweep(f, components, dtype, block_size, profile, cache, channel_batch,
                                   source_directivity, patterns)
        cache = None
        if block_size < len(f) and cache_bytes and (self._room.model.btm or self._room.model.xi is not None):
            active = f >= 1.
            first = int(active.argmax())
            last = len(f) - 1 - int(active[::-1].argmax())
            if active[first] and first // block_size != last // block_size:
                cache = _BinCache(int(cache_bytes))
        return self._sweep(f, components, dtype, block_size, profile, cache, channel_batch, source_directivity, patterns)

    def _sweep(self, f, components, dtype, block_size, profile, cache, channel_batch, source_directivity, patterns):
        if profile:
            stats = _IntegrationStats()
            token = _integration_stats.set(stats)
            start = perf_counter()
        try:
            result = self._evaluate(f, components, dtype, int(block_size), cache, channel_batch,
                                    source_directivity, patterns)
        finally:
            if profile:
                _integration_stats.reset(token)
        if not profile:
            return result
        elapsed = perf_counter() - start
        model = self._room.model
        precision = "float64"
        if model.backend == "torch":
            torch = require_torch()
            cpu = torch.device(model.device).type == "cpu"
            precision = str(dtype or (torch.float64 if cpu else torch.float32)).split(".")[-1]
        fallback = None
        if (stats.blocks["torch"] or stats.triple_blocks["torch"]) and model.btm_kernel != "torch":
            native = "float64" if model.btm_kernel == "numba" else "float32"
            if precision != native:
                fallback = "precision"
            else:
                fallback = "length cutoff" if stats.cut_blocks else "grid size"
        size = sum(v.nbytes for v in result.values()) if components else result.nbytes
        return result, dict(prepare_seconds=self._seconds, transfer_seconds=elapsed, output_bytes=size,
                            backend=model.backend, device=str(model.device), precision=precision,
                            search="numba" if model.pf.use_numba else "python", btm_kernel=model.btm_kernel,
                            btm_blocks=stats.blocks, btm3_blocks=stats.triple_blocks,
                            integration=stats.grids, grid_hz=model._grid_frequency(f.max()), fallback=fallback,
                            transforms=stats.transforms, channel_batches=stats.batches,
                            cache_hits=cache.hits if cache else 0,
                            face_cache_hits=cache.face_hits if cache else 0,
                            peak_cache_bytes=cache.peak if cache else 0)

    def _sweep_groups(self, peak, dtype, cache, channel_batch):
        """Keep the binned responses for each batch across frequency blocks."""
        for group in _channel_groups(self._mics, channel_batch):
            if cache is None or not self._room.model.btm or cache.limit < _BinCache.min_bytes:
                yield group
                continue
            pending = [group]
            while pending:
                batch = pending.pop()
                if batch.stop - batch.start > 1:
                    stats = _IntegrationStats(bins_only=True)
                    size = self._preview(batch, peak, dtype, stats)
                    if stats.smallest_bin <= cache.limit < size:
                        middle = (batch.start + batch.stop) // 2
                        pending.extend((slice(middle, batch.stop), slice(batch.start, middle)))
                        continue
                yield batch

    def _evaluate(self, f, components, dtype, block_size, cache, channel_batch, source_directivity, patterns):
        source_directivity = self._room._grid_pattern(source_directivity)
        shape = (len(self._mics), len(f))
        keys = self._room.model.components
        result = {k: np.empty(shape, complex) for k in keys} if components else np.empty(shape, complex)
        peak = f.max()
        stats = _integration_stats.get()
        unique, channels = self._distinct or (self, None)
        separate = patterns is not None and len(patterns) > 1
        if separate:
            channel_batch = 1
        for i in unique._sweep_groups(peak, dtype, cache, channel_batch):
            if stats is not None:
                stats.batches += 1
            mic = unique._mics[i.start]
            paths = tuple(unique._paths[i])
            if channels is not None:
                targets = channels[i]
            receiver = None
            if separate:
                indices = targets[0] if channels is not None else [i.start]
                receiver = mic, tuple(patterns[j] for j in indices)
            elif patterns is not None:
                points = unique._mics[i] if len(paths) > 1 else mic
                receiver = points, patterns
            if cache is not None and not self._reuse:
                cache.clear()
            pairs = None
            model = self._room.model
            # A sweep holds a full spectrum per order, up to six complex128 arrays of 1 MiB each.
            if (cache is not None and cache.limit >= _BinCache.min_bytes and not self._reuse and model.btm
                    and len(paths) == 1 and len(f) <= (1 << 16) and source_directivity is None and receiver is None):
                estimate = _IntegrationStats(bins_only=True)
                if unique._preview(i, peak, dtype, estimate) > cache.limit >= estimate.smallest_bin:
                    selected, rest = model._sweep_paths(paths[0])
                    if selected:
                        with self._room._lock:
                            pairs = model._transfer_channels(f, self._source, mic[2], (selected,), self._lmax, dtype,
                                                           grid_hz=peak, sweep=block_size)
                        paths = (rest,)
            for start in range(0, len(f), block_size):
                sl = slice(start, start + block_size)
                block = f[sl]
                with self._room._lock:
                    parts = self._room.model._transfer_channels(block, self._source, mic[2], paths, self._lmax, dtype,
                                                                cache=cache, source_directivity=source_directivity,
                                                                grid_hz=peak, receiver=receiver)
                if pairs is not None:
                    for key in ("d2", "d3", "d4"):
                        parts[key] += pairs[key][sl]
                if components:
                    outputs = ((result[k], parts[k]) for k in keys)
                else:
                    outputs = ((result, sum(parts.values())),)
                for out, values in outputs:
                    if separate:
                        out[indices, sl] = values
                    elif channels is None:
                        out[i, sl] = values
                    else:
                        for rows, value in zip(targets, values.reshape(-1, len(block)), strict=True):
                            out[rows, sl] = value
        return result
