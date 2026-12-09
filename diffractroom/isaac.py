"""Isaac Sim bridge: the room from the collision geometry of a USD stage, and the signals of a microphone array on a
robot, one block per physics step.

Inside Isaac Sim (a standalone SimulationApp script or the script editor), once the stage is loaded:

    from diffractroom import MicArray
    from diffractroom.isaac import room_from_stage, IsaacAudio

    room = room_from_stage(free_point=(1.0, 1.0), height=2.5, xi=18.0)       # occupancy map of the PhysX shapes
    audio = IsaacAudio(room, "/World/robot/base_link", MicArray.square((0.0, 0.0, 0.3)).positions, fs=16000,
                       fmax=4000.0, background=True)
    audio.add_source("speech", "/World/speaker", signal)
    audio.on_block(lambda block, t: ...)         # block [M, n] for every physics step, t: simulation time at its end
    # while the timeline plays, blocks follow the physics steps; audio.labels() gives the first sound per source

Coordinates are converted from the stage units (metersPerUnit) to metres. The Kit modules (omni.*, pxr) are imported
only when these functions are called, so the package itself does not need Isaac Sim; outside Isaac Sim the functions
that read the stage raise ImportError.
"""
import contextlib

import numpy as np

from .room import Room
from .stream import Auralizer


@contextlib.contextmanager
def _needs(what):
    """A missing module inside the block raises an ImportError that names what is needed."""
    try:
        yield
    except ImportError as e:
        raise ImportError("this needs %s (%s)" % (what, e)) from e


def _vec(v, n=3):
    """carb Float3 / Int3 -> list."""
    try:
        return [v[k] for k in range(n)]
    except TypeError:
        return [getattr(v, a) for a in "xyz"[:n]]


def _stage(stage=None):
    if stage is not None:
        return stage
    with _needs("Isaac Sim"):
        import omni.usd
    return omni.usd.get_context().get_stage()


def _meters_per_unit(stage):
    with _needs("Isaac Sim"):
        from pxr import UsdGeom
    return float(UsdGeom.GetStageMetersPerUnit(stage))


def _collision_bounds(stage, z0):
    """World (x, y) range [2, 2] in stage units of the prims with a collision API that reach above z0 (the floor
    and the ground plane are left out)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if r.IsEmpty() or r.GetMax()[2] <= z0:
            continue
        lo = np.minimum(lo, [r.GetMin()[0], r.GetMin()[1]])
        hi = np.maximum(hi, [r.GetMax()[0], r.GetMax()[1]])
    if not np.all(np.isfinite(lo)):
        raise ValueError("no collision geometry above the floor")
    return np.stack([lo, hi])


def occupancy_from_stage(free_point, cell=0.2, z_range=(0.1, 2.0), bounds=None, stage=None):
    """Occupancy grid of the PhysX collision shapes of the stage, by the occupancy-map generator of Isaac Sim.

    Parameters
    ----------
    free_point : array_like
        A point (x, y) in the free space, at least one cell from any wall, m. Only the free cells connected through
        their sides to its cell stay free; the rest is solid, so rooms are closed where the map is unknown.
    cell : float, optional
        Cell size, m. The cells are aligned to multiples of cell in the stage frame.
    z_range : (float, float), optional
        Heights between which the collision shapes are taken, m.
    bounds : ((float, float), (float, float)), optional
        ((xmin, ymin), (xmax, ymax)) of the map, m; default the extent of the collision prims that reach above
        z_range[0], with one cell of margin.
    stage : Usd.Stage, optional
        Stage of the units and of the default bounds; default the stage of the open USD context. The generator maps
        the stage of the open USD context, which PhysX simulates, so a stage given here should be that one.

    Returns
    -------
    occupancy : ndarray of uint8, shape (Ny, Nx)
        Rows along y, 1 = solid.
    origin : ndarray, shape (2,)
        World (x, y) of the grid corner, m.

    Raises
    ------
    ValueError
        If bounds is not given and no collision prim reaches above z_range[0], if the map has no free cell, or if
        free_point is not in a free cell of the map.
    RuntimeError
        If the generator returns free cells off its grid (`grid_from_cells`).

    Notes
    -----
    The generator (extension isaacsim.asset.gen.omap, enabled here when it is off) needs a PhysX scene and the
    timeline playing; the timeline is started for the map when it is not, and stopped again. The generator lays its
    cells out from the point it starts from, but the positions it returns are those of a grid aligned to multiples of
    cell; the two agree only when that point is a grid vertex, so the generator is started from the vertex nearest
    to free_point. A face that lies exactly on a cell boundary may mark the cell beyond it or not (floating-point
    rounding).
    """
    with _needs("Isaac Sim"):
        import omni.kit.app
        import omni.physx
        import omni.timeline
        import omni.usd

    manager = omni.kit.app.get_app().get_extension_manager()
    if not manager.is_extension_enabled("isaacsim.asset.gen.omap"):        # off in the default Isaac Sim app
        manager.set_extension_enabled_immediate("isaacsim.asset.gen.omap", True)
    from isaacsim.asset.gen.omap.bindings import _omap

    stage = _stage(stage)
    mpu = _meters_per_unit(stage)
    z0, z1 = (float(z_range[0]) / mpu, float(z_range[1]) / mpu)
    c = float(cell) / mpu
    if bounds is None:
        b = _collision_bounds(stage, z0)
        b = b + np.array([[-c], [c]])                       # one cell of margin
    else:
        b = np.asarray(bounds, float) / mpu
    fp_user = np.asarray(free_point, float)[:2] / mpu
    fp = np.round(fp_user / c) * c                          # the nearest grid vertex
    origin = (fp[0], fp[1], 0.5 * (z0 + z1))

    timeline = omni.timeline.get_timeline_interface()
    was_playing = timeline.is_playing()
    if not was_playing:
        timeline.play()
        for _ in range(2):
            omni.kit.app.get_app().update()
    try:
        gen = _omap.Generator(omni.physx.get_physx_interface(), omni.usd.get_context().get_stage_id())
        gen.update_settings(c, 1.0, 0.0, 0.5)
        gen.set_transform(origin, (b[0, 0] - origin[0], b[0, 1] - origin[1], z0 - origin[2]),
                          (b[1, 0] - origin[0], b[1, 1] - origin[1], z1 - origin[2]))
        gen.generate2d()
        free = np.array([_vec(p) for p in gen.get_free_positions()], float).reshape(-1, 3)
        lo = np.round(np.array(_vec(gen.get_min_bound()), float) / c) * c     # a grid vertex, given in float32
        dims = [int(d) for d in _vec(gen.get_dimensions())]
    finally:
        if not was_playing:
            timeline.stop()
            # let the app process the stop: otherwise, in the default Isaac Sim app, rigid bodies added to the stage
            # afterwards are not taken into the next simulation and do not move
            omni.kit.app.get_app().update()
    if not len(free):
        raise ValueError("the map has no free cell: is free_point in the free space and the timeline playing?")
    occ, origin = grid_from_cells(free[:, :2], lo[:2], dims[:2], c, fp_user)
    return occ, origin * mpu


def grid_from_cells(centres, lo, dims, cell, seed):
    """Occupancy grid from the centres of the free cells of a grid.

    Parameters
    ----------
    centres : array_like, shape (K, 2)
        Centres (x, y) of the free cells.
    lo : array_like, shape (2,)
        Corner (x, y) of the grid.
    dims : (int, int)
        Number of cells (nx, ny).
    cell : float
        Cell size, in the units of the positions.
    seed : array_like, shape (2,)
        A point (x, y) in a free cell; only the free cells connected through their sides to its cell stay free.

    Returns
    -------
    occupancy : ndarray of uint8, shape (Ny, Nx)
        Rows along y, 1 = solid, cropped to the free cells kept and one ring of cells around them where the grid
        has them (`Room` closes a free border with a solid ring).
    origin : ndarray, shape (2,)
        Corner (x, y) of the cropped grid.

    Raises
    ------
    RuntimeError
        If a centre does not lie at the centre of a cell of the grid.
    ValueError
        If there is no centre or seed is not in a free cell.
    """
    from scipy import ndimage
    lo, c = np.asarray(lo, float), float(cell)
    if not len(centres):
        raise ValueError("no free cell centres")
    f = (np.asarray(centres, float).reshape(-1, 2) - lo) / c - 0.5
    k = np.rint(f).astype(int)
    if (np.abs(f - k).max() > 1e-3 or k.min() < 0 or k[:, 0].max() >= dims[0] or k[:, 1].max() >= dims[1]):
        raise RuntimeError("free cell positions off the grid")
    mask = np.zeros((int(dims[1]), int(dims[0])), bool)
    mask[k[:, 1], k[:, 0]] = True
    lab, _ = ndimage.label(mask)                            # 4-connected: no sound through a corner contact
    si, sj = (int(np.floor((seed[1] - lo[1]) / c)), int(np.floor((seed[0] - lo[0]) / c)))
    if not (0 <= si < mask.shape[0] and 0 <= sj < mask.shape[1]) or not mask[si, sj]:
        raise ValueError("free_point is not in a free cell of the map")
    occ = (lab != lab[si, sj]).astype(np.uint8)
    rows, cols = np.flatnonzero((occ == 0).any(1)), np.flatnonzero((occ == 0).any(0))
    i0, i1 = max(rows[0] - 1, 0), min(rows[-1] + 2, occ.shape[0])        # the free cells and one ring around them
    j0, j1 = max(cols[0] - 1, 0), min(cols[-1] + 2, occ.shape[1])
    return occ[i0:i1, j0:j1].copy(), lo + c * np.array([j0, i0])


def room_from_stage(free_point, height, cell=0.2, z_range=None, bounds=None, stage=None, **room_kw):
    """Room from the collision geometry of the stage.

    Parameters
    ----------
    free_point : array_like
        A point (x, y) in the free space, m (`occupancy_from_stage`).
    height : float
        Height of the ceiling above the floor, m.
    cell : float, optional
        Cell size, m.
    z_range : (float, float), optional
        Heights between which the collision shapes are taken, m; default 0.1 m above the floor to 0.1 m below the
        ceiling.
    bounds : ((float, float), (float, float)), optional
        Extent of the map, m (`occupancy_from_stage`).
    stage : Usd.Stage, optional
        Default the stage of the open USD context.
    **room_kw
        Arguments of `Room` (xi, preset, device, ...).

    Returns
    -------
    Room

    Notes
    -----
    Every occupied cell is a wall from floor to ceiling, so objects lower than the ceiling (tables, robots) are best
    kept out of z_range or of the collision prims.
    """
    if z_range is None:
        z_range = (0.1, float(height) - 0.1)
    occ, origin = occupancy_from_stage(free_point, cell=cell, z_range=z_range, bounds=bounds, stage=stage)
    return Room(occ, cell=cell, height=height, origin=origin, **room_kw)


def world_points(prim_path, local, stage=None):
    """Points given in the frame of a prim, in the world frame.

    Parameters
    ----------
    prim_path : str
        Path of the prim.
    local : array_like, shape (K, 3)
        Points in the frame of the prim, its scale left out, m.
    stage : Usd.Stage, optional
        Default the stage of the open USD context.

    Returns
    -------
    ndarray, shape (K, 3)
        The points in the world frame, m.

    Raises
    ------
    ValueError
        If there is no prim at prim_path.
    """
    with _needs("Isaac Sim"):
        import omni.usd
    stage = _stage(stage)
    mpu = _meters_per_unit(stage)
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise ValueError("no prim at %s" % prim_path)
    m = np.array(omni.usd.get_world_transform_matrix(prim).RemoveScaleShear())   # row vectors: p' = p M
    p = np.atleast_2d(np.asarray(local, float)) / mpu
    return (np.hstack([p, np.ones((len(p), 1))]) @ m)[:, :3] * mpu


class IsaacAudio:
    """Signals of a microphone array mounted on a prim, from sources at other prims, one block per physics step.

    Parameters
    ----------
    room : Room
        The room, e.g. from `room_from_stage`.
    array_prim : str
        Path of the prim that carries the array (a robot link).
    offsets : array_like, shape (M, 3)
        Microphone positions in the frame of that prim, m.
    fs : int, optional
        Sampling rate, Hz.
    pose : callable, optional
        Function returning the microphone positions (M, 3) in the world frame, m, for poses that are not in USD
        (e.g. read from a physics view). By default they are read from the stage.
    stage : Usd.Stage, optional
        Default the stage of the open USD context.
    **aur_kw
        Arguments of `Auralizer` (duration, tol, background, fmax, ...).

    Attributes
    ----------
    error : Exception or None
        An error raised during a physics step (e.g. a microphone inside a wall); it stops the following of the
        physics steps.
    time : float
        Simulation time of the last block, s.

    Raises
    ------
    ValueError
        If pose is not given and there is no prim at array_prim, or as `Auralizer` and `Auralizer.set_array`.

    Notes
    -----
    The poses are read during the physics step, before the physics engine writes the new ones: each block is made
    with the poses at the start of its step (for a rigid body, the PhysX pose at the end of the previous step). This
    holds in the default Isaac Sim 6.0 app and in one without a renderer, without omni.physx.fabric; with it the
    poses may not be written to USD, and pose should be given (examples/isaac_door.py).
    """

    def __init__(self, room, array_prim, offsets, fs=16000, pose=None, stage=None, **aur_kw):
        self.room, self.fs = room, int(fs)
        self.array_prim, self.offsets = array_prim, np.atleast_2d(np.asarray(offsets, float))
        self.stage = _stage(stage)
        self.pose = pose
        self.aur = Auralizer(room, fs=self.fs, **aur_kw)
        self.sources = {}
        self.time, self.samples = 0.0, 0
        self.error = None
        self._callbacks = []
        self._sub = None
        self.aur.set_array(self.positions())
        self.start()

    def positions(self):
        """Microphone positions now, ndarray of shape (M, 3), world frame, m."""
        if self.pose is not None:
            return np.asarray(self.pose(), float)
        return world_points(self.array_prim, self.offsets, self.stage)

    def add_source(self, name, prim_path, signal, offset=(0.0, 0.0, 0.0), loop=True):
        """Add a source at a prim playing a signal.

        Parameters
        ----------
        name : hashable
            Name of the source.
        prim_path : str
            Path of the prim the source follows.
        signal : array_like, shape (N,)
            Signal at fs, as recorded 1 m from the source.
        offset : array_like, shape (3,), optional
            Position of the source in the frame of the prim, m.
        loop : bool, optional
            Play the signal in a loop; otherwise once, then silence.

        Raises
        ------
        ValueError
            If there is no prim at prim_path or the signal is empty.
        """
        self.sources[name] = (prim_path, np.asarray(offset, float))
        self.aur.add_source(name, world_points(prim_path, offset, self.stage)[0], signal, loop=loop)

    def remove_source(self, name):
        """Remove a source; KeyError for a name not added."""
        del self.sources[name]
        self.aur.remove_source(name)

    def on_block(self, fn):
        """Register a function called after every block that has samples.

        Parameters
        ----------
        fn : callable
            Called as fn(block, t) with the block, ndarray of shape (M, n), and the simulation time at its end, s.

        Returns
        -------
        callable
            fn, so that the method can be used as a decorator.
        """
        self._callbacks.append(fn)
        return fn

    def labels(self):
        """The first sound of each source at the array centre, for the positions of the last block that had samples
        (`Auralizer.labels`)."""
        return self.aur.labels()

    def step(self, dt):
        """Advance the simulation time and make the block of the samples that fall in the step.

        Parameters
        ----------
        dt : float
            Length of the step, s.

        Returns
        -------
        ndarray, shape (M, n)
            The block; n may be 0, and then the positions are not read and the callbacks are not called.

        Notes
        -----
        Errors of the poses, the prims, the responses and the callbacks propagate; during the physics steps they are
        kept in `error` instead.
        """
        self.time += float(dt)
        n = int(round(self.time * self.fs)) - self.samples
        if n <= 0:
            return np.zeros((len(self.offsets), 0))
        self.aur.set_array(self.positions())
        for name, (path, off) in self.sources.items():
            self.aur.move_source(name, world_points(path, off, self.stage)[0])
        block = self.aur.step(n)
        self.samples += n
        for fn in self._callbacks:
            fn(block, self.time)
        return block

    def _on_physics_step(self, dt):
        try:
            self.step(dt)
        except Exception as e:                  # raising here would only be logged by Kit, step after step
            self.error = e
            self.stop()

    def start(self):
        """Follow the physics steps (done on creation)."""
        if self._sub is None:
            with _needs("Isaac Sim"):
                import omni.physx
            self._sub =omni.physx.get_physx_interface().subscribe_physics_step_events(self._on_physics_step)

    def stop(self):
        """Stop following the physics steps (blocks can still be made with step)."""
        self._sub = None

    def close(self):
        """Stop following the physics steps and the worker thread of the Auralizer."""
        self.stop()
        self.aur.close()


def ros2_publisher(node, topic="mic_array/audio", fs=16000):
    """A callback for `IsaacAudio.on_block` that publishes each block on a ROS 2 topic.

    Parameters
    ----------
    node : rclpy.node.Node
        The node that publishes.
    topic : str, optional
        Name of the topic.
    fs : int, optional
        Sampling rate, Hz, written into the layout.

    Returns
    -------
    callable
        publish(block, t), which sends the block as std_msgs/Float32MultiArray: dimensions "channel" and "sample",
        row-major, with the sampling rate in the label of the second dimension (e.g. "sample@16000").
    """
    with _needs("ROS 2 (rclpy and std_msgs)"):
        from std_msgs.msg import Float32MultiArray, MultiArrayDimension
    pub = node.create_publisher(Float32MultiArray, topic, 10)

    def publish(block, t):
        msg = Float32MultiArray()
        m, n = block.shape
        msg.layout.dim = [MultiArrayDimension(label="channel", size=m, stride=m * n),
                          MultiArrayDimension(label="sample@%d" % fs, size=n, stride=n)]
        msg.data = block.astype(np.float32).ravel().tolist()
        pub.publish(msg)
    return publish
