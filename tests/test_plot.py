"""Saved path geometry, visibility and orthographic views."""

from io import BytesIO

import numpy as np
import pytest

from diffractroom import MicArray, Room
from diffractroom.plot import PathView, _basis, _check_walls, _face_order, _visible_segments, plot_floorplan, project
from examples.scenes import door_grid


@pytest.fixture(scope="module")
def room():
    return Room(door_grid(), device="cpu", use_numba=False)


@pytest.mark.parametrize("positions, label", [
    ((-1., 4., 1.4), "Source"),
    ([(-1., 4.)], "Source"),
    ([(-1., 4.), (1., 3.)], "Sources (2)"),
    ([(-1., 4., 1.4), (1., 3., 1.), (1., 3., 2.)], "Sources (3)"),
])
def test_floorplan_world_coordinates(positions, label):
    pytest.importorskip("matplotlib").use("Agg")
    plt = pytest.importorskip("matplotlib.pyplot")
    grid = np.zeros((4, 7), np.uint8)
    grid[1, 5] = 1
    room = Room(grid, cell=.5, origin=(-2., 3.), double_diffraction="utd", backend="numpy", use_numba=False)
    array = MicArray.square((1., 4., .2))
    ax = plot_floorplan(room, source=positions, microphones=array)
    try:
        image, = ax.images
        assert image.origin == "lower"
        np.testing.assert_array_equal(image.get_array(), np.pad(grid, 1, constant_values=1))
        np.testing.assert_array_equal(image.get_extent(), (-2.5, 2., 2.5, 5.5))
        assert ax.get_aspect() == 1
        assert ax.get_xlabel() == "x (m)" and ax.get_ylabel() == "y (m)"
        source, microphones = ax.collections
        np.testing.assert_array_equal(source.get_offsets(), np.atleast_2d(positions)[:, :2])
        np.testing.assert_array_equal(microphones.get_offsets(), array.positions[:, :2])
        assert [t.get_text() for t in ax.get_legend().texts] == [label, "Microphones (4)"]
        assert not ax.texts
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("degrees", [0., 90., -37.])
def test_floorplan_pixels_and_limits_after_rotation(degrees):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    grid = np.zeros((4, 7), np.uint8)
    grid[1, 5] = 1
    yaw = np.deg2rad(degrees)
    origin = np.array([-18., 33.])
    room = Room(grid, cell=.5, origin=origin, yaw=yaw, backend="numpy", double_diffraction="utd", use_numba=False)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, s], [-s, c]])
    frame = np.array([[-.5, -.5], [-.5, 2.5], [4., -.5], [4., 2.5]]) @ rotation + origin
    fig = Figure(figsize=(6., 5.), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = plot_floorplan(room, ax=fig.subplots())
    canvas.draw()
    np.testing.assert_allclose(ax.dataLim.get_points(), [frame.min(axis=0), frame.max(axis=0)], atol=1e-12)
    pixels = np.asarray(canvas.buffer_rgba())
    centres = np.array([[2.75, .75], [2.75, 1.25], [-.25, 1.]]) @ rotation + origin
    x, y = ax.transData.transform(centres).astype(int).T
    np.testing.assert_array_equal(pixels[-1 - y, x, :3], [[70, 84, 97], [250, 250, 248], [70, 84, 97]])
    ax.clear()
    plot_floorplan(room, ax=ax, source=centres[1], focus=.6)
    np.testing.assert_allclose(ax.get_xlim(), centres[1, 0] + np.array([-.6, .6]))
    np.testing.assert_allclose(ax.get_ylim(), centres[1, 1] + np.array([-.6, .6]))


def test_floorplan_outside_room(room):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    ax.set_xlim(1., 2.)
    assert plot_floorplan(room, source=(-1., 3.), microphones=[(2., 6.1), (15., 14.)], ax=ax) is ax
    assert ax.get_xlim()[0] < -1 and ax.get_xlim()[1] > 15
    assert ax.get_ylim()[0] <= 0 and ax.get_ylim()[1] > 14
    np.testing.assert_array_equal(ax.collections[1].get_offsets(), [[2., 6.1], [15., 14.]])
    ax.clear()
    plot_floorplan(room, microphones=(0., 0.), ax=ax)
    assert ax.get_xlim()[0] < 0 and ax.get_ylim()[0] < 0
    ax.clear()
    plot_floorplan(room, ax=ax)
    assert ax.get_legend() is None and not ax.collections


@pytest.mark.parametrize("shape", [(5, 100), (100, 5)])
def test_floorplan_corridor_markers(shape):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    room = Room(np.zeros(shape), cell=.2, double_diffraction="utd", backend="numpy", use_numba=False)
    fig = Figure(figsize=(6.4, 4.8), dpi=100, layout="constrained")
    canvas = FigureCanvasAgg(fig)
    src, mic = (-.3, -.3), np.array(shape[::-1]) * .2 + .3
    ax = plot_floorplan(room, source=src, microphones=mic, ax=fig.subplots())
    canvas.draw()
    for marker, point in zip(ax.collections, (src, mic)):
        centre = ax.transData.transform(point)
        size = marker.get_paths()[0].get_extents().size * np.sqrt(marker.get_sizes()[0])
        radius = (size + marker.get_linewidths()[0]) * fig.dpi / 144
        assert ax.bbox.contains(*(centre - radius)) and ax.bbox.contains(*(centre + radius))


def test_floorplan_shortest_path():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    room = Room(door_grid(), cell=.2, backend="numpy", double_diffraction="utd")
    a = room.first_arrival((4.5, 4.5, 1.4), (3., 7.6, .2), return_path=True)
    ax = plot_floorplan(room, ax=Figure().subplots(), arrivals=[a, None])
    line, = ax.collections
    np.testing.assert_allclose(line.get_segments()[0], [(4.5, 4.5), (5.6, 6.), (5.6, 6.2), (3., 7.6)])
    assert PathView(room, a).events == a["events"]
    close = plot_floorplan(room, ax=Figure().subplots(), arrivals=[a], focus=1.)
    np.testing.assert_allclose(close.get_xlim(), [2., 6.6])
    np.testing.assert_allclose(close.get_ylim(), [3.5, 8.6])
    with pytest.raises(ValueError, match="requires"):
        plot_floorplan(room, focus=1.)


def test_floorplan_invalid_positions(room):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    ax = Figure().subplots()
    for kwargs in [dict(source=[(1., 2.), (2., np.inf)]), dict(source=[1., np.nan]), dict(microphones=[]),
                   dict(microphones=[1.]), dict(microphones=[[1., 2., np.inf]])]:
        with pytest.raises(ValueError):
            plot_floorplan(room, ax=ax, **kwargs)
    assert not ax.images


def test_channel_order(room, tmp_path):
    array = MicArray.square((6.775, 7.6, .2))
    paths = room.array_paths((4.5, 4.5, 1.4), array, lmax=8.)
    direct, = [p for p in paths if not p["events"]]
    assert direct["present"].any() and not direct["present"].all()
    for path in paths:
        view = PathView(room, path)
        view.save(tmp_path / "path.npz")
        saved = PathView.load(tmp_path / "path.npz")
        assert saved.height == room.height and saved.events == path["events"]
        np.testing.assert_array_equal(saved.walls, room.walls)
        np.testing.assert_array_equal(saved.corners, room.corners)
        np.testing.assert_array_equal(saved.present, path["present"])
        np.testing.assert_array_equal(saved.points, path["points"])


def test_snapshot(room):
    p = room.path_geometry((4.5, 4.5, 1.4), (3., 7.6, .2), lmax=8., limit=1)[0]
    view = PathView(room, p)
    p["points"][:] = np.nan
    assert np.isfinite(view.points).all()
    assert view.points.shape == (1, 4, 3)
    with pytest.raises(ValueError):
        PathView(room, p)


def test_array_selection(room):
    array = MicArray.square((6.775, 7.6, .2))
    source = (4.5, 4.5, 1.4)
    paths = room.array_paths(source, array, lmax=8.)
    for channel in range(len(array)):
        expected = next(p for p in paths if p["present"][channel])
        view = PathView.from_array(room, source, array, channel=channel, lmax=8.)
        assert view.events == expected["events"]
        np.testing.assert_array_equal(view.points, expected["points"])
    empty = PathView.from_array(room, source, array.positions, lmax=.1)
    assert empty.points.shape == (4, 2, 3) and not empty.present.any()
    with pytest.raises(ValueError):
        PathView.from_array(room, source, array, channel=4)


def test_array_selection_beyond_prefix(room):
    array = np.array([[4.7, 4.6, .2], [2.1, 9.45, .2]])
    source = (4.5, 4.5, 1.4)
    paths = room.array_paths(source, array, lmax=10.)
    assert not any(p["present"][1] for p in paths[:2])
    view = PathView.from_array(room, source, array, channel=1, lmax=10.)
    expected = next(p for p in paths if p["present"][1])
    np.testing.assert_array_equal(view.points, expected["points"])


def test_invalid_archive(room):
    buf = BytesIO()
    PathView(room).save(buf)
    buf.seek(0)
    with np.load(buf) as archive:
        fields = dict(archive)
    for change in (dict(version=2), dict(present=[True]), dict(indices=[2]), dict(height=-1)):
        broken = BytesIO()
        np.savez(broken, **{**fields, **change})
        broken.seek(0)
        with pytest.raises(ValueError):
            PathView.load(broken)


def test_invalid_events(room):
    path = room.path_geometry((4.5, 4.5, 1.4), (3., 7.6, .2), lmax=8., limit=1)[0]
    for event in [("corner", -1), ("corner", 500), ("edge", 0), path["events"][1]]:
        with pytest.raises(ValueError):
            PathView(room, dict(path, events=[event, path["events"][1]]))


def test_wall_intersections():
    _check_walls(np.array([[[0., 0.], [1., 0.]], [[1., 0.], [1., 2.]]]))
    for other in [[[1., -1.], [1., 1.]], [[1., 0.], [3., 0.]], [[0., 0.], [1., 1.]], [[0., 0.], [0., 0.]]]:
        with pytest.raises(ValueError):
            _check_walls(np.array([[[0., 0.], [2., 0.]], other]))
    with pytest.raises(ValueError, match="Overlapping"):
        _check_walls(np.array([[[1., 3.], [1., 0.]], [[1., 1.], [1., 2.]]]))


def test_rotated_walls_and_reflection_points():
    rotation = np.array([[.8, .6], [-.6, .8]])
    offset = [1.e6, -2.e6]
    wall = [[0., 0.], [2., 0.]]
    _check_walls(np.array([wall, [[2., 0.], [2., 2.]]]) @ rotation + offset)
    for other in ([[1., -1.], [1., 1.]], [[1., 0.], [3., 0.]], [[2., 0.], [3., 1.]]):
        with pytest.raises(ValueError):
            _check_walls(np.array([wall, other]) @ rotation + offset)
    room = Room(np.zeros((8, 12)), cell=.5, origin=(-3., 2.), yaw=np.arctan2(.6, .8),
                backend="numpy", double_diffraction="utd", use_numba=False)
    a, b = room.to_world([[1.5, 1.5, 1.4], [4.5, 2., 1.]])
    paths = room.path_geometry(a, b, lmax=6.)
    reflection = next(path for path in paths if tuple(k for k, _ in path["events"]) == ("wall",))
    view = PathView(room, reflection)
    buf = BytesIO()
    view.save(buf)
    buf.seek(0)
    saved = PathView.load(buf)
    np.testing.assert_array_equal(saved.walls, room.walls)
    np.testing.assert_array_equal(saved.points, view.points)
    points = reflection["points"].copy()
    points[1, 0] += .01
    with pytest.raises(ValueError, match="Event coordinates"):
        PathView(room, dict(reflection, points=points))


def test_project():
    xyz = np.array([[3., 2., .2], [3., 2., 1.4]])
    np.testing.assert_allclose(project(xyz), xyz[:, :2])
    np.testing.assert_allclose(np.diff(project(xyz, yaw=25., elevation=60.), axis=0), [[0., .6]])
    with pytest.raises(ValueError):
        project(xyz[:, :2])


def test_plan_projection_at_wall():
    walls = np.array([[[0., 0.], [1., 0.]]])
    path = np.array([[.1, .0005, .1], [.9, .0005, .1]])
    for dtype in (np.float16, np.float32, float):
        angles = dict(yaw=dtype(0), elevation=dtype(90))
        visible = _visible_segments(path, walls, np.array([2.]), _basis(**angles)[2])
        np.testing.assert_array_equal(visible, [path])
        np.testing.assert_array_equal(project(path, **angles), path[:, :2])
    np.testing.assert_array_equal(project([[2., 3., 1.]], yaw=90.), [[3., -2.]])
    np.testing.assert_array_equal(_basis(1e20, 45), _basis(-80, 45))


@pytest.mark.parametrize("yaw", [None, 1j, [1], np.nan, np.inf])
def test_invalid_camera(yaw):
    with pytest.raises(ValueError):
        project([0., 0., 0.], yaw=yaw)


@pytest.mark.parametrize("degrees", [0., 37., 90.])
def test_order(room, degrees):
    walls = room.walls
    if degrees:
        c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
        walls = walls @ np.array([[c, s], [-s, c]]) + [1.e6, -2.e6]
    for yaw in range(0, 360, 15):
        basis = _basis(yaw + degrees, 50)
        order = _face_order(walls, basis)
        assert sorted(order) == list(range(len(walls)))
        coords = walls @ basis[[0, 2], :2].T
        for i, a in enumerate(coords[order]):
            for b in coords[order][i + 1:]:
                left = max(a[:, 0].min(), b[:, 0].min())
                right = min(a[:, 0].max(), b[:, 0].max())
                if right - left > 1e-9:
                    mid = .5 * (left + right)
                    far, near = (np.interp(mid, *p[p[:, 0].argsort()].T) for p in (a, b))
                    assert far <= near + 1e-9


def test_occlusion():
    eye = _basis(0., 45.)[2]
    walls = np.array([[[0., 0.], [1., 0.]], [[2., 0.], [3., 0.]]])
    line = np.array([[-1., 1., .2], [4., 1., .2]])
    visible = _visible_segments(line, walls, np.full(2, 2.), eye)
    np.testing.assert_allclose(visible[:, :, 0], [[-1, 0], [1, 2], [3, 4]], atol=1e-12)
    np.testing.assert_allclose(_visible_segments(line, walls, np.full(2, .5), eye), [line])
    vertical = np.array([[.5, 1., 0.], [.5, 1., 2.]])
    pieces = _visible_segments(vertical, walls, np.full(2, 2.), eye)
    np.testing.assert_allclose(pieces[0, :, 2], [1., 2.])
    assert not len(_visible_segments(vertical, walls, np.full(2, 4.), eye))


@pytest.mark.parametrize("degrees", [37., 90.])
def test_rotated_cutaway(room, degrees):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    rotated = Room(door_grid(), cell=.2, origin=(-12., 21.), yaw=np.deg2rad(degrees),
                   backend="numpy", double_diffraction="utd", use_numba=False)
    points = [[4.5, 4.5, 1.4], [3., 7.6, .2]]
    path = room.first_arrival(*points, return_path=True, check_model=False)
    other = rotated.first_arrival(*rotated.to_world(points), return_path=True, check_model=False)
    reference = PathView(room, path)
    actual = PathView(rotated, other)
    np.testing.assert_allclose(rotated.to_grid(actual.corners), reference.corners, atol=1e-12)
    ax = Figure().subplots()
    for yaw, cut in [(0., None), (35., None), (90., .15)]:
        ax.clear()
        visible = reference.draw(ax, yaw=yaw, elevation=45., cut=cut)
        ax.clear()
        result = actual.draw(ax, yaw=yaw + degrees, elevation=45., cut=cut)
        np.testing.assert_allclose(rotated.to_grid(result), visible, atol=1e-11)


def test_drawing(room):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    array = MicArray.square((6.775, 7.6, .2))
    paths = room.array_paths((4.5, 4.5, 1.4), array, lmax=8.)
    view = PathView(room, next(p for p in paths if not p["events"]))
    fig = Figure()
    ax = fig.subplots()
    assert PathView(room).draw(ax).shape == (0, 2, 3)
    for channel, present in enumerate(view.present):
        ax.clear()
        assert len(view.draw(ax, channel=channel)) == int(present)
    for kwargs in [dict(channel=-1), dict(channel=4), dict(elevation=0), dict(cut=-1), dict(yaw=np.nan)]:
        with pytest.raises(ValueError):
            view.draw(ax, **kwargs)
    ax.clear()
    view.draw(ax, channel=int(view.present.argmax()), yaw=20, elevation=45, cut=.15)
    for fmt in ("pdf", "svg"):
        buf = BytesIO()
        fig.savefig(buf, format=fmt)
        assert buf.tell() > 500


def test_cutaway_redraw(room):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    path = room.path_geometry((4.5, 4.5, 1.4), (3., 7.6, .2), lmax=8., limit=1)[0]
    view = PathView(room, path)
    fig = Figure(figsize=(4.4, 3.25), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    cut = np.full(len(view.walls), .15)

    def render(yaw=25., elevation=46., scene=view):
        ax.clear()
        scene.draw(ax, yaw=yaw, elevation=elevation, cut=cut)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba()).copy()

    expected = render()
    np.testing.assert_array_equal(render(np.float16(25), np.float16(46)), expected)
    assert not np.array_equal(render(yaw=35.), expected)
    grid = door_grid()
    grid[30, 33] = 0
    wider = Room(grid, device="cpu", use_numba=False)
    assert not np.array_equal(render(scene=PathView(wider, path)), expected)
    cut[:] = view.height
    assert not np.array_equal(render(), expected)
    cut[:] = .15
    fig.set_size_inches(5., 4.)
    assert render().shape == (400, 500, 4)
    fig.set_size_inches(4.4, 3.25)
    np.testing.assert_array_equal(render(), expected)
    for bad in [np.nan, np.inf, 1j, np.full(len(cut), .5 + .1j), cut[:-1]]:
        with pytest.raises(ValueError):
            view.draw(ax, cut=bad)


def test_rir_uses_one_search_per_channel(room, monkeypatch):
    src = (4.5, 4.5, 1.4)
    array = MicArray.square((6.775, 7.6, .2))
    opts = dict(fs=8000, duration=.03, lmax=8., fmax=500.)
    expected = room.rir(src, array, **opts)
    geometry = room.array_paths(src, array, lmax=8.)
    search = room.model.paths
    calls = []
    def traced(*args, **kwargs):
        calls.append(1)
        return search(*args, **kwargs)
    monkeypatch.setattr(room.model, "paths", traced)
    h, prepared = room.rir(src, array, return_paths=True, **opts)
    np.testing.assert_array_equal(h, expected)
    for channel in range(len(array)):
        view = PathView.from_prepared(prepared, channel=channel)
        path = next(p for p in geometry if p["present"][channel])
        np.testing.assert_array_equal(view.points, path["points"])
        assert view.events == path["events"]
    assert len(calls) == len(array)
    with pytest.raises(ValueError):
        prepared.array_paths(limit=0)


def test_rir_paths_components_and_empty_band(room):
    src = (4.5, 4.5, 1.4)
    arrays = [MicArray([[3., 7.6, .2]]), MicArray([[3., 7.8, .2], [3., 7.9, .2]])]
    kwargs = dict(fs=8000, duration=.03, lmax=8., fmax=500., components=True)
    expected = room.rir(src, arrays, **kwargs)
    parts, prepared = room.rir(src, arrays, return_paths=True, **kwargs)
    assert len(prepared) == len(parts) == 2
    for i, p in enumerate(prepared):
        assert len(p.array_paths(limit=1)[0]["points"]) == len(arrays[i])
        for key in expected[i]:
            np.testing.assert_array_equal(parts[i][key], expected[i][key])
    with pytest.warns(UserWarning, match="early response is silent"):
        h, p = room.rir(src, arrays[0], fs=8000, duration=.01, lmax=8., fmin=0, fmax=5, return_paths=True)
    assert not np.any(h) and p.array_paths(limit=1)
    with pytest.raises(ValueError):
        room.rirs([src], arrays[0].positions, return_paths=True)
