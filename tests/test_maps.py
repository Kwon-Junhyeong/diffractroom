"""Floor-plan images, ROS maps, grid resolution and wall rasterization."""
import math
import sys
from itertools import permutations

import numpy as np
import pytest

from diffractroom import MicArray, Room, coarsen, fit_grid, load_ros_map, mesh_first_hit, rasterize_segments, slice_mesh
from diffractroom.maps import _connected_blocks, load_floorplan_image


@pytest.mark.parametrize("compiled", [False, True])
def test_line_of_sight_for_paired_trajectories(compiled):
    if compiled:
        pytest.importorskip("numba")
    grid = np.zeros((8, 8), np.uint8)
    grid[2:6, 4] = 1
    room = Room(grid, cell=.5, origin=(-2., 1.), backend="numpy", double_diffraction="utd",
                use_numba=compiled)
    src = np.array([[-1., 1.5], [-1., 3.], [-1., 4.5]])
    mic = np.array([[1., 1.5, .7], [1., 3., .7], [1., 4.5, .7]])
    np.testing.assert_array_equal(room.line_of_sight(src, mic), [True, False, True])
    pairs = np.array([[room.line_of_sight(a, b) for b in mic] for a in src])
    np.testing.assert_array_equal(room.line_of_sight(src[:, None], mic), pairs)
    np.testing.assert_array_equal(room.line_of_sight(src[0], mic[::-1]), pairs[0, ::-1])
    assert room.line_of_sight(src[:0], mic[0]).shape == (0,)
    with pytest.raises(ValueError):
        room.line_of_sight(src, mic[:2])
    with pytest.raises(ValueError, match="finite"):
        room.line_of_sight(src, [[1., 2.], [1., np.nan], [1., 3.]])


def _door_room(openings=(3,), origin=(0., 0.)):
    grid = np.zeros((10, 10), np.uint8)
    grid[:, 4] = 1
    grid[list(openings), 4] = 0
    return Room(grid, cell=1., origin=origin, backend="numpy", double_diffraction="utd", use_numba=False)


def test_visibility_intervals_at_both_faces_of_a_doorway():
    origin = np.array([-6., 2.])
    room = _door_room(origin=origin)
    source = np.array([[1., 1.], [2., 6.]]) + origin
    mic = np.array([[8., 2., .25], [7., 6., 2.]])
    mic[:, :2] += origin
    # The line reaches y=3 at the near face x=4 and leaves y=4 at the far face x=5.
    start = (35 - math.sqrt(829)) / 18
    stop = (36 - math.sqrt(684)) / 18
    for a, b in ((source, mic), (mic, source)):
        np.testing.assert_allclose(room.visibility_intervals(a, b), [[start, stop]], rtol=0., atol=1e-12)
    np.testing.assert_allclose(room.visibility_intervals(source[::-1], mic[::-1]),
                               [[1 - stop, 1 - start]], rtol=0., atol=1e-12)


def test_visibility_intervals_brief_opening_and_isolated_contact():
    room = _door_room()
    source = [[2., .5], [2., 2.5]]
    mic = np.array([[8., 6.5], [8., 8.5]])
    # A unit slope fits between the two jambs only at t=1/4.
    assert room.visibility_intervals(source, mic).shape == (0, 2)
    gap = 2. ** -20
    mic[:, 1] -= 6 * gap
    # At slope 1-gap the heights at the faces are 2.5+2t-2gap and 3.5+2t-3gap.
    expected = [[.25 + gap, .25 + 1.5 * gap]]
    np.testing.assert_allclose(room.visibility_intervals(source, mic), expected, rtol=0., atol=1e-12)
    # At this clock offset both boundaries round to the same time.
    times = [1.8e9, 1.8e9 + .1]
    assert room.visibility_intervals(source, mic, times=times).shape == (0, 2)


def test_visibility_intervals_door_closes_just_before_the_last_pose():
    room = _door_room()
    gap = 2. ** -28
    source = np.array([[2., .5], [2., 1. + 4 * gap]])
    mic = source + [6., 6. - 6 * gap]
    # The sightline touches the jambs when the source reaches y=1+2gap and y=1+3gap.
    expected = np.array([[.5 + 2 * gap, .5 + 3 * gap]]) / (.5 + 4 * gap)
    np.testing.assert_allclose(room.visibility_intervals(source, mic), expected, rtol=0., atol=1e-14)


def test_visibility_intervals_fixed_source_and_two_openings():
    room = _door_room((2, 5))
    source = (2., 4., 1.5)
    mic = [[8., .5], [8., 7.5]]
    expected = [[0., 1 / 14], [13 / 14, 1.]]
    np.testing.assert_allclose(room.visibility_intervals(source, mic), expected, rtol=0., atol=1e-12)
    np.testing.assert_array_equal(room.visibility_intervals(mic[0], source), [[0., 1.]])
    assert room.visibility_intervals(source, (8., 4.)).shape == (0, 2)
    turn = [mic[0], mic[1], mic[0]]
    np.testing.assert_allclose(room.visibility_intervals(source, turn, times=[2., 16., 44.]),
                               [[2., 3.], [15., 18.], [42., 44.]])
    np.testing.assert_allclose(room.visibility_intervals(turn, source),
                               [[0., 1 / 28], [13 / 28, 15 / 28], [27 / 28, 1.]])


@pytest.mark.parametrize("contact", [.5, 1. - 2. ** -13, 1. - 2. ** -23])
def test_visibility_intervals_tangent_to_a_pillar(contact):
    grid = np.zeros((8, 8), np.uint8)
    grid[3, 4] = 1
    room = Room(grid, cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    u = np.array([0., 1.]) - contact
    source = np.column_stack(([2., 2.], 3. + u))
    # At x=4 the line height is 4 + u²/(4+u) or 4 - u²/(4-u).
    above = np.column_stack((6. + u, 5. - .5 * u))
    below = np.column_stack((6. - u, 5. - 1.5 * u))
    np.testing.assert_array_equal(room.visibility_intervals(source, above), [[0., 1.]])
    assert room.visibility_intervals(source, below).shape == (0, 2)
    # A small downward shift moves the closest point inside the pillar.
    for drop in (np.array([0., 1e-8]), np.array([0., 1e-10])):
        assert room.visibility_intervals(source - drop, below - drop).shape == (0, 2)


@pytest.mark.parametrize("row", [3, 4])
def test_visibility_intervals_along_a_wall_and_past_touching_corners(row):
    grid = np.zeros((8, 8), np.uint8)
    grid[row, 4] = 1
    source = [[2., 4.], [3., 4.]]
    mic = [[6.25, 4.], [7., 4.]]
    kw = dict(cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    np.testing.assert_array_equal(Room(grid, **kw).visibility_intervals(source, mic), [[0., 1.]])
    grid[7 - row, 5] = 1
    assert Room(grid, **kw).visibility_intervals(source, mic).shape == (0, 2)


@pytest.mark.parametrize("path", [[[2., 2.], [8., 2.]], [[2., 3.], [8., 3.]], [4.5, 2.],
                                  [1., 1., 0.], [1., np.nan], [[1., 1.]], np.ones((3, 4))])
def test_visibility_intervals_invalid_motion(path):
    room = _door_room()
    for a, b in ((path, (9., 8.)), ((9., 8.), path)):
        with pytest.raises(ValueError):
            room.visibility_intervals(a, b)


def test_visibility_intervals_mismatched_poses_and_times():
    room = _door_room()
    path = [[1., 1.], [1., 2.], [1., 3.]]
    with pytest.raises(ValueError, match="poses"):
        room.visibility_intervals(path, path[:2])
    for times in ([0., 1.], [0., 1., 1.], [0., 2., 1.], [0., 1., np.inf]):
        with pytest.raises(ValueError, match="times"):
            room.visibility_intervals((8., 1.), path, times=times)
    with pytest.raises(ValueError, match="times"):
        room.visibility_intervals((8., 1.), path[:2], times=[-1e308, 1e308])


def test_mesh_first_hit_reports_nearest_face_and_height():
    v = np.array([[1, -1, 0], [1, 1, 0], [1, 1, 1], [1, -1, 1]], float)
    f = np.array([[0, 1, 2], [2, 3, 0]])
    vertices = np.vstack((v, v + [1, 0, 0]))
    faces = np.vstack((f + 4, f))
    s = [0, 0, .5]
    m = [[3, 0, .5], [3, 0, 1.5], [3, 0, 2.5], [.75, 0, .5]]
    d, hit = mesh_first_hit(vertices, faces, s, m)
    np.testing.assert_allclose(d, [1., math.sqrt(10) / 3, np.inf, np.inf])
    np.testing.assert_array_equal(hit, [2, 3, -1, -1])
    assert mesh_first_hit(vertices, faces, m[0], s) == (1., 0)
    assert mesh_first_hit(vertices, faces[:, ::-1], s, m[0]) == (1., 2)
    lifted = vertices + [1.e6, -2.e6, 30.]
    x = np.array(m) + [1.e6, -2.e6, 30.]
    t = np.array(s) + [1.e6, -2.e6, 30.]
    np.testing.assert_array_equal(mesh_first_hit(lifted, faces, t, x)[1], hit)


def test_mesh_first_hit_shallow_crossing_in_map_coordinates():
    origin = np.array([1.e6, -2.e6, 0.])
    v = origin + [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    a = origin + [.125, .125, -1.e-8]
    b = origin + [[.625, .125, 1.e-8], [.625, .125, -1.e-8]]
    d, i = mesh_first_hit(v, [[0, 1, 2]], a, b)
    np.testing.assert_allclose(d, [.25, np.inf])
    np.testing.assert_array_equal(i, [0, -1])


def test_mesh_first_hit_thin_triangle_vertex():
    v = np.array([[-2.002, -3.999, -2.001], [1., 2., 1.], [1.002, 1.999, 1.001]])
    for face in permutations(range(3)):
        assert mesh_first_hit(v, [face], v[2] + [0, 0, 1], v[2]) == (1., 0)
        assert mesh_first_hit(v, [face], v[2], v[2] + [0, 0, 1]) == (0., 0)
    line = [[0, 0, 0], [.1, .2, .3], [.3, .6, .9]]
    assert mesh_first_hit(line, [[0, 1, 2]], [0, 0, -.5], [0, 0, .5]) == (np.inf, -1)


def test_mesh_first_hit_coplanar_segments_and_contact():
    v = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    f = [[0, 0, 0], [0, 1, 2]]

    def hit(a, b):
        return mesh_first_hit(v, f, a, b)

    assert hit([-1, .25, 0], [1, .25, 0]) == (1., 1)
    assert hit([-1, 0, 0], [1, 0, 0]) == (1., 1)
    assert hit([1, 0, 0], [2, 0, 0]) == (0., 1)
    assert hit([1, 1, 0], [.6, .6, 0]) == (np.inf, -1)
    assert hit([.3, .4, 0], [.3, .4, 0]) == (0., 1)
    assert hit([0, 0, 1], [0, 0, 0]) == (1., 1)
    assert hit([0, 0, 1.e-8], [.5, .5, 1.e-8]) == (np.inf, -1)
    assert hit([.8, .8, -1], [.8, .8, 1]) == (np.inf, -1)


@pytest.mark.parametrize("offset", [[0., 0., 0.], [1.e6, -2.e6, 30.]])
def test_mesh_first_hit_batch_matches_individual_segments(offset):
    rng = np.random.default_rng(213)
    triangles = rng.uniform(-5., 5., (2101, 1, 3)) + rng.normal(0., .12, (2101, 3, 3))
    triangles[0] = [[1., 0., 0.], [1., 1., 0.], [1., 0., 1.]]
    triangles[-1] = triangles[0, ::-1]
    triangles[1:5, 2] = triangles[1:5, 1]
    vertices = triangles.reshape(-1, 3) + offset
    faces = np.arange(len(vertices)).reshape(-1, 3)
    a, b = rng.uniform(-6., 6., (2, 77, 3))
    a[:4] = [[1., 0., 0.], [0., .25, .25], [1., .25, -.5], [1., .5, .5]]
    b[:4] = [[1., 0., 0.], [2., .25, .25], [1., .25, .5], [1., .5, .4]]
    a += offset
    b += offset
    expected = [mesh_first_hit(vertices, faces, p, q) for p, q in zip(a, b, strict=True)]
    d, hit = mesh_first_hit(vertices, faces, a.reshape(7, 11, 3), b.reshape(7, 11, 3))
    assert d.shape == hit.shape == (7, 11)
    np.testing.assert_array_equal(hit.ravel(), [x[1] for x in expected])
    np.testing.assert_allclose(d.ravel(), [x[0] for x in expected], rtol=1.e-14)
    np.testing.assert_array_equal(hit.ravel()[:4], 0)


def test_mesh_first_hit_batch_keeps_ties_and_misses():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = np.tile([[0, 1, 2]], (2049, 1))
    end = np.tile([[.2, .2, 1.], [2., 2., 1.], [.2, .2, -1.]], (12, 1))
    d, hit = mesh_first_hit(vertices, faces, [.2, .2, -1.], end)
    np.testing.assert_array_equal(hit, np.tile([0, -1, -1], 12))
    np.testing.assert_allclose(d, np.tile([1., np.inf, np.inf], 12))


def test_mesh_first_hit_batch_shapes_and_validation():
    empty = np.empty((0, 3), int)
    a = np.zeros((2, 1, 3))
    b = np.ones((3, 3))
    d, f = mesh_first_hit(empty, empty, a, b)
    assert d.shape == f.shape == (2, 3)
    assert np.all(np.isposinf(d)) and np.all(f == -1)
    assert mesh_first_hit(np.eye(3), [[0, 1, 2]], empty, [1., 2., 3.])[0].shape == (0,)
    for p in [0, [1., 2.], [1., 0., np.nan], [np.inf, 0., 1.]]:
        with pytest.raises(ValueError, match="start and end"):
            mesh_first_hit(np.eye(3), [[0, 1, 2]], p, b)
    with pytest.raises(ValueError, match="face index"):
        mesh_first_hit(np.eye(3), [[0, 1, 3]], a, b)
    with pytest.raises(ValueError, match="real coordinates"):
        mesh_first_hit(np.eye(3), [[0, 1, 2]], a, np.array([1j, 2, 3]))
    with pytest.raises(ValueError, match="real coordinates"):
        slice_mesh(np.eye(3, dtype=complex), [[0, 1, 2]], z=1.)


def test_route_clearance_at_a_corner_and_through_a_wall():
    grid = np.zeros((8, 8))
    grid[3, 3] = 1
    room = Room(grid, cell=1., backend="numpy", double_diffraction="utd")
    path = [[1.5, 4.], [4., 1.5], [4., 1.5]]
    np.testing.assert_allclose(room.route_clearance(path), [0.5 / math.sqrt(2), 1.5])
    tangent = [[2., 4.], [4., 2.]]
    assert room.line_of_sight(*tangent)
    assert room.route_clearance(tangent)[0] == 0
    for y in (3.5, 4., 4. + 5e-7):
        assert room.route_clearance([[2., y], [6., y]])[0] == 0
    np.testing.assert_allclose(room.route_clearance([[2., 4.1], [6., 4.1]]), [0.1])
    np.testing.assert_array_equal(room.route_clearance([[3.2, 3.1], [3.4, 3.5], [6., 6.]]), [0., 0.])


def test_route_clearance_for_a_moving_array():
    room = Room(np.zeros((6, 8)), cell=.5, height=3., origin=(-3., 4.), backend="numpy", double_diffraction="utd")
    poses = np.array([[[-2., 5., 0.25], [0.5, 5., 1.]],
                      [[-1., 6., 1.50], [0.5, 6., 1.]],
                      [[0., 6., 2.875], [1.5, 6., 1.]]])
    distance = room.route_clearance(poses)
    np.testing.assert_allclose(distance, [[.25, .5], [.125, 0.]])
    np.testing.assert_allclose(room.route_clearance(poses[::-1]), distance[::-1])
    np.testing.assert_allclose(room.route_clearance(poses[:, 0]), distance[:, 0])
    np.testing.assert_allclose(room.route_clearance(poses[:, 0, :2]), [1., 1.])
    for height in (-.1, 0., 3., 3.1):
        assert room.route_clearance([[-1., 5., 1.], [-1., 5., height]])[0] == 0


@pytest.mark.parametrize("points", [[], [[1., 2.]], [[1., 2.], [np.nan, 3.]], np.zeros((2, 0, 3)),
                                    np.zeros((3, 1, 2)), np.zeros((3, 4))])
def test_route_clearance_input(points):
    room = Room(np.zeros((3, 3)), backend="numpy", double_diffraction="utd")
    with pytest.raises(ValueError):
        room.route_clearance(points)


def test_oblique_wall_from_segments_closes_the_room():
    t = math.tan(math.radians(30))
    walls = [[0, 0, 6, 0], [6, 0, 6, 6], [6, 6, 0, 6], [0, 6, 0, 0], [0.0, 3 - 3 * t, 6.0, 3 + 3 * t]]
    room = Room.from_segments(walls, preset="fast", double_diffraction="utd", backend="numpy")
    assert room.geometry.pinch.any()
    src, mic = (4.6, 1.2, 1.4), (1.4, 4.6, 1.0)
    assert room.first_arrival(src, mic, check_model=False) is None
    assert np.all(room.transfer(src, MicArray([mic]), [250.0, 500.0], lmax=8.0) == 0)


def write_pgm(path, img):
    h, w = img.shape
    with open(path, "wb") as fh:
        fh.write(b"P5\n# test map\n%d %d\n255\n" % (w, h))
        fh.write(img.astype(np.uint8).tobytes())


@pytest.mark.parametrize("ascii_pgm", [True, False])
def test_floorplan_threshold_and_rows(tmp_path, ascii_pgm):
    path = tmp_path / "plan.PGM"
    if ascii_pgm:
        path.write_bytes(b"P2\n3 2\n10\n0 5 10 # upper row\n8 6 4\n")
    else:
        path.write_bytes(b"P5\r\n3 2\r\n10\r\n" + bytes([0, 5, 10, 8, 6, 4]))
    grid = load_floorplan_image(path)
    assert grid.dtype == np.uint8
    np.testing.assert_array_equal(grid, [[0, 0, 1], [1, 0, 0]])
    np.testing.assert_array_equal(load_floorplan_image(str(path), invert=True), [[1, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(load_floorplan_image(path, threshold=.6), [[0, 0, 1], [1, 1, 0]])
    np.testing.assert_array_equal(load_floorplan_image(path, threshold=1), [[1, 1, 1], [1, 1, 0]])
    assert not load_floorplan_image(path, threshold=0).any()


def test_floorplan_without_pillow(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    write_pgm(tmp_path / "m.pgm", np.array([[0, 127, 128, 255]]))
    np.testing.assert_array_equal(load_floorplan_image(tmp_path / "m.pgm"), [[1, 1, 0, 0]])
    with pytest.raises(ImportError, match="Pillow"):
        load_floorplan_image(tmp_path / "m.png")


def test_floorplan_bad_options(tmp_path):
    with pytest.raises(ValueError, match="threshold"):
        load_floorplan_image(tmp_path / "m.pgm", threshold=np.nan)
    with pytest.raises(ValueError, match="invert"):
        load_floorplan_image(tmp_path / "m.pgm", invert="false")


def test_floorplan_alpha(tmp_path):
    image = pytest.importorskip("PIL.Image")
    rgba = np.array([[[0, 0, 0, a] for a in (0, 127, 128, 255)],
                     [[255, 255, 255, a] for a in (0, 127, 128, 255)]], dtype=np.uint8)
    path = tmp_path / "m.png"
    image.fromarray(rgba).save(path)
    np.testing.assert_array_equal(load_floorplan_image(path), [[0, 0, 0, 0], [0, 0, 1, 1]])
    np.testing.assert_array_equal(load_floorplan_image(path, invert=True), [[0, 0, 1, 1], [0, 0, 0, 0]])
    # ROS trinary maps retain the original grayscale values, independent of alpha.
    np.testing.assert_array_equal(load_ros_map(map_file(tmp_path, "m.png"))[0], [[0] * 4, [1] * 4])


def test_floorplan_palette_transparency(tmp_path):
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / "palette.png"
    palette = image.new("P", (3, 1))
    palette.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0])
    palette.putdata([0, 1, 2])
    palette.save(path, transparency=0)
    np.testing.assert_array_equal(load_floorplan_image(path), [[0, 1, 0]])


def ros_image():
    img = np.full((6, 8), 254, np.uint8)
    img[0, :] = 0                              # top row occupied (largest y)
    img[:, 0] = 0
    img[2, 3] = 205
    return img


def test_ros_map_pgm(tmp_path):
    write_pgm(tmp_path / "m.pgm", ros_image())
    (tmp_path / "m.yaml").write_text("image: m.pgm\nresolution: 0.05\norigin: [-1.0, 2.0, 0.0]\nnegate: 0\n"
                                     "occupied_thresh: 0.65\nfree_thresh: 0.196\n")
    occ, cell, origin = load_ros_map(str(tmp_path / "m.yaml"))
    assert cell == 0.05 and origin == (-1.0, 2.0)
    assert occ.shape == (6, 8)
    assert occ[-1].all() and occ[:, 0].all()   # image top row -> largest grid row
    assert occ[3, 3] == 1
    assert occ[1, 4] == 0
    occ2, _, _ = load_ros_map(str(tmp_path / "m.yaml"), unknown="free")
    assert occ2[3, 3] == 0


def test_ros_map_negate_and_png(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image
    Image.fromarray(255 - ros_image()).save(tmp_path / "m.png")
    (tmp_path / "m.yaml").write_text("image: \"m.png\"\nresolution: 0.1\norigin: [0, 0, 0]\nnegate: 1\n")
    occ, cell, _ = load_ros_map(str(tmp_path / "m.yaml"))
    assert occ[-1].all() and occ[1, 4] == 0 and occ[3, 3] == 1


def test_ros_map_room_and_coarsen(tmp_path):
    img = np.full((40, 40), 254, np.uint8)
    img[:2, :] = img[-2:, :] = img[:, :2] = img[:, -2:] = 0
    write_pgm(tmp_path / "m.pgm", img)
    (tmp_path / "m.yaml").write_text("image: m.pgm\nresolution: 0.05\norigin: [1.0, 1.0, 0.0]\n")
    room = Room.from_ros_map(str(tmp_path / "m.yaml"), cell=0.1, double_diffraction="utd")
    assert room.cell == 0.1 and room.geometry.occ.shape == (20, 20)
    assert room.is_free((2.0, 2.0, 1.0)) and not room.is_free((1.05, 1.05, 1.0))
    for origin in ("[0, 0, 0.5]", "[0, 0, nan]", "[0, 0, 0, 0]", "[1, , 0]",
                   "[1, 2, 0,", "[[1, 2, 0]]"):
        with pytest.raises(ValueError):
            load_ros_map_origin(tmp_path, origin)
    assert load_ros_map_origin(tmp_path, "[1.0, 1.0, 0.0,]")[2] == pytest.approx((1.0, 1.0))
    for origin in ("['1.0', \"1.0\", 0.0]\ntags: [lab, floor1]\nlabels:\n- lab\nmeta:\n  origin: [5, 5, 0]",
                   "\n  - 1.0\n  - 1.0\n  - 0\n---"):
        assert load_ros_map_origin(tmp_path, origin)[2] == pytest.approx((1.0, 1.0))
    (tmp_path / "b.yaml").write_text("image: m.pgm  # the map\nresolution: 0.05\norigin: [1.0, 1.0, 0.0]\n",
                                     encoding="utf-8-sig")
    assert load_ros_map(str(tmp_path / "b.yaml"))[2] == pytest.approx((1.0, 1.0))


def load_ros_map_origin(tmp_path, origin):
    (tmp_path / "r.yaml").write_text("image: m.pgm\nresolution: 0.05\norigin: %s\n" % origin)
    return load_ros_map(str(tmp_path / "r.yaml"))


@pytest.fixture
def rotated_door(tmp_path):
    grid = np.zeros((12, 16), np.uint8)
    grid[:, 7:9] = 1
    grid[5:7, 7:9] = 0
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    yaw = math.atan2(4., 3.)
    path = tmp_path / "m.yaml"
    path.write_text(f"image: m.pgm\nresolution: 0.25\norigin: [-2, 1.5, {yaw}]\n")

    def world(points, origin=(-2., 1.5)):
        p = np.array(points, float)
        p[..., :2] = p[..., :2] @ [[.6, .8], [-.8, .6]] + origin
        return p

    return path, grid, yaw, world


def test_rotated_ros_map_keeps_world_routes(rotated_door):
    path, grid, yaw, world = rotated_door
    occ, cell, origin, angle = load_ros_map(path, return_yaw=True)
    np.testing.assert_array_equal(occ, grid)
    assert cell == .25 and origin == (-2., 1.5) and angle == pytest.approx(yaw)
    route = world([[1., 1.5], [3., 1.5]])
    other = world([[.8, .7], [.9, 1.2], [.9, 1.6]])
    blocked = world([[1., .75], [3., .75]])
    opts = dict(cell=[.75, .5, .25], backend="numpy", double_diffraction="utd", use_numba=False)
    with pytest.raises(ValueError, match="yaw"):
        Room.from_ros_map(path, yaw=0.)
    room = Room.from_ros_map(path, keep_route=[route, other], route_radius=[.2, .1], **opts)
    assert room.cell == .5 and room.yaw == pytest.approx(yaw)
    np.testing.assert_allclose(room.origin, world([-.5, -.25]))
    np.testing.assert_allclose(room.route_clearance(route), [.25])
    np.testing.assert_allclose(room.route_clearance(other), [.45, .6])
    with pytest.raises(ValueError, match="keep_route"):
        Room.from_ros_map(path, keep_route=route, route_radius=.25, **opts)
    # Preserving the detour around both jambs also requires a shift along the map's x axis.
    fitted = Room.from_ros_map(path, keep_connected=blocked, max_detour=0., keep_route=route, **opts)
    assert fitted.cell == .5
    np.testing.assert_allclose(fitted.origin, world([-.25, -.25]))
    assert fitted.line_of_sight(*route) and not fitted.line_of_sight(*blocked)
    a, b = world([[[1., .75], [1., 2.25]], [[3., .75], [3., 2.25]]])
    np.testing.assert_allclose(fitted.visibility_intervals(a, b), [[1 / 3, 2 / 3]])


def test_rotated_ros_map_tangency_at_large_origin(rotated_door):
    path, _, yaw, world = rotated_door
    path.write_text(f"image: m.pgm\nresolution: 0.25\norigin: [1000000, -1000000, {yaw}]\n")
    route = world([[1., 1.375], [3., 1.375]], origin=(1e6, -1e6))
    opts = dict(cell=[.5, .25], keep_route=route, backend="numpy", double_diffraction="utd", use_numba=False)
    with pytest.raises(ValueError, match="keep_route"):
        Room.from_ros_map(path, route_radius=.125, **opts)
    assert Room.from_ros_map(path, route_radius=.124, **opts).cell == .5


def test_rotated_ros_map_paths_and_pressure(rotated_door):
    path, grid, yaw, world = rotated_door
    opts = dict(backend="numpy", double_diffraction="utd", use_numba=False, max_reflections=1,
                diffraction_reflections=0, height=6.)
    ref = Room(grid, cell=.25, **opts)
    room = Room.from_ros_map(path, **opts)
    np.testing.assert_allclose(room.walls, world(ref.walls), atol=1e-14)
    np.testing.assert_allclose(room.corners, world(ref.corners), atol=1e-14)
    # Keep floor and ceiling images beyond the 3 m path limit.
    points = np.array([[1., .75, 3.4], [3., .71, 2.2], [1.125, 2.25, 2.7]])
    positions = world(points)
    np.testing.assert_allclose(room.to_grid(positions), ref.to_grid(points))
    np.testing.assert_allclose(room.to_world(ref.to_grid(points)), positions)
    np.testing.assert_allclose(room.to_world([.25, .25]), [-2., 1.5])
    src, mic, _ = positions
    first = room.first_arrival(src, mic, return_path=True)
    original = ref.first_arrival(*points[:2], return_path=True)
    assert first["kind"] == "d2" and first["modelled"]
    expected = (original["azimuth"] + math.degrees(yaw) + 180.) % 360. - 180.
    assert first["azimuth"] == pytest.approx(expected)
    np.testing.assert_allclose(first["points"], world(original["points"]))
    shortest, = room.path_geometry(src, mic, limit=1)
    np.testing.assert_allclose(shortest["points"], first["points"])
    assert np.linalg.norm(np.diff(shortest["points"], axis=0), axis=1).sum() == pytest.approx(first["length"])
    freq = [350., 900.]
    paths = room.prepare(src, positions[1:], lmax=3.)
    parts = paths.path_transfers(freq)
    assert any(p["kind"] == "d2" and p["present"][0] for p in parts)
    assert any(p["kind"] == "spec" and p["present"][1] for p in parts)
    total = sum(p["transfer"] for p in parts)
    np.testing.assert_allclose(total, ref.transfer(points[0], points[1:], freq, lmax=3.), rtol=1e-11, atol=1e-12)

    def along_x(d, f):
        return .5 + .5 * d[:, 0]

    weighted = np.zeros_like(total)
    for p in parts:
        present = p["present"]
        leg = p["points"][present, 1] - p["points"][present, 0]
        gain = along_x(leg / np.linalg.norm(leg, axis=1)[:, None], freq)
        weighted[present] += gain[:, None] * p["transfer"][present]
    np.testing.assert_allclose(paths.transfer(freq, source_directivity=along_x), weighted, rtol=1e-11, atol=1e-12)


def test_fit_grid_preserves_walls_and_pressure_with_unequal_margins():
    occ = np.zeros((12, 14), np.uint8)
    occ[5:7, :5] = occ[5:7, 8:] = 1
    image = np.pad(np.repeat(np.repeat(occ, 6, axis=0), 6, axis=1), ((5, 2), (1, 3)), constant_values=1)
    origin = (-3., 1.)
    options = dict(backend="numpy", double_diffraction="utd", use_numba=False)
    native = Room(image, cell=.0625, origin=origin, **options)
    for limit, expected in ((.3, .1875), (.5, .375)):
        out, step, corner = fit_grid(image, .0625, limit, origin=origin)
        assert step == expected
        fitted = Room(out, cell=step, origin=corner, **options)
        np.testing.assert_array_equal(native.walls, fitted.walls)
        np.testing.assert_array_equal(native.corners, fitted.corners)
        s, m = [-2., 2., 1.4], [-2., 5., .2]
        np.testing.assert_allclose(fitted.transfer(s, m, [250., 900., 1500.]),
                                   native.transfer(s, m, [250., 900., 1500.]), rtol=1e-11, atol=1e-12)


def test_fit_grid_preserves_door_jambs_in_world_coordinates(tmp_path):
    grid = np.zeros((12, 16), np.uint8)
    grid[:, 7:9] = 1
    grid[5:7, 7:9] = 0
    origin = (-2., 1.5)
    options = dict(backend="numpy", double_diffraction="utd", use_numba=False)
    source, mic = (-1., 3., 1.4), (1., 3., .4)
    original = Room(grid, cell=.25, origin=origin, **options)
    assert original.floor_area == original.input_floor_area == 10.75
    fixed, cell = coarsen(grid, .25, .5)
    closed = Room(fixed, cell=cell, origin=origin, **options)
    assert closed.first_arrival(source, mic, check_model=False) is None

    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    yaml = map_file(tmp_path, resolution=".25")
    aligned = Room.from_ros_map(yaml, cell=.5, keep_connected=[source[:2], mic[:2]], **options)
    assert aligned.cell == .5 and aligned.input_floor_area == original.floor_area
    assert aligned.line_of_sight(source, mic)
    assert aligned.first_arrival(source, mic, check_model=False)["length"] == pytest.approx(math.dist(source, mic))
    assert Room.from_ros_map(yaml, max_cell=.5, **options).cell == .25
    image = Room.from_image(tmp_path / "m.pgm", width=4., origin=origin, max_cell=.5, allow_shrink=True, **options)
    ros = Room.from_ros_map(yaml, max_cell=.5, allow_shrink=True, **options)
    for room in (image, ros):
        assert room.cell == .5
        assert room.input_floor_area == original.floor_area
        assert room.floor_area == 7.75
        assert room.line_of_sight(source, mic)
        np.testing.assert_array_equal(room.corners, original.corners)
        for z in (.4, 1.4):
            a, b = (-1., 2.25, z), (1., 2.25, .2)
            ref = original.first_arrival(a, b, check_model=False, return_path=True)
            fit = room.first_arrival(a, b, check_model=False, return_path=True)
            assert fit["kind"] == "d2"
            np.testing.assert_array_equal(fit["points"], ref["points"])
    with pytest.raises(ValueError, match="either cell or max_cell"):
        Room.from_ros_map(yaml, cell=.5, max_cell=.5, **options)


def test_max_detour_checks_all_pairs_against_the_input_path(tmp_path):
    grid = np.zeros((12, 16), np.uint8)
    grid[:5, 7:9] = 1
    yaml = map_file(tmp_path, resolution=".25")
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    a, b = (-1., 2.5), (1., 2.5)
    opts = dict(cell=.5, backend="numpy", double_diffraction="utd", use_numba=False)
    expected = .5 + 2 * math.hypot(.75, .25)

    def length(room):
        return room.first_arrival((*a, 1.), (*b, 1.), check_model=False)["length"]

    fixed = Room.from_ros_map(yaml, keep_connected=[a, b], **opts)
    assert length(fixed) > expected + .3
    for points in ([a, b], [b, a, a]):
        exact = Room.from_ros_map(yaml, keep_connected=points, max_detour=0, **opts)
        np.testing.assert_allclose(exact.origin - fixed.origin, [.25, .25])
        assert length(exact) == pytest.approx(expected)
        nearby = Room.from_ros_map(yaml, keep_connected=points, max_detour=.05, **opts)
        assert expected < length(nearby) <= expected + .05
    route = [(-1., 3.5), (1., 3.5)]
    combined = Room.from_ros_map(yaml, keep_route=route, keep_connected=[a, b], max_detour=0, **opts)
    assert length(combined) == pytest.approx(expected) and combined.route_clearance(route)[0] > 0
    selected = Room.from_ros_map(yaml, keep_route=route, keep_connected=[a, b], max_detour=0,
                                 **dict(opts, cell=[.75, .25, .5]))
    assert selected.cell == .5
    np.testing.assert_array_equal(selected.origin, combined.origin)
    np.testing.assert_array_equal(selected.geometry.occ, combined.geometry.occ)
    with pytest.raises(ValueError, match="max_detour"):
        Room.from_ros_map(yaml, keep_connected=[(-1.875, 3.5), a, b], max_detour=0, **opts)
    with pytest.raises(ValueError, match="requires keep_connected"):
        Room.from_ros_map(yaml, keep_route=route, max_detour=.1, **opts)
    for value in (-1., np.inf, np.nan):
        with pytest.raises(ValueError, match="max_detour"):
            Room.from_ros_map(yaml, keep_connected=[a, b], max_detour=value, **opts)


@pytest.mark.parametrize("constraint", ["keep_connected", "keep_route"])
def test_ros_map_selects_largest_listed_spacing(tmp_path, constraint):
    grid = np.ones((16, 20), np.uint8)
    grid[5:7, 1:19] = 0
    yaml = map_file(tmp_path, resolution=".25")
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    points = [(-1., 3.), (1., 3.)]
    kw = dict(backend="numpy", double_diffraction="utd", use_numba=False)
    kw[constraint] = points
    fixed = Room.from_ros_map(yaml, cell=.5, **kw)
    for sizes in ([.25, .75, .5, .5], np.array([.75, .5, .25]), [.5]):
        room = Room.from_ros_map(yaml, cell=sizes, **kw)
        assert room.cell == .5 and room.input_floor_area == fixed.input_floor_area
        np.testing.assert_array_equal(room.origin, fixed.origin)
        np.testing.assert_array_equal(room.geometry.occ, fixed.geometry.occ)
    assert Room.from_ros_map(yaml, cell=[.75, .25], **kw).cell == .25
    with pytest.raises(ValueError, match="no alignment"):
        Room.from_ros_map(yaml, cell=[.75, 1.], **kw)


def test_ros_map_validates_all_candidate_sizes_before_alignment(tmp_path):
    yaml = map_file(tmp_path, resolution=".25")
    write_pgm(tmp_path / "m.pgm", np.full((12, 16), 255, np.uint8))
    with pytest.raises(ValueError, match="require keep_route or keep_connected"):
        Room.from_ros_map(yaml, cell=[.5, .25])
    route = [(-1., 3.), (1., 3.)]
    with pytest.raises(ValueError, match="integer multiple"):
        Room.from_ros_map(yaml, cell=[.5, .3], keep_route=route)
    with pytest.raises(ValueError, match="either cell or max_cell"):
        Room.from_ros_map(yaml, cell=[.25, .5], max_cell=.5, keep_route=route)
    for sizes in ([], [[.5]], [.5, 0], [.5, -.25], [.5, np.nan], [.5, np.inf]):
        with pytest.raises(ValueError, match="cell"):
            Room.from_ros_map(yaml, cell=sizes, keep_route=route)


def test_keep_route_preserves_straight_motion(tmp_path):
    grid = np.zeros((12, 16), np.uint8)
    grid[4, 7] = 1
    yaml = map_file(tmp_path, resolution=".25")
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    route = [(-1., 2.875), (1., 2.875)]
    kw = dict(cell=.5, backend="numpy", double_diffraction="utd", use_numba=False)
    room = Room.from_ros_map(yaml, keep_connected=route, **kw)
    assert room.route_clearance(route)[0] == 0
    for order in (route, route[::-1]):
        aligned = Room.from_ros_map(yaml, keep_route=order, route_radius=.1, **kw)
        np.testing.assert_allclose(aligned.origin - room.origin, [0., .25])
        np.testing.assert_allclose(aligned.route_clearance(route), [.125])
    with pytest.raises(ValueError, match="keep_route"):
        Room.from_ros_map(yaml, keep_route=route, route_radius=.125, **kw)
    with pytest.raises(ValueError, match="finer grid"):
        Room.from_ros_map(yaml, keep_route=route, keep_connected=[(-1., 1.6), (1., 2.)], **kw)
    with pytest.raises(ValueError, match="fixed cell"):
        Room.from_ros_map(yaml, keep_route=route)
    with pytest.raises(ValueError, match="route_radius"):
        Room.from_ros_map(yaml, route_radius=.1, **kw)
    for radius in (-1., np.nan, np.inf):
        with pytest.raises(ValueError, match="route_radius"):
            Room.from_ros_map(yaml, keep_route=route, route_radius=radius, **kw)


def test_keep_route_does_not_join_separate_rooms(tmp_path):
    grid = np.zeros((12, 16), np.uint8)
    grid[:, 7:9] = 1
    yaml = map_file(tmp_path, resolution=".25")
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    left = [(-1., 2.5), (-.375, 3.), (-.375, 3.5)]
    right = [(1., 2.5), (1., 3.5)]
    kw = dict(cell=.5, backend="numpy", double_diffraction="utd", use_numba=False)
    for paths, radii in [([left, right], [.1, .25]), ([right, left], np.array([.25, .1]))]:
        room = Room.from_ros_map(yaml, keep_route=paths, route_radius=radii, **kw)
        assert room.route_clearance(left).min() == pytest.approx(.125)
        assert room.route_clearance(right).min() > .25
        assert room.first_arrival((*left[-1], 1.), (*right[0], 1.), check_model=False) is None
    with pytest.raises(ValueError, match="keep_route"):
        Room.from_ros_map(yaml, keep_route=[left, right], route_radius=[.125, .1], **kw)
    with pytest.raises(ValueError, match="keep_connected"):
        Room.from_ros_map(yaml, keep_route=[left, right], keep_connected=left[:2], **kw)


def test_keep_route_needs_one_alignment_for_every_route(tmp_path):
    grid = np.zeros((12, 16), np.uint8)
    grid[4, 7] = 1
    paths = np.array([[[-1., 2.375], [1., 2.375]], [[1., 2.875], [-1., 2.875]]])
    args = (grid, .25, 2, (-2., 1.5), None)
    assert [_connected_blocks(*args, path, .1)[1] for path in paths] == [0, 1]
    for order in (paths, paths[::-1]):
        with pytest.raises(ValueError, match="finer grid"):
            _connected_blocks(*args, order, .1)
    yaml = map_file(tmp_path, resolution=".25")
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    room = Room.from_ros_map(yaml, cell=[.5, .25], keep_route=paths, route_radius=[.1, .05],
                             backend="numpy", double_diffraction="utd", use_numba=False)
    assert room.cell == .25
    for path in paths:
        np.testing.assert_allclose(room.route_clearance(path), [.125])


def test_keep_route_validates_every_path_and_radius():
    args = (np.zeros((8, 8), np.uint8), 1., 1, (0., 0.), None)
    path = [(2., 2.), (5., 5.)]
    for invalid in ([], [path[0]], [[2., 2.], [5., np.inf]], [[2., 2., 1.], [5., 5., 1.]], [path, path]):
        with pytest.raises(ValueError, match="keep_route"):
            _connected_blocks(*args, [path, invalid])
    for radius in ([.1], [.1, .2, .3], [[.1], [.1]], [.1, -.1], [.1, np.nan], [np.inf, .1]):
        with pytest.raises(ValueError, match="route_radius"):
            _connected_blocks(*args, [path, path], radius)


def test_keep_route_tangencies_and_repeated_positions():
    occ = np.zeros((20, 20), np.uint8)
    occ[10, 10] = 1
    origin = np.array([-62.4, -35.6])
    step = .005
    for line, gap in [([[8., 10.], [10., 8.]], math.sqrt(2)), ([[9., 10.], [9., 10.]], 1.),
                      ([[9., 13.], [9., 8.]], 1.)]:
        points = origin + step * np.array(line)
        with pytest.raises(ValueError, match="wall"):
            _connected_blocks(occ, step, 1, origin, None, points, gap * step)
        result, row, col = _connected_blocks(occ, step, 1, origin, None, points, gap * step - 1e-5)
        assert result is occ and row == col == 0


def test_keep_connected_respects_sealed_and_narrow_doors(tmp_path):
    grid = np.zeros((12, 16), np.uint8)
    grid[:, 7:9] = 1
    yaml = map_file(tmp_path, resolution=".25")
    points = [(-1., 3.), (1., 3.)]
    kw = dict(backend="numpy", double_diffraction="utd", use_numba=False)
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    with pytest.raises(ValueError, match="input map"):
        Room.from_ros_map(yaml, cell=.5, keep_connected=points, **kw)
    grid[5, 7:9] = 0
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    with pytest.raises(ValueError, match="finer grid"):
        Room.from_ros_map(yaml, cell=.5, keep_connected=points, **kw)
    with pytest.raises(ValueError, match="fixed cell"):
        Room.from_ros_map(yaml, keep_connected=points, **kw)
    for invalid in ([], [points[0]], [points[0], (1., np.inf)], [points[0], (4., 3.)]):
        with pytest.raises(ValueError, match="keep_connected"):
            Room.from_ros_map(yaml, cell=.5, keep_connected=invalid, **kw)


def test_fixed_map_reports_split_even_when_region_count_is_unchanged(tmp_path):
    grid = np.ones((10, 20), np.uint8)
    grid[:8, :16] = 0
    grid[:8, 7:9] = 1
    grid[3:5, 7:9] = 0
    grid[3, 18] = 0
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    yaml = map_file(tmp_path, resolution=".25")
    with pytest.warns(UserWarning, match="split 1 floor region and removed 1 floor region"):
        Room.from_ros_map(yaml, cell=.5, backend="numpy", double_diffraction="utd", use_numba=False)


def test_fit_grid_keeps_narrow_routes_and_small_rooms():
    single = np.zeros((9, 16), np.uint8)
    single[:, 8] = 1
    single[4, 8] = 0
    separate = np.ones((9, 16), np.uint8)
    separate[1:8, 1:8] = 0
    separate[2, 12] = 0
    for grid in (single, separate):
        out, size, origin = fit_grid(grid, .1, .5, origin=(-4., 2.), allow_shrink=True)
        assert size == .1 and origin == (-4., 2.)
        np.testing.assert_array_equal(out, grid)


def test_fit_grid_keeps_pillar_separate_from_boundary():
    grid = np.zeros((12, 12), np.uint8)
    grid[1, 5] = 1
    out, size, _ = fit_grid(grid, .1, .2, allow_shrink=True)
    assert size == .1
    np.testing.assert_array_equal(out, grid)


def test_coarsen_list():
    occ, cell = coarsen([[0, 0, 1], [0, 0, 0]], 0.1, 0.2)
    assert occ.tolist() == [[0, 1]] and cell == pytest.approx(0.2)


def test_mesh_slice_preserves_opening_and_coordinates():
    walls = [(-2, -1, 2, -1, 0), (2, -1, 2, 3, 0), (2, 3, -2, 3, 0), (-2, 3, -2, -1, 0),
             (0, -1, 0, .5, 0), (0, 1.5, 0, 3, 0), (0, .5, 0, 1.5, 2)]
    vertices, faces = [], []
    for x, y, u, v, bottom in walls:
        i = len(vertices)
        vertices.extend([(x, y, bottom), (u, v, bottom), (x, y, 3), (u, v, 3)])
        faces.extend([(i, i + 1, i + 2), (i + 1, i + 3, i + 2)])
    for height, keep in [(1.5, 6), (2, 7)]:
        segments = slice_mesh(vertices, faces, z=height)
        room = Room.from_segments(segments, cell=.05, thickness=.05, height=3, backend="numpy",
                                  double_diffraction="utd")
        occ, origin = rasterize_segments([w[:4] for w in walls[:keep]], cell=.05, thickness=.05)
        np.testing.assert_array_equal(room.geometry.occ, occ)
        np.testing.assert_allclose(room.origin, origin)
        path = room.first_arrival((-1, 1, height), (1, 1, height), check_model=False)
        assert (path is None) == (height == 2)


def test_mesh_slice_at_valley():
    xz = [(0, 0), (4, 0), (4, 2), (2, 1), (0, 2)]
    vertices = [[x, y, z] for y in (0., .5) for x, z in xz]
    faces = [[0, 1, 3], [1, 2, 3], [0, 3, 4], [5, 8, 6], [6, 8, 7], [5, 9, 8]]
    for i in range(5):
        j = (i + 1) % 5
        faces.extend([[i, i + 5, j + 5], [i, j + 5, j]])
    for z, area in ((.95, 2.), (1., 2.), (1.05, 1.9)):
        section = slice_mesh(vertices, faces, z=z)
        room = Room.from_wall_outlines([section], cell=.05, margin=.1, fill_outside=False)
        assert room.geometry.occ[1:-1, 1:-1].sum() * room.cell ** 2 == pytest.approx(area)


def test_mesh_slice_winding_and_coplanar_faces():
    v = [[-1, 0, 0], [1, 0, 0], [0, 1, 2], [0, 1, 0], [1, 1, 2]]
    f = np.array([[0, 1, 2], [0, 1, 3], [2, 1, 0], [0, 2, 4]])
    np.testing.assert_array_equal(slice_mesh(v, f, z=0), [[-1, 0, 1, 0]])
    expected = [[-.5, .5, 0, .5], [-.5, .5, .5, .5]]
    for faces in (f, f[::-1, ::-1], np.roll(f, 1, axis=1)):
        np.testing.assert_array_equal(slice_mesh(v, faces, z=1), expected)
    for z in (-1, 2, 3):
        assert slice_mesh(v, f, z=z).shape == (0, 4)


@pytest.mark.parametrize("faces", [[[-1, 0, 1]], [[0, 1, 3]], [[0., 1., 2.]], [[0, 1]], [0, 1, 2]])
def test_mesh_slice_invalid_index(faces):
    with pytest.raises(ValueError, match="face"):
        slice_mesh(np.eye(3), faces, z=.5)


def test_mesh_slice_invalid_coordinates():
    for vertices in ([[0, 0]], [[0, np.inf, 0]]):
        with pytest.raises(ValueError, match="vertices"):
            slice_mesh(vertices, [[0, 0, 0]], z=0)
    for height in (np.nan, np.inf, [1], None, "high"):
        with pytest.raises(ValueError, match="height"):
            slice_mesh(np.eye(3), [[0, 1, 2]], z=height)


@pytest.mark.parametrize("angle", [0., -.42, np.deg2rad(27.)])
def test_segment_auto_yaw(angle):
    segments = np.array([[0., 0., 6., 0., .1], [6., 0., 6., 4., .1],
                         [6., 4., 0., 4., .1], [0., 4., 0., 0., .1],
                         [3., 0., 3., 1.5, .1], [1., 3., 1.3, 3.2, .2]])
    options = dict(cell=.1, backend="numpy", double_diffraction="utd", use_numba=False)
    ref = Room.from_segments(segments, **options)
    anchor = np.array([7., -3.])
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    segments[:, :4] = (segments[:, :4].reshape(-1, 2) @ rotation + anchor).reshape(-1, 4)
    segments.flags.writeable = False
    for walls in (segments, segments[::-1, [2, 3, 0, 1, 4]]):
        room = Room.from_segments(walls, yaw="auto", origin=anchor, **options)
        assert room.yaw == pytest.approx(angle, abs=1e-12)
        np.testing.assert_array_equal(room.geometry.occ, ref.geometry.occ)
        np.testing.assert_allclose(room.walls, ref.walls @ rotation + anchor, atol=1e-12)


def test_segment_yaw_matches_exhaustive_search():
    from diffractroom.maps import _wall_yaw

    def steps(v, theta):
        c, s = np.cos(theta), np.sin(theta)
        return np.min(np.abs(v @ [[c, -s], [s, c]]), axis=1).sum()

    rng = np.random.default_rng(362)
    for n in (1, 7, 83):
        for _ in range(12):
            segments = rng.normal(size=(n, 4))
            v = segments[:, 2:] - segments[:, :2]
            angles = np.arctan2(v[:, 1], v[:, 0])
            score = min(steps(v, t) for t in angles)
            assert steps(v, _wall_yaw(segments)) == pytest.approx(score, abs=1e-12)
    assert _wall_yaw(np.array([[0., 0., 1., 0.], [0., 0., 0., 0.]])) == 0.
    with pytest.raises(ValueError, match="nonzero"):
        Room.from_segments([[1., 1., 1., 1.]], yaw="auto")


def _rectangle_edges(x, y, w, h):
    corners = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    return np.column_stack((corners, np.roll(corners, -1, axis=0)))


@pytest.mark.parametrize("angle", [0., .47])
def test_wall_outlines_preserve_door_width(angle):
    walls = [_rectangle_edges(-2., -.1, 1.25, .2), _rectangle_edges(.75, -.1, 1.25, .2)]
    transform = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    anchor = np.array([7., -3.])
    moved = [(s.reshape(-1, 2) @ transform + anchor).reshape(-1, 4) for s in walls]
    r = Room.from_wall_outlines(moved, cell=.05, origin=anchor, yaw="auto", margin=1.5,
                                fill_outside=False, backend="numpy", double_diffraction="utd")
    path = np.array([[0., -.5], [0., .5]]) @ transform + anchor
    assert r.route_clearance(path)[0] == pytest.approx(.75)
    assert r.line_of_sight(*path)
    assert not r.line_of_sight(*(path + np.array([.77, 0.]) @ transform))
    assert r.geometry.occ[1:-1, 1:-1].sum() == 200


@pytest.mark.parametrize("conservative", [False, True])
def test_wall_outlines_holes_and_overlaps(conservative):
    shell = np.vstack((_rectangle_edges(0., 0., 4., 4.), _rectangle_edges(.25, .25, 3.5, 3.5)))
    partition = _rectangle_edges(.1, 1., 2.15, .25)
    r = Room.from_wall_outlines([shell[::-1], partition[:, [2, 3, 0, 1]]], cell=.25,
                                conservative=conservative, backend="numpy", double_diffraction="utd")
    assert r.floor_area == pytest.approx(3.5**2 - 2. * .25)
    assert not r.is_free((.125, 1.125))
    assert r.is_free((.375, 1.375))
    assert not r.is_free((.375, 1.125))


def test_wall_outlines_thin_partition_blocks_sound():
    shell = np.vstack((_rectangle_edges(-3.1, -2.1, 6.2, 4.2), _rectangle_edges(-2.9, -1.9, 5.8, 3.8)))
    # A 4 cm panel joins the thick ends of the partition between two columns of cell centres.
    xy = np.array([[-.1, -2.1], [.1, -2.1], [.1, -.45], [.02, -.45], [.02, .45], [.1, .45],
                   [.1, 2.1], [-.1, 2.1], [-.1, .45], [-.02, .45], [-.02, -.45], [-.1, -.45]])
    walls = [shell, np.column_stack((xy, np.roll(xy, -1, axis=0)))]
    options = dict(cell=.05, backend="numpy", double_diffraction="utd", use_numba=False)
    centre = Room.from_wall_outlines(walls, **options)
    covered = Room.from_wall_outlines(walls, conservative=True, **options)
    src, mic = (-1, 0, 1.4), (1, 0, 1.4)
    assert centre.route_clearance([src, mic])[0] == pytest.approx(.45)
    assert centre.first_arrival(src, mic, check_model=False)["length"] == pytest.approx(2.)
    assert covered.route_clearance([src, mic])[0] == 0.
    assert covered.first_arrival(src, mic) is None
    np.testing.assert_array_equal(covered.transfer(src, [mic], [500., 1000.], lmax=2.01), [[0., 0.]])


@pytest.mark.parametrize("half_width, clearance", [(.45, .45), (.425, .4), (.04, 0.)])
def test_conservative_outlines_doorway(half_width, clearance):
    walls = [_rectangle_edges(-2., -.1, 2. - half_width, .2),
             _rectangle_edges(half_width, -.1, 2. - half_width, .2)]
    angle = .47
    transform = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    anchor = np.array([500000., 9000000.])
    moved = [(s.reshape(-1, 2) @ transform + anchor).reshape(-1, 4) for s in walls]
    room = Room.from_wall_outlines(moved, cell=.05, origin=anchor, yaw="auto", margin=1.5, conservative=True,
                                   fill_outside=False, backend="numpy", double_diffraction="utd")
    path = np.array([[0., -.5], [0., .5]]) @ transform + anchor
    assert room.route_clearance(path)[0] == pytest.approx(clearance)
    assert room.line_of_sight(*path) == (clearance > 0)


@pytest.mark.parametrize("width, cells", [(0., 64), (.04, 68), (1e-7, 68)])
def test_conservative_outlines_auto_yaw_at_distant_door(width, cells):
    walls = [_rectangle_edges(x, y - .2, 1.6, .4) for x in (-2., .4) for y in (0., 50.)]
    if width:
        walls.append(_rectangle_edges(-width / 2, 49.8, width, .4))
    angle = -.332
    anchor = np.array([500000., 9000000.])
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    moved = [(w.reshape(-1, 2) @ rotation + anchor).reshape(-1, 4) for w in walls]
    path = np.array([[0., 49.5], [0., 50.5]]) @ rotation + anchor
    for yaw in (angle, "auto"):
        room = Room.from_wall_outlines(moved, cell=.2, margin=1., fill_outside=False, origin=anchor, yaw=yaw,
                                       conservative=True, backend="numpy", double_diffraction="utd")
        assert room.geometry.occ[1:-1, 1:-1].sum() == cells
        assert room.route_clearance(path)[0] == pytest.approx(0. if width else .4)


@pytest.mark.parametrize("half_width, cells, clearance", [(.4, 64, .4), (.39999, 72, .2)])
def test_conservative_auto_yaw_with_subdivided_walls(half_width, cells, clearance):
    angle = .47
    anchor = np.array([500000., 9000000.])
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    walls = []
    for y in (0., 100.):
        for left, right in ((-2., -half_width), (half_width, 2.)):
            x = np.linspace(left, right, 33)
            xy = np.array([(u, y - .2) for u in x] + [(u, y + .2) for u in x[::-1]]) @ rotation + anchor
            edges = np.column_stack((xy, np.roll(xy, -1, axis=0)))
            edges[::2] = edges[::2, [2, 3, 0, 1]]
            walls.append(np.vstack((edges[1::2], edges[::2])))
    path = np.array([[0., 99.5], [0., 100.5]]) @ rotation + anchor
    for yaw in (angle, "auto"):
        room = Room.from_wall_outlines(walls, cell=.2, margin=1., fill_outside=False, origin=anchor, yaw=yaw,
                                       conservative=True, backend="numpy", double_diffraction="utd")
        assert room.geometry.occ[1:-1, 1:-1].sum() == cells
        assert room.route_clearance(path)[0] == pytest.approx(clearance)


def test_conservative_outlines_exclude_edge_and_vertex_contact():
    xy = np.array([[0., 0.], [.6, .6], [0., .6]])
    triangle = np.column_stack((xy, np.roll(xy, -1, axis=0)))
    opts = dict(cell=.1, margin=.2, fill_outside=False, backend="numpy", double_diffraction="utd")
    room = Room.from_wall_outlines([triangle], conservative=True, **opts)
    expected = np.zeros((10, 10), np.uint8)
    expected[2:8, 2:8] = np.tri(6)
    np.testing.assert_array_equal(room.geometry.occ[1:-1, 1:-1], expected)
    thin = _rectangle_edges(.01, .02, .01, .01)
    room = Room.from_wall_outlines([thin], conservative=True, **opts)
    assert room.geometry.occ[1:-1, 1:-1].sum() == 1
    with pytest.raises(ValueError, match="conservative"):
        Room.from_wall_outlines([triangle], conservative="False", **opts)


def test_conservative_doorway_with_rounded_wall_heights():
    left = np.array([[.17, .23], [.47, .23], [.47, .63], [.17, .63]])
    right = np.array([[1.25, .23], [1.63, .23], [1.63, .63], [1.25, .63]])

    def doorway():
        edges = [np.column_stack((p, np.roll(p, -1, axis=0))) for p in (left, right)]
        return Room.from_wall_outlines([np.vstack(edges)], cell=.1, margin=.2, fill_outside=False,
                                       conservative=True, backend="numpy", double_diffraction="utd")

    original = doorway()
    right[1, 1] += np.spacing(1.)
    rounded = doorway()
    np.testing.assert_array_equal(rounded.geometry.occ, original.geometry.occ)
    assert rounded.line_of_sight([.8, .1], [.8, .7])
    assert not rounded.line_of_sight([.3, .1], [.3, .7])


def test_conservative_outlines_crossing_loops():
    xy = np.array([[0., 0.], [.4, 0.], [1.4, 1.], [1., 1.]])
    up = np.column_stack((xy, np.roll(xy, -1, axis=0)))
    down = up.copy()
    down[:, [1, 3]] = 1. - down[:, [1, 3]]
    opts = dict(cell=.1, fill_outside=False, conservative=True, backend="numpy", double_diffraction="utd")
    single = Room.from_wall_outlines([np.vstack((up, down))], **opts)
    separate = Room.from_wall_outlines([up, down], **opts)
    for room in (single, separate):
        assert room.is_free((.65, .05))
        assert not room.is_free((.05, .05))
    assert single.is_free((.65, .45))
    assert not separate.is_free((.65, .45))


def test_conservative_outlines_coincident_edges_with_different_endpoints():
    def edges(p):
        return np.column_stack((p, np.roll(p, -1, axis=0)))

    opts = dict(cell=1., margin=1., fill_outside=False, conservative=True, backend="numpy", double_diffraction="utd")
    a = edges([(0, 0), (2, 6), (2, 0)])
    b = edges([(0, 0), (1, 3), (2, 6), (2, 0)])
    c = _rectangle_edges(-1., -1., 1., 1.)
    room = Room.from_wall_outlines([np.vstack((a, b, c))], **opts)
    assert room.geometry.occ[1:-1, 1:-1].sum() == 1
    assert not room.is_free((-.5, -.5))

    a = edges([(0, 0), (3, 9), (3, 0)])
    b = edges([(1, 3), (3, 9), (3, 3)])
    room = Room.from_wall_outlines([np.vstack((a, b))], **opts)
    expected = np.zeros((11, 5), np.uint8)
    expected[1:4, 1:4] = 1
    np.testing.assert_array_equal(room.geometry.occ[1:-1, 1:-1], expected)


@pytest.mark.parametrize("shift, first", [(0., 5), (1e-9, 4), (-1e-9, 5)])
def test_conservative_outlines_shallow_edge_at_vertex(shift, first):
    xy = np.array([[0., .99895 + shift], [10., 1.00105 + shift], [10., 0.], [0., 0.]])
    outline = np.column_stack((xy, np.roll(xy, -1, axis=0)))
    room = Room.from_wall_outlines([outline], cell=1., margin=1., fill_outside=False, conservative=True,
                                   backend="numpy", double_diffraction="utd")
    expected = np.zeros((4, 12), np.uint8)
    expected[1, 1:11] = 1
    expected[2, first + 1:11] = 1
    np.testing.assert_array_equal(room.geometry.occ[1:-1, 1:-1], expected)


def test_wall_outlines_oblique():
    xy = np.array([[.2, .3], [3., 1.], [1., 2.]])
    edges = np.column_stack((xy, np.roll(xy, -1, axis=0)))
    r = Room.from_wall_outlines([edges], cell=.025, fill_outside=False, backend="numpy",
                                double_diffraction="utd")
    rows, cols = np.indices(r.geometry.occ.shape)
    x, y = r.to_world(np.stack([cols + .5, rows + .5], axis=-1) * r.cell).transpose(2, 0, 1)
    side = np.stack([(b - a) * (y - c) - (d - c) * (x - a) for a, c, b, d in edges])
    compare = np.min(np.abs(side), axis=0) > 1e-9
    compare[[0, -1], :] = False
    compare[:, [0, -1]] = False
    np.testing.assert_array_equal(r.geometry.occ[compare], np.all(side > 0, axis=0)[compare])


def test_wall_outlines_require_closed_solids():
    edges = _rectangle_edges(0., 0., 3., .03)
    for bad in ([], [edges[:0]], [edges[:, :3]], [edges * np.nan], [edges[:-1]]):
        with pytest.raises(ValueError, match="outline"):
            Room.from_wall_outlines(bad)
    with pytest.raises(ValueError, match="smaller cell"):
        Room.from_wall_outlines([edges], cell=.2, fill_outside=False)


def test_segments_rectangle():
    segs = [(0, 0, 4, 0), (4, 0, 4, 3), (4, 3, 0, 3), (0, 3, 0, 0)]
    occ, origin = rasterize_segments(segs, cell=0.2, thickness=0.2)
    free = occ == 0
    assert free.sum() == 266                   # 19 by 14 free cells
    for order in ([s[2:] + s[:2] for s in segs], segs[::-1]):
        occ2, origin2 = rasterize_segments(order, cell=0.2, thickness=0.2)
        assert np.array_equal(occ2, occ) and origin2 == origin
    room = Room.from_segments(segs, preset="fast", double_diffraction="utd")
    assert room.is_free((2.0, 1.5, 1.0)) and not room.is_free((2.0, 3.1, 1.0)) and not room.is_free((5.0, 1.5, 1.0))
    assert len(room.corners) == 0


def test_segments_thickness_and_open_plan():
    occ, _ = rasterize_segments([(0, 0, 4, 0, 0.4)], cell=0.2, fill_outside=False)
    assert occ.sum(axis=0).max() == 2          # 0.4 m wall -> two rows of cells
    with pytest.raises(ValueError):
        rasterize_segments([(0, 0, 4, 0)], cell=0.2)


def test_segment_endpoint_order():
    up = [0.2, 0.2, 0.2 - 1e-12, 1.2]                       # Endpoint offset of 1e-12 m
    a = rasterize_segments([up], cell=0.2, thickness=0.2, fill_outside=False)
    b = rasterize_segments([up[2:] + up[:2]], cell=0.2, thickness=0.2, fill_outside=False)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def map_file(tmp_path, image="m.pgm", resolution="0.1", extra=""):
    path = tmp_path / "map.yaml"
    path.write_text(f"image: {image}\nresolution: {resolution}\norigin: [-2, 1.5, 0]\n{extra}\n")
    return path


def test_one_metre_door_in_world_coordinates(tmp_path):
    # A 4 m square between wall centres, with a partial vertical wall at x = 0.125 m.
    grid = np.zeros((17, 17), np.uint8)
    grid[[0, -1], :] = grid[:, [0, -1]] = 1
    grid[:7, 8] = grid[11:, 8] = 1
    segments = [(-1.875, 1.625, 2.125, 1.625), (2.125, 1.625, 2.125, 5.625),
                (2.125, 5.625, -1.875, 5.625), (-1.875, 5.625, -1.875, 1.625),
                (.125, 1.625, .125, 3.125), (.125, 4.375, .125, 5.625)]
    write_pgm(tmp_path / "m.pgm", 255 * (1 - grid[::-1]))
    options = dict(backend="numpy", double_diffraction="utd", use_numba=False)
    rooms = [Room(grid, cell=.25, origin=(-2., 1.5), **options),
             Room.from_image(tmp_path / "m.pgm", cell=.25, origin=(-2., 1.5), **options),
             Room.from_ros_map(map_file(tmp_path, resolution=".25"), **options),
             Room.from_segments(segments, cell=.25, thickness=.25, margin=0., **options)]
    for room in rooms:
        np.testing.assert_array_equal(room.geometry.occ, grid)
        np.testing.assert_array_equal(room.origin, [-2., 1.5])
        assert room.line_of_sight((-.875, 3.5), (1.125, 3.5))
        src, mic = (-.875, 2.375, 1.4), (1.125, 2.375, 1.4)
        assert not room.line_of_sight(src, mic)
        first = room.first_arrival(src, mic, check_model=False)
        assert first["kind"] == "d2"
        assert first["length"] == pytest.approx(2 * math.hypot(.875, .875) + .25)


@pytest.mark.parametrize("quote", ["'", '"'])
def test_flow_map_yaml(tmp_path, quote):
    write_pgm(tmp_path / "room, [a] # 1.pgm", np.array([[255, 0], [0, 255]]))
    path = tmp_path / "map.yaml"
    path.write_text(
        "---\n{image: " + quote + "room, [a] # 1.pgm" + quote + ", resolution: 0.05, origin: [\n"
        "  -25.0, -25.0, 0.0], # map origin\n"
        "  metadata: {image: ignored, nested: [3, 4]}, occupied_thresh: 0.65, free_thresh: 0.196, negate: 0}\n"
        "...\n")
    occ, cell, origin = load_ros_map(path)
    assert cell == .05 and origin == (-25., -25.)
    np.testing.assert_array_equal(occ, [[1, 0], [0, 1]])


def test_multiline_map_origin(tmp_path):
    write_pgm(tmp_path / "m.pgm", ros_image())
    assert load_ros_map_origin(tmp_path, "[\n  -1, # west\n  2, 0\n]")[2] == (-1., 2.)


@pytest.mark.parametrize("end", ["[0, 0]", "[0, 0}", "[0, 0}}"])
def test_invalid_flow_map_yaml(tmp_path, end):
    path = tmp_path / "map.yaml"
    path.write_text("{image: m.pgm, resolution: 0.05, origin: " + end)
    with pytest.raises(ValueError, match="map metadata"):
        load_ros_map(path)


@pytest.mark.parametrize("quote", ["'", '"'])
def test_quoted_image_and_ascii_comments(tmp_path, quote):
    (tmp_path / "room # 1.pgm").write_bytes(b"P2\n# map\n3 2\n15\n15 15 0 # high y\n0 15 15\n")
    path = map_file(tmp_path, f"{quote}room # 1.pgm{quote} # map")
    occ, cell, origin = load_ros_map(path)
    assert cell == 0.1 and origin == (-2., 1.5)
    np.testing.assert_array_equal(occ, [[1, 0, 0], [0, 0, 1]])


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("first", [10, 32, 35, 255])
def test_binary_pixel_boundary(tmp_path, newline, first):
    header = newline.join([b"P5", b"2 1", b"255", b""])
    (tmp_path / "m.pgm").write_bytes(header + bytes([first, 255]))
    occ, _, _ = load_ros_map(map_file(tmp_path))
    np.testing.assert_array_equal(occ, [[first != 255, 0]])


@pytest.mark.parametrize("extension", ["pgm", "png"])
def test_sixteen_bit_map(tmp_path, extension):
    pixels = np.array([[0, 4096, 32768, 65535]], dtype=np.uint16)
    name = "m." + extension
    if extension == "pgm":
        (tmp_path / name).write_bytes(b"P5\n4 1\n65535\n" + pixels.astype(">u2").tobytes())
    else:
        image = pytest.importorskip("PIL.Image")
        image.fromarray(pixels).save(tmp_path / name)
    path = map_file(tmp_path, name)
    np.testing.assert_array_equal(load_floorplan_image(tmp_path / name), [[1, 1, 0, 0]])
    np.testing.assert_array_equal(load_floorplan_image(tmp_path / name, invert=True), [[0, 0, 1, 1]])
    np.testing.assert_array_equal(load_floorplan_image(tmp_path / name, threshold=4096 / 65535), [[1, 0, 0, 0]])
    np.testing.assert_array_equal(load_ros_map(path)[0], [[1, 1, 1, 0]])
    np.testing.assert_array_equal(load_ros_map(path, unknown="free")[0], [[1, 1, 0, 0]])


@pytest.mark.parametrize("data", [
    b"", b"P5\n# truncated", b"P5 1 1 255", b"P5 2 1 255\n\x00", b"P5 0 1 255\n", b"P5 1 1 0\n\x00",
    b"P5 1 1 65536\n\x00\x00", b"P5 1 1 16\n\x11", b"P2 1 1 255\n-1", b"P2 1 1 255\n256",
    b"P2 1 1 255\nnan", b"P2 2 1 255\n1",
])
def test_invalid_pgm(tmp_path, data):
    (tmp_path / "m.pgm").write_bytes(data)
    with pytest.raises(ValueError, match="PGM"):
        load_ros_map(map_file(tmp_path))


@pytest.mark.parametrize("resolution", ["0", "-1", "inf", "nan"])
def test_invalid_resolution(tmp_path, resolution):
    with pytest.raises(ValueError, match="resolution"):
        load_ros_map(map_file(tmp_path, resolution=resolution))


@pytest.mark.parametrize("extra", [
    "free_thresh: -1", "occupied_thresh: 1.1", "occupied_thresh: nan", "free_thresh: 0.8", "negate: 0.9"
])
def test_invalid_occupancy_options(tmp_path, extra):
    write_pgm(tmp_path / "m.pgm", ros_image())
    with pytest.raises(ValueError):
        load_ros_map(map_file(tmp_path, extra=extra))


def test_raw_and_negated_maps(tmp_path):
    write_pgm(tmp_path / "m.pgm", np.array([[0, 100, 101, 255]]))
    path = map_file(tmp_path, extra="mode: raw")
    np.testing.assert_array_equal(load_ros_map(path)[0], [[0, 1, 1, 1]])
    np.testing.assert_array_equal(load_ros_map(path, unknown="free")[0], [[0, 1, 0, 0]])
    path = map_file(tmp_path, extra="negate: true")
    np.testing.assert_array_equal(load_ros_map(path, unknown="free")[0], [[0, 0, 0, 1]])


def test_coarsen_nonzero_and_padding():
    grid = np.zeros((5, 5))
    grid[0, 0], grid[2, 3] = 256, .5
    np.testing.assert_array_equal(coarsen(grid, .1, .1)[0], grid != 0)
    np.testing.assert_array_equal(coarsen(grid, .1, .2)[0], [[1, 0, 1], [0, 1, 1], [1, 1, 1]])
    np.testing.assert_array_equal(coarsen([[0]], .1, 10.)[0], [[1]])


@pytest.mark.parametrize("grid", [[], [0, 1], [[]], [[np.nan]], [[np.inf]], [[["x"]]]])
def test_invalid_grid(grid):
    with pytest.raises(ValueError):
        coarsen(grid, .1, .1)


@pytest.mark.parametrize("cell, new", [(0, .1), (-1, -2), (.1, 0), (.1, .15), (np.inf, 1), (1, np.nan)])
def test_invalid_cell_sizes(cell, new):
    with pytest.raises(ValueError):
        coarsen([[0]], cell, new)


@pytest.mark.parametrize("segments", [np.empty((0, 4)), np.zeros((2, 4, 1)), [0, np.nan, 1, 2],
                                      [0, 0, 1, 2, -1], [0, 0, 1, 2, np.inf]])
def test_invalid_segments(segments):
    with pytest.raises(ValueError):
        rasterize_segments(segments, fill_outside=False)


@pytest.mark.parametrize("options", [dict(cell=0), dict(cell=np.nan), dict(margin=-.1), dict(margin=np.inf),
                                     dict(thickness=-.1), dict(thickness=np.nan)])
def test_invalid_raster_sizes(options):
    with pytest.raises(ValueError):
        rasterize_segments([0, 0, 1, 2], fill_outside=False, **options)
