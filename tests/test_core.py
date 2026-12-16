import copy
import math
import pickle
import warnings

import numpy as np
import pytest

import diffractroom
from diffractroom import C_SOUND, Geometry, MicArray, Room, load_ros_map, rasterize_segments
from diffractroom import diffraction, impedance, model, presets, tail
from diffractroom.maps import coarsen
from diffractroom.paths import PathFinder, numba_available
from diffractroom.tail import schroeder_t20


def box(nx, ny):
    occ = np.ones((ny + 2, nx + 2), np.uint8)
    occ[1:-1, 1:-1] = 0
    return occ


def l_room():
    occ = box(20, 20)
    occ[11:21, 11:21] = 1                     # Convex corner at (2.2, 2.2) m
    return occ


def test_box_has_four_walls_and_no_corner():
    g = Geometry(box(10, 8))
    assert len(g.walls) == 4
    assert len(g.corners) == 0
    for w in g.walls:                         # normals point into the free space
        mid = 0.5 * (w.p0 + w.p1) + 0.05 * w.n
        assert g.free(mid[0], mid[1])


def test_l_room_corner():
    g = Geometry(l_room())
    assert len(g.corners) == 1
    cn = g.corners[0]
    assert np.allclose(cn.pos, (2.2, 2.2))
    assert len(cn.faces) == 2
    assert np.allclose(g.face_len[0], [2.0, 2.0])
    assert cn.a == 0.0                                               # solid quadrant towards +x, +y
    assert math.isclose(cn.phi(2.2, 3.0), 0.0, abs_tol=1e-12)        # along face 0 (towards +y)
    assert math.isclose(cn.phi(3.0, 2.2), 1.5 * math.pi, abs_tol=1e-12)
    assert not g.clear(np.array([3.0, 1.5]), np.array([1.5, 3.0]))


def test_door_corners():
    occ = box(30, 30)
    occ[15, 1:13] = 1
    occ[15, 18:31] = 1
    g = Geometry(occ)
    pos = sorted(tuple(np.round(c.pos, 6)) for c in g.corners)
    assert pos == [(2.6, 3.0), (2.6, 3.2), (3.6, 3.0), (3.6, 3.2)]


def test_line_of_sight():
    g = Geometry(l_room())
    assert g.clear(np.array([0.5, 0.5]), np.array([3.5, 0.5]))
    assert not g.clear(np.array([3.0, 1.0]), np.array([3.0, 3.0]))
    h = 1e-4
    for d, free in ((-1e-6, True), (0.0, True), (1e-7, True), (2e-7, False), (1e-6, False), (5e-4, False)):
        e = h + d * math.sqrt(2)                             # Penetration depth d (m)
        for clear in (g.clear, g._clear_fn()):
            assert clear(np.array([2.2 - h, 2.2 + e]), np.array([2.2 + e, 2.2 - h])) is free
            assert clear(np.array([2.2 + e, 2.2 - h]), np.array([2.2 - h, 2.2 + e])) is free


@pytest.mark.parametrize("use_numba", [False, True])
@pytest.mark.parametrize("a, b", [((1.5, 1.5), (3.5, 3.5)), ((2.2, 1.2), (4.2, 2.2)), ((4.2, 2.2), (2.2, 1.2))])
def test_reflections_through_a_concave_corner(a, b, use_numba):
    """The legs of a line exactly through concave corners are those of a line just beside them."""
    if use_numba and not numba_available():
        pytest.skip("numba is not installed")
    pf = PathFinder(Geometry(box(40, 40)), 4, 30.0, use_numba=use_numba)

    def sums(d):
        out = {}
        for lg in pf.legs(np.array(a), np.array(b) + [d, 0.0]):
            s = out.setdefault((len(lg.walls), round(lg.length, 2)), np.zeros(2))
            s += lg.weight, lg.weight * sum(lg.cos_in)
        return out

    beside = sums(1e-5)
    for d in (0.0, 1e-8, -1e-7, 3e-7, -1e-5):
        got = sums(d)
        assert got.keys() == beside.keys()
        assert all(np.allclose(got[k], beside[k], atol=1e-4) for k in beside)


@pytest.mark.parametrize("use_numba", [False, True])
def test_legs_from_a_corner_back_to_it(use_numba):
    """Check return paths through concave corners and half weights at wall ends."""
    if use_numba and not numba_available():
        pytest.skip("numba is not installed")
    g = Geometry(l_room())
    c = g.corners[0].pos
    legs = PathFinder(g, 2, 10.0, use_numba=use_numba).legs(c, c)
    got = [(len(lg.walls), lg.weight, round(lg.length, 6)) for lg in legs]
    assert got.count((2, 1.0, round(4 * math.sqrt(2), 6))) == 3
    assert got.count((1, 0.5, 4.0)) == 2
    assert {k[1] for k in got if k[0] == 2 and k[2] < 5.7} == {1.0}


@pytest.mark.parametrize("use_numba", [False, True])
def test_cells_touching_at_a_vertex_close_the_free_space(use_numba):
    if use_numba and not numba_available():
        pytest.skip("numba not installed")
    occ = box(20, 20)
    for i in range(1, 21):
        occ[i, i] = 1                          # One-cell diagonal wall
    room = Room(occ, preset="fast", double_diffraction="utd", backend="numpy", use_numba=use_numba)
    g = room.geometry
    assert g.pinch.sum() == 19
    clear = g._clear_fn() if use_numba else g.clear
    assert not clear(np.array([3.1, 0.9]), np.array([0.9, 3.1]))        # through the pinch vertex (2.0, 2.0)
    assert not clear(np.array([0.5, 2.0]), np.array([3.5, 2.0]))        # along a grid line through (2.0, 2.0)
    assert not clear(np.array([2.0002, 1.9998]), np.array([1.9998, 2.0002]))     # 0.6 mm segment through the vertex
    assert not clear(np.array([2.0005, 1.9995]), np.array([0.9, 3.1]))
    assert clear(np.array([3.1, 0.9]), np.array([3.9, 2.9]))
    src, mic = (3.1, 0.9, 1.4), (0.9, 3.1, 1.0)
    assert not room.line_of_sight(src, mic)
    assert room.first_arrival(src, mic) is None
    assert np.all(room.transfer(src, MicArray([mic]), [250.0, 500.0]) == 0)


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


def test_coarsen_list():
    occ, cell = coarsen([[0, 0, 1], [0, 0, 0]], 0.1, 0.2)
    assert occ.tolist() == [[0, 1]] and cell == pytest.approx(0.2)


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


def test_random_floorplan_shape():
    occ = diffractroom.random_floorplan(1)
    assert occ.shape == (62, 62)
    assert occ[0].all() and occ[:, -1].all()


@pytest.mark.skipif(not numba_available(), reason="numba not installed")
def test_numba_and_python_search_identical():
    g = Geometry(diffractroom.random_floorplan(202))
    free = np.argwhere(g.occ == 0)
    rng = np.random.default_rng(0)
    pts = [((free[i, 1] + 0.5) * 0.2, (free[i, 0] + 0.5) * 0.2) for i in rng.choice(len(free), 6, replace=False)]
    for a, b in zip(pts[::2], pts[1::2]):
        a, b = np.array(a), np.array(b)
        for kw in (dict(), dict(near=b + 0.03, slack=0.1)):
            lp = PathFinder(g, 4, 14.0, use_numba=False).legs(a, b, **kw)
            ln = PathFinder(g, 4, 14.0, use_numba=True).legs(a, b, **kw)
            assert len(lp) == len(ln)
            for x, y in zip(lp, ln):
                assert x.walls == y.walls and x.weight == y.weight
                assert math.isclose(x.length, y.length, rel_tol=0, abs_tol=1e-12)
                assert np.allclose(x.cos_in, y.cos_in, atol=1e-12, rtol=0)


def test_reflection_count():
    g = Geometry(box(10, 10))
    legs = PathFinder(g, 1, 30.0, use_numba=False).legs(np.array([0.7, 1.1]), np.array([1.5, 1.3]))
    assert sorted(len(lg.walls) for lg in legs) == [0, 1, 1, 1, 1]


def test_direct_floor_and_ceiling_images():
    room = Room(box(100, 100), height=3.0, preset="fast", max_reflections=0, floor_ceiling_order=0,
                double_diffraction="utd", backend="numpy")
    s, m = np.array([9.0, 10.0, 1.2]), np.array([12.0, 11.0, 0.8])
    f = np.array([100.0, 500.0, 1000.0])
    G = room.transfer(s, MicArray([m]), f)
    k = 2 * np.pi * f / C_SOUND
    L1 = np.linalg.norm(s - m)
    L2 = np.linalg.norm(s * [1, 1, -1] - m)
    L3 = np.linalg.norm(s * [1, 1, -1] + [0, 0, 6.0] - m)
    assert np.allclose(G[0], sum(np.exp(-1j * k * L) / L for L in (L1, L2, L3)), rtol=1e-12, atol=0)


def test_rir_direct_pulse():
    room = Room(box(100, 100), height=20.0, preset="fast", max_reflections=0, floor_ceiling_order=0,
                double_diffraction="utd", backend="numpy")
    s, m = np.array([9.0, 10.0, 10.0]), np.array([12.0, 11.0, 10.0])
    fs = 16000
    h = room.rir(s, MicArray([m]), fs=fs, duration=0.03)
    L = np.linalg.norm(s - m)
    i = int(np.argmax(np.abs(h[0])))
    assert abs(i - L / C_SOUND * fs) <= 1
    # A unit pulse has energy 1 / L^2 before the roll-off above 0.9 times Nyquist.
    assert np.sum(h[0] ** 2) * L ** 2 == pytest.approx(0.95, abs=0.03)


def test_rir_full_band_warning():
    pytest.importorskip("torch")
    room = Room(box(10, 10), preset="fast", device="cpu", max_length=4.0)
    src, mic = (0.5, 0.5, 1.2), MicArray([(1.5, 1.2, 1.0)])
    with pytest.warns(UserWarning, match="fmax"):
        room.rir(src, mic, fs=16000, duration=0.01)
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        room.rir(src, mic, fs=16000, duration=0.01, fmax=4000)
    assert not any("fmax" in str(w.message) for w in got)


def test_shapes_and_batches():
    room = Room(l_room(), preset="fast", double_diffraction="utd", backend="numpy", max_length=8.0)
    src = (3.0, 1.0, 1.2)
    a1 = MicArray.square((1.0, 3.0), side=0.05, height=0.5)
    a2 = MicArray.circle((1.0, 1.0, 0.5), radius=0.05, n=6)
    f = np.linspace(100, 1000, 7)
    G = room.transfer(src, a1, f)
    assert G.shape == (4, 7) and np.iscomplexobj(G)
    Gs = room.transfer(src, [a1, a2], f)
    assert [g.shape for g in Gs] == [(4, 7), (6, 7)]
    assert np.allclose(Gs[0], G)
    parts = room.transfer(src, a1, f, components=True)
    assert set(parts) == {"spec", "d1", "d2", "d3", "d4"}
    assert np.abs(parts["d1"]).max() > 0
    assert not np.any(parts["d4"])
    h = room.rir(src, [a1, a2], fs=8000, duration=0.05)
    assert [x.shape for x in h] == [(4, 400), (6, 400)]
    with pytest.raises(ValueError):
        room.transfer((3.0, 3.0, 1.0), a1, f)
    with pytest.raises(ValueError):
        room.transfer((3.0, 1.0, 3.0), a1, f)


def test_shadow_needs_diffraction():
    room = Room(l_room(), preset="fast", double_diffraction="utd", backend="numpy", max_length=8.0)
    src, mic = (3.5, 1.0, 1.2), MicArray([(1.0, 3.5, 1.2)])
    assert not room.line_of_sight(src, mic.positions[0])
    parts = room.transfer(src, mic, [500.0], components=True)
    assert np.abs(parts["d1"][0, 0]) > 0


def test_first_arrival():
    occ = l_room()[1:-1, 1:-1].copy()          # Padding shifts the grid origin
    room = Room(occ, origin=(5.0, -2.0), preset="fast", double_diffraction="utd", backend="numpy", max_length=8.0)
    corner = room.corners[0]
    src = np.array([corner[0] + 1.3, corner[1] - 1.2, 1.2])
    mic = np.array([corner[0] - 1.2, corner[1] + 1.3, 0.4])
    fa = room.first_arrival(src, mic)
    L = np.linalg.norm(src[:2] - corner) + np.linalg.norm(corner - mic[:2])
    assert fa["kind"] == "d1"
    assert fa["length"] == pytest.approx(math.hypot(L, 0.8), abs=1e-9)
    assert fa["delay"] == pytest.approx(fa["length"] / C_SOUND)
    d = corner - mic[:2]
    assert fa["azimuth"] == pytest.approx(math.degrees(math.atan2(d[1], d[0])), abs=1e-9)
    near = np.array([corner[0] + 0.5, corner[1] - 0.6, 1.2])
    fa = room.first_arrival(src, near)
    d = src[:2] - near[:2]
    assert fa["kind"] == "spec"
    assert fa["length"] == pytest.approx(np.linalg.norm(d), abs=1e-9)
    assert fa["azimuth"] == pytest.approx(math.degrees(math.atan2(d[1], d[0])), abs=1e-9)


def test_shortest_path_around_wall_end():
    occ = np.zeros((20, 20), np.uint8)
    occ[0], occ[-1], occ[:, 0], occ[:, -1] = 1, 1, 1, 1
    occ[1:15, 10] = 1                             # Wall ends at y = 3.0 m
    room = Room(occ, preset="fast", double_diffraction="utd", backend="numpy", max_length=10.0)
    a, b = np.array([1.0, 1.0]), np.array([3.2, 1.0])
    L, chain = room.geometry.shortest_path(a, b)
    c1, c2 = np.array([2.0, 3.0]), np.array([2.2, 3.0])
    assert [tuple(room.geometry.corners[i].pos) for i in chain] == [tuple(c1), tuple(c2)]
    assert L == pytest.approx(np.linalg.norm(c1 - a) + 0.2 + np.linalg.norm(b - c2), abs=1e-12)
    fa = room.first_arrival((*a, 1.4), (*b, 0.2))
    assert fa["corners"] == 2 and fa["kind"] == "d2" and fa["modelled"]
    assert fa["length"] == pytest.approx(math.hypot(L, 1.2), abs=1e-12)
    assert fa["azimuth"] == pytest.approx(math.degrees(math.atan2(c2[1] - b[1], c2[0] - b[0])), abs=1e-9)
    assert room.geometry.shortest_path(a, (1.0, 2.0)) == (1.0, [])


def test_third_order_chain_once():
    pytest.importorskip("torch")
    occ = np.zeros((62, 62), np.uint8)
    occ[0], occ[-1], occ[:, 0], occ[:, -1] = 1, 1, 1, 1
    occ[20:40, 20:40] = 1                         # 4 m square with two shared faces
    room = Room(occ, preset="fast", device="cpu")
    d3 = room.paths((3.0, 6.0, 1.4), (8.5, 3.5, 0.2))["d3"]
    keys = [(cs, tuple(map(id, legs))) for _, cs, legs in d3]
    assert len(set(keys)) == len(keys)
    pos = lambda c: tuple(np.round(room.geometry.corners[c].pos, 6))
    wrap = [cs for _, cs, legs in d3 if [pos(c) for c in cs] == [(4.0, 8.0), (8.0, 8.0), (8.0, 4.0)]
            and not any(lg.walls for lg in legs)]
    assert len(wrap) == 1


def two_doors():
    """Two offset doors force the shortest path around four corners."""
    occ = np.ones((31, 50), np.uint8)
    occ[1:30, 1:20] = 0
    occ[1:30, 21:29] = 0
    occ[1:30, 30:49] = 0
    occ[5:10, 20] = 0
    occ[20:25, 29] = 0
    return occ


def test_path_geometry_world_frame():
    room = Room(np.zeros((10, 10)), cell=1., origin=(-5., 7.), use_numba=False)
    src, mic = (-4., 9., 1.5), (-2., 9., .5)
    paths = room.path_geometry(src, mic, lmax=4.2)
    direct, reflected = paths
    assert direct["events"] == () and direct["kind"] == "spec"
    np.testing.assert_allclose(direct["points"], [src, mic])
    assert reflected["kind"] == "spec"
    (event, index), = reflected["events"]
    assert event == "wall"
    np.testing.assert_allclose(room.walls[index, :, 0], -5.)
    np.testing.assert_allclose(reflected["points"], [src, (-5., 9., 1.25), mic])
    assert reflected["length"] == pytest.approx(math.sqrt(17))
    assert reflected["delay"] == pytest.approx(math.sqrt(17) / C_SOUND)
    assert len(room.path_geometry(src, mic, lmax=4.)) == 1
    assert room.path_geometry(src, mic, lmax=2.) == []
    direct["points"][:] = 0
    first, = room.path_geometry(src, mic, limit=1)
    np.testing.assert_allclose(first["points"], [src, mic])


def test_path_geometry_vertical_and_invalid():
    room = Room(box(10, 10), use_numba=False)
    a, b = (1., 1., 1.5), (1., 1., .5)
    vertical, = room.path_geometry(a, b, lmax=1.)
    assert vertical["length"] == 1.
    np.testing.assert_allclose(vertical["points"], [a, b])
    for limit in (0, -1, 2.5, True, "2"):
        with pytest.raises(ValueError, match="limit"):
            room.path_geometry(a, b, limit=limit)
    for length in (0., -1., math.nan):
        with pytest.raises(ValueError, match="lmax"):
            room.path_geometry(a, b, lmax=length)
    with pytest.raises(ValueError, match="coincides"):
        room.path_geometry(a, a)
    with pytest.raises(ValueError, match="microphone"):
        room.path_geometry(a, (0., 0., 1.))


@pytest.mark.parametrize("use_numba", [False, True])
def test_path_geometry_concave(use_numba):
    if use_numba and not numba_available():
        pytest.skip("numba is not installed")
    room = Room(box(40, 40), use_numba=use_numba)
    paths = room.path_geometry((1.5, 1.5, 1.4), (3.5, 3.5, .2), lmax=7.)
    double = [p for p in paths if len(p["events"]) == 2 and np.allclose(p["points"][1], p["points"][2])]
    assert len(double) == 1
    a, b = double[0]["events"]
    assert a[0] == b[0] == "wall" and a[1] != b[1]


def test_path_geometry_two_doors():
    room = Room(two_doors(), fourth_order=True, third_order_far=2., third_order_pairs="face", use_numba=False)
    src, mic = (2., 5., 1.4), (8., 1., .2)
    paths = room.path_geometry(src, mic)
    assert paths[0]["kind"] == "d4"
    assert paths[0]["length"] == pytest.approx(room.first_arrival(src, mic)["length"])
    assert {p["kind"] for p in paths} >= {"d3", "d4"}
    assert any({"wall", "corner"} == {k for k, i in p["events"]} for p in paths)
    assert [p["length"] for p in paths] == sorted(p["length"] for p in paths)
    corners, walls = room.corners, room.walls
    for p in paths:
        points = p["points"]
        assert len(points) == len(p["events"]) + 2
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        assert lengths.sum() == pytest.approx(p["length"])
        for (kind, index), point in zip(p["events"], points[1:-1]):
            if kind == "corner":
                np.testing.assert_allclose(point[:2], corners[index])
            else:
                a, b = walls[index]
                assert math.dist(a, point[:2]) + math.dist(b, point[:2]) == pytest.approx(math.dist(a, b))

def test_fourth_order_two_doors():
    pytest.importorskip("torch")
    src, rec = (2.0, 5.0, 1.4), (8.0, 1.0, 0.2)
    kw = dict(preset="fast", device="cpu", third_order_far=2.0, third_order_pairs="face")
    off = Room(two_doors(), fourth_order=False, **kw)
    fa = off.first_arrival(src, rec)
    assert fa["corners"] == 4 and not fa["modelled"]
    on = Room(two_doors(), fourth_order=True, **kw)
    assert on.first_arrival(src, rec)["modelled"]
    pats = {p[0] for p in on.paths(src, rec)["d4"]}
    assert pats == {"PP", "PCC", "CPC", "CCP"}
    f = np.linspace(200, 1500, 9)
    a, b = (r.transfer(src, MicArray([rec]), f, lmax=fa["length"] + 4.5, components=True) for r in (off, on))
    assert np.all(np.isfinite(b["d4"])) and np.abs(b["d4"]).max() > 0
    paths = on.path_transfers(src, [rec], f, lmax=fa["length"] + 4.5)
    for kind in ("d3", "d4"):
        total = sum(p["transfer"] for p in paths if p["kind"] == kind)
        np.testing.assert_allclose(total, b[kind], atol=1e-13)
    for k in ("spec", "d1", "d2", "d3"):
        assert np.allclose(a[k], b[k], rtol=1e-12, atol=0)


def test_close_pairs_door():
    """Check unit weight across a doorway and half weight along a shared face."""
    pytest.importorskip("torch")
    src, rec = (2.0, 5.0, 1.4), (8.0, 1.0, 0.2)
    kw = dict(preset="fast", device="cpu", third_order_far=3.0, fourth_order=False)
    face = Room(two_doors(), third_order_pairs="face", **kw)
    close = Room(two_doors(), third_order_pairs="close", **kw)
    pf, pc = face.paths(src, rec)["d3"], close.paths(src, rec)["d3"]
    key = lambda p: (p[0], p[1], tuple(lg.length for lg in p[2]))
    assert {key(p) for p in pf} < {key(p) for p in pc}
    m = close.model
    new = [p for p in pc if key(p) not in {key(q) for q in pf}]
    pair = lambda p: (p[1][1], p[1][2], p[2][2]) if p[0] == 1 else (p[1][0], p[1][1], p[2][1])
    assert any(m._pair_weight(*pair(p)) == 1.0 for p in new)
    with pytest.raises(ValueError):
        Room(two_doors(), preset="fast", device="cpu", third_order_pairs="any")
    f = np.linspace(200, 1500, 9)
    a, b = (r.transfer(src, MicArray([rec]), f, lmax=16.0, components=True) for r in (face, close))
    assert np.all(np.isfinite(b["d3"])) and not np.allclose(a["d3"], b["d3"])
    for k in ("spec", "d1", "d2"):
        assert np.allclose(a[k], b[k], rtol=1e-12, atol=0)


def test_btm3_ray_limit():
    """Compare a BTM triple with a BTM pair followed by a distant UTD corner."""
    torch = pytest.importorskip("torch")
    pi = math.pi
    tS, tA, tB0, tB1, tC, tR = 0.35 * pi, 1.2 * pi, 0.3 * pi, 1.25 * pi, 0.4 * pi, 1.2 * pi
    rS, d0, d1, rR, zs, zr = 3.0, 0.6, 10.0, 6.0, 1.4, 0.2
    f = np.array([1000.0, 1250.0, 1500.0])
    H = rS + d0 + d1 + rR
    sb = H / math.hypot(H, zr - zs)
    G2 = diffraction.btm2_each([[rS, d0, d1 + rR, zs, zr, tS, tA, tB0, tB1, 1.0, 1, 1, 1, 1]], f, 3.0, "cpu",
                               dtype=torch.float64, ppw=4.0)[0].numpy()
    s_in, s_out = d1 / sb, rR / sb
    one = np.ones(1)
    D = diffraction.utd_D(np, 2 * pi * f / C_SOUND, tR * one, tC * one, s_in * s_out / (s_in + s_out) * sb ** 2 * one,
                          sb * one, one, one).reshape(-1)
    cascade = G2 * math.sqrt((s_in + s_out) / (s_in * s_out)) * D
    G3 = diffraction.btm3_weighted([[rS, d0, d1, rR, zs, zr, tS, tA, tB0, tB1, tC, tR, 1.0] + [1.0] * 6], f, 3.0,
                                   "cpu", dtype=torch.float64, ppw=4.0).numpy()
    assert np.all(np.abs(20 * np.log10(np.abs(G3 / cascade))) < 0.7)
    assert np.all(np.abs(np.degrees(np.angle(G3 / cascade))) < 5.0)


@pytest.mark.parametrize("dth", [0.3, 0.03, 1e-3, 1e-4])
def test_btm_grid_near_boundary(dth):
    """Check sensitivity to grid spacing and precision near a shadow boundary."""
    torch = pytest.importorskip("torch")
    pi = math.pi
    f = np.array([500.0, 1000.0, 1700.0])
    one = [1.0] * 4
    pairs = [[3.0, 0.1, 3.0, 1.4, 1.2, 0.8, 1.5 * pi, 0.0, pi + s * dth, 0.5] + one for s in (1, -1)]
    pairs += [[3.0, 0.1, 3.0, 1.4, 1.2, 0.5 * pi + s * dth, 1.5 * pi, 0.0, 2.0, 0.5] + one for s in (1, -1)]
    triple = [[3.0, 0.2, 0.2, 3.0, 1.4, 1.2, 0.8, 1.5 * pi, 0.0, 1.5 * pi, 0.0, pi + dth, 0.25] + [1.0] * 6]
    g2 = lambda ppw, dt: diffraction.btm2_each(pairs, f, 2.0, "cpu", dtype=dt, ppw=ppw).numpy()
    g3 = lambda ppw, dt: diffraction.btm3_weighted(triple, f, 2.0, "cpu", dtype=dt, ppw=ppw).numpy()[None]
    for g in (g2, g3):
        ref = g(17.0, torch.float64)
        assert np.all(np.abs(g(8.5, torch.float64) / ref - 1) < 0.01)
        assert np.all(np.abs(g(8.5, torch.float32) / ref - 1) < 0.01)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_btm2_zero_weight(precision):
    """A vanishing path near a shadow boundary leaves the quadrature of every other path unchanged."""
    torch = pytest.importorskip("torch")
    pi = math.pi
    f = np.array([500.0, 1000.0, 1700.0])
    path = [3.0, 0.2, 3.0, 1.4, 1.2, 0.8, 1.5 * pi, 0.0, pi - 0.8, 0.5] + [1.0] * 4
    zero = path[:8] + [pi - 1e-4, 0.0] + path[10:]
    args = (f, 2.0, "cpu")
    dt = getattr(torch, precision)
    ref = diffraction.btm2_each([path], *args, dtype=dt)[0]
    assert ref.abs().max() > 0
    for rows, i in (([zero, path], 1), ([path, zero], 0)):
        result = diffraction.btm2_each(rows, *args, dtype=dt)
        torch.testing.assert_close(result[i], ref)
        assert not result[1 - i].any()
        weights = torch.tensor([[2.0], [3.0]], dtype=dt)
        total = diffraction.btm2_weighted(rows, *args, lambda sl: weights[sl], dtype=dt, chunk=1)
        torch.testing.assert_close(total, weights[i] * ref)
    for rows in ([], [zero], [path]):
        assert not diffraction.btm2_batch(rows, *args, dtype=dt, lcut=1.0).any()


def test_btm2_jump_across_boundary():
    """Check the field jump at edge B and the mean of its one-sided limits."""
    torch = pytest.importorskip("torch")
    pi = math.pi
    f = np.array([500.0, 1000.0, 1700.0])
    item = lambda th: [3.0, 0.1, 3.0, 1.3, 1.3, 0.8, 1.5 * pi, 0.0, th, 0.5, 1.0, 1.0, 1.0, 1.0]
    lo, on, hi = diffraction.btm2_each([item(pi + d) for d in (-1e-4, 0.0, 1e-4)], f, 3.0, "cpu", dtype=torch.float64,
                                       ppw=17.0).numpy()
    assert np.all(np.abs(on - 0.5 * (lo + hi)) < 0.01 * np.abs(hi - lo))
    one = np.ones(1)
    D = diffraction.utd_D(np, 2 * pi * f / C_SOUND, 1.5 * pi * one, 0.8 * one, 3.0 * 3.1 / 6.1 * one, one, one,
                          one).reshape(-1)
    G1 = D / math.sqrt(3.0 * 3.1 * 6.1)
    assert np.all(np.abs(np.abs(hi - lo) / np.abs(G1) - 1) < 0.03)


@pytest.mark.parametrize("xi", [None, 18.0])
def test_field_symmetric_in_height(xi):
    """Turning the room upside down (source and microphone heights z -> H - z) does not change the field."""
    r = Room(l_room(), height=2.5, preset="quick", backend="numpy", double_diffraction="utd", xi=xi)
    f = np.array([250.0, 500.0, 1000.0])
    a, b = (r.transfer((1.0, 1.1, zs), MicArray([(3.3, 1.3, zr)]), f, lmax=40.0)
            for zs, zr in ((1.4, 0.3), (1.1, 2.2)))
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("xi", [None, 18.0])
@pytest.mark.parametrize("src, mic", [((12.2, 4.2, 1.4), (4.2, 12.2, 1.2)), ((12.2, 4.2, 1.4), (12.2, 12.2, 1.2)),
                                      ((13.2, 12.2, 1.4), (3.2, 12.2, 1.2))],
                         ids=["shadow", "reflection", "image shadow"])
def test_field_continuous_at_boundary(src, mic, xi):
    """Check continuity across shadow and reflection boundaries in both precisions."""
    torch = pytest.importorskip("torch")
    occ = box(80, 80)
    occ[1:41, 1:41] = 1                        # corner at (8.2, 8.2)
    r = Room(occ, preset="fast", device="cpu", xi=xi, floor_ceiling_order=0)
    f = np.array([250.0, 500.0, 1000.0, 1700.0])
    axis = 1 if src[1] == mic[1] else 0
    G = []
    for d in (0.0, 1e-8, -1e-7, 1e-7, 3e-7, -3e-7, 1e-6, -1e-6):
        m = np.array(mic)
        m[axis] += d
        for dt in (torch.float64, torch.float32):
            G.append(np.asarray(r.transfer(src, MicArray([m]), f, lmax=13.0, dtype=dt)).reshape(-1))
    G = np.array(G)
    assert np.all(np.abs(G - G[0]) < 2e-3 * np.abs(G[0]))


def slit_room():
    """A one-cell slit forces a path around three nearby corners."""
    occ = np.ones((28, 52), np.uint8)
    occ[15:26, 1:51] = 0
    occ[1:10, 1:47] = 0
    occ[1:15, 48] = 0
    occ[1:5, 47] = 0
    return occ


def test_close_triples_slit():
    pytest.importorskip("torch")
    src, rec = (5.0, 4.2, 1.4), (8.0, 1.6, 0.2)
    kw = dict(preset="fast", device="cpu", fourth_order=True, third_order_far=3.0, third_order_pairs="face",
              btm_span=1.0, btm_ppw=4.0)
    off, on = Room(slit_room(), **kw), Room(slit_room(), close_triples=True, **kw)
    fa = off.first_arrival(src, rec)
    assert fa["corners"] == 3 and not fa["modelled"]
    assert on.first_arrival(src, rec)["modelled"]
    p = on.paths(src, rec)
    assert 3 in {x[0] for x in p["d3"]} and "CT" in {x[0] for x in p["d4"]}
    f = np.linspace(300, 1000, 8)
    a, b = (r.transfer(src, MicArray([rec]), f, lmax=fa["length"] + 2.0, components=True) for r in (off, on))
    assert all(np.all(np.isfinite(v)) for v in b.values())
    assert np.mean(np.abs(b["d3"]) ** 2) > 10 * np.mean(np.abs(a["d3"]) ** 2)
    paths = on.path_transfers(src, [rec], f, lmax=fa["length"] + 2.0)
    for kind in ("d3", "d4"):
        total = sum(p["transfer"] for p in paths if p["kind"] == kind)
        np.testing.assert_allclose(total, b[kind], atol=1e-13)
    for k in ("spec", "d1", "d2"):
        assert np.allclose(a[k], b[k], rtol=1e-12, atol=0)


def test_shorter_search_reuses_legs():
    """Check path order after a shorter search and cache renewal after a longer one."""
    pytest.importorskip("torch")
    src, rec = (2.0, 5.0, 1.4), (8.0, 1.0, 0.2)
    kw = dict(preset="fast", device="cpu", fourth_order=True, third_order_far=2.0, third_order_pairs="close",
              close_triples=True)

    def plain(x):
        if isinstance(x, tuple):
            return tuple(plain(y) for y in x)
        return (x.walls, x.length, x.weight) if hasattr(x, "walls") else x

    used = Room(two_doors(), **kw)
    s, r = used.to_grid(src)[:2], used.to_grid(rec)[:2]
    for L in (14.0, 9.0, 16.0, 12.0):
        a = used.model.paths(s, r, lmax=L, max_len=L)
        b = Room(two_doors(), **kw).model.paths(s, r, lmax=L, max_len=L)
        assert a.keys() == b.keys()
        for k in a:
            assert plain(tuple(a[k])) == plain(tuple(b[k])), (L, k)
    assert a["d3"] and a["d4"]


def test_random_placement():
    room = Room.random(707, preset="fast", double_diffraction="utd", backend="numpy")
    src = room.random_source(1)
    assert src[2] == 1.4 and room.is_free(src)
    for los in (True, False):
        pts = room.random_points(src, 4, 2, line_of_sight=los)
        assert pts.shape[1] == 3 and len(pts) > 0 and np.all(pts[:, 2] == 0.2)
        d = np.linalg.norm(pts[:, :2] - src[:2], axis=1)
        assert np.all((d >= 2.0) & (d <= 9.0))
        assert all(room.line_of_sight(src, p) == los for p in pts)
        assert all(np.linalg.norm(p - q) >= 1.0 for i, p in enumerate(pts[:, :2]) for q in pts[:i, :2])
    assert np.allclose(room.random_source(3), room.random_source(np.random.default_rng(3)))
    with pytest.raises(ValueError):
        room.random_source(clearance=50.0)
    assert all(room.is_free(room.random_source(i, clearance=0.0)) for i in range(50))
    assert room.random_points(src, 0).shape == (0, 3)


def test_invalid_inputs():
    kw = dict(preset="fast", double_diffraction="utd", backend="numpy")
    with pytest.raises(ValueError):
        Room(np.zeros((0, 5)), **kw)
    for bad in (dict(cell=0.0), dict(height=-1.0), dict(xi=math.nan), dict(xi=0.0), dict(origin=(0.0, math.inf)),
                dict(max_reflections=1.5), dict(max_reflections=math.inf), dict(btm_ppw=0.0), dict(btm_near=-1.0),
                dict(third_order_pairs="any")):
        with pytest.raises(ValueError):
            Room(l_room(), **kw, **bad)
    room = Room(l_room(), max_length=8.0, **kw)
    src, mic = (3.0, 1.0, 1.2), MicArray([(1.0, 3.0, 0.5)])
    for call in (lambda: room.rirs([src], [(1.0, 3.0, 0.5)], fs=8000, duration=0.05, components=True),
                 lambda: room.rirs(np.zeros((0, 3)), [(1.0, 3.0, 0.5)], fs=8000, duration=0.05),
                 lambda: room.rirs([src[:2]], [(1.0, 3.0, 0.5)], fs=8000, duration=0.05),
                 lambda: room.rirs([src, (math.nan, 1.0, 1.2)], [(1.0, 3.0, 0.5)], fs=8000, duration=0.05),
                 lambda: room.transfer(src, mic, [[300.0]]), lambda: room.transfer(src, mic, [math.nan]),
                 lambda: room.transfer(src, mic, [300.0], lmax=0.0),
                 lambda: room.transfer(src, mic, [300.0], lmax=math.nan),
                 lambda: room.rir(src, mic, fs=8000, duration=0.05, lmax=-1.0),
                 lambda: room.rir(src, mic, fs=8000, duration=0.05, fmin=5000.0),
                 lambda: diffractroom.random_floorplan(1, size=60.5),
                 lambda: diffractroom.random_floorplan(1, n=math.inf),
                 lambda: diffractroom.random_floorplan(1, n="128"),
                 lambda: diffractroom.random_floorplan(1, size=np.bool_(True)),
                 lambda: room.transfer(src, MicArray([src]), [300.0]),
                 lambda: room.rir(src, mic, fs=0.0, duration=0.05),
                 lambda: room.random_points(src, 2.5), lambda: room.random_points(src, math.inf),
                 lambda: MicArray(np.zeros((0, 3)))):
        with pytest.raises(ValueError):
            call()


def test_edge_inputs():
    up = [0.2, 0.2, 0.2 - 1e-12, 1.2]                       # Endpoint offset of 1e-12 m
    a = rasterize_segments([up], cell=0.2, thickness=0.2, fill_outside=False)
    b = rasterize_segments([up[2:] + up[:2]], cell=0.2, thickness=0.2, fill_outside=False)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]
    assert Geometry(np.empty((2, 0))).walls == []
    g = Geometry(box(7, 7), cell=2e-7)                        # Sub-tolerance cell size
    assert g.wall_distance(3.5e-7 * 2, 4.5e-7 * 2, 1e-6) == pytest.approx(5e-7)
    room = Room(l_room(), xi=18.0, preset="fast", double_diffraction="utd", backend="numpy", max_length=8.0)
    ss = np.random.SeedSequence(5)
    room.rirs([(3.0, 1.0, 1.2)], [(1.0, 3.0, 0.5)], fs=8000, duration=0.05, seed=ss)
    assert ss.n_children_spawned == 0
    src, mic = (3.0, 1.0, 1.2), MicArray([(1.0, 3.0, 0.5)])
    with pytest.raises(ValueError, match="t_join"):
        room.rir(src, mic, fs=8000, duration=0.05, lmax=math.inf, tail=True)
    h = room.rir(src, mic, fs=8000, duration=0.05, lmax=math.inf, tail=True, t_join=0.03, seed=0, components=True)
    assert np.abs(h["tail"]).max() > 0
    assert np.array_equal(room.rir(src, mic, fs=8000, duration=0.05, fmax=math.inf),
                          room.rir(src, mic, fs=8000, duration=0.05, fmax=4000.0))
    fs, dur = np.float32(1000), np.float32(0.0205)            # Half-sample boundary in float32
    h = room.rirs([src], mic.positions, fs=fs, duration=dur)[0]
    assert h.shape == (1, 20) and np.array_equal(h, room.rir(src, mic, fs=fs, duration=dur))
    assert np.all(np.isfinite(room.transfer(src, MicArray([(3.0 + 5e-7, 1.0, 1.2)]), [300.0])))
    for twin in (pickle.loads(pickle.dumps(room)), copy.deepcopy(room)):
        assert np.array_equal(twin.transfer(src, mic, [300.0]), room.transfer(src, mic, [300.0]))
    torch = pytest.importorskip("torch")
    assert diffraction._edge_grid(np.array([1000.0]), 1e-8, 8.5, torch.float64, "cpu")[2].numel() == 1
    btm = Room(two_rooms(), xi=18.0, preset="fast", device="cpu")
    near, far = (1.0, 1.5, 1.4), MicArray([(5.0, 2.5, 1.0)])
    assert np.abs(btm.transfer(near, far, [300.0], components=True)["d2"]).max() > 0
    assert not np.any(btm.transfer(near, far, [0.0, 0.5]))
    assert not np.any(btm.rir(near, far, fs=8000, duration=0.001, fmax=400.0))


def test_rirs_layout():
    room = Room(l_room(), preset="fast", double_diffraction="utd", backend="numpy", max_length=8.0)
    srcs = np.array([(3.0, 1.0, 1.2), (1.0, 1.0, 1.0)])
    rcv = MicArray.square((1.0, 3.0), side=0.05, height=0.5)
    h = room.rirs(srcs, rcv.positions, fs=8000, duration=0.05)
    assert h.shape == (2, 4, 400)
    assert np.allclose(h[1], room.rir(srcs[1], rcv, fs=8000, duration=0.05))


def test_padding_keeps_world_frame():
    occ = box(20, 20)[1:-1, 1:-1].copy()
    occ[10:, 10:] = 1
    room = Room(occ, origin=(5.0, -2.0), preset="fast", double_diffraction="utd", backend="numpy")
    assert room.geometry.occ.shape == (22, 22)
    assert np.allclose(room.corners, [(7.0, 0.0)])


def test_presets():
    assert set(presets.PRESETS) == {"fast", "quick", "accurate"}
    diff = {k for k in presets.PRESETS["fast"] if presets.PRESETS["fast"][k] != presets.PRESETS["quick"][k]}
    assert diff == {"fourth_order", "third_order_far", "third_order_pairs"}
    assert presets.resolve("quick")["fourth_order"] is False
    p = presets.resolve("accurate", btm_span=3.0)
    assert p["btm_span"] == 3.0 and p["max_reflections"] == 6
    with pytest.raises(ValueError):
        presets.resolve("fast", nonsense=1)
    with pytest.raises(ValueError):
        presets.resolve("slow")
    kw = presets.model_kwargs(presets.resolve("accurate"))
    assert kw["btm_near"] == math.inf and kw["mz"] == 4


def test_missing_torch(monkeypatch):
    monkeypatch.setattr(diffraction, "torch", None)
    monkeypatch.setattr(model, "torch", None)
    with pytest.raises(ImportError, match="double_diffraction='utd'"):
        Room(l_room(), preset="fast")
    room = Room(l_room(), preset="fast", double_diffraction="utd", max_length=8.0)
    assert room.model.backend == "numpy"
    G = room.transfer((3.0, 1.0, 1.2), MicArray([(1.0, 3.0, 0.5)]), [300.0, 600.0])
    assert np.all(np.isfinite(G))


def test_torch_and_numpy_utd_agree():
    pytest.importorskip("torch")
    kw = dict(preset="fast", double_diffraction="utd", xi=10.0, max_length=8.0)
    src, mic = (3.5, 1.0, 1.2), MicArray([(1.0, 3.5, 1.0), (0.6, 0.6, 2.0)])
    f = np.linspace(50, 2000, 40)
    Gt = Room(l_room(), backend="torch", device="cpu", **kw).transfer(src, mic, f)
    Gn = Room(l_room(), backend="numpy", **kw).transfer(src, mic, f)
    assert np.max(np.abs(Gt - Gn)) < 1e-10 * np.max(np.abs(Gn))


def test_absorption_inverse():
    for a in (0.05, 0.32, 0.8):
        assert impedance.random_incidence_absorption(impedance.xi_from_absorption(a)) == pytest.approx(a, abs=1e-8)


def test_impedance_table_against_exact():
    for phi, php, eta in ((4.0, 0.7, 0.2), (3.3, 1.2, 0.5)):
        exact = impedance.delta_exact(phi, php, eta, eta)
        assert impedance.delta(phi, php, eta, eta) == pytest.approx(exact, abs=2e-3 * max(1.0, abs(exact)))


def test_tail_decay():
    room = Room(box(30, 30), height=2.5, xi=18.0, preset="fast", max_reflections=2, double_diffraction="utd",
                backend="numpy")
    fs = 8000
    h = room.rir((1.0, 1.0, 1.4), MicArray.square((4.0, 4.0, 1.0)), fs=fs, duration=0.4, tail=True, fmax=1000)
    e = np.mean(h ** 2, axis=0)
    t20 = schroeder_t20(e, 1 / fs, 0.08)
    eyring = 0.161 * (6 * 6 * 2.5) / (-(2 * 36 + 4 * 6 * 2.5) * math.log(1 - impedance.random_incidence_absorption(18)))
    assert 0.6 * eyring < t20 < 2.0 * eyring
    with pytest.raises(ValueError):
        Room(box(30, 30), preset="fast", double_diffraction="utd").rir((1, 1, 1), MicArray([(4, 4, 1)]), tail=True)


def two_rooms():
    occ = box(30, 15)
    occ[1:-1, 16] = 1
    occ[7:10, 16] = 0                         # 0.6 m doorway at x = 3.2 to 3.4 m
    return occ


def test_rirs_tails_per_receiver_and_source():
    room = Room(two_rooms(), xi=18.0, preset="fast", double_diffraction="utd", backend="numpy", max_reflections=2)
    src, src2, near, far = (1.0, 1.5, 1.4), (1.6, 0.8, 1.2), (2.0, 2.5, 1.0), (5.0, 2.5, 1.0)
    kw = dict(fs=8000, duration=0.2, fmax=1000.0, lmax=4.0, tail=True)
    late = slice(int(0.06 * 8000), None)
    db = lambda a, b: 10 * np.log10(np.sum(a[late] ** 2) / np.sum(b[late] ** 2))
    h = room.rirs([src, src2], [near, far], seed=1, **kw)
    for k, p in enumerate((near, far)):
        assert db(h[0, k], room.rir(src, MicArray([p]), seed=2, **kw)[0]) == pytest.approx(0, abs=1.0)
    assert db(h[0, 0], h[0, 1]) > 1.0
    assert abs(np.corrcoef(h[0, 0, late], h[1, 0, late])[0, 1]) < 0.3
    assert np.array_equal(h, room.rirs([src, src2], [near, far], seed=1, **kw))
    one = lambda **k: room.rir(src, MicArray([near]), **kw, **k)
    assert not np.allclose(one(), one())
    assert np.array_equal(one(seed=5), one(seed=5))


def test_tail_one_field_for_all_arrays():
    room = Room(two_rooms(), xi=18.0, preset="fast", double_diffraction="utd", backend="numpy", max_reflections=2)
    a, b = MicArray([(2.0, 2.5, 1.0), (2.0, 2.5, 1.4)]), MicArray([(2.0, 2.5, 1.0)])
    h = room.rir((1.0, 1.5, 1.4), [a, b], fs=8000, duration=0.2, fmax=1000.0, lmax=4.0, tail=True, seed=4,
                 components=True)
    assert np.allclose(h[0]["tail"][0], h[1]["tail"][0], rtol=0, atol=1e-12 * np.max(np.abs(h[0]["tail"])))


def test_tail_envelope_time_and_strong_losses():
    occ = box(20, 20)
    alpha = impedance.random_incidence_absorption(18.0)
    w, dt, info = tail.diffusion_energy(occ, 0.2, 2.5, (1.1, 1.1), [(1.1, 1.1), (3.1, 2.1)], alpha, 0.05)
    assert w[0, 0] == pytest.approx(1 / (0.2 ** 2 * 2.5)) and w[0, 1] == 0      # w[k] is the density at k dt
    assert dt == pytest.approx(0.2 * 0.2 ** 2 / info["D"])
    for H, cell, xi in ((0.04, 0.2, 18.0), (2.5, 2.0, 1.6)):
        big = box(12, 12) if cell > 1 else occ
        a = impedance.random_incidence_absorption(xi)
        w, dt, info = tail.diffusion_energy(big, cell, H, (1.5 * cell, 1.5 * cell), [(5.5 * cell, 4.5 * cell)], a,
                                            0.3)
        assert dt < 0.2 * cell ** 2 / info["D"] and np.all(np.isfinite(w)) and w.min() >= 0
    small = np.ones((4, 4), np.uint8)                       # 2 by 2 free cells
    small[1:3, 1:3] = 0
    w, dt, info = tail.diffusion_energy(small, 0.125, 0.01, (0.19, 0.19), [(0.19, 0.19)], 0.125, 0.01)
    assert w.min() >= 0 and (len(w) - 1) * dt >= 0.01
    one = np.ones((3, 3), np.uint8)                         # Isolated lossless cell
    one[1, 1] = 0
    w, dt, info = tail.diffusion_energy(one, 0.2, 2.5, (0.3, 0.3), [(0.3, 0.3)], 0.0, 0.01)
    assert dt == pytest.approx(0.2 * 0.2 ** 2 / info["D"]) and np.all(w == w[0, 0])


def test_tail_short_join_and_centre_cell():
    occ = box(20, 20)
    occ[10, 15] = 1                       # Array centre at x = 3.0 m
    mics = [np.array([(2.7, 2.1, 1.0), (3.3, 2.1, 1.0)])]
    h = tail.tail_ir(occ, 0.2, 2.5, (1.1, 1.1), mics, 18.0, 16000.0, 1600, t_join=0.02, fade=0.0, seed=1)[0]
    full = tail.tail_ir(occ, 0.2, 2.5, (1.1, 1.1), mics, 18.0, 16000.0, 1600, t_join=0.0, fade=0.0, seed=1)[0]
    assert np.all(h[:, :320] == 0) and np.array_equal(h[:, 320:], full[:, 320:])   # a step from sample 320 on
    assert np.all(np.abs(h[:, 320:]).max(1) > 0)
    h = tail.tail_ir(occ, 0.2, 2.5, (1.1, 1.1), mics, 18.0, 16000.0, 4, t_join=0.0)[0]
    assert h.shape == (2, 4) and np.all(np.isfinite(h))
    for kw in (dict(t_join=math.nan), dict(t_join=0.0, fade=-0.01), dict(t_join=0.0, fade=math.inf)):
        with pytest.raises(ValueError):
            tail.tail_ir(occ, 0.2, 2.5, (1.1, 1.1), mics, 18.0, 16000.0, 4, **kw)
