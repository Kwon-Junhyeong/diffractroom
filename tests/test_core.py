import copy
import math
import pickle
import sys
import warnings

import numpy as np
import pytest

import diffractroom
from diffractroom import C_SOUND, Geometry, MicArray, Room
from diffractroom import diffraction, impedance, model, presets, tail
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


@pytest.mark.parametrize("angle", [0., -.31, math.pi / 2, 2.43])
@pytest.mark.parametrize("anchor", [(-12.2, 5.3), (1e6, -6.7e5)])
def test_rotated_segment_grid(angle, anchor):
    walls = np.array([[0., 0., 6., 0., .1], [6., 0., 6., 5., .1], [6., 5., 0., 5., .1],
                      [0., 5., 0., 0., .1], [3., 0., 3., 3., .2]])
    cfg = dict(cell=.1, backend="numpy", double_diffraction="utd", use_numba=False)
    ref = Room.from_segments(walls, **cfg)
    x, y = np.cos(angle), np.sin(angle)
    matrix = np.array([[x, y], [-y, x]])
    moved = walls.copy()
    moved[:, :4] = (walls[:, :4].reshape(-1, 2) @ matrix + anchor).reshape(-1, 4)
    moved.flags.writeable = False
    r = Room.from_segments(moved, origin=anchor, yaw=angle, **cfg)
    np.testing.assert_array_equal(r.geometry.occ, ref.geometry.occ)
    np.testing.assert_allclose(r.corners, ref.corners @ matrix + anchor, atol=1e-12)
    np.testing.assert_allclose(r.walls, ref.walls @ matrix + anchor, atol=1e-12)
    points = np.array([[1.15, 2.05, 1.25], [4.85, 1.8, 1.55]])
    world = points.copy()
    world[:, :2] = points[:, :2] @ matrix + anchor
    np.testing.assert_allclose(r.to_world(r.to_grid(world)), world, atol=1e-12)
    assert not r.line_of_sight(*world)
    assert r.first_arrival(*world, check_model=False)["length"] == pytest.approx(
        ref.first_arrival(*points, check_model=False)["length"])
    source = r.random_source(452)
    np.testing.assert_allclose(source[:2], ref.random_source(452)[:2] @ matrix + anchor, atol=1e-12)


@pytest.mark.parametrize("yaw", [np.nan, np.inf, 1j, [1.], None])
def test_invalid_room_yaw(yaw):
    with pytest.raises(ValueError, match="yaw"):
        Room(box(2, 2), yaw=yaw)


def test_box_has_four_walls_and_no_corner():
    g = Geometry(box(10, 8))
    assert len(g.walls) == 4
    assert len(g.corners) == 0
    for w in g.walls:                         # normals point into the free space
        mid = 0.5 * (w.p0 + w.p1) + 0.05 * w.n
        assert g.free(mid[0], mid[1])


def test_free_at_grid_lines_and_corners():
    g = Geometry(l_room())
    x = np.array([-.1, .2, 1., 2.2, 2.2 + 1e-6, 4.2, 4.5])
    y = np.array([.1, .2, 2.2, 2.2 + 1e-6, 3.])
    expected = [[bool(g.free(i, j)) for i in x] for j in y]
    np.testing.assert_array_equal(g.free(x, y[:, None]), expected)
    np.testing.assert_array_equal(g.free(x, 3.), [False, True, True, True, False, False, False])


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


@pytest.mark.parametrize("cell, left", [(1e-9, 1), (1., 100000)])
def test_corner_face_lengths_at_different_scales(cell, left):
    occ = np.zeros((4, left + 4), np.uint8)
    occ[1:3, left] = 1
    g = Geometry(occ, cell)
    expected = np.array([[2, 1], [1, 2], [1, 2], [2, 1]]) * cell
    np.testing.assert_allclose(g.face_len, expected, rtol=1e-14, atol=0)


def test_door_corners():
    occ = box(30, 30)
    occ[15, 1:13] = 1
    occ[15, 18:31] = 1
    g = Geometry(occ)
    pos = sorted(tuple(np.round(c.pos, 6)) for c in g.corners)
    assert pos == [(2.6, 3.0), (2.6, 3.2), (3.6, 3.0), (3.6, 3.2)]


@pytest.mark.parametrize("cell", [-0.2, 0., np.nan, np.inf])
def test_geometry_rejects_invalid_cell_sizes(cell):
    with pytest.raises(ValueError, match="cell size"):
        Geometry(np.zeros((2, 3)), cell)


@pytest.mark.skipif(not numba_available(), reason="numba not installed")
def test_corner_visibility_and_shortest_paths_match_python(monkeypatch):
    occ = box(28, 20)
    occ[1:15, 8:10] = 1
    occ[6:21, 17:19] = 1
    occ[5, 19] = 1
    occ[1:21, 24] = 1
    occ[8:11, 26] = 1
    cell = .05
    a, b = np.array([[3.5, 4.5], [22., 15.]]) * cell
    fast = Geometry(occ, cell)
    distances = fast.corner_distances(a)
    route = fast.shortest_path(a, b)
    assert len(route[1]) >= 4 and np.isinf(distances).any()
    visible = [fast._visible(i) for i in range(len(fast.corners))]
    monkeypatch.setattr(diffractroom._numba_paths, "AVAILABLE", False)
    slow = Geometry(occ, cell)
    np.testing.assert_array_equal(distances, slow.corner_distances(a))
    assert route == slow.shortest_path(a, b)
    assert visible == [slow._visible(i) for i in range(len(slow.corners))]


def test_line_of_sight():
    g = Geometry(l_room())
    assert g.clear(np.array([0.5, 0.5]), np.array([3.5, 0.5]))
    assert not g.clear(np.array([3.0, 1.0]), np.array([3.0, 3.0]))
    h = 1e-4
    for d, free in ((-1e-6, True), (0.0, True), (1e-7, True), (1.001e-7, False), (2e-7, False),
                    (1e-6, False), (5e-4, False)):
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
def test_incidence_near_a_concave_corner(use_numba):
    if use_numba and not numba_available():
        pytest.skip("numba is not installed")
    finder = PathFinder(Geometry(box(6, 6), cell=1.), 2, 8., use_numba=use_numba)
    a = np.array([2.5, 2.5])
    b = np.array([3.5, 3.500001])
    direction = a + b - 2 * np.array([1., 1.])
    direction /= np.linalg.norm(direction)
    for start, end in ((a, b), (b, a)):
        leg, = [p for p in finder.legs(start, end) if len(p.walls) == 2 and (p.virt_a < 0).all()]
        expected = [abs(finder.g.walls[k].n @ direction) for k in leg.walls]
        np.testing.assert_allclose(leg.cos_in, expected, rtol=1e-14, atol=0)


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
    assert room.first_arrivals(src, mic) == [None]
    assert np.all(room.transfer(src, MicArray([mic]), [250.0, 500.0]) == 0)


def test_random_floorplan_shape():
    occ = diffractroom.random_floorplan(1)
    assert occ.shape == (62, 62)
    assert occ[0].all() and occ[:, -1].all()


@pytest.mark.skipif(not numba_available(), reason="numba not installed")
def test_distance_bound_uses_the_finite_wall():
    via = diffractroom._numba_paths._via_wall
    assert via(2., 1., 6., 3., 4., 1., 4., 3.) == pytest.approx(math.sqrt(20))
    assert via(2., 5., 6., 5., 4., 3., 4., 1.) == pytest.approx(2 * math.sqrt(8))
    assert via(5., 2., 5., 6., 1., 4., 3., 4.) == pytest.approx(2 * math.sqrt(8))


@pytest.mark.skipif(not numba_available(), reason="numba not installed")
def test_wall_occlusion_keeps_an_opening_at_either_end():
    blocked = diffractroom._numba_paths._occluded
    occ = box(9, 7)
    occ[:, 5] = 1
    for row in (1, 6):
        for solid in (1, 0):
            occ[row, 5] = solid
            assert blocked(occ, 1., 2., 1.5, 2., 6.5, 8., 6.5, 8., 1.5, 1e-6) == bool(solid)
            assert blocked(occ.T, 1., 6.5, 8., 1.5, 8., 1.5, 2., 6.5, 2., 1e-6) == bool(solid)
        occ[row, 5] = 1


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


def test_single_precision_image_phases():
    torch = pytest.importorskip("torch")
    room = Room(box(60, 10), cell=1., height=3., max_reflections=0, floor_ceiling_order=0,
                backend="torch", use_numba=False, device="cpu")
    source = (1.2, 3.5, 1.55)
    mic = np.array([54.526, 5.362, .73])
    images = np.array([[1.2, 3.5, z] for z in (1.55, -1.55, 4.45)])
    distance = np.linalg.norm(images - mic, axis=1)
    f = np.array([717.25, 1420.2, 4103.7, 7600.])
    k = 2 * np.pi * f / C_SOUND
    expected = (np.exp(-1j * distance[:, None] * k) / distance[:, None]).sum(0)
    h = room.transfer(source, [mic], f, lmax=57., dtype=torch.float32)
    np.testing.assert_allclose(h[0], expected, atol=2e-8, rtol=0)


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


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_omit_floor_and_ceiling(backend):
    if backend == "torch":
        pytest.importorskip("torch")
    room = Room(box(30, 30), height=3., backend=backend, device="cpu", double_diffraction="utd",
                floor_ceiling_order=None, max_reflections=0, use_numba=False)
    src = np.array([1.1, 1.2, 2.8])
    mics = np.array([[2.1, 2.2, .2], [4., 1., 1.2]])
    f = np.array([100., 500., 1000.])
    distance = np.linalg.norm(mics - src, axis=1)[:, None]
    expected = np.exp(-2j * np.pi * f * distance / C_SOUND) / distance
    paths = room.prepare(src, mics)
    np.testing.assert_allclose(paths.transfer(f, channel_batch=2), expected, atol=1e-12)
    np.testing.assert_allclose(sum(row["transfer"] for row in paths.path_transfers(f)), expected, atol=1e-12)
    h = room.rir(src, mics, fs=16000, duration=.02)
    np.testing.assert_equal(np.argmax(abs(h), axis=1), np.rint(distance[:, 0] * 16000 / C_SOUND))


@pytest.mark.parametrize("order", [False, True, np.bool_(False), -1, .5, np.nan])
def test_invalid_image_order(order):
    with pytest.raises(ValueError, match="floor_ceiling_order"):
        presets.resolve("fast", floor_ceiling_order=order)


def test_rir_without_images_is_independent_of_room_height():
    src = (4.5, 4.5, 1.3)
    mic = (5.5, 4.5, .6)
    kwargs = dict(fs=8000, duration=.005, lmax=np.inf, fmin=0)
    signals = []
    for height in (2.5, 5.):
        room = Room(np.zeros((20, 20)), cell=.5, height=height, max_length=2., max_reflections=0,
                    backend="numpy", double_diffraction="utd", floor_ceiling_order=None, use_numba=False)
        with pytest.warns(UserWarning, match="early response is silent"):
            assert not room.rir(src, mic, fmax=60, **kwargs).any()
        h = room.rir(src, mic, fmax=500, **kwargs)
        assert h.any()
        np.testing.assert_array_equal(room.rirs([src], [mic], fmax=500, **kwargs)[0], h)
        signals.append(h)
    np.testing.assert_array_equal(*signals)


def test_unequal_heights_without_images():
    room = Room(np.zeros((20, 20)), cell=.5, height=5., max_length=2., max_reflections=0,
                backend="numpy", double_diffraction="utd", floor_ceiling_order=None, use_numba=False)
    sources = [(4.5, 4.5, 1.3), (4.5, 4.5, 4.8)]
    mics = [(5.5, 4.5, .6), (5.5, 4.5, 4.1)]
    kwargs = dict(fs=8000, duration=.005, lmax=np.inf, fmax=500)
    expected = np.array([[room.rir(s, m, **kwargs)[0] for m in mics] for s in sources])
    np.testing.assert_array_equal(room.rirs(sources, mics, **kwargs), expected)
    parts, paths = room.rir(sources[0], mics, components=True, return_paths=True, **kwargs)
    np.testing.assert_array_equal(sum(parts.values()), expected[0])
    assert paths.array_paths()
    with pytest.warns(UserWarning, match="early response is silent"):
        short = room.rirs(sources, mics, fs=8000, duration=.005, lmax=np.inf, fmin=0, fmax=60)
    assert not short[0, 0].any() and short[1, 0].any()


def test_doorway_without_floor_and_ceiling():
    pytest.importorskip("torch")
    occ = np.zeros((60, 60))
    occ[29, :27] = occ[29, 32:] = 1
    options = dict(device="cpu", cell=.2, xi=18., double_diffraction="btm", max_reflections=1,
                   diffraction_reflections=0, btm_span=.9, btm_margin=0., third_order=False,
                   fourth_order=False, use_numba=False)

    def transfer(height, z, order):
        room = Room(occ, height=height, floor_ceiling_order=order, **options)
        paths = room.prepare((4.5, 4.5, z), [(3., 7.6, z), (6., 7.6, z)], lmax=7.2)
        return paths.transfer([130., 415.], components=True, channel_batch=2)

    # In the taller room the shortest floor and ceiling reflections exceed the length limit.
    reference = transfer(10., 5., 0)
    actual = transfer(2.5, 1.4, None)
    assert np.linalg.norm(reference["d2"]) > 0.
    for kind in reference:
        np.testing.assert_allclose(actual[kind], reference[kind], atol=1e-12)


@pytest.mark.parametrize("speed", [0, -1, np.nan, np.inf, None, "343", True, [343], 343 + 1j])
def test_invalid_sound_speed(speed):
    with pytest.raises(ValueError, match="sound_speed"):
        Room(box(8, 8), backend="numpy", double_diffraction="utd", sound_speed=speed)


def test_room_sound_speed():
    grid = box(60, 60)
    options = dict(backend="numpy", double_diffraction="utd", max_reflections=0, floor_ceiling_order=0)
    ref = Room(grid, **options)
    speed = 346.98
    room = Room(grid, sound_speed=speed, **options)
    src, mic = (2., 2., 1.), (5., 2., 1.)
    f = np.array([100., 500., 1500.])
    assert ref.sound_speed == C_SOUND and room.sound_speed == speed
    arrival = room.first_arrival(src, mic)
    assert arrival["length"] == ref.first_arrival(src, mic)["length"] == 3.
    assert arrival["model_delay"] == arrival["delay"] == 3 / speed
    assert room._rir_limit(.01, None) == speed * .01
    for p in room.path_geometry(src, mic):
        assert p["delay"] == pytest.approx(p["length"] / speed)
    for p in room.array_paths(src, [mic]):
        np.testing.assert_allclose(p["delay"], p["length"] / speed)
    np.testing.assert_allclose(room.transfer(src, mic, f), ref.transfer(src, mic, f * C_SOUND / speed), atol=1e-13)
    assert np.argmax(abs(room.rir(src, mic, fs=48000, duration=.02)[0])) == round(3 / speed * 48000)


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


@pytest.mark.parametrize("limit", [7.7, math.inf])
def test_late_path_does_not_wrap(limit):
    room = Room(np.zeros((12, 12)), cell=1., height=2.5, use_numba=False,
                backend="numpy", double_diffraction="utd", max_reflections=0)
    src, mic = (2., 6., 1.25), (9.5, 6., 1.25)
    kw = dict(fs=16000, fmax=2000, lmax=limit)
    full = room.rir(src, mic, duration=.1, **kw)
    early, paths = room.rir(src, mic, duration=.01, return_paths=True, **kw)
    direct = round(7.5 / C_SOUND * kw["fs"])
    assert np.argmax(np.abs(full[0, :direct + 8])) == direct
    assert np.max(np.abs(early)) < .01 * abs(full[0, direct])
    assert paths.array_paths()
    np.testing.assert_allclose(room.rirs([src], [mic], duration=.01, **kw)[0], early)


@pytest.mark.parametrize("source,mic,cell,length", [
    ((.2, 1., 1.), (2.2, 1., 1.), .2, 2.),
    ((2., 2., 1.), (2., 2.1, 2.7), 1., None),
])
def test_direct_path_at_inclusive_limit(source, mic, cell, length):
    room = Room(np.zeros((20, 30)), cell=cell, height=4., backend="numpy",
                double_diffraction="utd", use_numba=False)
    if length is None:
        length = room.first_arrival(source, mic)["length"]
    assert room.first_arrival(source, mic, lmax=length)["modelled"]
    expected = np.exp(-2j * np.pi * 200 * length / room.sound_speed) / length
    h = room.transfer(source, [mic], [200.], lmax=length)
    np.testing.assert_allclose(h, expected, atol=1e-13)
    paths = room.prepare(source, [mic], lmax=length)
    np.testing.assert_allclose(paths.transfer([200.]), expected, atol=1e-13)
    assert len(room.path_geometry(source, mic, lmax=length)) == 1
    assert not room.transfer(source, [mic], [200.], lmax=length - 1e-9).any()
    for ulps in range(-12, 2):
        limit = length + ulps * math.ulp(12.)
        included = room.first_arrival(source, mic, lmax=limit)["modelled"]
        assert included == bool(room.path_geometry(source, mic, lmax=limit))
        assert included == room.transfer(source, [mic], [200.], lmax=limit).any()


def test_grazing_incidence_after_rotation():
    occ = np.zeros((24, 24), np.uint8)
    occ[9:11, :10] = occ[9:11, 14:] = 1
    source, mic = (2.5, 1., 4.), (2.5, 3.5, 4.)

    def pressure(yaw, origin):
        room = Room(occ, cell=.25, height=8., yaw=yaw, origin=origin, max_reflections=0,
                    diffraction_reflections=0, floor_ceiling_order=0, backend="numpy",
                    double_diffraction="utd", use_numba=False)
        c, s = np.cos(yaw), np.sin(yaw)
        a, b = np.array([source, mic]) @ [[c, s, 0], [-s, c, 0], [0, 0, 1]] + [*origin, 0.]
        assert room.line_of_sight(a, b)
        np.testing.assert_array_equal(room.visibility_intervals(a, b), [[0., 1.]])
        return room.transfer(a, [b], [200., 700.], lmax=3.93, components=True)

    reference = pressure(0., (0., 0.))
    assert reference["d1"].any() and reference["d2"].any()
    for yaw in (-.7, .52):
        rotated = pressure(yaw, (7., -3.))
        for kind in reference:
            np.testing.assert_allclose(rotated[kind], reference[kind], atol=1e-12, rtol=1e-12)
    for yaw, origin in ((-1.697, (5e5, 9e6)), (1.376, (5e5, 1e6))):
        rotated = pressure(yaw, origin)
        for kind in reference:
            np.testing.assert_allclose(rotated[kind], reference[kind], atol=1e-8, rtol=1e-8)


def test_grazing_path_at_distant_origin():
    occ = np.zeros((40, 24), np.uint8)
    occ[:6, 9:11] = 1
    options = dict(height=8., max_reflections=0, floor_ceiling_order=0, diffraction_reflections=0,
                   double_diffraction="utd", backend="numpy", use_numba=False)
    origin = (5e5, 9e6)
    a, b = np.array([[.8, 1.2, 4.], [2.8, 1.2, 4.]])
    s, m = a + [*origin, 0.], b + [*origin, 0.]
    room = Room(occ, cell=.2, origin=origin, **options)
    ref = Room(occ, cell=.2, **options)
    assert room.line_of_sight(s, m)
    np.testing.assert_array_equal(room.visibility_intervals(s, m), [[0., 1.]])
    np.testing.assert_allclose(room.transfer(s, [m], [200.], lmax=2.01),
                               ref.transfer(a, [b], [200.], lmax=2.01), atol=1e-9)

    occ = np.zeros((24, 24), np.uint8)
    occ[9:11, :10] = occ[9:11, 14:] = 1
    angle = -1.697
    room = Room(occ, cell=.25, origin=origin, yaw=angle, **options)
    c, s = np.cos(angle), np.sin(angle)
    a, b = np.array([[2.125, 1.5], [2.875, 3.]]) @ [[c, s], [-s, c]] + origin
    assert room.line_of_sight(a, b)
    np.testing.assert_array_equal(room.visibility_intervals([a, a], [b, b]), [[0., 1.]])


def test_arrival_length_limit():
    room = Room(np.zeros((10, 25)), cell=1., backend="numpy", double_diffraction="utd", use_numba=False)
    src = (1., 1., 1.4)
    for x in (16.98, 17.1):
        array = MicArray([(x, 1., .2)])
        mic = array.centre_xyz
        np.testing.assert_array_equal(mic[:2], array.centre)
        fa = room.first_arrival(src, mic)
        assert fa["length"] > 16. and not fa["modelled"]
        assert not room.transfer(src, array, [500.]).any()
        for limit in (20., math.inf):
            arrival = room.first_arrival(src, mic, lmax=limit)
            assert arrival["length"] == fa["length"]
            assert arrival["modelled"] == bool(room.transfer(src, array, [500.], lmax=limit).any())
        assert room.first_arrival(src, mic, lmax=20.)["modelled"]
    with pytest.raises(ValueError, match="lmax"):
        room.first_arrival(src, mic, lmax=0.)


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
    fixed = Room(box(10, 10), preset="fast", device="cpu", max_length=4.0, btm_grid_hz=8000)
    with pytest.warns(UserWarning, match="btm_grid_hz .*8000 Hz"):
        fixed.rir(src, mic, fs=16000, duration=0.01)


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


def test_arrivals_by_channel():
    room = Room(np.zeros((8, 8)), cell=1., sound_speed=340., backend="numpy",
                double_diffraction="utd", use_numba=False)
    src = (1., 2., 1.)
    array = MicArray([(5., 2., 1.), (3., 2., 1.), (4., 2., 1.)])
    results = room.first_arrivals(src, array, lmax=3., return_path=True)
    assert [a["status"] for a in results] == ["beyond_limit", "included", "included"]
    assert [a["model_in_window"] for a in results] == [False, True, True]
    np.testing.assert_allclose([a["time_margin"] for a in results], [-1. / 340., 1. / 340., 0.])
    for a, p in zip(results, array.positions):
        np.testing.assert_allclose(a["points"], [src, p])
    window = room.first_arrivals(src, array.positions, duration=3. / 340.)
    assert [a["status"] for a in window] == ["outside_window", "included", "outside_window"]
    assert window[-1]["modelled"] and not window[-1]["model_in_window"]
    np.testing.assert_allclose([a["time_margin"] for a in window], [a["time_margin"] for a in results])
    boundary, = room.first_arrivals(src, (1.4, 2., 1.), duration=.4 / 340.)
    assert boundary["status"] == "outside_window" and not boundary["model_in_window"]
    assert boundary["time_margin"] == 0.
    with pytest.raises(ValueError, match="first_arrivals"):
        room.first_arrival(src, array)
    for option in [dict(duration=np.nan), dict(duration=0.), dict(lmax=-1.)]:
        with pytest.raises(ValueError):
            room.first_arrivals(src, array, **option)


def test_first_arrival():
    occ = l_room()[1:-1, 1:-1].copy()          # Padding shifts the grid origin
    room = Room(occ, origin=(5.0, -2.0), preset="fast", double_diffraction="utd", backend="numpy", max_length=8.0)
    corner = room.corners[0]
    src = np.array([corner[0] + 1.3, corner[1] - 1.2, 1.2])
    mic = np.array([corner[0] - 1.2, corner[1] + 1.3, 0.4])
    fa = room.first_arrival(src, mic, return_path=True)
    np.testing.assert_allclose(fa["points"][[0, -1]], [src, mic])
    np.testing.assert_allclose(fa["points"][1, :2], corner)
    assert fa["events"] == (("corner", 0),)
    assert np.linalg.norm(np.diff(fa["points"], axis=0), axis=1).sum() == pytest.approx(fa["length"])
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


def test_first_arrival_without_compiled_visibility(monkeypatch):
    def unexpected(*args):
        pytest.fail("compiled visibility used by Python path search")

    for name in ("clear_seg", "visible_corners"):
        monkeypatch.setattr(diffractroom._numba_paths, name, unexpected, raising=False)
    occ = np.zeros((20, 20))
    occ[:15, 10] = 1
    room = Room(occ, cell=.2, use_numba=False, max_reflections=0, diffraction_reflections=0,
                double_diffraction="utd", backend="numpy")
    src, mic = (1., 1., 1.4), (3.2, 1., 1.4)
    arrival = room.first_arrival(src, mic)
    assert arrival["corners"] == 2 and arrival["modelled"]
    expected = 2 * np.sqrt(5) + .2
    assert arrival["length"] == pytest.approx(expected)
    left, right, _ = room.model._corner_bounds(room.to_grid(src)[:2], room.to_grid(mic)[:2])
    np.testing.assert_allclose(left + right, expected)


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
    assert fa["model_length"] == pytest.approx(fa["length"])
    assert fa["model_delay"] == pytest.approx(fa["delay"])
    assert fa["length"] == pytest.approx(math.hypot(L, 1.2), abs=1e-12)
    assert fa["azimuth"] == pytest.approx(math.degrees(math.atan2(c2[1] - b[1], c2[0] - b[0])), abs=1e-9)
    assert room.geometry.shortest_path(a, (1.0, 2.0)) == (1.0, [])
    limited = room.first_arrival((*a, 1.4), (*b, 0.2), lmax=1., return_path=True)
    assert not limited["modelled"]
    assert limited["model_length"] is limited["model_delay"] is None
    unchecked = room.first_arrival((*a, 1.4), (*b, 0.2), check_model=False)
    assert not {"modelled", "model_delay", "model_length"}.intersection(unchecked)
    np.testing.assert_allclose(limited["points"][:, :2], [a, c1, c2, b])
    assert limited["events"] == tuple(("corner", i) for i in chain)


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


@pytest.mark.parametrize("use_numba", [False, True])
@pytest.mark.parametrize("mic, bounces", [
    ((8., 1.), [(4., 1.), (6., 5.)]),
    ((9., 1.4), [(4., 1.), (6., 5.), (8.4, .2)]),
])
def test_reflection_at_two_door_ends(use_numba, mic, bounces):
    if use_numba and not numba_available():
        pytest.skip("numba is not installed")
    finder = PathFinder(Geometry(two_doors()), len(bounces), use_numba=use_numba)
    a, b = np.array([2., 5.]), np.array(mic)
    length = sum(math.dist(x, y) for x, y in zip([a, *bounces], [*bounces, b], strict=True))
    for start, end in ((a, b), (b, a)):
        paths = finder.legs(start, end)
        leg, = [p for p in paths if math.isclose(p.length, length)]
        assert leg.weight == .25
        _, points, _ = finder._trace(start, end, leg.walls)
        np.testing.assert_allclose(points[1:-1], bounces if start is a else bounces[::-1])
        for dy in (-1e-5, 1e-5):
            assert all(p.walls != leg.walls for p in finder.legs(start, end + [0., dy]))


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

def five_bends():
    occ = np.zeros((25, 36), np.uint8)
    occ[:16, [8, 26]] = 1
    occ[8:, 17] = 1
    return occ, (.9, 1.3, 1.5), (6.5, 3.7, .3)


def test_directional_fifth_order_batch():
    pytest.importorskip("torch")
    occ, s, m = five_bends()
    room = Room(occ, device="cpu", max_reflections=0, diffraction_reflections=0, floor_ceiling_order=1,
                btm_span=.5, btm_ppw=4., use_numba=False, shortest_fifth=True)
    mics = [m, (.5, .5, .3), (6.6, 3.8, .3)]
    pattern = diffractroom.cardioid([1., 1., .3])
    f = [0., 200., 550., 1000.]
    kw = dict(components=True, receiver_directivity=pattern)
    ref = room.transfer(s, mics, f, lmax=10., **kw)["d5"]
    assert ref[0].any() and not ref[1].any() and ref[2].any()
    paths = room.prepare(s, mics, lmax=10.)
    result = paths.transfer(f, channel_batch=3, block_size=2, **kw)
    np.testing.assert_allclose(result["d5"], ref, rtol=1e-10, atol=1e-13)


def test_repeated_fifth_order_channel_uses_the_same_bins():
    pytest.importorskip("torch")
    occ, s, m = five_bends()
    room = Room(occ, device="cpu", max_reflections=0, diffraction_reflections=0, floor_ceiling_order=1,
                btm_span=.5, btm_ppw=4., use_numba=False, shortest_fifth=True)
    plan = room.prepare(s, [m, (6.6, 3.8, .3), m, (.5, .5, .3)], lmax=10.)
    f = [670., 170., 850., 435.]
    work = plan.estimate(f, channel_batch=4)
    distinct = room.prepare(s, [m, (6.6, 3.8, .3), (.5, .5, .3)], lmax=10.)
    size = distinct.estimate(f, channel_batch=4)["bin_cache_bytes"]
    assert work["bin_cache_bytes"] == size
    ref = distinct.transfer(f)
    for budget, batches in ((size, 1), (size - 1, 2)):
        h, stats = plan.transfer(f, channel_batch=4, block_size=2, cache_bytes=budget, profile=True)
        assert stats["channel_batches"] == batches
        assert stats["cache_hits"] > 0
        assert stats["integration"]["btm2"]["points"] == work["integration"]["btm2"]["points"]
        np.testing.assert_allclose(h, ref[[0, 1, 0, 2]], atol=1e-14)


def test_shortest_fifth_is_optional():
    occ, s, m = five_bends()
    with pytest.raises(ValueError, match="shortest_fifth"):
        Room(occ, shortest_fifth=True, double_diffraction="utd")
    with pytest.raises(ValueError, match="boolean"):
        Room(occ, shortest_fifth="false")
    pytest.importorskip("torch")
    kw = dict(device="cpu", max_reflections=0, diffraction_reflections=0, use_numba=False)
    base = Room(occ, **kw)
    shortest = base.first_arrival(s, m)
    assert shortest["kind"] == "d5" and not shortest["modelled"]
    assert "d5" not in base.paths(s, m)
    room = Room(occ, shortest_fifth=True, **kw)
    length = shortest["length"]
    assert room.first_arrival(s, m, lmax=length)["modelled"]
    assert not room.first_arrival(s, m, lmax=length - .01)["modelled"]
    path, = room.path_geometry(s, m, lmax=length)
    assert path["kind"] == "d5" and len(path["events"]) == 5
    assert path["length"] == pytest.approx(length)
    assert not room.path_geometry(s, m, lmax=length - .01)
    assert not room.paths(s, (6.5, 1., .3))["d5"]
    assert not room.paths(s, (4.5, 1., .3))["d5"]


@pytest.mark.parametrize("xi", [None, 18.])
def test_shortest_fifth_reciprocity_and_components(xi):
    pytest.importorskip("torch")
    occ, s, m = five_bends()
    kw = dict(device="cpu", xi=xi, max_reflections=0, diffraction_reflections=0, floor_ceiling_order=1,
              btm_span=1., btm_ppw=5., use_numba=False, shortest_fifth=True)
    room = Room(occ, **kw)
    f = np.array([0., 200., 550., 1000.])
    mics = [m, (6.6, 3.8, .3), (.5, .5, .3)]
    plan = room.prepare(s, mics, lmax=10.)
    parts = plan.transfer(f, components=True, block_size=2, channel_batch=3)
    ref = room.transfer(s, mics, f, lmax=10., components=True)
    for key in ref:
        np.testing.assert_allclose(parts[key], ref[key], rtol=1e-9, atol=1e-13)
    d5 = ref["d5"]
    assert np.all(np.abs(d5[:2, 1:]) > 0) and not d5[:, 0].any() and not d5[2].any()
    by_path = [p for p in plan.path_transfers(f) if p["kind"] == "d5"]
    np.testing.assert_allclose(sum(p["transfer"] for p in by_path), d5, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(room.transfer(m, [s], f, lmax=10.), d5[:1], rtol=1e-9, atol=1e-13)
    grid = room.transfer_grid(s, [m[0]], [m[1]], m[2], f, lmax=10., components=True)
    np.testing.assert_allclose(grid["d5"][0], d5[:1], rtol=1e-10, atol=1e-13)
    ir = room.rir(s, [m], fs=4000, duration=.04, fmax=1000, components=True, lmax=10.)
    assert np.any(ir["d5"]) and np.isfinite(ir["d5"]).all()
    if xi is None:
        other = Room(occ, sound_speed=350., **kw)
        scaled = other.transfer(s, [m], f * (350. / 343.), lmax=10.)
        np.testing.assert_allclose(scaled, d5[:1], rtol=1e-8, atol=1e-12)


def test_shortest_only_keeps_the_selected_path_and_its_height_images():
    pytest.importorskip("torch")
    src, rec = (2., 5., 1.4), (8., 1., .2)
    f = np.array([200., 500., 1000.])
    kwargs = dict(device="cpu", max_reflections=0, diffraction_reflections=0, use_numba=False)
    full = Room(two_doors(), **kwargs)
    room = Room(two_doors(), shortest_only=True, **kwargs)
    first = full.first_arrival(src, rec, return_path=True)
    expected = next(p for p in full.path_transfers(src, [rec], f) if p["events"] == first["events"])
    plan = room.prepare(src, [rec, rec], reuse=True)
    assert len(plan.array_paths()) == 1
    actual = plan.transfer(f, channel_batch=2)
    np.testing.assert_allclose(actual, np.repeat(expected["transfer"], 2, axis=0), rtol=1e-8, atol=1e-10)
    disabled = Room(two_doors(), shortest_only=True, fourth_order=False, **kwargs)
    assert disabled.first_arrivals(src, rec)[0]["status"] == "no_model_path"
    assert not disabled.rir(src, rec, fs=4000, fmax=1000).any()


def test_first_arrival_skips_unrelated_paths(monkeypatch):
    opts = dict(backend="numpy", double_diffraction="utd", use_numba=False)
    room = Room(l_room(), **opts)
    src = (1., 3., 1.2)
    mics = [(1., 2., .3), (3., 1.8, .3)]
    monkeypatch.setattr(room, "_search", lambda *args: pytest.fail("unexpected reflection search"))
    assert [r["status"] for r in room.first_arrivals(src, mics)] == ["included", "included"]
    short = Room(l_room(), shortest_only=True, **opts)
    assert [p["kind"] for p in short.array_paths(src, mics)] == ["spec", "d1"]
    h = short.rir(src, mics, fs=4000, duration=.04, fmax=1000)
    assert np.all(np.any(h, axis=1))
    with pytest.raises(ValueError, match="shortest_only"):
        Room(l_room(), shortest_only="false", **opts)


@pytest.mark.parametrize("x, count", [(1.15, 3), (3.15, 4)])
def test_relative_spacing(x, count):
    pytest.importorskip("torch")
    occ = box(25, 25)
    occ[[10, 16]] = 1
    occ[10, 14:19] = occ[16, 5:10] = 0
    kw = dict(height=2.4, origin=(-.2, -.2), device="cpu", use_numba=False,
              max_reflections=0, diffraction_reflections=0, floor_ceiling_order=None)
    s, m = (1.05, .75, 1.35), (x, 4.15, .45)
    full = Room(occ, third_order_pairs="relative", **kw)
    arrival = full.first_arrival(s, m, return_path=True)
    assert arrival["corners"] == count and arrival["modelled"]
    limit = arrival["length"] + .01
    short = Room(occ, shortest_only=True, third_order_pairs="relative", **kw)
    assert short.first_arrival(m, s, lmax=limit)["modelled"]
    assert not Room(occ, **kw).first_arrival(s, m, lmax=limit)["modelled"]
    f = [200., 750., 1500.]
    h = short.transfer(s, m, f, lmax=limit)
    paths = full.path_transfers(s, m, f, lmax=limit)
    match, = [p for p in paths if p["events"] == arrival["events"]]
    assert np.isfinite(h).all() and np.all(abs(h) > 0)
    np.testing.assert_allclose(h, match["transfer"], rtol=1e-8, atol=1e-10)
    if count == 3:
        triples = Room(occ, third_order_pairs="relative", close_triples=True, **kw)
        rows = triples.paths(s, m)["d3"]
        ids = tuple(index for _, index in arrival["events"])
        assert [tag for tag, chain, _ in rows if chain == ids] == [3]


def test_relative_spacing_next_to_a_distant_corner():
    pytest.importorskip("torch")
    occ = box(40, 20)
    occ[:16, 11] = occ[15, 11:35] = occ[9:16, 34] = 1
    s, m = (1.3, 1.3, 1.4), (6.3, 1.9, .2)
    options = dict(device="cpu", use_numba=False, max_reflections=0, diffraction_reflections=0,
                   floor_ceiling_order=None, third_order_pairs="relative")
    full = Room(occ, **options)
    short = Room(occ, shortest_only=True, **options)
    triple = Room(occ, close_triples=True, **options)
    pair = Room(occ, close_triples=True, third_order=False, **options)
    disabled = Room(occ, close_triples=True, third_order=False, **dict(options, third_order_pairs="close"))
    for a, b, tag, grouped in [(s, m, "CCP", "CT"), (m, s, "PCC", "TC")]:
        arrival = full.first_arrival(a, b, return_path=True)
        assert arrival["corners"] == 4 and arrival["modelled"]
        ids = tuple(index for _, index in arrival["events"])
        assert not disabled.first_arrival(a, b)["modelled"]
        for room, pattern in [(full, tag), (short, tag), (triple, grouped), (pair, tag)]:
            rows = room.paths(a, b)["d4"]
            assert [kind for kind, chain, _ in rows if chain == ids] == [pattern]


def test_shared_legs_at_four_corners(monkeypatch):
    pytest.importorskip("torch")
    room = Room(two_doors(), device="cpu", fourth_order=True, third_order_far=2., third_order_pairs="face")
    paths = room.paths((2., 5., 1.4), (8., 1., .2))["d4"]
    corners = room.model.g.corners
    expected = [[(corners[c].phi(*legs[i].virt_a), corners[c].phi(*legs[i + 1].virt_b))
                 for i, c in enumerate(chain)] for _, chain, legs in paths]
    cls = type(corners[0])
    phi = cls.phi
    calls = 0

    def count(self, *args):
        nonlocal calls
        calls += 1
        return phi(self, *args)

    monkeypatch.setattr(cls, "phi", count)
    np.testing.assert_array_equal(room.model._fourth_angles(paths), expected)
    assert 0 < calls < len(paths) * 8


def test_fourth_order_two_doors():
    pytest.importorskip("torch")
    src, rec = (2.0, 5.0, 1.4), (8.0, 1.0, 0.2)
    kw = dict(preset="fast", device="cpu", third_order_far=2.0, third_order_pairs="face")
    off = Room(two_doors(), fourth_order=False, **kw)
    fa = off.first_arrival(src, rec)
    assert fa["corners"] == 4 and not fa["modelled"]
    later = off.path_geometry(src, rec, limit=1)[0]
    assert fa["model_length"] == pytest.approx(later["length"])
    assert fa["model_delay"] == pytest.approx(later["length"] / C_SOUND)
    assert fa["model_delay"] > fa["delay"]
    cut = off.first_arrival(src, rec, lmax=(fa["model_length"] + fa["length"]) / 2)
    assert cut["model_delay"] is cut["model_length"] is None
    limit = (fa["model_length"] + fa["length"]) / 2
    assert off.first_arrivals(src, rec, lmax=limit)[0]["status"] == "no_model_path"
    late, = off.first_arrivals(src, rec, duration=limit / C_SOUND, lmax=20.)
    assert late["status"] == "later" and not late["model_in_window"]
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


@pytest.mark.parametrize("compiled", [False, True])
def test_reflection_at_wall_end_tolerance(compiled):
    if compiled and not numba_available():
        pytest.skip("Numba unavailable")
    occ = np.zeros((60, 60))
    occ[30:, 30:] = 1
    room = Room(occ, cell=.2, height=3., use_numba=compiled, backend="numpy", double_diffraction="utd",
                max_reflections=1, diffraction_reflections=0, floor_ceiling_order=None)
    for angle, p, q in ((30., 2., .25), (.25, 1., 1.)):
        theta = np.deg2rad(angle)
        src = (6 + p * np.cos(theta), 6 - p * np.sin(theta), 1.4)
        for sign in (-1, 1):
            offset = sign * 1e-7 * (p + q) / (p * q)
            phi = theta + offset
            mic = (6 - q * np.cos(phi), 6 - q * np.sin(phi), 1.4)
            for a, b in ((src, mic), (mic, src)):
                legs = [leg for leg in room.paths(a, b)["spec"] if leg.walls and leg.length < p + q + .1]
                assert [leg.weight for leg in legs] == [.5]


@pytest.mark.parametrize("compiled", [False, True])
def test_grazing_reflection_counts_a_wall_end_once(compiled):
    if compiled and not numba_available():
        pytest.skip("Numba unavailable")
    occ = np.zeros((40, 40))
    occ[20:, 20:] = 1
    r = Room(occ, cell=.2, height=3.2, use_numba=compiled, backend="numpy", double_diffraction="utd")
    source = [3.9, 5.8, 1.6]
    offset = np.array([-.3, -.15, 0., .15, .3]) * 1e-6
    mics = [np.array([3.9 + d, 2.2, 1.6]) for d in offset]
    for mic in mics[1:-1]:
        for a, b in [(source, mic), (mic, source)]:
            spec = [leg for leg in r.paths(a, b)["spec"] if leg.length < 3.8 and leg.walls]
            assert [leg.weight for leg in spec] == [.5]
    h = r.transfer(source, np.array(mics), [500., 1000., 1500.], lmax=3.8)
    np.testing.assert_allclose(h, np.broadcast_to(h[2], h.shape), atol=1e-6)


@pytest.mark.parametrize("xi", [None, 18.])
@pytest.mark.parametrize("x", [14.99, 15.01], ids=["reflection", "shadow"])
def test_microphone_close_to_diffraction_edge(xi, x):
    occ = np.zeros((30, 30))
    occ[15:, 15:] = 1
    r = Room(occ, cell=1., height=24., xi=xi, wall_reflection="spherical",
             backend="numpy", double_diffraction="utd")
    source = [14., 16., 4.]
    mics = np.tile([x, 14.99, 4.], (7, 1))
    mics[:, 0] += np.arange(-3, 4) * 5e-8
    h = r.transfer(source, mics, np.arange(200., 1701., 25.), lmax=4., channel_batch=7)
    assert np.max(np.linalg.norm(h - h[3], axis=1)) < 1e-5 * np.linalg.norm(h[3])


@pytest.mark.parametrize("xi", [None, 12.])
@pytest.mark.parametrize("order,per_leg,x,y,limit", [
    (0, 0, .4, 3.8, .95), (0, 0, .8, 3.8, .95), (1, 0, .8, 3.9, 1.2),
    (2, 1, .4, 3.5, 2.05), (3, 1, .4, 3.95, 1.95), (4, 3, .3, 3.82, 3.05),
])
def test_single_edge_order_at_shadow_and_reflection_boundaries(xi, order, per_leg, x, y, limit):
    occ = np.zeros((40, 20))
    occ[20:, 3:] = 1
    r = Room(occ, cell=.2, height=3.4, xi=xi, wall_reflection="spherical", match_reflection_order=True,
             max_reflections=order, diffraction_reflections=per_leg, backend="numpy", double_diffraction="utd")
    source = [.2, 4.4, 1.7]
    mics = np.array([[x, y + d, 1.7] for d in (-1e-6, 0., 1e-6)])
    h = r.transfer(source, mics, np.arange(200., 1800., 100.), lmax=limit, channel_batch=3)
    assert np.linalg.norm(h[2] - h[0]) < 5e-5 * np.linalg.norm(h[1])
    np.testing.assert_allclose((h[0] + h[2]) / 2, h[1], atol=2e-7)


@pytest.mark.parametrize("kernel", ["torch", "numba"])
def test_btm2_reflected_terms(kernel):
    torch = pytest.importorskip("torch")
    if kernel == "numba":
        pytest.importorskip("numba")
    f = np.array([400., 800.])
    # At zero incidence each direct term equals its reflected counterpart.
    row = [1., .15, 1.2, 1.3, 1.4, 0., .7, 0., 1.3, 1.] + [1.] * 4
    items = np.tile(row, (4, 1))
    opts = dict(dtype=torch.float64, ppw=6, kernel=diffraction._btm_kernel(kernel, "cpu"))
    full = diffraction.btm2_batch(items[:1], f, .5, "cpu", **opts)
    assert np.linalg.norm(full) > 0
    order = np.arange(4)
    grouped = diffraction.btm2_weighted(items, f, .5, "cpu", None, face_order=order,
                                         channel_ends=np.arange(1, 5), chunk=2, **opts)
    np.testing.assert_allclose(grouped.numpy(), np.array([.25, .75, 1., 1.])[:, None] * full, atol=1e-12)

    # Each plane-wave reflection contributes half the face factor at zero incidence.
    faces = np.tile([.6, .6, .8, .8], (4, 1))
    grouped = diffraction.btm2_weighted(np.column_stack((items, faces)), f, .5, "cpu", None,
                                         face_order=order, channel_ends=np.arange(1, 5), **opts)
    scale = np.array([.7 * .6, 1. - .3 * .4, 1., 1.])
    np.testing.assert_allclose(grouped.numpy(), scale[:, None] * full, atol=1e-12)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("order", [None, 0, 1, 2])
def test_btm_pair_reciprocity(shared, order):
    pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    if shared:
        occ[20:, 3:5] = 1
        src, mic, limit = [.24, 4.55, 1.7], [1.4, 4.01, .65], 1.95
    else:
        occ[18:, :3] = 1
        occ[:21, 7:] = 1
        src, mic, limit = [.24, 3.5, 1.7], [1.8, 4.21, .65], 2.23
    room = Room(occ, cell=.2, height=3.4, xi=2., device="cpu", use_numba=False,
                max_reflections=4 if order is None else order, diffraction_reflections=0,
                floor_ceiling_order=None, match_reflection_order=order is not None)
    f = [90., 120., 250., 510., 1000., 1540.]

    def transfer(a, b):
        paths = room.path_transfers(a, [b], f, lmax=limit)
        assert len(paths) == 1 and paths[0]["kind"] == "d2"
        return paths[0]["transfer"][0]

    h = transfer(src, mic)
    assert np.max(np.abs(h)) > 1e-3
    # Reversal exchanges the inner and outer quadrature grids.
    assert np.max(np.abs(h - transfer(mic, src))) < 1e-3 * np.max(np.abs(h))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("order", [None, 1])
def test_hybrid_shadow_blend(shared, order):
    pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    if shared:
        occ[20:, 3:5] = 1
        src, edge, angle, limit = [.24, 4.55, 1.7], (1., 4.), 0., 1.95
    else:
        occ[18:, :3] = 1
        occ[:21, 7:] = 1
        src, edge, angle, limit = [.24, 3.5, 1.7], (1.4, 4.2), np.arctan2(.6, .8), 2.23
    f = [90., 120., 250., 510., 1000., 1540.]
    offsets = np.array([-12., -5., -.0001, 0., .0001, 5., 12.])
    mics = np.tile([edge[0] + .4, edge[1], .65], (len(offsets), 1))
    mics[:, 1] += .4 * np.tan(angle + np.radians(offsets))

    def paths(mode, blend=False, array=mics):
        room = Room(occ, cell=.2, height=3.4, xi=2., device="cpu", use_numba=False, floor_ceiling_order=None,
                    third_order=False, fourth_order=False, match_reflection_order=order is not None,
                    max_reflections=4 if order is None else order, diffraction_reflections=0,
                    double_diffraction=mode, blend_shadow_boundaries=blend)
        return room.prepare(src, array, lmax=limit)

    blended = paths("hybrid", True)
    h, stats = blended.transfer(f, channel_batch=7, profile=True)
    assert stats["integration"] == blended.estimate(f, channel_batch=7)["integration"]
    assert paths("hybrid", True, mics[2:5]).estimate(f)["integration"]["btm2"]["points"] == 0
    assert np.max(np.abs(h[2] - h[4])) < 2e-5 * np.max(np.abs(h[3]))
    np.testing.assert_allclose(h, blended.transfer(f, block_size=2), atol=1e-11)
    btm = paths("btm").transfer(f)
    utd = paths("utd").transfer(f)
    t = np.array([1., 4 / 9, 0., 0., 0., 4 / 9, 1.])[:, None]
    w = t * t * (3 - 2 * t)
    np.testing.assert_allclose(h, w * btm + (1 - w) * utd, atol=1e-11)


def test_shadow_blend_requires_hybrid():
    for mode in ("utd", "btm"):
        with pytest.raises(ValueError, match="hybrid"):
            Room(l_room(), double_diffraction=mode, blend_shadow_boundaries=True)
    with pytest.raises(ValueError, match="boolean"):
        Room(l_room(), blend_shadow_boundaries=1)


@pytest.mark.parametrize("xi", [2., 18.])
def test_btm_pair_across_face_extension(xi):
    pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    occ[18:, :3] = 1
    occ[:21, 7:] = 1
    src = np.array([.24, 3.5, 1.7])
    mics = np.array([[1.4 + d, 4.47, .65] for d in (-1e-8, 0., 1e-8)])

    def response(plan, s, m):
        room = Room(plan, cell=.2, height=3.4, xi=xi, device="cpu", use_numba=False,
                    max_reflections=0, diffraction_reflections=0, floor_ceiling_order=0,
                    third_order=False, fourth_order=False)
        f = [90., 120., 250., 510., 1000., 1540.]
        return room.transfer(s, m, f, lmax=5., channel_batch=3, components=True)["d2"]

    # The paths stay visible on both sides of the vertical face at x = 1.4 m.
    h = response(occ, src, mics)
    transposed = response(occ.T, src[[1, 0, 2]], mics[:, [1, 0, 2]])
    peak = np.max(np.abs(h))
    assert peak > 1e-3
    assert np.max(np.abs(h - h[1])) < 1e-3 * peak
    assert np.max(np.abs(h - transposed)) < 1e-3 * peak


@pytest.mark.parametrize("order", [0, 1])
def test_doorway_at_face_extension(monkeypatch, order):
    torch = pytest.importorskip("torch")
    occ = np.zeros((60, 60))
    occ[29, :27] = occ[29, 32:] = 1
    room = Room(occ, cell=.2, height=2.5, device="cpu", xi=18., max_reflections=order,
                diffraction_reflections=0, match_reflection_order=True, double_diffraction="btm",
                btm_span=.9, btm_margin=0., btm_kernel="torch", third_order=False, fourth_order=False,
                floor_ceiling_order=1, use_numba=False)
    paths = room.prepare((4.5, 4.5, 1.4), [(3., 7.6, .2)], lmax=7.2)
    original = model.Model._btm_out

    def response(offset):
        def shift(self, incident, outgoing):
            angle = original(self, incident, outgoing)
            return np.where((outgoing == np.pi) & (angle != outgoing), np.pi + offset, angle)

        monkeypatch.setattr(model.Model, "_btm_out", shift)
        return paths.transfer([130., 415., 805., 1150.], components=True, dtype=torch.float64)["d2"]

    ref = response(1e-4)
    assert np.linalg.norm(ref) > 1e-4
    for offset in (1e-3, 1e-5):
        assert np.linalg.norm(response(offset) - ref) < .01 * np.linalg.norm(ref)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_shared_face_rigid_limit(order):
    torch = pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1

    def pair(xi):
        room = Room(occ, cell=.2, height=2.5, device="cpu", xi=xi, max_reflections=order,
                    diffraction_reflections=0, match_reflection_order=True, double_diffraction="btm",
                    btm_span=.9, btm_margin=0., btm_kernel="torch", third_order=False, fourth_order=False,
                    use_numba=False)
        paths = room.prepare((.24, 4.35, 1.45), [(1.4, 4.35, 1.95)], lmax=1.75)
        return paths.transfer([130., 415.], components=True, dtype=torch.float64)["d2"]

    rigid = pair(None)
    assert np.linalg.norm(rigid) > 1e-4
    np.testing.assert_allclose(pair(1e10), rigid, rtol=1e-5)


@pytest.mark.parametrize("method", ["utd", "hybrid"])
@pytest.mark.parametrize("xi, wave", [
    (18., [.582299 - .032835j, .578271 + .003375j, .578118 + .024042j]),
    (8., [.569876 - .033088j, .563311 - .000545j, .562498 + .018466j]),
])
def test_grazing_reflection_between_two_edges(method, xi, wave):
    if method == "hybrid":
        pytest.importorskip("torch")
    occ = np.zeros((120, 122))
    occ[60:, 59:63] = 1
    centre = np.array([.7625, .75, 1.25])
    source = centre + [.353125, -.009375, 0.]
    offsets = np.array([-.002, -.001, 0., .001, .002, .003])
    mics = centre + [-.328125, -.009375, 0.] + offsets[:, None] * [0., 1., 0.]
    f = np.array([1000., 2750., 4500.])
    options = dict(cell=.0125, xi=xi, height=2.5, max_reflections=1, diffraction_reflections=1,
                   floor_ceiling_order=None, third_order=False, fourth_order=False, use_numba=False,
                   btm_span=.62, btm_margin=0., device="cpu", double_diffraction=method,
                   backend="numpy" if method == "utd" else "torch")
    room = Room(occ, **options)
    parts = room.transfer(source, mics, f, lmax=1.16, channel_batch=len(mics), components=True)
    h = sum(parts.values())
    # Pressure relative to free field at zero offset, from 3D FDTD with a 1/480 m grid.
    length = np.linalg.norm(mics[2] - source)
    relative = h[2] * length * np.exp(2j * np.pi * f * length / room.sound_speed)
    np.testing.assert_allclose(relative, wave, rtol=.06, atol=0.)
    assert np.max(abs(np.diff(h, axis=0))) < .03
    swapped = room.transfer(mics[2], source, f, lmax=1.16, components=True)
    for key in ("spec", "d1"):
        np.testing.assert_allclose(parts[key][2], swapped[key][0], rtol=0., atol=1.e-11)
    # The inner and outer BTM grids exchange roles on reversal.
    tol = 1.e-3 if method == "hybrid" else 1.e-11
    np.testing.assert_allclose(parts["d2"][2], swapped["d2"][0], rtol=tol, atol=1.e-11)
    transposed = Room(occ.T, **options)
    axes = [1, 0, 2]
    other = transposed.transfer(source[axes], mics[:, axes], f, lmax=1.16, channel_batch=len(mics))
    np.testing.assert_allclose(h, other, atol=1.e-11)


@pytest.mark.parametrize("width, distance", [(.05, .01), (.05, .04), (.2, .16)])
def test_short_face_at_either_extension(width, distance):
    pytest.importorskip("torch")
    occ = np.zeros((144, 144))
    occ[72:, 72:72 + round(width / .0125)] = 1
    centre = np.array([.9, .9, 1.25])
    room = Room(occ, cell=.0125, xi=18., height=2.5, device="cpu", use_numba=False, max_reflections=1,
                diffraction_reflections=1, floor_ceiling_order=None, third_order=False, fourth_order=False,
                btm_span=.62, btm_margin=0.)
    source = centre + [width + .328125, -.009375, 0.]
    f = np.arange(1000., 4501., 250.)
    for side in (1, -1):
        mics = centre + [[-distance, -1.e-6, 0.], [-distance, 1.e-6, 0.]]
        src = source.copy()
        if side < 0:
            src[0] = 2 * centre[0] + width - source[0]
            mics[:, 0] = 2 * centre[0] + width - mics[:, 0]
        h = room.transfer(src, mics, f, lmax=1.16, channel_batch=2)
        step = np.linalg.norm(h[0] - h[1]) * np.linalg.norm(src - mics[0]) / np.sqrt(len(f))
        assert step < .022


@pytest.mark.parametrize("xi", [2., 18.])
def test_plane_reflection_away_from_the_boundary(xi):
    room = Room(l_room(), xi=xi, backend="numpy", double_diffraction="utd", use_numba=False)
    i = np.array([0])
    u, v = np.deg2rad([[20.], [60.]])
    a, b = np.array([2.]), np.array([9.])
    forward = room.model._single_faces(u, v, np.ones(1), i, a, b)
    reverse = room.model._single_faces(v, u, np.ones(1), i, b, a)
    np.testing.assert_allclose(forward, reverse, atol=1e-12, rtol=0.)
    c = np.sin([u, v])
    length = room.geometry.face_len[0, 0]
    weight = room.model.face_W(c, np.minimum(length, [a, b])).min(axis=0)
    mean = ((xi * c - 1) / (xi * c + 1)).mean(axis=0)
    np.testing.assert_allclose(forward[0], 1 + weight * (mean - 1), atol=1e-12, rtol=0.)


@pytest.mark.parametrize("reflection", ["plane", "spherical"])
@pytest.mark.parametrize("angle", [.25, .5, 2., 30.])
def test_single_edge_at_reflection_boundary(reflection, angle):
    occ = np.zeros((60, 60))
    occ[30:, 30:] = 1
    room = Room(occ, cell=.2, height=3., xi=18., wall_reflection=reflection, use_numba=False,
                max_reflections=1, diffraction_reflections=0, floor_ceiling_order=None,
                match_reflection_order=True, backend="numpy", double_diffraction="utd")
    theta = np.deg2rad(angle)
    src = (6 + np.cos(theta), 6 - np.sin(theta), 1.4)
    a = theta + np.deg2rad([-.0001, 0., .0001])
    mics = np.column_stack((6 - np.cos(a), 6 - np.sin(a), np.full(3, 1.4)))

    def response(s, m):
        return room.transfer(s, m, [130., 415., 805., 1150.], lmax=2.3, channel_batch=3)

    h = response(src, mics)
    # The reflected path disappears here. Its jump must cancel the change in the edge term.
    assert np.linalg.norm(np.diff(h, axis=0)) < 1e-4
    np.testing.assert_allclose(h[1], response(mics[1], src)[0], atol=1e-11)
    np.testing.assert_allclose(h, response((src[1], src[0], src[2]), mics[:, [1, 0, 2]]), atol=1e-11)


@pytest.mark.parametrize("reflection", ["plane", "spherical"])
@pytest.mark.parametrize("xi", [2., 18.])
def test_utd_shared_face_boundary(xi, reflection):
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    src = [.24, 4.55, 1.7]
    mics = [[1.4, 4. + dy, .65] for dy in (-1e-6, 0., 1e-6)]
    freqs = [100., 200., 540., 800., 1200., 1600.]
    for order in (0, 1, 2):
        room = Room(occ, cell=.2, height=3.4, xi=xi, use_numba=False, backend="numpy",
                    double_diffraction="utd", wall_reflection=reflection, floor_ceiling_order=0,
                    max_reflections=order, diffraction_reflections=order, match_reflection_order=True)
        # Only the single-edge path and its continuation along the shared face fit this length.
        paths = room.prepare(src, mics, lmax=1.95)
        parts = paths.transfer(freqs, components=True, channel_batch=3, block_size=4)
        assert np.max(abs(parts["d1"][0])) > .01
        assert not np.any(parts["d1"][2])
        h = sum(parts.values())
        assert np.max(abs(np.diff(h, axis=0))) < 1e-5 * np.max(abs(h))
        reverse = np.concatenate([room.transfer(m, src, freqs, lmax=1.95) for m in mics])
        np.testing.assert_allclose(h, reverse, atol=1e-12)
        rows = paths.path_transfers(freqs)
        np.testing.assert_allclose(h, sum(row["transfer"] for row in rows), atol=1e-12)


@pytest.mark.parametrize("reflection", ["plane", "spherical"])
@pytest.mark.parametrize("mode", ["utd", "hybrid"])
def test_offset_edges_at_shadow_boundary(mode, reflection):
    occ = np.zeros((70, 90))
    occ[30:, :30] = 1
    occ[:31, 47:] = 1
    opts = {"backend": "numpy"}
    if mode == "hybrid":
        pytest.importorskip("torch")
        opts = {"backend": "torch", "device": "cpu"}
    room = Room(occ, cell=.2, height=3., xi=18., use_numba=False, double_diffraction=mode,
                wall_reflection=reflection, **opts)
    src = [5.4, 5.97, 1.5]
    # The line through (6, 6) and (9.4, 6.2) separates the one-edge and two-edge regions.
    boundary = 6. + (11.9 - 6.) * .2 / 3.4
    mics = [[11.9, y, 1.1] for y in (6.24, boundary - 1e-6, boundary, boundary + 1e-6)]
    f = [130., 415., 805., 1150.]
    paths = room.prepare(src, mics, lmax=6.61)
    parts = paths.transfer(f, components=True, channel_batch=4, block_size=2)
    assert not np.any(parts["d1"][:2])
    assert np.max(abs(parts["d1"][-1])) > .05
    assert np.max(abs(parts["d2"][0])) > .01
    total = sum(parts.values())
    assert np.max(abs(np.diff(total[1:], axis=0))) < 1e-6
    reverse = np.concatenate([room.transfer(m, src, f, lmax=6.61) for m in mics])
    np.testing.assert_allclose(total, reverse, rtol=0., atol=1e-12)
    rows = paths.path_transfers(f)
    np.testing.assert_allclose(total, sum(r["transfer"] for r in rows), rtol=0., atol=1e-12)


def test_utd_shared_face_short_outer_legs():
    torch = pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    room = Room(occ, cell=.2, height=3.4, use_numba=False, double_diffraction="utd",
                backend="torch", device="cpu", max_reflections=0, diffraction_reflections=0)
    # Each outer leg is about 1e-5 of the middle leg.
    a = 4.05246e-6
    src = [.6 - .6 * a, 4. + .8 * a, 1.]
    mic = [1. + .6 * a, 4. + .8 * a, 1.]
    paths = room.prepare(src, mic, lmax=.9)

    def response(dtype):
        return paths.transfer(np.linspace(100., 6000., 257), components=True, dtype=dtype)["d2"]

    reference = response(torch.float64)
    assert np.max(abs(reference)) > .01
    np.testing.assert_allclose(response(torch.float32), reference, atol=2e-5 * np.max(abs(reference)), rtol=0.)


def test_short_wall_at_grazing_limit():
    occ = np.zeros((60, 60))
    occ[30:, 30:31] = 1
    room = Room(occ, cell=.2, height=3., xi=18., use_numba=False, floor_ceiling_order=None,
                max_reflections=1, diffraction_reflections=0, backend="numpy", double_diffraction="utd")
    theta = np.deg2rad(.0001)
    src = (6 + np.cos(theta), 6 - np.sin(theta), 1.4)

    def differences(step):
        offsets = np.array([-1 - step, -1 + step, 1 - step, 1 + step])
        angles = theta + 2e-7 * offsets
        mics = np.column_stack((6 - np.cos(angles), 6 - np.sin(angles), np.full(4, 1.4)))
        h = room.transfer(src, mics, [130., 415., 805., 1150.], lmax=3., channel_batch=4)
        return np.linalg.norm(h[::2] - h[1::2], axis=1)

    large, small = differences(.01), differences(.0001)
    assert max(large) < .001
    assert np.all(small < .02 * large)


@pytest.mark.parametrize("match", [False, True])
def test_grazing_incidence_at_an_absorbing_wall(match):
    occ = np.zeros((40, 20))
    occ[20:, 3:5] = 1
    f = [130., 415., 805., 1150.]
    # Both receivers are on the same side of the wall extension.
    src = (.24, 4.005, 1.45)
    mics = [(1.4, 4. - offset, 1.95) for offset in (1.e-6, .5e-6)]
    opts = dict(cell=.2, height=2.5, xi=18., max_reflections=1, diffraction_reflections=0,
                match_reflection_order=match, backend="numpy", double_diffraction="utd", use_numba=False)
    room = Room(occ, **opts)
    mirrored = Room(occ[:, ::-1], **opts)

    def single(r, s, m):
        return r.transfer(s, m, f, lmax=1.75, components=True)["d1"]

    forward = single(room, src, mics)
    reverse = np.concatenate([single(room, mic, src) for mic in mics])
    reflected = single(mirrored, (3.76, *src[1:]), [(2.6, *mic[1:]) for mic in mics])
    for values in (forward, reverse, reflected):
        assert np.linalg.norm(values[0] - values[1]) < 1e-5
        assert np.linalg.norm(values - forward) < 1e-4 * np.linalg.norm(forward)


def test_shared_face_reflection_count():
    torch = pytest.importorskip("torch")
    occ = np.zeros((40, 8))
    occ[20:, 3:5] = 1
    src = [.24, 4.55, 1.7]
    mics = [[1.4, 4. + y, 1.7] for y in (-1e-6, 0., 1e-6)]
    f = np.arange(200., 1800., 100.)
    reference = {}
    for order in (3, 2, 1, 0):
        room = Room(occ, cell=.2, height=3.4, max_length=2.2, device="cpu", use_numba=False,
                    max_reflections=order, match_reflection_order=True, third_order=False)
        paths = room.prepare(src, mics)
        h = paths.transfer(f, channel_batch=3, dtype=torch.float64)
        assert np.linalg.norm(h[0] - h[2]) < .07 * np.linalg.norm(h[1])
        rows = paths.path_transfers(f)
        np.testing.assert_allclose(sum(row["transfer"] for row in rows), h, atol=1e-12)
        counts = set()
        for row in rows:
            if row["kind"] != "d2":
                continue
            key = row["events"]
            walls = len(key) - 2
            counts.add(walls)
            full = reference.setdefault(key, row["transfer"])
            # When the outer legs use all the reflections, only the direct term remains.
            np.testing.assert_allclose(row["transfer"], full * (.5 if walls == order else 1.), atol=1e-12)
        assert counts == ({0, 1} if order else {0})


def test_matched_order_at_two_edges():
    torch = pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    occ[20:, 3:] = 1
    occ[19:, 5:] = 1
    s = [.24, 4.55, 1.7]
    m = np.array([[1.4, 3.6 + dy, 1.7] for dy in (-1e-6, 0., 1e-6)])
    f = np.arange(200., 1800., 100.)
    opts = dict(cell=.2, height=3.4, max_length=2.1, max_reflections=1, device="cpu",
                match_reflection_order=True, third_order=False)
    values = []
    for per_leg in (0, 1, 2):
        room = Room(occ, diffraction_reflections=per_leg, **opts)
        paths = room.paths(s, m[0])["d2"]
        assert sorted(sum(len(x.walls) for x in row[2:]) for row in paths) == [0, 1]
        h = room.transfer(s, m, f, channel_batch=3, dtype=torch.float64)
        np.testing.assert_allclose(h, room.transfer(s, m, f), atol=1e-12)
        assert np.linalg.norm(h[2] - h[0]) < .04 * np.linalg.norm(h[1])
        values.append(h)
    np.testing.assert_allclose(values[1:], [values[0]] * 2, atol=1e-12)
    rows = room.path_transfers(s, m[:1], f)
    np.testing.assert_allclose(sum(r["transfer"] for r in rows), h[:1], atol=1e-12)


@pytest.mark.parametrize("compiled", [False, True])
def test_double_diffraction_grazing_distance(compiled):
    if compiled and not numba_available():
        pytest.skip("numba unavailable")
    occ = np.zeros((40, 20))
    occ[20:, 3:] = 1
    occ[19:, 5:] = 1
    src = [.24, 4.55, 1.7]
    # Rotate the ray at the first edge until it clears the second edge by exactly GRAZE.
    angle = -math.atan(.5)
    limit = math.asin(1.e-7 / math.hypot(.4, .2))
    mics = [[1.4, 4. + .8 * math.tan(angle + a), 1.7] for a in (-.9 * limit, .9 * limit, -limit, limit)]
    room = Room(occ, cell=.2, height=3.4, max_reflections=0, max_length=1.7,
                backend="numpy", double_diffraction="utd", match_reflection_order=True, use_numba=compiled)
    components = room.transfer(src, mics, np.arange(200., 1800., 100.), components=True)
    blocked = [1.4, 3.6 + math.sqrt(5) * 1.e-7, 1.7]
    assert not room.paths(src, blocked)["d1"]
    for name in ("d1", "d2"):
        for a, b in components[name].reshape(2, 2, -1):
            assert np.linalg.norm(a - b) < 1e-4 * np.linalg.norm(a)


def test_matching_reflections_preserves_specular_paths():
    torch = pytest.importorskip("torch")
    occ = np.zeros((40, 20))
    occ[20:, 3] = occ[:14, 3] = 1
    src = [.2, 4.4, 1.7]
    mics = np.array([[.3, 3.82, 1.7], [.9, 3.84, 1.7]])
    opts = dict(cell=.2, height=3.4, xi=12., wall_reflection="spherical", double_diffraction="utd",
                diffraction_reflections=1, max_reflections=3, max_length=3.05)
    f = [250., 500., 1000., 2000.]
    baseline = Room(occ, backend="numpy", **opts).transfer(src, mics, f, components=True)
    r = Room(occ, backend="numpy", match_reflection_order=True, **opts)
    ref = r.transfer(src, mics, f, components=True)
    assert np.any(baseline["spec"])
    np.testing.assert_allclose(ref["spec"], baseline["spec"], atol=1e-12)
    assert np.any(ref["d2"] != baseline["d2"])
    for mic in mics:
        paths = r.paths(src, mic)["d2"]
        assert paths and all(sum(len(leg.walls) for leg in x[2:]) <= 3 for x in paths)
    r = Room(occ, backend="torch", device="cpu", match_reflection_order=True, **opts)
    out = r.transfer(src, mics, f, channel_batch=2, dtype=torch.float64)
    np.testing.assert_allclose(out, sum(ref.values()), atol=1e-10)
    with pytest.raises(ValueError, match="match_reflection_order"):
        Room(occ, backend="numpy", match_reflection_order="yes", **opts)


def test_spherical_wall_reflection():
    from scipy.special import erfc

    r = Room(box(50, 50), backend="numpy", double_diffraction="utd", xi=12., wall_reflection="spherical")
    src = np.array([.3, 3., 1.25])
    mic = np.array([.32, 5., 1.25])
    f = np.array([250., 500., 1000., 1600.])
    k = 2 * np.pi * f / r.sound_speed
    length = np.hypot(.22, 2.)
    c = .22 / length
    plane = (r.xi * c - 1) / (r.xi * c + 1)
    w = np.sqrt(-.5j * k * length) * (c + 1 / r.xi)
    loss = 1 - 1j * np.sqrt(np.pi) * w * np.exp(-w * w) * erfc(1j * w)
    q = plane + (1 - plane) * loss
    direct = np.linalg.norm(src - mic)
    ref = np.exp(-1j * k * direct) / direct + q * np.exp(-1j * k * length) / length
    np.testing.assert_allclose(r.transfer(src, mic, f, lmax=2.1)[0], ref, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="wall_reflection"):
        Room(box(10, 10), backend="numpy", double_diffraction="utd", wall_reflection="invalid")


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("shift", [0., 12.])
def test_spherical_edge_continuity_and_reciprocity(transpose, shift):
    occ = np.zeros((30, 30))
    occ[15:, int(15 - shift):] = 1
    if shift:
        src, mic, limit = [2., 20., 4.], [2.8, 14.8, 10.], 11.
    else:
        src, mic, limit = [14., 17., 4.], [14.5, 14., 10.], 9.
    f = np.arange(200., 1701., 25.)
    pos = mic + np.array([[0., 0., 0.], [0., -1e-6, 0.], [0., 1e-6, 0.]])
    if not shift:
        pos = np.vstack((pos, [[15. - 1e-6, 14., 10.], [15. + 1e-6, 14., 10.]]))
    if transpose:
        src[0], src[1] = src[1], src[0]
        occ, pos = occ.T, pos[:, [1, 0, 2]]
    r = Room(occ, cell=1., height=24., xi=18., backend="numpy", double_diffraction="utd",
             wall_reflection="spherical")
    h = r.transfer(src, pos, f, lmax=limit, channel_batch=len(pos))
    reverse = np.vstack([r.transfer(p, src, f, lmax=limit) for p in pos])
    np.testing.assert_allclose(h, reverse, atol=1e-11, rtol=1e-10)
    assert np.linalg.norm(h[1] - h[2]) < 4e-5 * np.linalg.norm(h[0])
    if not shift:
        assert np.linalg.norm(h[3] - h[4]) < 4e-5 * np.linalg.norm(h[3])


def test_spherical_torch_and_numpy():
    torch = pytest.importorskip("torch")
    f = np.array([0., 1., 100., 500., 3000., 12000.])
    kw = dict(xi=6., wall_reflection="spherical", double_diffraction="utd")
    positions = np.array([[1.1, 1.1, 1.25], [3.1, 1.7, 1.25]])
    src = [1.5, 2.8, .9]
    r = Room(l_room(), backend="numpy", **kw)
    ref = r.transfer(src, positions, f, lmax=8., components=True)
    r = Room(l_room(), backend="torch", device="cpu", **kw)
    for dtype, tol in [(torch.float64, 1e-10), (torch.float32, 2e-4)]:
        h = r.transfer(src, positions, f, lmax=8., components=True, dtype=dtype, channel_batch=2)
        for name in ref:
            np.testing.assert_allclose(h[name], ref[name], atol=tol, rtol=tol)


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


def test_reflected_triples_at_a_wall_step():
    pytest.importorskip("torch")
    occ = np.zeros((80, 84))
    occ[42:, 37:42] = 1
    occ[43:48, :37] = 1
    src = [.425, .68, 1.25]
    mics = np.array([[1.175, .84 + dy, 1.25] for dy in [-1e-6, 0., 1e-6]])
    f = np.arange(500., 1501., 250.)
    options = dict(cell=.02, btm_span=.65, btm_ppw=6, device="cpu", max_length=1.31)
    ref = Room(occ, **options)
    room = Room(occ, reflected_triples=True, **options)
    a, b = (r.transfer(src, mics, f, components=True, channel_batch=3) for r in (ref, room))
    for name in ("spec", "d1", "d2", "d4"):
        np.testing.assert_array_equal(a[name], b[name])
    before, after = sum(a.values()), sum(b.values())
    assert np.linalg.norm(after[2] - after[0]) < .15 * np.linalg.norm(before[2] - before[0])
    paths = room.paths(src, mics[0])["d3"]
    assert sorted(row[1] for row in paths) == [(0, 0, 1), (0, 0, 1), (1, 0, 0)]
    for _, corners, legs in paths:
        i = 1 if corners[0] == corners[1] else 2
        assert len(legs[i].walls) == 1 and not legs[3 - i].walls
    reverse = room.transfer(mics[0], src, f, components=True)
    np.testing.assert_allclose(reverse["d3"][0], b["d3"][0], atol=1e-12)
    rows = room.path_transfers(src, [mics[0]], f)
    parts = sum(row["transfer"] for row in rows if row["kind"] == "d3")
    np.testing.assert_allclose(parts, b["d3"][:1], atol=1e-12)
    assert not Room(occ, reflected_triples=True, third_order_far=.08, **options).paths(src, mics[0])["d3"]


def test_absorbing_wall_step_near_grazing():
    pytest.importorskip("torch")
    occ = np.zeros((80, 84))
    occ[42:, 37:42] = 1
    occ[43:48, :37] = 1
    src = [.425, .68, 1.25]
    mics = [[1.175, .84 + dy, 1.25] for dy in (-1e-6, 1e-6)]
    f = np.arange(500., 1501., 250.)
    room = Room(occ, cell=.02, xi=8., wall_reflection="spherical", reflected_triples=True,
                btm_span=.65, btm_ppw=6, device="cpu", max_length=1.31)
    forward = room.transfer(src, mics, f, components=True, channel_batch=2)
    for i, mic in enumerate(mics):
        reverse = room.transfer(mic, src, f, components=True)
        for name in ("d2", "d3"):
            a, b = forward[name][i], reverse[name][0]
            assert np.linalg.norm(a - b) < .02 * np.linalg.norm(b)


def test_grazing_wall_step_after_transpose():
    pytest.importorskip("torch")
    occ = np.zeros((80, 84))
    occ[42:, 37:39] = 1
    occ[44:49, :37] = 1
    src = np.array([.425, .68, 1.25])
    mic = np.array([1.175, .840001, 1.25])
    opts = dict(cell=.02, btm_span=.65, btm_ppw=6, device="cpu", max_length=1.31, reflected_triples=True)
    f = np.arange(500., 1501., 250.)
    forward = Room(occ, **opts).transfer(src, mic, f, components=True)
    reverse = Room(occ.T, **opts).transfer(src[[1, 0, 2]], mic[[1, 0, 2]], f, components=True)
    for name in forward:
        np.testing.assert_allclose(reverse[name], forward[name], atol=1e-11)


def test_wall_step_at_grazing_limit():
    pytest.importorskip("torch")
    occ = np.zeros((80, 84))
    occ[42:, 37:39] = 1
    occ[44:49, :37] = 1
    src = np.array([.425, .68, 1.25])
    mic = np.array([1.175, .84 + 1.0875e-6, 1.25])
    opposite = np.array([1.68, 1.6, 2.5])
    opts = dict(cell=.02, btm_span=.65, btm_ppw=6, device="cpu", max_length=1.31, reflected_triples=True)
    f = np.arange(500., 1501., 250.)
    forward = Room(occ, **opts).transfer(src, mic, f, components=True)
    rotated = Room(occ[::-1, ::-1], **opts).transfer(opposite - src, opposite - mic, f, components=True)
    for name in forward:
        np.testing.assert_allclose(rotated[name], forward[name], atol=1e-10)


def test_reflected_triples_distance_threshold():
    pytest.importorskip("torch")
    occ = np.zeros((80, 84))
    occ[42:, 37:42] = 1
    occ[43:48, :37] = 1
    s, m = [.425, .68, 1.25], [1.175, .839999, 1.25]
    for pad in [1, 5]:
        walls = np.pad(occ, ((1, 1), (pad, 1)), constant_values=1)
        for far, count in [(.1 - 1e-9, 0), (.1, 0), (.1 + 1e-9, 3)]:
            room = Room(walls, origin=(-pad * .02, -.02), cell=.02, device="cpu",
                        reflected_triples=True, max_length=1.31, third_order_far=far)
            assert len(room.paths(s, m)["d3"]) == count
    m = [1.175, .61, 1.25]
    args = dict(cell=.02, device="cpu", reflected_triples=True)
    rows = Room(occ, **args).paths(s, m)["d3"]
    length = min(sum(g.length for g in legs) for _, _, legs in rows)
    for cut, count in [(length, 1), (length - 1e-9, 0)]:
        room = Room(occ, max_length=cut, **args)
        assert len(room.paths(s, m)["d3"]) == len(room.paths(m, s)["d3"]) == count


def test_reflected_triples_require_reflections_and_btm():
    for kw in (dict(double_diffraction="utd"), dict(third_order=False), dict(third_order_reflections=0),
               dict(diffraction_reflections=0)):
        with pytest.raises(ValueError, match="reflected_triples"):
            Room(l_room(), reflected_triples=True, **kw)


def test_low_frequency_through_slit():
    pytest.importorskip("torch")
    src, rec = (5., 4.2, 1.4), (8., 1.6, .2)
    room = Room(slit_room(), preset="fast", device="cpu", close_triples=True, third_order_far=3.,
                third_order_pairs="face", btm_span=.5, btm_ppw=5., sound_speed=333., use_numba=False)
    first = room.first_arrival(src, rec)
    assert first["modelled"] and first["corners"] == 3
    paths = room.prepare(src, rec, lmax=first["length"] + .001)
    low, stats = paths.transfer([63.], components=True, profile=True)
    wide = paths.transfer([63., 2500.], components=True)
    assert stats["integration"] == paths.estimate([63.])["integration"]
    assert stats["integration"]["btm3"]["points"] > 0
    assert np.linalg.norm(wide["d3"][:, 0]) > 0
    np.testing.assert_allclose(low["d3"][:, 0], wide["d3"][:, 0], rtol=.005, atol=0.)


@pytest.mark.parametrize("scene,s,r,name", [
    (slit_room, (5., 4.2, 1.4), (8., 1.6, .2), "d3"),
    (two_doors, (2., 5., 1.4), (8., 1., .2), "d4"),
])
def test_wall_impedance_at_close_edges(scene, s, r, name):
    pytest.importorskip("torch")
    opts = dict(device="cpu", floor_xi=4., ceiling_xi=9., btm_span=1., btm_ppw=4.,
                close_triples=True, fourth_order=True, third_order_far=3., third_order_pairs="face")
    base = Room(scene(), xi=18., **opts)
    changed = base.with_wall_impedances(dict.fromkeys(range(len(base.walls)), 6.))
    ref = Room(scene(), xi=6., **opts)
    limit = ref.first_arrival(s, r)["length"] + 2.
    f = [300., 510., 700.]
    expected = ref.transfer(s, [r], f, components=True, lmax=limit)
    actual = changed.prepare(s, [r], lmax=limit, reuse=True).transfer(f, components=True)
    assert np.any(expected[name])
    np.testing.assert_allclose(actual[name], expected[name], atol=1e-13, rtol=1e-10)


@pytest.mark.parametrize("xi", [None, 18.])
def test_close_triples_reciprocity(xi):
    pytest.importorskip("torch")
    s, r = (5., 4.2, 1.4), (8., 1.6, .2)
    room = Room(slit_room(), device="cpu", xi=xi, close_triples=True, third_order_far=3.,
                floor_ceiling_order=1, btm_span=1., btm_ppw=4., use_numba=False)
    limit = room.first_arrival(s, r)["length"] + .5
    results = []
    for source, receiver in ((s, r), (r, s)):
        paths = room.prepare(source, receiver, lmax=limit, reuse=True)
        triples = paths._paths[0]["d3"]
        assert triples and all(row[0] == 3 for row in triples)
        f = [300., 510., 700., 1000.]
        result = paths.transfer(f, components=True)["d3"]
        assert np.linalg.norm(result) > 1.e-4
        np.testing.assert_allclose(paths.transfer(f, components=True, block_size=2)["d3"], result,
                                   rtol=1.e-10, atol=1.e-13)
        results.append(result)
    np.testing.assert_allclose(*results, rtol=1.e-10, atol=1.e-13)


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


def test_higher_orders_share_corner_search(monkeypatch):
    pytest.importorskip("torch")
    room = Room(two_doors(), device="cpu", fourth_order=True, third_order_far=2.,
                third_order_pairs="close", close_triples=True)
    model = room.model
    pairs = model._pairs
    distances = room.geometry.corner_distances
    limits, points = [], []

    def collect_pairs(limit, active):
        limits.append(limit)
        return pairs(limit, active)

    def collect_distances(point, *, use_numba):
        points.append(tuple(point))
        return distances(point, use_numba=use_numba)

    monkeypatch.setattr(model, "_pairs", collect_pairs)
    monkeypatch.setattr(room.geometry, "corner_distances", collect_distances)
    src, rec = (2., 5.), (8., 1.)
    paths = model.paths(src, rec, lmax=12., max_len=12.)
    assert paths["d3"] and paths["d4"]
    assert limits == [12.] and points == [src, rec]


@pytest.mark.parametrize("third, double", [(0, 2), (1, 2), (2, 1)])
def test_intermediate_reflection_limits(monkeypatch, third, double):
    pytest.importorskip("torch")
    options = dict(device="cpu", use_numba=False, diffraction_reflections=double,
                   third_order_reflections=third, third_order_far=2., fourth_order=True)
    r = Room(two_doors(), **options)
    ref = Room(two_doors(), **options)
    find = ref.model._mid_legs

    def full(a, b, limit, order=None):
        legs = find(a, b, total, double if order is None else order)
        return [lg for lg in legs if len(lg.walls) <= third] if order is None else legs

    monkeypatch.setattr(ref.model, "_mid_legs", full)
    def chains(room, point):
        paths = room.model.paths((2., 5.), point, near=(8., 1.), slack=.2, lmax=total, max_len=total)
        pairs = [(a, b, x.walls, y.walls, z.walls) for a, b, x, y, z in paths["d2"]]
        higher = [(pat, ids, tuple(lg.walls for lg in legs)) for k in ("d3", "d4") for pat, ids, legs in paths[k]]
        return pairs, higher

    for total, receiver in ((12., (8., 1.)), (14., (8., 1.1)), (12., (7.9, 1.))):
        assert chains(r, receiver) == chains(ref, receiver)
        assert any(order == min(third, double) for _, _, order in r.model._mids)


def test_corner_paths_at_length_limit_with_moving_receiver():
    occ = box(8, 8)
    occ[4:6, 4:6] = 1
    kw = dict(cell=1., backend="numpy", double_diffraction="utd", use_numba=False,
              max_reflections=0, diffraction_reflections=0)
    room = Room(occ, **kw)
    src, top, bottom, far = (2., 5.), (5., 8.), (5., 2.), (8., 5.)
    # Each end leg spans two cells along one axis and one along the other.
    one = 2 * math.sqrt(5.)
    two = one + 2.

    def paths(r):
        found = r.model.paths(src, rec, max_len=limit)
        return ([(i, a.length + b.length) for i, a, b in found["d1"]],
                [(i, j, a.length + b.length + c.length) for i, j, a, b, c in found["d2"]])

    for rec, limit, counts in [(top, one, (1, 0)), (bottom, one, (1, 0)),
                               (bottom, np.nextafter(one, 0.), (0, 0)), (far, two, (0, 2)),
                               (top, one, (1, 0)), (far, np.nextafter(two, 0.), (0, 0)), (far, two, (0, 2))]:
        result = paths(room)
        assert result == paths(Room(occ, **kw))
        assert tuple(map(len, result)) == counts
        assert all(path[-1] == limit for group in result for path in group)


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


def test_sample_positions_by_shortest_path():
    opts = dict(backend="numpy", double_diffraction="utd", use_numba=False)
    room = Room(two_doors(), origin=(5., -4.), yaw=.7, **opts)
    source = room.to_world([2., 5., 1.4])
    filters = dict(min_corners=4, max_corners=4, max_path_length=10., spacing=.2)
    points = room.random_points(source, 3, 42, **filters)
    assert len(points) == 3
    np.testing.assert_array_equal(points, room.random_points(source[:2], 3, 42, **filters))
    for p in points:
        a = room.first_arrival(source, p, check_model=False, return_path=True)
        assert a["corners"] == 4
        assert np.linalg.norm(np.diff(a["points"][:, :2], axis=0), axis=1).sum() <= 10.
    divided = box(12, 10)
    divided[:, 6] = 1
    other = Room(divided, **opts)
    assert not len(other.random_points((.5, 1.), 10, 4, min_dist=0, min_corners=1))
    for invalid in (dict(min_corners=True), dict(max_corners=-1), dict(max_corners=1.5),
                    dict(max_path_length=0), dict(max_path_length=np.inf), dict(min_corners=3, max_corners=2)):
        with pytest.raises(ValueError):
            room.random_points(source, 1, **invalid)


def test_path_filters_match_individual_queries_around_a_partition():
    occ = box(30, 28)
    occ[10:21, 14:16] = 1
    room = Room(occ, backend="numpy", double_diffraction="utd", use_numba=False)
    source = (2.1, 3.1, 1.2)
    options = dict(n=1000, rng=42, clearance=.2, min_dist=.2, spacing=0., line_of_sight=False)
    candidates = room.random_points(source, **options)
    assert len(candidates) > 100
    expected = []
    for point in candidates:
        length, chain = room.geometry.shortest_path(source, point, use_numba=False)
        if len(chain) == 2 and length <= 5.:
            expected.append(point)
    selected = room.random_points(source, min_corners=2, max_corners=2, max_path_length=5., **options)
    np.testing.assert_array_equal(selected, expected)


def test_room_keeps_origin_after_input_changes():
    origin = np.array([10., -5.])
    room = Room(l_room(), origin=origin, double_diffraction="utd", backend="numpy")
    source, mic = (13., -4., 1.), (11., -2., .5)
    arrival = room.first_arrival(source, mic)
    assert arrival is not None
    walls = room.walls
    origin[:] = 0.
    np.testing.assert_array_equal(room.walls, walls)
    assert room.first_arrival(source, mic) == arrival


def test_geometry_rejects_invalid_positions():
    room = Room(l_room(), double_diffraction="utd", backend="numpy")
    src = (3., 1., 1.)
    for point in ((1., 3., np.nan), (np.inf, 1., 1.), (1., 3., 1., 0.)):
        assert not room.is_free(point)
        with pytest.raises(ValueError):
            room.first_arrival(src, point, check_model=False)
        with pytest.raises(ValueError):
            MicArray(point)
    for point in ((np.nan, 1.), (1.,), (1., 2., 3., 4.)):
        with pytest.raises(ValueError):
            room.line_of_sight(src, point)
        with pytest.raises(ValueError):
            MicArray.square(point, height=1.)
        with pytest.raises(ValueError):
            MicArray.circle(point, .1, 3, height=1.)
    for n in (0, 1.5, False, np.inf):
        with pytest.raises(ValueError, match="positive integer"):
            MicArray.circle(src, .1, n)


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
    options = dict(fs=8000, duration=0.05, lmax=math.inf, tail=True, t_join=0.03, seed=0)
    h = room.rir(src, mic, components=True, **options)
    assert np.abs(h["tail"]).max() > 0
    np.testing.assert_allclose(room.rir(src, mic, **options), sum(h.values()), atol=1e-13)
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


def test_restore_prepared_paths_with_missing_options():
    pytest.importorskip("torch")
    room = Room(two_rooms(), device="cpu", use_numba=False, max_reflections=0, diffraction_reflections=0,
                floor_ceiling_order=0, third_order=False, btm_span=.5)
    src, mic = (1., 1.5, 1.4), (5., 2.5, 1.)
    paths = room.prepare(src, mic, lmax=7.)
    f = [300., 500.]
    ref = paths.transfer(f)
    for key in ("match_reflection_order", "reflected_triples", "wall_reflection", "btm_grid_hz",
                "blend_shadow_boundaries", "shortest_only", "_length_tol", "_accumulate_triple"):
        delattr(paths._room.model, key)
    loaded = pickle.loads(pickle.dumps(paths))
    assert loaded.estimate(f)["integration"]["btm2"]["points"] > 0
    np.testing.assert_array_equal(loaded.transfer(f), ref)
    np.testing.assert_array_equal(loaded._room.transfer(src, mic, f, lmax=7.), ref)


def test_arrival_records_for_sources_and_receivers(monkeypatch):
    grid = box(24, 20)
    grid[:, 16] = 1
    room = Room(grid, xi=18., backend="numpy", double_diffraction="utd", use_numba=False)
    src = [(1., 1., 1.), (1.5, 1., 1.2)]
    mics = [(2., 1., 1.), (4., 1., 1.), (1., 1., 1.9)]
    kw = dict(fs=8000, duration=.05, tail=True, lmax=3., seed=3, channel_batch=2)
    original = room.rirs(src, mics, **kw)
    calls = []
    find = room.model.paths

    def search(*args, **kwargs):
        calls.append(1)
        return find(*args, **kwargs)

    monkeypatch.setattr(room.model, "paths", search)
    h, a = room.rirs(src, mics, return_arrivals=True, **kw)
    assert len(calls) == 6 and a.shape == h.shape[:2]
    np.testing.assert_array_equal(h, original)
    assert a["status"].tolist() == [["included", "unreachable", "included"]] * 2
    assert np.all(np.isnan(a["delay"][:, 1])) and np.all(a["corners"][:, 1] == -1)
    np.testing.assert_allclose(a["time_margin"], kw["lmax"] / room.sound_speed - a["delay"], equal_nan=True)
    assert np.isnan(a[0, 2]["azimuth"])
    for i, (y, report) in enumerate(room.iter_rirs(src, mics, return_arrivals=True, **kw)):
        np.testing.assert_array_equal(y, h[i])
        for key in a.dtype.names:
            np.testing.assert_array_equal(report[key], a[i][key])
    with pytest.raises(ValueError, match="return_arrivals"):
        room.rirs(src, mics, return_arrivals="yes")


def test_arrival_records_with_directivity_and_paths():
    room = Room(box(20, 20), backend="numpy", double_diffraction="utd", use_numba=False)
    source = (1., 1., 1.)
    mics = [(2., 2., 1.)] * 2
    options = dict(fs=4000, duration=.02, lmax=2., receiver_directivity=[None, lambda u, f: 0.])
    for keep in (False, True):
        h, *paths, a = room.rir(source, mics, **options, return_paths=keep, return_arrivals=True)
        assert len(paths) == int(keep)
        assert a["model_in_window"].all() and np.all(a["status"] == "included")
        np.testing.assert_allclose(a["model_delay"], np.sqrt(2.) / C_SOUND)
        np.testing.assert_array_equal(a["early_peak"], np.max(np.abs(h), axis=1))
        assert a["early_peak"][0] > 0 and a["early_peak"][1] == 0
    h, a = room.rir(source, [MicArray(mics), MicArray(mics)], **options, return_arrivals=True)
    assert len(h) == len(a) == 2 and a[0].shape == a[1].shape == (2,)


def test_arrival_records_outside_window_and_later_path():
    pytest.importorskip("torch")
    room = Room(two_doors(), device="cpu", fourth_order=False, third_order_far=2., third_order_pairs="face")
    src, mic = (2., 5., 1.4), (8., 1., .2)
    first = room.first_arrival(src, mic)
    for end, status in ((first["delay"], "outside_window"), (first["model_delay"], "later")):
        _, a = room.rir(src, mic, fs=4000, duration=end, lmax=16., return_arrivals=True)
        assert a["status"][0] == status and not a["model_in_window"][0]
        assert a["model_delay"][0] == pytest.approx(first["model_delay"])
        assert a["time_margin"][0] == pytest.approx(end - first["delay"])


def test_arrival_records_with_only_a_diffuse_tail():
    pytest.importorskip("torch")
    grid = box(30, 30)
    grid[:, [12, 17]] = 1
    grid[15:20, 12] = grid[8:13, 17] = 0
    src, mic = (1.2, 1.4, 1.5), (4.6, 4.8, 1.5)
    opts = dict(fs=16000, fmax=1600, duration=.1, lmax=6.65, tail=True, seed=3, return_arrivals=True)
    for rule, status in (("close", "no_model_path"), ("relative", "included")):
        room = Room(grid, cell=.2, height=2.7, xi=18., device="cpu", third_order_pairs=rule)
        parts, paths, a = room.rir(src, mic, components=True, return_paths=True, **opts)
        assert a["status"][0] == status and a["corners"][0] == 4
        assert a["tail_peak"][0] == np.max(np.abs(parts.pop("tail"))) > 0
        assert a["early_peak"][0] == np.max(np.abs(sum(parts.values())))
        assert bool(a["early_peak"][0]) == (rule == "relative")
        assert a["model_in_window"][0] == (rule == "relative")
        assert np.isnan(a["model_delay"][0]) == (rule == "close")


def test_rirs_layout():
    room = Room(l_room(), preset="fast", double_diffraction="utd", backend="numpy", max_length=8.0)
    srcs = np.array([(3.0, 1.0, 1.2), (1.0, 1.0, 1.0)])
    rcv = MicArray.square((1.0, 3.0), side=0.05, height=0.5)
    h = room.rirs(srcs, rcv.positions, fs=8000, duration=0.05)
    assert h.shape == (2, 4, 400)
    assert np.allclose(h[1], room.rir(srcs[1], rcv, fs=8000, duration=0.05))


@pytest.mark.parametrize("as_array", [True, False])
def test_iter_rirs_source_order_and_storage(monkeypatch, as_array):
    room = Room(l_room(), double_diffraction="utd", backend="numpy", use_numba=False)
    sources = np.array([(3., 1., 1.2), (1., 1., 1.)])
    receivers = np.array([(1., 3., .5), (1.1, 3., .5)])
    kw = dict(fs=8000, duration=.05, lmax=6.)
    expected = room.rirs(sources, receivers, **kw)
    early = room._early
    calls = []

    def count(s, *args, **kwargs):
        calls.append(s)
        return early(s, *args, **kwargs)

    monkeypatch.setattr(room, "_early", count)
    responses = room.iter_rirs(sources, MicArray(receivers) if as_array else receivers, **kw)
    sources.fill(0)
    receivers.fill(0)
    assert not calls
    first = next(responses)
    assert len(calls) == 1
    second = next(responses)
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal([first, second], expected)
    with pytest.raises(StopIteration):
        next(responses)
    with pytest.raises(ValueError, match="source"):
        room.iter_rirs([(1., 1., 1.), (0., 0., 0.)], (1., 3., .5), **kw)
    assert len(calls) == 2


@pytest.mark.parametrize("seed", [int, np.random.SeedSequence, np.random.default_rng])
def test_iter_rirs_tail_streams(seed):
    room = Room(box(20, 20), xi=18., double_diffraction="utd", backend="numpy", use_numba=False)
    sources = [(1., 1., 1.4), (3., 1., 1.)]
    mics = [(1., 3., .5), (2., 3., .5)]
    kw = dict(fs=8000, duration=.08, lmax=5., tail=True)
    a, b = seed(17), seed(17)
    responses = room.iter_rirs(sources, mics, seed=a, **kw)
    if isinstance(a, np.random.Generator):
        assert a.bit_generator.state == b.bit_generator.state
    if isinstance(a, np.random.SeedSequence):
        assert a.n_children_spawned == len(sources)
    expected = room.rirs(sources, MicArray(mics), seed=b, **kw)
    np.testing.assert_array_equal(list(responses), expected)
    if isinstance(a, np.random.Generator):
        assert a.bit_generator.state == b.bit_generator.state


def test_render_releases_source_responses(monkeypatch):
    import weakref

    from scipy.signal import oaconvolve

    room = Room(box(20, 20), xi=18., double_diffraction="utd", backend="numpy", use_numba=False)
    sources = [(1., 1., 1.4), (3., 1., 1.)]
    mics = [(1., 3., .5), (2., 3., .5)]
    kw = dict(fs=8000, duration=.08, lmax=5., tail=True, seed=7)
    x = np.random.default_rng(3).normal(size=(2, 8192))
    h = room.rirs(sources, mics, **kw)
    expected = [sum(oaconvolve(track, ir) for track, ir in zip(x, pair)) for pair in h.transpose(1, 0, 2)]
    early = room._early
    refs = []

    def observe(*args, **kwargs):
        assert not refs or refs[-1]() is None
        response = early(*args, **kwargs)
        refs.append(weakref.ref(response))
        return response

    monkeypatch.setattr(room, "_early", observe)
    np.testing.assert_array_equal(room.render(sources, mics, x, **kw), expected)
    assert len(refs) == len(sources)
    assert all(ref() is None for ref in refs)


def test_multisource_missing_data():
    room = Room(box(20, 20), double_diffraction="utd", backend="numpy", use_numba=False)
    sources = np.array([(1., 1., 1.4), (3., 1., 1.)])
    mics = [(1., 3., .5)]
    for fn in (room.iter_rirs, room.rirs):
        for invalid in (np.ma.masked_equal(sources, 1.4), sources + 1j):
            with pytest.raises(ValueError, match="source positions"):
                fn(invalid, mics)
    tracks = np.ma.masked_equal([[1., 0.], [2., 1.]], 2.)
    for signals in (tracks, list(tracks)):
        with pytest.raises(ValueError, match="signals"):
            room.render(sources, mics, signals, fs=8000)


def test_render_respects_custom_rirs(monkeypatch):
    room = Room(box(20, 20), double_diffraction="utd", backend="numpy", use_numba=False)
    monkeypatch.setattr(Room, "rirs", lambda *args, **kw: np.array([[[1., .5]], [[0., 2.]]]))
    y = room.render([(1., 1., 1.), (2., 1., 1.)], (3., 1., 1.), [[1.], [2.]], fs=8000)
    np.testing.assert_array_equal(y, [[1., 4.5]])


def test_render_large_finite_signal(monkeypatch):
    room = Room(box(30, 30), device="cpu", use_numba=False, xi=18.)
    source, mic = (2., 2., 1.), (2., 3., 1.)
    kw = dict(fs=8000, duration=.01, fmax=1000, lmax=2.)
    signal = np.full(100, 1e307)
    h = room.rirs(source, mic, **kw)[0, 0]
    y = room.render(source, mic, signal, **kw)[0]
    np.testing.assert_allclose(y / signal[0], np.convolve(signal, h) / signal[0], atol=1e-14)

    monkeypatch.setattr(Room, "rirs", lambda *args, **kwargs: np.array([[[2.]]]))
    with pytest.raises(FloatingPointError):
        room.render(source, mic, [np.finfo(float).max], **kw)


def test_render_unequal_lengths():
    room = Room(box(20, 20), double_diffraction="utd", backend="numpy", use_numba=False)
    sources = [(1., 1., 1.4), (3., 1., 1.)]
    mics = MicArray([(1., 3., .5), (2., 3., .5)])
    tracks = [[2., -1.], np.random.default_rng(7).standard_normal(531).astype(np.float32)]
    h = room.rirs(sources, mics.positions, fs=8000, duration=.025)
    expected = np.zeros((2, 730))
    for m in range(2):
        expected[m] = np.convolve(tracks[1], h[1, m])
        expected[m, :201] += np.convolve(tracks[0], h[0, m])
    actual = room.render(sources, mics, tracks, fs=8000, duration=.025)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="signals"):
        room.render(sources, mics, [tracks[0], []], fs=8000)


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
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="double_diffraction='utd'"):
        Room(l_room(), preset="fast")
    room = Room(l_room(), preset="fast", double_diffraction="utd", max_length=8.0)
    assert room.model.backend == "numpy"
    G = room.transfer((3.0, 1.0, 1.2), MicArray([(1.0, 3.0, 0.5)]), [300.0, 600.0])
    assert np.all(np.isfinite(G))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_utd_transition_at_table_limits(backend):
    from scipy.special import erfcx

    xp = np if backend == "numpy" else pytest.importorskip("torch")
    x = np.array([[0., 1e-13, 1e-8, 2e-8], [.125, 1e5, 2e5, 1e8]]).T
    z = np.sqrt(1j * x)
    expected = np.sqrt(np.pi) * z * erfcx(z)
    values = x if xp is np else xp.as_tensor(x)
    with np.errstate(divide="raise", invalid="raise"):
        result = diffraction.F_t(xp, values)
        zero = diffraction.F_t(xp, values[0, 0])
    np.testing.assert_allclose(result, expected, rtol=3e-8, atol=0.)
    assert zero == 0.


def test_torch_and_numpy_utd_agree():
    pytest.importorskip("torch")
    kw = dict(preset="fast", double_diffraction="utd", xi=10.0, max_length=8.0)
    src, mic = (3.5, 1.0, 1.2), MicArray([(1.0, 3.5, 1.0), (0.6, 0.6, 2.0)])
    f = np.linspace(50, 2000, 40)
    Gt = Room(l_room(), backend="torch", device="cpu", **kw).transfer(src, mic, f)
    Gn = Room(l_room(), backend="numpy", **kw).transfer(src, mic, f)
    assert np.max(np.abs(Gt - Gn)) < 1e-10 * np.max(np.abs(Gn))


def test_diffuse_field_sound_speed():
    occ = box(10, 10)
    points = np.array([[1.1, 1.1, .5], [.8, 1.4, 1.]])
    def solve(speed):
        return tail.diffusion_energy(occ, .2, 2., (1., 1.), points[:, :2], .2, 5 / speed, sound_speed=speed)

    w, dt, info = solve(340.)
    v, step, other = solve(350.)
    assert dt * 340 == pytest.approx(step * 350)
    for key in ("D", "h"):
        assert info[key] / 340 == pytest.approx(other[key] / 350)
    np.testing.assert_allclose(w, v, atol=1e-13)
    def noise(speed):
        return tail.diffuse_noise(points, 20 * speed, 512, np.random.default_rng(0), K=12, sound_speed=speed)

    np.testing.assert_allclose(noise(340), noise(350), atol=1e-12)


def test_tail_band_and_join():
    room = Room(np.zeros((30, 30)), cell=.2, xi=18., backend="numpy", double_diffraction="utd", use_numba=False)
    src, mic = (1., 1., 1.4), (4., 4., 1.)
    kw = dict(fs=16000, duration=.3, fmax=1000., t_join=.04, tail=True, seed=0)
    part = room.rir(src, mic, components=True, **kw)["tail"][0]
    early = room.rir(src, mic, **dict(kw, tail=False))
    batch = room.rirs([src], [mic], **kw)[0] - early
    for late in (part, batch[0]):
        assert not late[:640].any()
        energy = abs(np.fft.rfft(late)) ** 2
        f = np.fft.rfftfreq(len(late), 1 / kw["fs"])
        assert 0 < energy.sum() and energy[f > 1000.].sum() < .001 * energy.sum()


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


def test_rirs_reuses_frequency_grid(monkeypatch):
    room = Room(box(30, 15), backend="numpy", double_diffraction="utd", max_reflections=0)
    sources = [(1., 1., 1.4), (1.5, 1., .7)]
    receivers = [(2., 1.5, .2), (3., 1.5, .2)]
    kw = dict(fs=11025, duration=.023, fmin=75., fmax=1600., lmax=5.)
    reference = np.stack([room.rir(s, receivers, **kw) for s in sources])
    nfft = room._rir_nfft
    calls = []

    def count(*args):
        calls.append(args)
        return nfft(*args)

    monkeypatch.setattr(room, "_rir_nfft", count)
    np.testing.assert_array_equal(room.rirs(sources, receivers, **kw), reference)
    assert len(calls) == 1


@pytest.mark.parametrize("duration", [.06, .1])
def test_tail_waits_for_distant_microphone(duration):
    room = Room(np.zeros((20, 130)), cell=.2, xi=18., device="cpu", use_numba=False)
    s, mics = (1., 2., 1.), [(2., 2., 1.), (23., 2., 1.)]
    kw = dict(fs=8000, duration=duration, fmax=2000, tail=True, seed=117)
    first = math.ceil(22 / room.sound_speed * kw["fs"])
    h = room.rirs(s, mics, **kw)[0]
    assert np.any(h[0]) and not np.any(h[1, :first])
    assert np.any(h[1, first:]) == (h.shape[1] > first)
    np.testing.assert_array_equal(h, room.render(s, mics, [1.], **kw))
    late = room.rirs(s, mics, t_join=22 / room.sound_speed, **kw)[0]
    np.testing.assert_array_equal(h[1], late[1])


@pytest.mark.parametrize("fade", [0., .002])
def test_tail_waits_for_path_around_partition(fade):
    room = Room(two_rooms(), xi=18., sound_speed=320., double_diffraction="utd", backend="numpy", use_numba=False)
    s, p = (2.8, .5, .5), (3.8, .5, 2.)
    arrival = room.first_arrival(s, p, check_model=False)
    assert arrival["corners"] == 2
    delay = arrival["delay"]
    assert delay > math.dist(s, p) / room.sound_speed
    kw = dict(fs=8000, duration=.05, fmax=2000, lmax=1., tail=True, fade=fade, seed=13, components=True)
    arr = MicArray([p])
    tail = room.rir(s, arr, t_join=0., **kw)["tail"]
    assert not tail[0, :math.ceil(delay * kw["fs"])].any() and tail.any()
    np.testing.assert_array_equal(tail, room.rir(s, arr, t_join=delay, **kw)["tail"])
    later = room.rir(s, arr, t_join=.03, **kw)["tail"]
    assert not later[0, :240].any() and later.any()


def test_rirs_tails_per_receiver_and_source():
    room = Room(two_rooms(), xi=18.0, preset="fast", double_diffraction="utd", backend="numpy", max_reflections=2)
    src, src2, near, far = (1.0, 1.5, 1.4), (1.6, 0.8, 1.2), (2.0, 2.5, 1.0), (5.0, 2.5, 1.0)
    kw = dict(fs=8000, duration=0.2, fmax=1000.0, lmax=4.0, tail=True)
    late = slice(int(0.06 * 8000), None)
    db = lambda a, b: 10 * np.log10(np.sum(a[late] ** 2) / np.sum(b[late] ** 2))
    h = room.rirs([src, src2], [near, far], seed=1, **kw)
    arrays = [MicArray([p]) for p in (near, far)]
    for i, child in enumerate(np.random.SeedSequence(1).spawn(2)):
        reference = room.rir((src, src2)[i], arrays, seed=child, **kw)
        np.testing.assert_allclose(h[i], np.vstack(reference), atol=1e-13)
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


def test_response_length_keeps_delayed_and_quiet_channels():
    h = np.zeros((2, 3, 14))
    h[0, 0, 1] = 1e250
    h[0, 0, 13] = 1e247
    h[1, 2, 9] = 1e-250
    h.flags.writeable = False
    assert tail.response_length(h, tail_db=-40) == 10
    assert tail.response_length(h, tail_db=-61) == 14
    assert tail.response_length(h[0, 0], tail_db=-40) == 2
    assert tail.response_length(h[0, 1], tail_db=-40) == 0
    assert tail.response_length([1e200, 1e-100], tail_db=-7000) == 2


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
def test_response_length_matches_direct_energy_sums(dtype):
    h = np.random.default_rng(806).integers(-300, 300, (5, 53)).astype(dtype)[:, ::-2]
    e = h.astype(float) ** 2
    for db in (-.5, -3., -20., -50.):
        threshold = e.sum(axis=1) * 10. ** (db / 10)
        expected = next(i for i in range(h.shape[1] + 1) if (e[:, i:].sum(axis=1) <= threshold).all())
        assert tail.response_length(h, tail_db=db) == expected


@pytest.mark.parametrize("h, stricter, looser, keep", [
    ([1, 1], -3.010299956639812, -3.0102999566398116, 1),
    ([27, 1], -28.63322860120456, -28.633228601204557, 1),
    ([37, 3], -21.850067081322823, -21.85006708132282, 1),
    (np.ones(27), -11.303337684950062, -11.30333768495006, 25),
])
def test_response_length_resolves_adjacent_db_limits(h, stricter, looser, keep):
    assert np.nextafter(stricter, 0.) == looser
    assert tail.response_length(h, tail_db=stricter) == keep + 1
    assert tail.response_length(h, tail_db=looser) == keep


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.float32, np.float64])
def test_response_length_includes_the_energy_limit(dtype):
    h = np.zeros(48000, dtype=dtype)
    h[37999] = 1
    for peaks in ([99, 14, 1, 1], [1, 1, 14, 99]):
        h[200:204] = peaks
        assert tail.response_length(h, tail_db=-40) == 204
    h[201] = 0
    assert tail.response_length(h, tail_db=-40) == 38000


def test_response_length_counts_small_echoes_at_the_limit():
    h = np.zeros(20000, dtype=np.int32)
    h[[0, 2001, 19999]] = [300000000, 1, 100000000]
    assert tail.response_length(h, tail_db=-10) == 2002


def test_response_length_rejects_invalid_recordings_and_levels():
    for bad in (None, 0, 1, -np.inf, np.nan, True, [-1], "-20", 1j, np.ma.masked):
        with pytest.raises(ValueError, match="tail_db"):
            tail.response_length([1., 0.], tail_db=bad)
    for h in ([], 1., [1j], [[1., 1.], [0., np.inf]], [[1., np.nan]], np.ma.masked_equal([1., 2.], 2.)):
        with pytest.raises(ValueError, match="responses"):
            tail.response_length(h, tail_db=-20.)


def test_clarity_uses_arrival_and_excludes_split_sample():
    e = np.zeros(120)
    e[[0, 20, 69, 70, 99, 100]] = [100., 3., 1., 2., 1., 1.]
    for scale in (1., 1e-300, 1e300):
        assert tail.clarity(scale * e, .001, arrival=.02) == pytest.approx(0., abs=1e-11)
        assert tail.clarity(scale * e[20:], .001, arrival=0., early=.08) == pytest.approx(10 * math.log10(7))
    assert tail.clarity([1e308, 1e308, 1e-300], .025, arrival=0.) == pytest.approx(6080 + 10 * math.log10(2))


def test_clarity_missing_energy():
    for e in ([0., 1.], [1., 0.], [0., 0.], [1.]):
        assert math.isnan(tail.clarity(e, .05, arrival=0.))
    assert math.isnan(tail.clarity([1., 1.], .05, arrival=.1))
    for start, interval in [(-.01, .05), (np.nan, .05), (0., 0.), (0., np.inf)]:
        with pytest.raises(ValueError):
            tail.clarity([1., 1.], .05, arrival=start, early=interval)


def test_decay_fit_two_slopes():
    dt = .001
    t = np.arange(2001) * dt
    level = -80. * np.minimum(t, .3) - 12. * np.maximum(t - .3, 0.)
    e = -np.diff(10. ** (level / 10), append=0.)
    for gain in (1., 1e-300, 1e300):
        early = tail.decay_fit(e * gain, dt, .05, .15)
        late = tail.decay_fit(e * gain, dt, .8, 1.8)
        assert early == pytest.approx(dict(slope=-80., decay_time=.75, r_squared=1.))
        assert late == pytest.approx(dict(slope=-12., decay_time=5., r_squared=1.))
        assert tail.decay_fit(e * gain, dt, .05, 1.8)["r_squared"] < .9
        assert schroeder_t20(e * gain, dt, .4) == pytest.approx(5.)


def test_decay_fit_incomplete_tail():
    e = np.zeros(100)
    assert tail.decay_fit(e, .01, .4, .8) is None
    assert np.isnan(schroeder_t20(e, .01, 0.))
    e[60] = 1.
    assert tail.decay_fit(e, .01, .1, .5) is None
    assert tail.decay_fit(e, .01, .4, .8) is None
    assert np.isnan(schroeder_t20(e, .01, .8))
    assert np.isnan(schroeder_t20(e, .01, 1.))
    assert tail.decay_fit(np.ones(8), .01, 0., .01) is None
    for invalid in ([], [[1., 2.]], [1., -1.], [np.nan], [np.inf], [1j]):
        with pytest.raises(ValueError, match="energy"):
            tail.decay_fit(invalid, .01, 0., .01)
    for dt, start, stop in [(0., 0., .9), (.01, -.1, .2), (.01, .5, .5), (.01, .5, 1.1)]:
        with pytest.raises(ValueError):
            tail.decay_fit(e, dt, start, stop)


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


def test_diffusion_source_region():
    occ = np.ones((14, 22), np.uint8)
    occ[3:8, 4:10] = 0
    occ[8:13, 10:21] = 0  # Only a corner touches the source room.
    src = (1.375, 1.125)
    rec = [src, (2.125, 1.875), (2.875, 2.125)]
    w, dt, info = tail.diffusion_energy(occ, .25, 2., src, rec, .2, .03)
    isolated = np.zeros((5, 6), np.uint8)
    xy = np.asarray(rec[:2]) - [1., .75]
    ref, step, stats = tail.diffusion_energy(isolated, .25, 2., xy[0], xy, .2, .03)
    assert info == stats and dt == step
    assert info["V"] == 3.75 and info["S"] == 14.75
    np.testing.assert_array_equal(w[:, :2], ref)
    assert not w[:, 2].any()
    occ[7, 10] = 0
    opened, _, larger = tail.diffusion_energy(occ, .25, 2., src, rec, .2, .03)
    assert larger["V"] > info["V"] and opened[:, 2].max() > 0


@pytest.mark.parametrize("x", [[1.875, 2.875, 1.125], [1.875, 2.875, 3.875]])
def test_tail_array_across_sealed_wall(x):
    occ = box(18, 8)
    occ[:, 9] = 1
    room = Room(occ, cell=.25, xi=18., preset="quick", double_diffraction="utd", backend="numpy")
    mics = MicArray([(p, 1.125, 1.) for p in x])
    kw = dict(tail=True, duration=.06, t_join=.01, lmax=3., fs=8000, seed=7, components=True)
    h = room.rir((.875, .875, 1.5), mics, **kw)["tail"]
    np.testing.assert_array_equal(np.any(h != 0, axis=1), np.array(x) < 2.25)


@pytest.mark.parametrize("mirror", [False, True])
def test_tail_centre_on_wall_face(mirror):
    occ = box(10, 10)
    occ[5, 4] = 1
    src = np.array([.625, 1.375])
    mics = np.array([[.875, 1.375, 1.], [1.625, 1.375, 1.]])
    if mirror:
        occ = occ[:, ::-1]
        src[0] = 3. - src[0]
        mics[:, 0] = 3. - mics[:, 0]
    args = (occ, .25, 2.5, src, [mics], 18., 8000, 240)
    kw = dict(t_join=0., fade=0., seed=77)
    expected = tail.tail_ir(*args, at_mics=True, **kw)[0]
    np.testing.assert_array_equal(tail.tail_ir(*args, **kw)[0], expected)


@pytest.mark.parametrize("x", [-.01, 2.51])
def test_tail_outside_grid(x):
    occ = np.zeros((10, 10), np.uint8)
    with pytest.raises(ValueError, match="microphone"):
        tail.tail_ir(occ, .25, 2.5, (.625, .625), [[(x, .875, 1.), (.875, .875, 1.)]], 18., 8000, 240, 0.)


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
