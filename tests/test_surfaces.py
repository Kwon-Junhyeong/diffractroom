"""Surface impedances and diffuse energy."""
import pickle

import numpy as np
import pytest

from diffractroom import Room


def plane_room(**kwargs):
    return Room(np.zeros((20, 20), dtype=np.uint8), cell=.5, height=3., max_reflections=0,
                backend="numpy", double_diffraction="utd", **kwargs)


@pytest.mark.parametrize("floor,ceiling", [(2., 12.), (np.inf, 3.), (6., np.inf), (np.inf, np.inf)])
def test_image_pressure(floor, ceiling):
    room = plane_room(floor_xi=floor, ceiling_xi=ceiling, xi=5, floor_ceiling_order=2)
    source, mic = (4., 4., .7), (6., 4., 1.8)
    freqs = np.array([200., 451., 1300.])
    total = np.zeros(3, complex)
    for n in range(6):
        for first in (("floor", "ceiling") if n else ("floor",)):
            z = source[2]
            materials = []
            for j in range(n):
                if (first == "floor") == (j % 2 == 0):
                    z = -z
                    materials.append(floor)
                else:
                    z = 6 - z
                    materials.append(ceiling)
            length = np.hypot(2., z - mic[2])
            cosine = abs(z - mic[2]) / length
            gain = 1.
            for xi in materials:
                if np.isfinite(xi):
                    gain *= (xi * cosine - 1) / (xi * cosine + 1)
            total += gain * np.exp(-2j * np.pi * freqs * length / 343) / length
    for a, b in ((source, mic), (mic, source)):
        actual = room.transfer(a, [b], freqs, lmax=30.)
        np.testing.assert_allclose(actual[0], total, atol=1e-10, rtol=0)


@pytest.mark.parametrize("key", ["floor_xi", "ceiling_xi"])
@pytest.mark.parametrize("bad", [-1, 0, np.nan, -np.inf, True, 3j, [2.], "5"])
def test_invalid_surface(key, bad):
    with pytest.raises(ValueError, match=key):
        plane_room(**{key: bad})


def test_separate_losses():
    src, mic = (4., 4., .7), (6., 4., 1.8)
    def tail(room):
        return room.rir(src, [mic], fs=8000, duration=.08, tail=True, lmax=4, seed=8, components=True)["tail"]

    plain = plane_room(xi=5)
    same = plane_room(xi=5, floor_xi=5, ceiling_xi=5)
    np.testing.assert_array_equal(tail(plain), tail(same))
    a = tail(plane_room(floor_xi=3))
    b = tail(plane_room(ceiling_xi=3))
    np.testing.assert_array_equal(a, b)
    assert np.linalg.norm(a) > np.linalg.norm(tail(plane_room(floor_xi=3, ceiling_xi=3))) > 0


def test_diffraction_images_and_saved_paths():
    grid = np.ones((62, 62), dtype=np.uint8)
    grid[1:-1, 1:-1] = 0
    grid[30, 1:28] = grid[30, 33:-1] = 1
    args = dict(xi=18, device="cpu", use_numba=False, floor_ceiling_order=0)
    s = (4.5, 4.5, 1.4)
    m = [(3., 7.6, .2)]
    freqs = [250, 500]
    room = Room(grid, floor_xi=3, ceiling_xi=6, **args)
    prep = room.prepare(s, m, lmax=6)
    out = prep.transfer(freqs)
    np.testing.assert_array_equal(out, pickle.loads(pickle.dumps(prep)).transfer(freqs))
    assert not np.allclose(out, Room(grid, **args).transfer(s, m, freqs, lmax=6))
    np.testing.assert_allclose(sum(prep.transfer(freqs, components=True).values()), out)


def test_wall_reflections_and_rigid_limit():
    geom = dict(cell=.5, height=3., max_reflections=1, double_diffraction="utd",
                backend="numpy", floor_ceiling_order=None)
    room = Room(np.zeros((20, 20), np.uint8), **geom)
    left = int(np.flatnonzero((room.walls[:, :, 0] == 0).all(axis=1))[0])
    patch = room.with_wall_impedances({left: 3.})
    s, r = (1., 4., 1.), (2., 4., 1.)
    f = np.array([250., 500., 700.])
    expected = np.exp(-2j * np.pi * f / 343.) + .5 * np.exp(-6j * np.pi * f / 343.) / 3
    for a, b in ((s, r), (r, s)):
        np.testing.assert_allclose(patch.transfer(a, [b], f, lmax=4)[0], expected, atol=1e-12, rtol=0)
    assert np.isinf(room.wall_impedances).all()
    patch.wall_impedances[left] = 1.
    assert patch.wall_impedances[left] == 3.
    for value in (np.inf, None):
        reset = patch.with_wall_impedances({left: value})
        np.testing.assert_array_equal(reset.transfer(s, [r], f), room.transfer(s, [r], f))
    kw = dict(fs=8000, fmax=2500, duration=.12, seed=4, tail=True, lmax=4, components=True)
    assert np.linalg.norm(patch.rir(s, [r], **kw)["tail"]) > 0
    with pytest.raises(ValueError, match="absorbing"):
        room.rir(s, [r], **kw)


def test_wall_impedance_uniform_limit():
    grid = np.ones((62, 62), np.uint8)
    grid[1:-1, 1:-1] = 0
    grid[30, 1:28] = grid[30, 33:-1] = 1
    args = dict(device="cpu", use_numba=False, floor_xi=4., ceiling_xi=9.)
    room = Room(grid, xi=18., **args)
    changed = room.with_wall_impedances(dict.fromkeys(range(len(room.walls)), 7.))
    ref = Room(grid, xi=7., **args)
    s, m = (4.5, 4.5, 1.4), [(3., 7.6, .2), (4.6, 4.8, 1.)]
    kw = dict(fs=8000, fmax=700, duration=.08, seed=8, tail=True, lmax=6, components=True)
    actual = pickle.loads(pickle.dumps(changed)).rir(s, m, **kw)
    expected = ref.rir(s, m, **kw)
    assert np.any(expected["d2"])
    for k in expected:
        np.testing.assert_allclose(actual[k], expected[k], atol=1e-12, rtol=1e-10)
    face = min(room.geometry.corners[0].faces)
    with pytest.raises(ValueError, match="diffracting edge"):
        room.with_wall_impedances({face: 3.})
    with pytest.raises(ValueError, match="boundary type"):
        room.with_wall_impedances(dict.fromkeys(range(len(room.walls)), np.inf))


def test_invalid_wall_materials():
    room = plane_room()
    for bad in ({-1: 4.}, {4: 2.}, {False: 2.}, {0: -1}, {0: np.nan}, {1: "4"}, [1.]):
        with pytest.raises(ValueError, match="wall"):
            room.with_wall_impedances(bad)
    with pytest.raises(ValueError, match="plane"):
        plane_room(xi=4., wall_reflection="spherical").with_wall_impedances({1: 2.})


@pytest.mark.parametrize("size", [10, 11, 20])
def test_diffuse_wall_symmetry(size):
    room = Room(np.zeros((size, size)), cell=5/size, height=3., tail_sampling="bilinear",
                backend="numpy", double_diffraction="utd", max_reflections=1)
    opts = dict(fs=6000, duration=.08, fmax=1000, lmax=7, seed=1, tail=True, components=True)
    for axis in (0, 1):
        pair = np.flatnonzero(np.isclose(np.diff(room.walls[:, :, axis], axis=1).ravel(), 0))
        a, b = [room.with_wall_impedances({i: 3.5}).rir((2.5, 2.5, 1.), [(2.5, 2.5, 2.)],
                                                       **opts)["tail"] for i in pair]
        assert np.linalg.norm(a) > 0
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-10)
    with pytest.raises(ValueError, match="tail_sampling"):
        plane_room(tail_sampling="cubic")


def test_diffuse_energy_interpolation():
    from diffractroom.tail import _diffusion_energy

    region = np.ones((5, 6), bool)
    region[1, 2] = region[2, 1] = False
    centres = [(x+.5, y+.5) for y, x in zip(*np.nonzero(region))]
    source = (1.9, 1.8)
    mic = (4.2, 2.6)

    def energy(s, points):
        return _diffusion_energy(region, 1., 2., s, points, 0., .02, 343., bilinear=True)[0]

    w = energy(source, centres)
    np.testing.assert_allclose(w.sum(axis=1) * 2, 1., rtol=1e-12)
    assert w[0, centres.index((2.5, 2.5))] == 0.
    np.testing.assert_allclose(energy(source, [mic]), energy(mic, [source]), atol=1e-15)
    region[:, 3] = False
    region[:, 4:] = False
    assert not energy(source, [mic]).any()
