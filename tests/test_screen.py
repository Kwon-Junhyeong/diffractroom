import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from diffractroom import MicArray, screen_transfer


PLATE = np.array([[-.5, 0., -.5], [.5, 0., -.5], [.5, 0., .5], [-.5, 0., .5]])
STANDING = PLATE + [0., 0., .5]
MIC = np.array([0., -1.25, 0.])


def _surface(src, mic, f, vertices, speed, *, direct=True):
    """Subtract the Kirchhoff integral over triangles from the free field."""
    k = 2j * np.pi * f / speed
    d = np.linalg.norm(src - mic)
    pressure = np.exp(-k * d) / d if direct else np.zeros_like(k)
    u, w = np.polynomial.legendre.leggauss(96)
    u = (u + 1) / 2
    origin = vertices[0]
    for left, right in zip(vertices[1:-1], vertices[2:]):
        a, b = left - origin, right - origin
        normal = np.cross(a, b)
        area = np.linalg.norm(normal)
        normal /= area
        points = origin + u[:, None, None] * a + (1 - u[:, None, None]) * u[None, :, None] * b
        r = np.linalg.norm(points - src, axis=2)
        s = np.linalg.norm(points - mic, axis=2)
        cos1 = abs((origin - src) @ normal) / r
        cos2 = abs((origin - mic) @ normal) / s
        weights = area * np.outer(w * (1 - u), w) / 4
        for i, wave in enumerate(k):
            gradient = (wave + 1 / r) * cos1 + (wave + 1 / s) * cos2
            pressure[i] -= np.sum(weights * np.exp(-wave * (r + s)) * gradient / (4 * np.pi * r * s))
    return pressure


@pytest.mark.parametrize("x, z", [(0., 0.), (1., 0.), (1., 1.), (1.75, .25)])
def test_screen_matches_surface_at_shadow_edge_and_corner(x, z):
    source = np.array([x, 1.25, z])
    f = np.array([8000., 125., 2500., 125.])
    actual = screen_transfer(source, MIC, f, PLATE)
    assert actual.shape == (1, len(f))
    assert_allclose(actual[0], _surface(source, MIC, f, PLATE, 343.), atol=2e-13, rtol=0)


def test_tilted_screen_with_multiple_receivers():
    rotation = Rotation.from_rotvec([.33, .12, -.82]).as_matrix()
    vertices = PLATE[:3] @ rotation + [.08, .03, .12]
    source = np.array([.22, 1.34, -.6])
    receivers = MicArray([MIC, [-.5, -1.1, .2]])
    f = np.array([2350., 500., 1.])
    out = screen_transfer(source, receivers, f, vertices, sound_speed=330.)
    for i, rec in enumerate(receivers.positions):
        expected = _surface(source, rec, f, vertices, 330.)
        assert_allclose(out[i], expected, rtol=0, atol=2e-13)
        reverse = screen_transfer(rec, source, f, vertices[::-1], sound_speed=330.)
        assert_allclose(out[i], reverse[0], rtol=0, atol=2e-13)


def test_rigid_floor_matches_surface_and_is_reciprocal():
    rotate = Rotation.from_rotvec([0., 0., 1.23]).apply
    offset = [1.34, -2.5, 0.]
    vertices = rotate(STANDING) + offset
    source = rotate([.25, 1.1, .77]) + offset
    receivers = MicArray(rotate([[.1, -1.2, .23], [.75, -1.1, 1.23]]) + offset)
    f = np.array([2350., 500., 1., 500.])
    out = screen_transfer(source, receivers, f, vertices, sound_speed=330., rigid_floor=True)
    mirror = [1., 1., -1.]
    for i, rec in enumerate(receivers.positions):
        expected = np.zeros_like(f, complex)
        for src in (source, source * mirror):
            expected += _surface(src, rec, f, vertices, 330.)
            expected += _surface(src, rec * mirror, f, vertices, 330., direct=False)
        assert_allclose(out[i], expected, rtol=0, atol=2e-13)
        reverse = screen_transfer(rec, source, f, np.roll(vertices[::-1], 1, axis=0),
                                  sound_speed=330., rigid_floor=True)
        assert_allclose(out[i], reverse[0], rtol=0, atol=2e-13)


@pytest.mark.parametrize("zs, zr", [(0., .25), (.15, 0.), (0., 0.)])
def test_rigid_floor_doubles_pressure_on_the_floor(zs, zr):
    source, rec = [.15, 1., zs], [.24, -1.2, zr]
    f = np.linspace(0., 6000., 257)
    actual = screen_transfer(source, rec, f, STANDING, rigid_floor=True)
    expected = 2 * screen_transfer(source, rec, f, PLATE * [1., 1., 2.])
    assert_allclose(actual, expected, atol=2e-13, rtol=0)


def test_rigid_floor_world_coordinates():
    rotate = Rotation.from_rotvec([0., 0., -.71]).apply

    def world(points):
        return (rotate(points) + [40.8, -40.2, 0.]).astype(np.float32)

    vertices = world(np.roll(STANDING, -1, axis=0))
    source, rec = [.12, 1.1, .85], [.2, -1.2, .31]
    expected = screen_transfer(source, rec, 1000., STANDING, rigid_floor=True)
    actual = screen_transfer(world(source), MicArray(world(rec)), 1000., vertices, rigid_floor=np.bool_(True))
    assert_allclose(actual, expected, atol=3e-5, rtol=0)
    with pytest.raises(ValueError, match="opposite"):
        screen_transfer(world(source), MicArray(world([.1, 0., .5])), 1000., vertices, rigid_floor=True)


@pytest.mark.parametrize("vertices", [
    PLATE, STANDING[:3], STANDING + [0., 0., .001], STANDING[[0, 1, 3, 2]],
    STANDING + [[0., 0., 0.], [0., 0., 0.], [0., .001, 0.], [0., .001, 0.]],
    STANDING + [[0., 0., 0.], [0., 0., 0.], [.001, 0., 0.], [0., 0., 0.]],
    STANDING + [[0., 0., 0.], [0., 0., 0.], [0., 0., .001], [0., 0., 0.]],
])
def test_invalid_rigid_floor_screen(vertices):
    with pytest.raises(ValueError, match="vertical rectangle"):
        screen_transfer(-MIC, MIC, 0., vertices, rigid_floor=True)


def test_invalid_rigid_floor_arguments():
    with pytest.raises(ValueError, match="rigid_floor"):
        screen_transfer(-MIC, MIC, 0., STANDING, rigid_floor="False")
    with pytest.raises(ValueError, match="z >= 0"):
        screen_transfer([0., 1., -.01], MIC, 0., STANDING, rigid_floor=True)
    with pytest.raises(ValueError, match="z >= 0"):
        screen_transfer(-MIC, [MIC, [0., -1., -.01]], 0., STANDING, rigid_floor=True)


def test_receiver_on_tilted_edge():
    vertices = [[0, 0, 0], [1, 2, 3], [5, 2, 5], [4, 0, 2]]
    with pytest.raises(ValueError, match="opposite"):
        screen_transfer([0, 0, -1], [.5, 1, 1.5], 1000, vertices)


def test_screen_rounding_in_world_coordinates():
    rotation = Rotation.from_euler("xyz", [31, 42, 3], degrees=True)

    def world(points):
        return (rotation.apply(points) + [40.17, 40.89, 1.83]).astype(np.float32)

    vertices = PLATE[:, [0, 2, 1]]
    src, rec = np.array([0., 0., 1.]), np.array([0., 0., -1.])
    expected = screen_transfer(src, rec, 1000., vertices)
    actual = screen_transfer(world(src), MicArray(world(rec)), 1000., world(vertices))
    assert_allclose(actual, expected, atol=3e-5, rtol=0)
    with pytest.raises(ValueError, match="opposite"):
        screen_transfer(world(src), MicArray(world([0., 0., 0.])), 1000., world(vertices))
    warped = world(vertices)
    warped[-1, 2] += .001
    with pytest.raises(ValueError, match="one plane"):
        screen_transfer(world(src), world(rec), 1000., warped)


def test_partition_at_direct_ray():
    f = np.array([110., 1500., 4600.])
    src = -MIC
    whole = screen_transfer(src, MIC, f, PLATE)
    left = screen_transfer(src, MIC, f, PLATE[:3])
    right = screen_transfer(src, MIC, f, PLATE[[0, 2, 3]])
    free = np.exp(-2j * np.pi * f * 2.5 / 343.) / 2.5
    assert_allclose(left + right - free, whole, atol=2e-13, rtol=0)


def test_screen_sweep_across_blocks_near_an_edge():
    f = np.linspace(80., 16000., 513)
    src, rec = [.4999, .0002, 0.], [.5, -.0001, 0.]
    pressure = screen_transfer(src, rec, f, PLATE)
    assert np.isfinite(pressure).all()
    reverse = screen_transfer(rec, src, f[::64], np.roll(PLATE, 1, axis=0))
    assert_allclose(pressure[:, ::64], reverse, rtol=1e-11, atol=1e-9)


@pytest.mark.parametrize("count, reverse", [(257, False), (4097, True)])
def test_screen_uniform_band_matches_individual_frequencies(count, reverse):
    src = [1.2, .9, .35]
    f = np.linspace(200., 12100., count)
    if reverse:
        f = f[::-1]
    selected = np.unique(np.r_[np.arange(0, count, 73), count - 1, count // 3, 2 * count // 3])
    expected = screen_transfer(src, MIC, f[selected], PLATE)
    actual = screen_transfer(src, MIC, f, PLATE)
    assert_allclose(actual[:, selected], expected, atol=2e-13, rtol=0)
    varied = f.copy()
    varied[selected[1]] += .0001
    expected = screen_transfer(src, MIC, varied[selected], PLATE)
    actual = screen_transfer(src, MIC, varied, PLATE)
    assert_allclose(actual[:, selected], expected, atol=2e-13, rtol=0)


@pytest.mark.parametrize("tilted", [False, True])
def test_screen_band_with_ray_at_quadrature_node(tilted):
    vertices = PLATE[:, [0, 2, 1]]
    x = .5 if tilted else np.nextafter(.5, 1.)
    y = .5 * np.polynomial.legendre.leggauss(16)[0][8]
    src, rec = np.array([[x, y, 1.25], [x, y, -1.25]])
    if tilted:
        rotate = Rotation.from_euler("xyz", [65, 22, 13], degrees=True).apply
        vertices = rotate(vertices)
        src, rec = rotate([src, rec])
    f = np.linspace(100., 500., 513)
    result = screen_transfer(src, rec, f, vertices)[0]
    direct = np.concatenate([screen_transfer(src, rec, block, vertices)[0] for block in np.array_split(f, 5)])
    assert_allclose(result, direct, atol=2e-13, rtol=0)
    keep = [0, 48, 256, 512]
    expected = _surface(src, rec, f[keep], vertices, 343.)
    assert_allclose(result[keep], expected, atol=2e-13, rtol=0)


def test_screen_frequency_order_and_cutoff():
    freqs = np.array([-20., 0., .99, 300., 1700.])[::-1]
    actual = screen_transfer(-MIC, MIC, freqs, PLATE)
    assert actual.shape == (1, 5)
    assert actual.dtype == np.complex128
    assert (actual[0, 2:] == 0).all()
    for i in (0, 1):
        single = screen_transfer(-MIC, MIC, freqs[i], PLATE[::-1])
        assert single.shape == (1, 1)
        assert_allclose(actual[0, i], single[0, 0], atol=2e-13, rtol=0)


@pytest.mark.parametrize("vertices", [
    PLATE[:2], PLATE[[0, 1, 1, 3]], PLATE[[0, 1, 3, 2]], PLATE[[0, 1, 2, 3, 0]],
    np.vstack((PLATE[:2], [.1, 0, -.2], PLATE[2:])),
    np.vstack((PLATE[:2], [.5, 0, .1], PLATE[2:])),
    np.vstack((PLATE[:3], [-.5, .1, .5])), PLATE * np.nan, PLATE.astype(complex),
])
def test_invalid_screen(vertices):
    with pytest.raises(ValueError, match="vertices"):
        screen_transfer(-MIC, MIC, 1000., vertices)


@pytest.mark.parametrize("args", [
    dict(source=[1., 2.]), dict(source=[0., 0., 0.]), dict(source=[0., np.nan, 1.]),
    dict(array=[MIC, -MIC]), dict(array=[MIC, PLATE[0]]), dict(array=[]),
    dict(freqs=[1000., float("inf")]), dict(sound_speed=0.),
])
def test_invalid_screen_arguments(args):
    values = dict(source=-MIC, array=MIC, freqs=0., vertices=PLATE)
    values.update(args)
    with pytest.raises(ValueError):
        screen_transfer(**values)
