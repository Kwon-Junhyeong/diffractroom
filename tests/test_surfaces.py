"""Floor and ceiling images with different boundary impedances."""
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
