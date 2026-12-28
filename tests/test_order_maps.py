"""Cumulative levels and signed differences from a single transfer grid."""

import numpy as np
import pytest

from diffractroom import Room
from diffractroom.plot import OrderMaps
from examples.scenes import door_grid


def test_maps_from_doorway():
    room = Room(door_grid(), backend="numpy", double_diffraction="utd", use_numba=False)
    source = (4.5, 4.5, 1.4)
    x, y = [3., 4.5, 6., 6.8], [7.6, 6.1, 4.5]
    parts = room.transfer_grid(source, x, y, 1.4, [250., 700.], lmax=8., components=True)
    maps = OrderMaps(x, y, parts)
    assert maps.levels.shape == (5, 3, 4)
    assert np.isnan(maps.levels[:, 1, :2]).all()  # wall
    assert np.isnan(maps.levels[:, 2, 1]).all()   # source
    assert np.isfinite(maps.levels[-1, 0]).all()
    with np.errstate(divide="ignore"):
        expected = 20 * np.log10(np.linalg.norm(sum(parts.values()), axis=-1) / np.sqrt(2))
    np.testing.assert_allclose(maps.levels[4], expected, atol=1e-12)


def test_add_complex_pressures_in_order_before_averaging_power():
    spec = np.array([[[1j, -1j], [1., 1.]]])
    first = np.array([[[-1j, -1j], [-.5, -.5]]])
    parts = {f"d{i}": np.zeros_like(spec) for i in range(5, 1, -1)}
    parts.update(d1=first, spec=spec)
    parts["d5"][0, 0] = [0., 1j]
    maps = OrderMaps([1., 2.], [3.], parts)
    np.testing.assert_array_equal(maps.levels[0], [[0., 0.]])
    np.testing.assert_allclose(maps.change(1), [[10 * np.log10(2), -20 * np.log10(2)]])
    np.testing.assert_allclose(maps.change(5), [[-20 * np.log10(2), 0.]])
    np.testing.assert_array_equal(spec, [[[1j, -1j], [1., 1.]]])


def test_silence_and_walls():
    spec = np.array([[[0.], [0.], [1.], [np.nan]]])
    first = np.array([[[0.], [1.], [-1.], [np.nan]]])
    with np.errstate(all="raise"):
        maps = OrderMaps(range(4), [0], dict(spec=spec, d1=first))
        np.testing.assert_array_equal(maps.levels[0], [[-np.inf, -np.inf, 0., np.nan]])
        np.testing.assert_array_equal(maps.change(1), [[0., np.inf, -np.inf, np.nan]])
    for order in (0, -1, 2, 1., True):
        with pytest.raises(ValueError, match="order"):
            maps.change(order)


@pytest.mark.parametrize("axis", [
    [], [1., np.inf], [[1., 2.]], [1., 1.], [1., 4., 2.], [True, False], [True, 2.], ["1", "2"],
])
def test_invalid_coordinates(axis):
    with pytest.raises(ValueError, match="x must"):
        OrderMaps(axis, [1.], {"spec": np.zeros((1, 2, 1))})


def test_masked_inputs():
    x = np.ma.array([1., 2.], mask=[False, True])
    spec = np.ma.array([[[1.], [99.]]], mask=[[[False], [True]]])
    with pytest.raises(ValueError, match="masked coordinates"):
        OrderMaps(x, [3.], {"spec": spec.data})
    with pytest.raises(ValueError, match="masked pressures"):
        OrderMaps(x.data, [3.], {"spec": spec})


def test_invalid_components():
    spec = np.ones((1, 2, 2), complex)
    partial = spec.copy()
    partial[0, 1, 0] = np.nan
    for parts in (spec, {}, {"d1": spec}, {"spec": spec, "d2": spec}, {"spec": partial},
                  {"spec": spec[0]}, {"spec": spec[..., :0]}, {"spec": spec.transpose(1, 0, 2)},
                  {"spec": spec, "d1": spec[..., :1]}, {"spec": spec, "d1": np.full_like(spec, np.nan)},
                  {"spec": np.full_like(spec, np.inf)}):
        with pytest.raises(ValueError):
            OrderMaps([1., 2.], [3.], parts)


def test_plot_coordinates_masks_and_limits():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    spec = np.array([[0., 1., np.nan], [.01, .1, .1]])[..., None]
    first = np.array([[.1, -1., np.nan], [.01, -.05, 0.]])[..., None]
    maps = OrderMaps([1., 2., 4.], [3., 2.], dict(spec=spec, d1=first))
    fig, axes = plt.subplots(1, 2, layout="constrained")
    try:
        assert maps.plot(0, ax=axes[0]) is axes[0]
        assert maps.plot(1, change=True, ax=axes[1]) is axes[1]
        fig.canvas.draw()
        for ax, limits in zip(axes, [(-60, 0), (-4, 4)]):
            mesh, = ax.collections
            assert mesh.get_clim() == limits
            assert ax.get_aspect() == 1
            np.testing.assert_array_equal(mesh.get_coordinates()[0, :, 0], [.5, 1.5, 3., 5.])
            np.testing.assert_array_equal(mesh.get_coordinates()[:, 0, 1], [3.5, 2.5, 1.5])
            np.testing.assert_array_equal(np.ma.getmaskarray(mesh.get_array()).reshape(2, 3), np.isnan(spec[..., 0]))
        assert "1 m" in axes[0].collections[0].colorbar.ax.get_xlabel()
        np.testing.assert_array_equal(axes[1].collections[0].get_array().reshape(2, 3)[0, :2], [4., -4.])
        assert maps.change(1)[1, 0] > 4 and maps.change(1)[1, 1] < -4
        with pytest.raises(ValueError, match="order"):
            maps.plot(0, change=True)
        with pytest.raises(ValueError, match="two coordinates"):
            OrderMaps([1.], [1.], {"spec": np.ones((1, 1, 1))}).plot(0)
    finally:
        plt.close(fig)


def test_finite_pressures_near_limits():
    p = np.array([[[1e-200], [1e200], [0.]]])
    maps = OrderMaps([0, 1, 2], [0], {"spec": p})
    np.testing.assert_allclose(maps.levels[0, 0], [-4000, 4000, -np.inf])
