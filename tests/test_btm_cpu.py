"""CPU quadrature at a path length limit."""
import numpy as np
import pytest


def test_triple_cut_preserves_boundary_and_interior_gaps():
    pytest.importorskip("numba")
    from diffractroom._numba_btm import _triple_part

    # The first accepted point lies on the limit. Regrouping the last two
    # legs before adding them to the first two would round it outwards.
    m = np.array([[.2, .2], [.2, .5], [.2, .2]])
    d = np.full_like(m, .1)
    first = m, d, np.zeros_like(m), np.ones_like(m)
    g = np.array([[.3, 0., -.4, 0., .2], [.2, .1, .3, -.2, .5], [0., .1, 0., .1, .2]])
    e, l = np.hypot(.2, g), np.hypot(.1, g)
    gain = np.arange(1., g.size + 1).reshape(g.shape)
    third = e, g, l, gain
    params = (1., 0., 0., 0., 1., 1., 1., 1.), .1, .2, 1., 1., .1
    bins = np.zeros(12)
    _triple_part(first, third, *params, .6, 0., 1, 5, bins)
    expected = np.zeros_like(bins)
    for row in range(1, 5):
        i, j = divmod(row, m.shape[1])
        keep = m[i, j] + d[i, j] + e + l <= .6
        masked = e, g, l, np.where(keep, gain, 0.)
        _triple_part(first, masked, *params, np.inf, 0., row, row + 1, expected)
    assert expected.sum() > 0.
    np.testing.assert_array_equal(bins, expected)
