"""Test random-incidence absorption, its inverse and the impedance wedge table."""
from contextlib import contextmanager

import numpy as np
import pytest

from diffractroom import impedance


def test_absorption_inverse():
    for a in (0.05, 0.32, 0.8):
        assert impedance.random_incidence_absorption(impedance.xi_from_absorption(a)) == pytest.approx(a, abs=1e-8)


def test_absorption_arrays():
    # The number of materials can equal the number of angles in the integral.
    x = np.resize([1., 18., 124.], 2000)
    expected = np.resize([0.9096450062975902, 0.3224318088395736, 0.06000779461566947], x.size)
    np.testing.assert_allclose(impedance.random_incidence_absorption(x), expected, rtol=1e-13)
    a = np.array([[.01, .32], [.88, .75]])[:, ::-1]
    xi = impedance.xi_from_absorption(a)
    assert xi.shape == a.shape and (xi > 1.567).all()
    np.testing.assert_allclose(impedance.random_incidence_absorption(xi), a, rtol=1e-10)
    for fn, value in [(impedance.random_incidence_absorption, 18.), (impedance.xi_from_absorption, .32)]:
        assert isinstance(fn(np.array(value)), float)
        assert fn([value]).shape == (1,)
        assert fn(np.empty((2, 0))).shape == (2, 0)


def test_absorption_low_loss_limits():
    x = np.array([np.finfo(float).smallest_subnormal, 1e-22, 1e22, np.finfo(float).max])
    with np.errstate(all="raise"):
        a = impedance.random_incidence_absorption(x)
    assert np.all(np.isfinite(a) & (a > 0))
    # The angular quadrature ends one step short of grazing incidence.
    assert a[1] / x[1] == pytest.approx(8 / 3, rel=1e-6)
    np.testing.assert_allclose(a[2:] * x[2:], 8., rtol=1e-3)


def test_inverse_limits():
    lower = impedance.random_incidence_absorption(1e6)
    alpha = [lower, np.nextafter(.95, 0.)]
    xi = impedance.xi_from_absorption(alpha)
    assert xi[0] == 1e6
    np.testing.assert_allclose(impedance.random_incidence_absorption(xi), alpha, rtol=1e-10)
    for invalid in (np.nextafter(lower, 0.), .95, 1.):
        with pytest.raises(ValueError, match="alpha"):
            impedance.xi_from_absorption([.32, invalid])


@pytest.mark.parametrize("bad", [0., -1., np.nan, np.inf, -np.inf, 1j, True, None, "0.1", [.2, np.nan]])
def test_invalid_material(bad):
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="xi"):
            impedance.random_incidence_absorption(bad)
        with pytest.raises(ValueError, match="alpha"):
            impedance.xi_from_absorption(bad)


def test_impedance_table_against_exact():
    for phi, php, eta in ((4.0, 0.7, 0.2), (3.3, 1.2, 0.5)):
        exact = impedance.delta_exact(phi, php, eta, eta)
        assert impedance.delta(phi, php, eta, eta) == pytest.approx(exact, abs=2e-3 * max(1.0, abs(exact)))


def test_face_combinations_share_interpolation():
    phi = np.radians([0., .25, 42., 90., 180., 270.])[None, :]
    phip = np.pi - phi[:, :5].T
    eta = np.array([0., .005, .12, .25, 1.1])[:, None]
    w0, wn = np.abs(np.sin(phi)), np.abs(np.cos(phip))
    a, b = impedance._tpm(phi, phip, eta)
    d = []
    for i, (x, y) in enumerate(((eta, eta), (eta, 0.), (0., eta))):
        expected = impedance.tpm_T(phi, phip, x, y)
        np.testing.assert_array_equal((a[i], b[i]), expected)
        d.append(impedance.delta(phi, phip, x, y))
    combined = w0 * wn * d[0] + w0 * (1 - wn) * d[1] + (1 - w0) * wn * d[2]
    np.testing.assert_array_equal(impedance._mixed_delta(phi, phip, eta, w0, wn), combined)


def test_pair_factors_at_an_absorbing_face():
    a, b = np.radians([[25., 54., 207.], [99., 235., 243.]])
    eta = np.array([.01, .1, .3])
    one, zero = np.ones_like(a), np.zeros_like(a)
    weights = impedance._pair_factors(a, b, eta, one, zero, one)
    np.testing.assert_array_equal(impedance._pair_factors(a, b, eta, one, zero, zero), np.ones((4, 3)))

    def angular_sum(u, v, w):
        angles = np.array([u + v, u - v, v - u, -u - v])
        phase = (np.pi + angles) * (2 / 3)
        return (w * np.sin(phase) / (1.3 - np.cos(phase))).sum(axis=0)

    expected = []
    for x, y, e0, en in ((a, b, eta, zero), (1.5 * np.pi - a, 1.5 * np.pi - b, zero, eta)):
        for u, v in ((x, y), (y, x)):
            minus, plus = impedance.tpm_T(v, u, e0, en)
            expected.append(angular_sum(u, v, [plus, minus, plus, minus]))
    np.testing.assert_allclose(angular_sum(a, b, weights), np.mean(expected, axis=0), atol=1e-13)


def test_table_closes_on_failure_and_reuses_success(monkeypatch):
    records = []
    table = dict(etas=np.array([.1]), phi=np.array([.1, .2]), phip=np.array([.3, .4]), dp1=np.zeros((3, 1, 2, 2)))

    @contextmanager
    def load(path):
        assert path == impedance.TABLE
        records.append("open")
        try:
            yield table
        finally:
            records.append("closed")

    monkeypatch.setattr(impedance, "_TAB", None)
    monkeypatch.setattr(np, "load", load)
    with pytest.raises(KeyError):
        impedance._table()
    assert records == ["open", "closed"]
    table["delta"] = np.ones_like(table["dp1"])
    assert impedance._table() is impedance._table()
    assert records == ["open", "closed"] * 2
    tables = impedance._table()[0]
    assert "g1" not in tables
    impedance.tpm_T(.2, .3, .1, .1)
    assert "g1" in tables
    assert impedance._table(btm=True)[0] is tables
    assert records == ["open", "closed"] * 3
