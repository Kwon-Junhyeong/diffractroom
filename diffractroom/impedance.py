"""Malyuzhinets correction to the UTD coefficient for absorbing wedge faces.

Angles run from face 0 to face n over 3 pi / 2 radians. The lookup table stores the difference between
the impedance and Luebbers brackets. See docs/method.md, "Absorbing faces".
"""
import math
import os
import warnings
from functools import lru_cache
from threading import Lock

import numpy as np
from scipy.special import wofz

PHI = 3 * math.pi / 4                     # Half the exterior angle (rad)
N_W = 2 * PHI / math.pi
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "utd_imp_table.npz")
ETAS = np.concatenate([np.linspace(0, 0.1, 11)[1:], np.linspace(0.12, 0.3, 10), np.linspace(0.35, 0.95, 13)])

_ANGLES = np.linspace(0, math.pi / 2, 2001)[:-1]
_COS = np.cos(_ANGLES)
_WEIGHT = 4 * _COS * np.sin(2 * _ANGLES)
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _boundary_loss(x):
    """Weyl–van der Pol boundary loss for exp(-ikr), x = sqrt(kL) (cos(theta) + 1/xi)."""
    w = (.5 + .5j) * x
    return (1. + 1j * np.sqrt(np.pi) * w * wofz(w)).conj()


@lru_cache(maxsize=1)
def _loss_spline():
    """Cubic coefficients on t = x / (1 + x) for devices without a complex error function."""
    from scipy.interpolate import CubicSpline

    t = np.linspace(0., 1., 2049)
    y = np.r_[_boundary_loss(t[:-1] / (1. - t[:-1])), 0j]
    return CubicSpline(np.arange(len(t)), y)


def spherical_reflection(xp, k, xi):
    """Return a reflection coefficient evaluator for one frequency grid."""
    root = xp.sqrt(k)[None, :]
    spline = _loss_spline()
    intervals = len(spline.x) - 1
    if xp is not np:
        dtype = xp.complex128 if k.dtype == xp.float64 else xp.complex64
        table = xp.as_tensor(spline.c.T, dtype=dtype, device=k.device)

    def evaluate(cosine, length):
        c = np.nan_to_num(cosine)
        strength = np.where(np.isnan(cosine), 0., 2. / (1. + xi * c))
        scale = np.sqrt(length) * (c + 1. / xi)
        if xp is not np:
            scale, strength = xp.as_tensor(np.stack((scale, strength)), dtype=k.dtype, device=k.device)
        x = scale[:, None] * root
        t = intervals * (1. - 1. / (1. + x))
        if xp is np:
            loss = spline(t)
        else:
            i = t.long().clamp_max(intervals - 1)
            u = t - i
            a, b, c, d = table[i].unbind(dim=2)
            loss = ((a * u + b) * u + c) * u + d
        return 1. + strength[:, None] * (loss - 1.)

    return evaluate


def _material_values(name, values):
    x = np.asarray(values)
    if x.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    with np.errstate(over="ignore", under="ignore"):
        x = x.astype(float, copy=False)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be finite")
    return x


def _absorption(xi):
    """Integrate over the last axis for a scalar or a block of impedances."""
    # Scale 4 xi cos(theta) / (1 + xi cos(theta))^2 before integration to retain both low-loss limits.
    with np.errstate(under="ignore"):
        lo = np.minimum(xi, 1.)
        hi = np.maximum(xi, 1.)
        den = 1. / hi[..., None] + lo[..., None] * _COS
        return _trapz(_WEIGHT / den ** 2, _ANGLES) * lo / hi


def random_incidence_absorption(xi):
    """Random-incidence (Paris) absorption coefficient of a locally reacting surface.

    Parameters
    ----------
    xi : float or array_like
        Finite positive real specific impedance Z / (rho c).

    Returns
    -------
    float or ndarray
        The absorption coefficient, the integral of 1 - R(theta)^2 weighted by sin(2 theta) over the angle of
        incidence. Arrays retain the shape of xi.

    Raises
    ------
    ValueError
        If an impedance is nonpositive, nonfinite or not real.
    """
    x = _material_values("xi", xi)
    if np.any(x <= 0):
        raise ValueError("xi must be positive")
    if not x.ndim:
        return float(_absorption(x))
    flat = x.ravel()
    out = np.empty(flat.size)
    # Limit each temporary array of angular samples to about 1 MiB.
    for start in range(0, flat.size, 64):
        out[start:start + 64] = _absorption(flat[start:start + 64])
    return out.reshape(x.shape)


def xi_from_absorption(alpha):
    """Real specific impedance whose random-incidence absorption is alpha.

    Parameters
    ----------
    alpha : float or array_like
        Random-incidence absorption coefficient, from random_incidence_absorption(1e6) up to but excluding 0.95.

    Returns
    -------
    float or ndarray
        xi, the root above 1.567, where the absorption falls with xi (the largest absorption of a real impedance is
        about 0.951). Arrays retain the shape of alpha.

    Raises
    ------
    ValueError
        If a coefficient is not real, is outside (0, 0.95) or is so small that xi would exceed 1e6.
    """
    from scipy.optimize import brentq
    a = _material_values("alpha", alpha)
    if np.any((a <= 0) | (a >= 0.95)):
        raise ValueError("alpha must lie in (0, 0.95)")
    if np.any(a < _absorption(1e6)):
        raise ValueError("alpha is so small that xi would exceed 1e6")
    out = np.empty(a.shape)
    for i, value in enumerate(a.flat):
        out.flat[i] = brentq(lambda x: _absorption(x) - value, 1.5672, 1e6, xtol=1e-10)
    return out if a.ndim else out.item()


def _lnpsi_strip(z):
    from scipy.integrate import quad
    a, b = math.pi / 2, 2 * PHI

    def f(t):
        if t < 1e-6:
            return z * z / (2 * b) + 0j
        den = (1 + np.exp(-2 * a * t)) * (1 - np.exp(-2 * b * t)) * t
        return (2 * (np.exp((z - a - b) * t) + np.exp((-z - a - b) * t)) - 4 * np.exp(-(a + b) * t)) / den
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        re = quad(lambda t: f(t).real, 0, 80, limit=400)[0]
        im = quad(lambda t: f(t).imag, 0, 80, limit=400)[0]
    return -0.5 * (re + 1j * im)


def lnpsi(z):
    """log of the Malyuzhinets function psi_PHI(z): integral representation in its strip, functional equation
    psi(z + 2 PHI) / psi(z - 2 PHI) = cot(z / 2 + pi / 4) outside."""
    z = complex(z)
    if z.real < 0:
        z = -z
    if z.real <= 2 * PHI + math.pi / 2 - 0.3:
        return _lnpsi_strip(z)
    return lnpsi(z - 4 * PHI) + np.log(1 / np.tan((z - 2 * PHI) / 2 + math.pi / 4) + 0j)


def psi(z):
    return np.exp(lnpsi(z))


def _q(x, t):
    return (psi(x + math.pi / 2 - t) * psi(x - math.pi / 2 + t) / (psi(x + math.pi / 2) * psi(x - math.pi / 2))).real


def _cot(x):
    return 1 / np.tan(x / (2 * N_W))


def delta_exact(phi, phip, eta0, etan):
    """Compute the impedance correction for scalar angles (rad from face 0) and face admittances eta0 and etan."""
    t0, tn = math.asin(min(eta0, 0.999)), math.asin(min(etan, 0.999))
    W = lambda a: _q(a + PHI, tn) * _q(a - PHI, t0)
    w0 = W(phip - PHI)
    T1, T2 = W(phi - PHI - math.pi) / w0, W(phi - PHI + math.pi) / w0
    bm, bp = phi - phip, phi + phip
    R = lambda s, e: (abs(math.sin(s)) - e) / (abs(math.sin(s)) + e) if e > 0 else 1.0
    R0, Rn = R(phip, eta0), R(N_W * math.pi - phi, etan)
    exact = T1 * (_cot(math.pi - bm) + _cot(math.pi - bp)) + T2 * (_cot(math.pi + bm) + _cot(math.pi + bp))
    lueb = _cot(math.pi - bm) + _cot(math.pi + bm) + R0 * _cot(math.pi - bp) + Rn * _cot(math.pi + bp)
    return exact - lueb


def build_table(path=TABLE, verbose=True):
    """Tabulate delta and (T1 - 1) S1 (for tpm_T) on phi = (i + 0.25) deg, phi' = (j + 0.5) deg (never on a
    boundary), for ETAS and the face combinations 0: both faces eta, 1: face 0 only, 2: face n only."""
    ph = np.radians(np.arange(270) + 0.25)
    pp = np.radians(np.arange(270) + 0.5)
    out = np.zeros((3, len(ETAS), len(ph), len(pp)), np.float32)
    out1 = np.zeros_like(out)
    cache = {}

    def q(x, t):
        key = (round(x, 12), round(t, 12))
        if key not in cache:
            cache[key] = _q(x, t)
        return cache[key]
    for ie, eta in enumerate(ETAS):
        t = math.asin(eta)
        for combo, (t0, tn) in enumerate(((t, t), (t, 0.0), (0.0, t))):
            e0, en = math.sin(t0), math.sin(tn)
            W = lambda a: q(a + PHI, tn) * q(a - PHI, t0)
            w0 = np.array([W(p - PHI) for p in pp])
            w1 = np.array([W(p - PHI - math.pi) for p in ph])
            w2 = np.array([W(p - PHI + math.pi) for p in ph])
            T1, T2 = w1[:, None] / w0[None, :], w2[:, None] / w0[None, :]
            bm, bp = ph[:, None] - pp[None, :], ph[:, None] + pp[None, :]
            R0 = (np.abs(np.sin(pp)) - e0) / (np.abs(np.sin(pp)) + e0)
            Rn = (np.abs(np.sin(N_W * math.pi - ph)) - en) / (np.abs(np.sin(N_W * math.pi - ph)) + en)
            exact = T1 * (_cot(math.pi - bm) + _cot(math.pi - bp)) + T2 * (_cot(math.pi + bm) + _cot(math.pi + bp))
            lueb = (_cot(math.pi - bm) + _cot(math.pi + bm) + R0[None, :] * _cot(math.pi - bp)
                    + Rn[:, None] * _cot(math.pi + bp))
            out[combo, ie] = exact - lueb
            out1[combo, ie] = (T1 - 1) * (_cot(math.pi - bm) + _cot(math.pi - bp))
        if verbose:
            print("eta' %.3f done" % eta, flush=True)
    np.savez_compressed(path, delta=out, dp1=out1, etas=ETAS, phi=ph, phip=pp)


_TAB = None
_TABLE_LOCK = Lock()


def delta(phi, phip, eta0, etan):
    """Table lookup, vectorized: phi, phip (radians from face 0), eta0, etan arrays (0 = rigid face; both faces
    must use the same eta' or one of them 0). Linear in all three coordinates; eta' clipped to 0.95."""
    return _interpolator(phi, phip, eta0, etan)("delta")


def _mixed_delta(phi, phip, eta, w0, wn):
    """Blend both absorbing faces, face 0 alone and face n alone at the same table coordinates."""
    both, first, last = _interpolator(phi, phip, eta)("delta")
    return w0 * wn * both + w0 * (1 - wn) * first + (1 - w0) * wn * last


RB_WINDOW = math.radians(60.0)   # Face 0 reflection window (rad)


def _rb_window(bp):
    """Gaussian window in phi + phi' around the reflection boundary of face 0 (phi + phi' = pi): 1 there, with zero
    slope, and 1.2e-4 at the reflection boundary of face n (phi + phi' = 2 pi)."""
    return np.exp(-((bp - math.pi) / RB_WINDOW) ** 2)


def tpm_T(phi, phip, eta0, etan):
    """Return the BTM factors T1 and T2 for negative and positive receiver-angle terms.

    Interpolate the regular part of (T1 - 1) S1 and restore the pole at phi + phip = pi.
    Use unit factors where the corresponding cotangent sum has magnitude at most 1e-12.
    """
    return _tpm(phi, phip, eta0, etan)


def _tpm(phi, phip, eta0, etan=None):
    """With a single admittance, evaluate the three face combinations together."""
    values = phi, phip, eta0, eta0 if etan is None else etan
    phi, phip, e0, en = np.broadcast_arrays(*(np.asarray(v, float) for v in values))
    # Offset by 1e-7 rad to avoid cotangent poles at shadow and reflection boundaries.
    on = np.zeros(phi.shape, bool)
    for b in (phi - phip, phi + phip):
        for sg in (1, -1):
            on |= np.abs(np.sin((math.pi + sg * b) / (2 * N_W))) < 1e-9
    phi = np.where(on, phi + 1e-7, phi)
    bm, bp = phi - phip, phi + phip
    cm1, cp1, cm2, cp2 = _cot(math.pi - bm), _cot(math.pi - bp), _cot(math.pi + bm), _cot(math.pi + bp)
    S1, S2 = cm1 + cp1, cm2 + cp2
    R = lambda s, e: np.where(e > 0, (np.abs(np.sin(s)) - e) / np.maximum(np.abs(np.sin(s)) + e, 1e-300), 1.0)
    R0, Rn = R(phip, e0), R(N_W * math.pi - phi, en)
    if etan is None:
        one = np.ones_like(R0)
        R0 = np.stack((R0, R0, one))
        Rn = np.stack((Rn, one, Rn))
    w = _rb_window(bp)
    lookup = _interpolator(phi, phip, e0, etan, btm=True)
    g = lookup("g1")
    P1 = S1 + g + (R0 - 1) * cp1 * w
    P2 = cm2 + Rn * cp2 + lookup("delta") - g + (R0 - 1) * cp1 * (1 - w)
    T1 = np.where(np.abs(S1) > 1e-12, P1 / np.where(np.abs(S1) > 1e-12, S1, 1.0), 1.0)
    T2 = np.where(np.abs(S2) > 1e-12, P2 / np.where(np.abs(S2) > 1e-12, S2, 1.0), 1.0)
    return T1, T2


def _pair_factors(incident, outgoing, eta, w0, wn, fade):
    """Average the BTM angular factors over ray reversal and both choices of reference face."""
    end = N_W * math.pi
    ph = np.stack((outgoing, incident, end - outgoing, end - incident))
    w0, wn = np.stack((w0, w0, wn, wn)), np.stack((wn, wn, w0, w0))
    both, first, last = w0 * wn, w0 * (1 - wn), (1 - w0) * wn

    def mix(values):
        a, b, c = values
        return 1 + fade * (both * (a - 1) + first * (b - 1) + last * (c - 1))

    minus, plus = map(mix, _tpm(ph, ph[[1, 0, 3, 2]], eta))
    # Reversing a ray exchanges the mixed signs. Swapping faces flips both signs.
    pos, back_pos = .25 * (plus[:2] + minus[2:])
    neg, back_neg = .25 * (minus[:2] + plus[2:])
    return pos + back_pos, neg + back_pos, pos + back_neg, neg + back_neg


def _table(*, btm=False):
    """Load the pole correction only for the BTM integrals."""
    global _TAB
    if _TAB is not None and (not btm or "g1" in _TAB[0]):
        return _TAB
    with _TABLE_LOCK:
        if _TAB is None:
            with np.load(TABLE) as z:
                _TAB = ({"delta": z["delta"]}, z["etas"], z["phi"], z["phip"])
        tables, etas, ph, pp = _TAB
        if btm and "g1" not in tables:
            with np.load(TABLE) as z:
                g1 = z["dp1"].astype(np.float64)
            # Remove the pole at the face 0 reflection boundary for combinations 0 and 1.
            bp = ph[:, None] + pp[None, :]
            crb = _cot(math.pi - bp) * _rb_window(bp)
            for ie, e in enumerate(etas):
                R0 = (np.abs(np.sin(pp)) - e) / (np.abs(np.sin(pp)) + e)
                g1[:2, ie] -= (R0[None, :] - 1) * crb
            tables["g1"] = g1
        return _TAB


def _interpolator(phi, phip, eta0, etan=None, *, btm=False):
    """Share trilinear weights across tables and, for a single admittance, all face combinations."""
    tables, etas, ph, pp = _table(btm=btm)
    phi, phip, eta = (np.asarray(v, float) for v in (phi, phip, eta0))
    if etan is None:
        combo = slice(None)
    else:
        en = np.asarray(etan, float)
        combo = np.where(eta <= 0, 2, np.where(en <= 0, 1, 0))
        eta = np.maximum(eta, en)
    eta = np.clip(eta, 0, etas[-1])
    ge = np.concatenate([[0.0], etas])                                   # eta' = 0: delta = 0
    ie = np.clip(np.searchsorted(ge, eta) - 1, 0, len(ge) - 2)
    we = (eta - ge[ie]) / (ge[ie + 1] - ge[ie])
    step = ph[1] - ph[0]
    fi = np.clip((phi - ph[0]) / step, 0, len(ph) - 1.000001)
    fj = np.clip((phip - pp[0]) / step, 0, len(pp) - 1.000001)
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    wi, wj = fi - i0, fj - j0
    w00, w10 = (1 - wi) * (1 - wj), wi * (1 - wj)
    w01, w11 = (1 - wi) * wj, wi * wj

    def at(D, e_idx):
        e = np.maximum(e_idx, 0)
        v = (w00 * D[combo, e, i0, j0] + w10 * D[combo, e, i0 + 1, j0]
             + w01 * D[combo, e, i0, j0 + 1] + w11 * D[combo, e, i0 + 1, j0 + 1])
        return np.where(e_idx >= 0, v, 0.)

    def lookup(name):
        values = tables[name]
        return (1 - we) * at(values, ie - 1) + we * at(values, ie)

    return lookup
