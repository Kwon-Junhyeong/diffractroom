"""Correction of the UTD coefficient for absorbing faces of a 1.5 pi wedge (exterior angle n pi, n = 1.5).

Luebbers' heuristic (the reflection terms times the plane-wave reflection coefficient of the face) overestimates the
field diffracted into the shadow of a 1.5 pi wedge with absorbing faces, by up to a few dB near the shadow-side face
or for grazing incidence. The correction adds to the uniform Luebbers bracket

    delta(phi, phi') = [T1 (c(pi - b-) + c(pi - b+)) + T2 (c(pi + b-) + c(pi + b+))]          exact (Malyuzhinets)
                     - [c(pi - b-) + c(pi + b-) + R0 c(pi - b+) + Rn c(pi + b+)]                Luebbers, non-uniform

with c(x) = cot(x / 2n), b-+ = phi -+ phi', R0 = R(|sin phi'|), Rn = R(|sin(n pi - phi)|), angles from face 0
(0 .. 1.5 pi), T1 = W(a1) / W(a0), T2 = W(a2) / W(a0), a0 = phi' - Phi, a1 = phi - Phi - pi, a2 = phi - Phi + pi,
Phi = 3 pi / 4, W(a) = q(a + Phi; t_n) q(a - Phi; t_0), q(x; t) = Q(x; t) / Q(x; 0),
Q(x; t) = psi(x + pi/2 - t) psi(x - pi/2 + t) (psi: Malyuzhinets function of half-angle Phi), t = arcsin(eta') with
eta' = 1 / (xi sin beta) for each face (0 = rigid). This is the Tiberio-Pelosi-Manara form of the exact far-field
coefficient with the rigid Malyuzhinets factors divided out. Both brackets have the same residues on the shadow and
reflection boundaries, so delta is finite and frequency independent. It is tabulated on a 1-degree grid (offset from
the boundaries) for eta' in [0, 0.95] and three face combinations (both faces, face 0 only, face n only) and
interpolated; the table ships with the package (``data/utd_imp_table.npz``, rebuilt by ``build_table``).
"""
import math
import os
import warnings

import numpy as np

PHI = 3 * math.pi / 4                     # half fluid angle; exterior angle 2 PHI = 1.5 pi
N_W = 2 * PHI / math.pi                   # 1.5
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "utd_imp_table.npz")
ETAS = np.concatenate([np.linspace(0, 0.1, 11)[1:], np.linspace(0.12, 0.3, 10), np.linspace(0.35, 0.95, 13)])


def random_incidence_absorption(xi):
    """Random-incidence (Paris) absorption coefficient of a locally reacting surface.

    Parameters
    ----------
    xi : float
        Real specific impedance Z / (rho c).

    Returns
    -------
    float
        The absorption coefficient, the integral of 1 - R(theta)^2 weighted by sin(2 theta) over the angle of
        incidence.
    """
    th = np.linspace(0, math.pi / 2, 2001)[:-1]
    c = np.cos(th)
    R = (xi * c - 1) / (xi * c + 1)
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz((1 - R ** 2) * np.sin(2 * th), th))


def xi_from_absorption(alpha):
    """Real specific impedance whose random-incidence absorption is alpha.

    Parameters
    ----------
    alpha : float
        Random-incidence absorption coefficient, below 0.95 and above about 1e-5 (xi up to 1e6).

    Returns
    -------
    float
        xi, the root above 1.567, where the absorption falls with xi (the largest absorption of a real impedance is
        about 0.951).

    Raises
    ------
    ValueError
        If alpha is outside (0, 0.95) or so small that xi would exceed 1e6.
    """
    from scipy.optimize import brentq
    if not 0 < alpha < 0.95:
        raise ValueError("alpha must lie in (0, 0.95)")
    if alpha < random_incidence_absorption(1e6):
        raise ValueError("alpha %g is so small that xi would exceed 1e6" % alpha)
    return float(brentq(lambda x: random_incidence_absorption(x) - alpha, 1.5672, 1e6, xtol=1e-10))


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
    """delta for scalar angles (radians, from face 0) and face admittances eta0, etan (eta' = 1 / (xi sin beta)),
    from the Malyuzhinets function directly (slow; the table reproduces it)."""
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


def delta(phi, phip, eta0, etan):
    """Table lookup, vectorized: phi, phip (radians from face 0), eta0, etan arrays (0 = rigid face; both faces
    must use the same eta' or one of them 0). Linear in all three coordinates; eta' clipped to 0.95."""
    return _lookup("delta", phi, phip, eta0, etan)


RB_WINDOW = math.radians(60.0)   # width of the window around the reflection boundary of face 0 (tpm_T)


def _rb_window(bp):
    """Gaussian window in phi + phi' around the reflection boundary of face 0 (phi + phi' = pi): 1 there, with zero
    slope, and 1.2e-4 at the reflection boundary of face n (phi + phi' = 2 pi)."""
    return np.exp(-((bp - math.pi) / RB_WINDOW) ** 2)


def tpm_T(phi, phip, eta0, etan):
    """(T1, T2): the factors of the terms pi - beta (T1) and pi + beta (T2) of the exact coefficient, for the BTM
    terms (theta_R sign -1 -> T1, +1 -> T2). Tabulated as products with the cot sums (finite where T has a pole and
    the sum vanishes) and divided here; T = 1 where a sum is below 1e-12.

    Near the reflection boundary of face 0 (phi + phi' = pi) the product (T1 - 1) S1 is itself singular, like
    (R0 - 1) c(pi - b+), and the interpolated table cannot follow it. The lookup therefore interpolates the regular
    part g = (T1 - 1) S1 - (R0 - 1) c(pi - b+) w (window w = _rb_window; derived from the stored product in _table)
    and the singular term is added back exactly:
    P1 = S1 + g + (R0 - 1) c(pi - b+) w, P2 = c(pi + b-) + Rn c(pi + b+) + delta - g + (R0 - 1) c(pi - b+) (1 - w)."""
    phi, phip, eta0, etan = np.broadcast_arrays(*(np.asarray(v, float) for v in (phi, phip, eta0, etan)))
    # exactly on a shadow or reflection boundary the cot sums are infinite; T is continuous there (-> 1 or the
    # face reflection coefficient from both sides), so it is evaluated 1e-7 rad away
    on = np.zeros(phi.shape, bool)
    for b in (phi - phip, phi + phip):
        for sg in (1, -1):
            on |= np.abs(np.sin((math.pi + sg * b) / (2 * N_W))) < 1e-9
    phi = np.where(on, phi + 1e-7, phi)
    bm, bp = phi - phip, phi + phip
    cm1, cp1, cm2, cp2 = _cot(math.pi - bm), _cot(math.pi - bp), _cot(math.pi + bm), _cot(math.pi + bp)
    S1, S2 = cm1 + cp1, cm2 + cp2
    R = lambda s, e: np.where(e > 0, (np.abs(np.sin(s)) - e) / np.maximum(np.abs(np.sin(s)) + e, 1e-300), 1.0)
    R0, Rn = R(phip, eta0), R(N_W * math.pi - phi, etan)
    w = _rb_window(bp)
    g = _lookup("g1", phi, phip, eta0, etan)
    P1 = S1 + g + (R0 - 1) * cp1 * w
    P2 = cm2 + Rn * cp2 + _lookup("delta", phi, phip, eta0, etan) - g + (R0 - 1) * cp1 * (1 - w)
    T1 = np.where(np.abs(S1) > 1e-12, P1 / np.where(np.abs(S1) > 1e-12, S1, 1.0), 1.0)
    T2 = np.where(np.abs(S2) > 1e-12, P2 / np.where(np.abs(S2) > 1e-12, S2, 1.0), 1.0)
    return T1, T2


def _table():
    global _TAB
    if _TAB is None:
        z = np.load(TABLE)
        etas, ph, pp = z["etas"], z["phi"], z["phip"]
        # regular part of (T1 - 1) S1 for tpm_T: the reflection-boundary term of face 0 removed (face 0 absorbing:
        # combinations 0 and 1)
        g1 = z["dp1"].astype(np.float64)
        bp = ph[:, None] + pp[None, :]
        crb = _cot(math.pi - bp) * _rb_window(bp)
        for ie, e in enumerate(etas):
            R0 = (np.abs(np.sin(pp)) - e) / (np.abs(np.sin(pp)) + e)
            g1[:2, ie] -= (R0[None, :] - 1) * crb
        _TAB = ({"delta": z["delta"].astype(np.float64), "g1": g1}, etas, ph, pp)
    return _TAB


def _lookup(name, phi, phip, eta0, etan):
    D, etas, ph, pp = _table()
    D = D[name]
    phi, phip, eta0, etan = np.broadcast_arrays(*(np.asarray(v, float) for v in (phi, phip, eta0, etan)))
    combo = np.where(eta0 <= 0, 2, np.where(etan <= 0, 1, 0))
    eta = np.clip(np.maximum(eta0, etan), 0, etas[-1])
    ge = np.concatenate([[0.0], etas])                                   # eta' = 0: delta = 0
    ie = np.clip(np.searchsorted(ge, eta) - 1, 0, len(ge) - 2)
    we = (eta - ge[ie]) / (ge[ie + 1] - ge[ie])
    step = ph[1] - ph[0]
    fi = np.clip((phi - ph[0]) / step, 0, len(ph) - 1.000001)
    fj = np.clip((phip - pp[0]) / step, 0, len(pp) - 1.000001)
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    wi, wj = fi - i0, fj - j0

    def at(e_idx):
        valid = e_idx >= 0
        e = np.maximum(e_idx, 0)
        v = ((1 - wi) * (1 - wj) * D[combo, e, i0, j0] + wi * (1 - wj) * D[combo, e, i0 + 1, j0]
             + (1 - wi) * wj * D[combo, e, i0, j0 + 1] + wi * wj * D[combo, e, i0 + 1, j0 + 1])
        return np.where(valid, v, 0.0)
    return (1 - we) * at(ie - 1) + we * at(ie)
