"""Edge diffraction by vertical 1.5 pi wedges: Kouyoumjian-Pathak UTD and the second-order Biot-Tolstoy-Medwin
edge-source integral (Svensson's formulation).

Time convention e^{j w t}: a path of length L contributes e^{-j k L}. The UTD functions are written for an array
namespace ``xp`` (``torch`` or ``numpy``), so single and UTD double diffraction run without PyTorch; the BTM
integrals need PyTorch (CPU or GPU).
"""
import math

import numpy as np
from scipy.special import fresnel

from .geometry import C_SOUND

try:
    import torch
except ImportError:                       # BTM then raises a clear error; the UTD runs on numpy
    torch = None

NU_W = 2.0 / 3.0                          # pi / exterior angle of the 1.5 pi wedges
_E_P4 = complex(math.cos(math.pi / 4), math.sin(math.pi / 4))
_E_M4 = complex(math.cos(-math.pi / 4), math.sin(-math.pi / 4))


def require_torch():
    if torch is None:
        raise ImportError("this configuration needs PyTorch (second-order BTM edge diffraction): pip install torch; "
                          "or ask for UTD only with double_diffraction='utd'")
    return torch


def _is_torch(xp):
    return torch is not None and xp is torch


def _clamp(xp, x, lo, hi):
    return torch.clamp(x, lo, hi) if _is_torch(xp) else np.clip(x, lo, hi)


def _as_index(xp, x):
    return x.long() if _is_torch(xp) else x.astype(np.int64)


def _cast(xp, x, like):
    return x.to(like.dtype) if _is_torch(xp) else x.astype(like.dtype)


def F_tr(X):
    """Kouyoumjian-Pathak transition function F(X) = 2j sqrt(X) e^{jX} int_{sqrt X}^inf e^{-j t^2} dt, X >= 0."""
    X = np.maximum(X, 1e-12)
    u = np.sqrt(X)
    S, Cf = fresnel(u * np.sqrt(2 / np.pi))
    tail = np.sqrt(np.pi / 2) * ((0.5 - Cf) - 1j * (0.5 - S))
    return 2j * u * np.exp(1j * X) * tail


_FT = {}


def _F_table(xp, like):
    """Table of F_tr on a log grid of X from 1e-8 to 1e5, in the namespace, device and precision of 'like'."""
    if _is_torch(xp):
        key = ("torch", str(like.device), like.dtype)
    else:
        key = ("numpy", like.dtype.str)
    if key not in _FT:
        u = np.linspace(math.log(1e-8), math.log(1e5), 60001)
        Fv = F_tr(np.exp(u))
        if _is_torch(xp):
            ct = torch.complex128 if like.dtype == torch.float64 else torch.complex64
            tab = torch.tensor(Fv, dtype=ct, device=like.device)
        else:
            tab = Fv.astype(np.complex128)
        _FT[key] = (float(u[0]), float(u[1] - u[0]), tab)
    return _FT[key]


def F_t(xp, X):
    """F_tr for a real array X >= 0: linear interpolation of a table in log X between 1e-8 and 1e5, the small-X
    series below and the asymptotic series above."""
    u0, du, Tb = _F_table(xp, X)
    p = (xp.log(_clamp(xp, X, 1e-8, 1e5)) - u0) / du
    i = _clamp(xp, xp.floor(p), 0, len(Tb) - 2)
    w = p - i
    i = _as_index(xp, i)
    out = Tb[i] * (1 - w) + Tb[i + 1] * w
    e = _E_P4
    small = (xp.sqrt(math.pi * X) - 2 * X * e) * e
    big = 1 + 1j / (2 * X) - 3 / (4 * X ** 2)
    out = xp.where(X < 1e-8, _cast(xp, small, out), out)
    return xp.where(X > 1e5, _cast(xp, big, out), out)


def a_pm(beta, n, sign):
    """a^{+-}(beta) = 2 cos^2((2 pi n N - beta) / 2) of the UTD, N the integer closest to satisfying
    2 pi n N - beta = +-pi."""
    N = np.round((beta + sign * np.pi) / (2 * np.pi * n))
    return 2 * np.cos((2 * np.pi * n * N - beta) / 2) ** 2


def _cot_F(xp, k, L, beta, n, sgn):
    """cot((pi + sgn beta) / 2n) F(k L a(beta)): k [F], L and beta [P] -> [P, F]. When the cot argument x is within
    1e-6 of a multiple of pi (shadow or reflection boundary) the product takes its Kouyoumjian-Pathak limit
    n [sgn(d) sqrt(2 pi k L) - 4 k L n d e^{j pi/4}] e^{j pi/4}, d = x - m pi. Exactly on the boundary sgn(d) = 0,
    the mean of the lit and shadow limits, to go with the half weight the path search gives a reflection at the end
    of a wall or a leg through a corner."""
    x = (math.pi + sgn * beta) / (2 * n)
    d = x - math.pi * xp.round(x / math.pi)
    near = xp.abs(d) < 1e-6
    N = xp.round((beta + sgn * math.pi) / (2 * math.pi * n))
    a = 2 * xp.cos((2 * math.pi * n * N - beta) / 2) ** 2
    kL = k[None, :] * L[:, None]
    tx = xp.where(near, xp.ones_like(x), xp.tan(x))
    far = F_t(xp, kL * a[:, None]) / tx[:, None]
    s = xp.where(xp.abs(d) < 1e-10, xp.zeros_like(d), xp.sign(d))
    e = _E_P4
    nearv = n * (s[:, None] * xp.sqrt(2 * math.pi * kL) - 4 * kL * n * d[:, None] * e) * e
    return xp.where(near[:, None], _cast(xp, nearv, far), far)


def utd_D(xp, k, phi, phip, L, sinb0, R0, Rn, n=1.5, delta=None):
    """Kouyoumjian-Pathak UTD coefficient of a wedge of exterior angle n pi with hard faces: k [F]; phi (receiver),
    phip (source) angles from face 0, distance parameter L, sin of the cone angle sinb0, R0, Rn [P] or [P, F]
    factors of the reflection terms of face 0 and face n (1 = rigid) -> [P, F]. delta [P]: frequency-independent
    term added to the bracket (impedance.delta: Luebbers -> exact impedance wedge)."""
    terms = 0
    for idx, beta in enumerate((phi - phip, phi + phip)):
        for sgn in (+1, -1):
            c = _cot_F(xp, k, L, beta, n, sgn)
            if idx == 0:
                terms = terms + c
            else:
                Rf = Rn if sgn > 0 else R0
                terms = terms + (Rf if Rf.ndim == 2 else Rf[:, None]) * c
    if delta is not None:
        terms = terms + (delta if delta.ndim == 2 else delta[:, None])
    return -_E_M4 / (2 * n * xp.sqrt(2 * math.pi * k)[None, :] * sinb0[:, None]) * terms


def _beta_t(th_s, th_r, x, r0=None, rn=None):
    """BTM beta for a batch: th_s, th_r [B, 1, 1] tensors, x [B, N, N]. r0, rn [B, 1, 1]: factors of the two terms
    with -th_r (T1) and the two with +th_r (T2) of an impedance wedge."""
    ch = torch.cosh(NU_W * torch.acosh(torch.clamp(x, min=1.0)))
    b = torch.zeros_like(x)
    for a in (1, -1):
        for c in (1, -1):
            ph = NU_W * (math.pi + a * th_s + c * th_r)
            s = torch.sin(ph)
            tol = 1e-9 if s.dtype == torch.float64 else 1e-5                # float32: angles carry ~1e-7 rad
            s = torch.where(torch.abs(s) > tol, s, torch.zeros_like(s))      # sin = 0: the term vanishes
            if c == 1 and rn is not None:
                s = s * rn
            if c == -1 and r0 is not None:
                s = s * r0
            den = ch - torch.cos(ph)
            b = b + torch.where(s == 0, torch.zeros_like(den), s / torch.where(den == 0, torch.ones_like(den), den))
    return b


def _phases(ft, tl, budget=2 ** 24):
    """exp(-2 pi j f t) [F, nloc] for the frequencies ft and the time bins tl, or None when it would hold more than
    budget elements; _transform then builds it in blocks of frequencies."""
    if len(ft) * len(tl) > budget:
        return None
    return torch.exp(-2j * math.pi * ft[:, None] * tl[None, :])


def _transform(ir, ft, tl, E, budget=2 ** 24):
    """ir [n, nloc] complex (binned impulse responses) -> [n, F]: sum over the bins of ir exp(-2 pi j f t), with E
    from _phases or, when that is None, the exponential built for a block of frequencies at a time."""
    if E is not None:
        return ir @ E.T
    out = torch.empty((ir.shape[0], len(ft)), dtype=ir.dtype, device=ir.device)
    rows = max(1, int(budget // len(tl)))
    for r0 in range(0, len(ft), rows):
        out[:, r0:r0 + rows] = ir @ torch.exp(-2j * math.pi * ft[r0:r0 + rows, None] * tl[None, :]).T
    return out


def _edge_grid(f, span, ppw, dt, device):
    """Edge grid step dz (ppw points per wavelength at the highest frequency), time bin dtb, the offsets u of the
    grid around the stationary points and its cosine taper over the outer 20 % of the span. When span is within 1e-6
    of a whole number (one or more) of steps the grid is moved by half a step, so that no point falls on a stationary
    point: on a shadow or reflection boundary the integrand is singular there (docs/method.md for the lines through
    them)."""
    fmax = float(np.max(f))
    dz = C_SOUND / (ppw * fmax)
    dtb = 1.0 / (32.0 * fmax)              # binning step; the linear-interpolation loss sinc^2(f dtb) is divided out
    r = span / dz
    u0 = -span + (0.5 * dz if round(r) >= 1 and abs(r - round(r)) < 1e-6 else 0.0)
    u = torch.arange(u0, span + 1e-9, dz, dtype=dt, device=device)
    tap = 0.5 + 0.5 * torch.cos(math.pi * torch.clamp((torch.abs(u) / span - 0.8) / 0.2, 0, 1))
    return dz, dtb, u, tap


def btm2_batch(items, f, span, device, dtype=None, lcut=None, ppw=8.5, chunk=None):
    """Second-order BTM transfer function summed over items, at frequencies f (Hz) -> [F] complex (numpy).

    item = (rS, d0, rR, zs, zr, thS, thA, thB, thR, weight[, fA0, fAn, fB0, fBn]): plan distances source -> A,
    A -> B, B -> receiver (unfolded), heights of the source image and of the receiver, wedge angles (source and B
    seen from A, A and receiver seen from B), weight (1/2 for a middle leg along a shared face, times the reflection
    coefficients) and optionally the factors of the T1 and T2 terms of both edges (absorbing faces).
    lcut: integration points whose path m + d + l is longer than lcut (m) are skipped.

        G2 = nu^2 / (16 pi^2) * weight * int int beta1 beta2 / (m d l) exp(-jk (m + d + l)) dz1 dz2

    The double integral over the two edges is summed on a grid of step dz (span m on both sides of the stationary
    points), binned in time with linear interpolation and Fourier transformed."""
    require_torch()
    dt = dtype or torch.float64
    lcut = math.inf if lcut is None else lcut
    dz, dtb, u, tap = _edge_grid(f, span, ppw, dt, device)
    N = len(u)
    chunk = chunk or max(1, int(4e6 // (N * N)))
    it = torch.tensor(np.array(items, float), dtype=dt, device=device)
    rS, d0, rR, zs, zr = (it[:, i, None, None] for i in range(5))
    tS, tA, tB, tR, wgt = (it[:, i, None, None] for i in range(5, 10))
    if it.shape[1] >= 14:
        fA0, fAn, fB0, fBn = (it[:, i, None, None] for i in range(10, 14))
    else:
        fA0 = fAn = fB0 = fBn = None
    H = rS + d0 + rR
    z1c, z2c = zs + (zr - zs) * rS / H, zs + (zr - zs) * (rS + d0) / H
    tmin = float(torch.min(torch.sqrt(H[:, 0, 0] ** 2 + (zr - zs)[:, 0, 0] ** 2))) / C_SOUND
    tmax = float(torch.max(H[:, 0, 0] + torch.abs(zr - zs)[:, 0, 0] + 4 * span)) / C_SOUND    # m + d + l bound
    nb = int((tmax - tmin) / dtb) + 3
    ir = torch.zeros(nb, dtype=dt, device=device)
    for s in range(0, len(it), chunk):
        sl = slice(s, s + chunk)
        z1 = z1c[sl] + u[None, :, None]
        z2 = z2c[sl] + u[None, None, :]
        m = torch.sqrt(rS[sl] ** 2 + (z1 - zs[sl]) ** 2)
        l = torch.sqrt(rR[sl] ** 2 + (z2 - zr[sl]) ** 2)
        d = torch.sqrt(d0[sl] ** 2 + (z2 - z1) ** 2)
        m, l = m.expand_as(d), l.expand_as(d)
        x1 = (m * d + (z1 - zs[sl]) * (z1 - z2)) / (rS[sl] * d0[sl])
        x2 = (d * l + (z2 - z1) * (z2 - zr[sl])) / (d0[sl] * rR[sl])
        mdl = m + d + l
        keep = (mdl <= lcut).nonzero(as_tuple=True)
        if not len(keep[0]):
            continue
        bi = keep[0]
        th = lambda v: None if v is None else v[sl][bi]           # [n, 1, 1]
        amp = ((NU_W ** 2 / (16 * math.pi ** 2)) * wgt[sl][bi, 0, 0]
               * _beta_t(th(tS), th(tA), x1[keep][:, None, None], th(fA0), th(fAn))[:, 0, 0]
               * _beta_t(th(tB), th(tR), x2[keep][:, None, None], th(fB0), th(fBn))[:, 0, 0]
               / (m[keep] * d[keep] * l[keep]) * dz * dz * tap[keep[1]] * tap[keep[2]])
        pos = (mdl[keep] / C_SOUND - tmin) / dtb
        i0 = torch.floor(pos)
        fr = pos - i0
        i0 = i0.long().clamp(0, nb - 2).flatten()
        a = amp.flatten()
        fr = fr.flatten()
        ir.index_add_(0, i0, a * (1 - fr))
        ir.index_add_(0, i0 + 1, a * fr)
    h = ir.cpu().numpy().astype(float)
    tt = tmin + dtb * np.arange(nb)
    fa = np.asarray(f, float)
    G = np.empty(len(fa), complex)
    rows = max(1, int(4e6 // max(nb, 1)))                     # frequency rows per block of the transform
    for r0 in range(0, len(fa), rows):
        G[r0:r0 + rows] = np.exp(-2j * np.pi * np.outer(fa[r0:r0 + rows], tt)) @ h
    G /= np.sinc(fa * dtb) ** 2
    return G


def btm2_weighted(items, f, span, device, factor, dtype=None, lcut=None, ppw=8.5, chunk=None):
    """sum_i factor_i(f) G2_i(f): the second-order BTM transfer function of every item (as btm2_batch, with the
    14 columns) times a frequency-dependent factor (a callable: slice of items -> [n, F] complex tensor). Each item
    is binned on its own time axis (from its shortest path) and transformed separately. Returns a [F] complex
    tensor."""
    require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    total = torch.zeros(len(f), dtype=ct, device=device)
    for sl, G in _btm2_items(items, f, span, device, dt, lcut, ppw, chunk):
        total += (factor(sl) * G).sum(0)
    return total


def btm2_each(items, f, span, device, dtype=None, lcut=None, ppw=8.5, chunk=None):
    """The second-order BTM transfer function of every item (as btm2_weighted): [n, F] complex tensor."""
    require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    out = torch.zeros((len(items), len(f)), dtype=ct, device=device)
    for sl, G in _btm2_items(items, f, span, device, dt, lcut, ppw, chunk):
        out[sl] = G
    return out


def _btm2_items(items, f, span, device, dt, lcut, ppw, chunk):
    """(slice, G [n, F]) per chunk of items: their second-order BTM transfer functions (see btm2_weighted)."""
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    if not len(items):
        return
    dz, dtb, u, tap = _edge_grid(f, span, ppw, dt, device)
    N = len(u)
    chunk = chunk or max(1, int(4e6 // (N * N)))
    it = np.asarray(items, float)
    H = it[:, 0] + it[:, 1] + it[:, 2]
    t0 = np.hypot(H, it[:, 4] - it[:, 3]) / C_SOUND                                 # per item
    t1 = (H + np.abs(it[:, 4] - it[:, 3]) + 4 * span) / C_SOUND
    if lcut is not None:
        t1 = np.minimum(t1, lcut / C_SOUND)
    nloc = int(np.max(t1 - t0) / dtb) + 3
    ft = torch.tensor(np.asarray(f, float), dtype=dt, device=device)
    tl = dtb * torch.arange(nloc, dtype=dt, device=device)
    E = _phases(ft, tl)                                                              # [F, nloc] or None
    sinc2 = torch.tensor(np.sinc(np.asarray(f, float) * dtb) ** 2, dtype=dt, device=device)
    itt = torch.tensor(it, dtype=dt, device=device)
    t0t = torch.tensor(t0, dtype=dt, device=device)
    for s0 in range(0, len(it), chunk):
        sl = slice(s0, s0 + chunk)
        rS, d0, rR, zs, zr = (itt[sl, i, None, None] for i in range(5))
        tS, tA, tB, tR, wgt = (itt[sl, i, None, None] for i in range(5, 10))
        fA0, fAn, fB0, fBn = (itt[sl, i, None, None] for i in range(10, 14))
        Hc = rS + d0 + rR
        z1 = zs + (zr - zs) * rS / Hc + u[None, :, None]
        z2 = zs + (zr - zs) * (rS + d0) / Hc + u[None, None, :]
        mm = torch.sqrt(rS ** 2 + (z1 - zs) ** 2).expand(-1, N, N)
        ll = torch.sqrt(rR ** 2 + (z2 - zr) ** 2).expand(-1, N, N)
        dd = torch.sqrt(d0 ** 2 + (z2 - z1) ** 2)
        mdl = mm + dd + ll
        keep = (mdl <= (lcut if lcut is not None else float("inf"))).nonzero(as_tuple=True)
        if not len(keep[0]):
            continue
        bi = keep[0]
        z1k, z2k = z1.expand(-1, N, N)[keep], z2.expand(-1, N, N)[keep]
        x1 = (mm[keep] * dd[keep] + (z1k - zs[bi, 0, 0]) * (z1k - z2k)) / (rS[bi, 0, 0] * d0[bi, 0, 0])
        x2 = (dd[keep] * ll[keep] + (z2k - z1k) * (z2k - zr[bi, 0, 0])) / (d0[bi, 0, 0] * rR[bi, 0, 0])
        th = lambda v: v[bi]
        amp = ((NU_W ** 2 / (16 * math.pi ** 2)) * wgt[bi, 0, 0]
               * _beta_t(th(tS), th(tA), x1[:, None, None], th(fA0), th(fAn))[:, 0, 0]
               * _beta_t(th(tB), th(tR), x2[:, None, None], th(fB0), th(fBn))[:, 0, 0]
               / (mm[keep] * dd[keep] * ll[keep]) * dz * dz * tap[keep[1]] * tap[keep[2]])
        pos = (mdl[keep] / C_SOUND - t0t[s0:s0 + chunk][bi]) / dtb
        i0 = torch.floor(pos)
        fr = pos - i0
        i0 = i0.long().clamp(0, nloc - 2)
        n = int(rS.shape[0])
        ir = torch.zeros(n * nloc, dtype=dt, device=device)
        ir.index_add_(0, bi * nloc + i0, amp * (1 - fr))
        ir.index_add_(0, bi * nloc + i0 + 1, amp * fr)
        G = (_transform(ir.view(n, nloc).to(ct), ft, tl, E)
             * torch.exp(-2j * math.pi * ft[None, :] * t0t[s0:s0 + chunk, None]))
        yield slice(s0, s0 + n), G / sinc2


def btm3_weighted(items, f, span, device, factor=None, dtype=None, lcut=None, ppw=8.5):
    """sum_i factor_i(f) G3_i(f): the third-order BTM transfer function of every item times a frequency-dependent
    factor (a callable: slice of items -> [n, F] complex tensor; None: 1). Returns a [F] complex tensor.

    item = (rS, d0, d1, rR, zs, zr, thS, thA, thB0, thB1, thC, thR, weight, fA0, fAn, fB0, fBn, fC0, fCn): plan
    distances source -> A, A -> B, B -> C, C -> receiver (unfolded), heights of the source image and of the receiver,
    wedge angles (source and B seen from A, A and C seen from B, B and receiver seen from C), weight (1/2 per middle
    leg along a shared face, times the reflection coefficients) and the factors of the T1 and T2 terms of the three
    edges (absorbing faces). lcut: integration points whose path is longer than lcut (m) are skipped.

        G3 = -nu^3 / (64 pi^3) * weight * int int int beta1 beta2 beta3 / (m d e l) exp(-jk (m + d + e + l)) dz1 dz2 dz3

    the edge-source chain of btm2_batch with one more edge, on the same edge grid (in slabs of z1), binned in time per
    item and Fourier transformed."""
    require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    total = torch.zeros(len(f), dtype=ct, device=device)
    for sl, G in _btm3_items(items, f, span, device, dt, lcut, ppw):
        total += (G if factor is None else factor(sl) * G).sum(0)
    return total


def _btm3_items(items, f, span, device, dt, lcut, ppw, group=64):
    """(slice, G [n, F]) per group of items: their third-order BTM transfer functions (see btm3_weighted)."""
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    if not len(items):
        return
    dz, dtb, u, tap = _edge_grid(f, span, ppw, dt, device)
    N = len(u)
    it = np.asarray(items, float)
    H = it[:, 0] + it[:, 1] + it[:, 2] + it[:, 3]
    t0 = np.hypot(H, it[:, 5] - it[:, 4]) / C_SOUND
    t1 = (H + np.abs(it[:, 5] - it[:, 4]) + 6 * span) / C_SOUND
    if lcut is not None:
        t1 = np.minimum(t1, lcut / C_SOUND)
    nloc = int(np.max(t1 - t0) / dtb) + 3
    ft = torch.tensor(np.asarray(f, float), dtype=dt, device=device)
    tl = dtb * torch.arange(nloc, dtype=dt, device=device)
    E = _phases(ft, tl)                                                              # [F, nloc] or None
    sinc2 = torch.tensor(np.sinc(np.asarray(f, float) * dtb) ** 2, dtype=dt, device=device)
    K = -(NU_W ** 3 / (64 * math.pi ** 3)) * dz ** 3
    slab = max(1, int(2e6 // (N * N)))
    cut = math.inf if lcut is None else float(lcut)
    t0t = torch.tensor(t0, dtype=dt, device=device)
    IR = torch.zeros((group, nloc), dtype=dt, device=device)
    for i in range(len(it)):
        if i % group == 0:
            IR.zero_()
        rS, d0, d1, rR, zs, zr = (float(v) for v in it[i, :6])
        th = [torch.tensor(float(v), dtype=dt, device=device) for v in it[i, 6:19]]
        tS, tA, tB0, tB1, tC, tR, w, fA0, fAn, fB0, fBn, fC0, fCn = th
        Hi = rS + d0 + d1 + rR
        z1c = zs + (zr - zs) * rS / Hi
        z2 = zs + (zr - zs) * (rS + d0) / Hi + u                                         # [N]
        z3 = zs + (zr - zs) * (rS + d0 + d1) / Hi + u                                    # [N]
        e = torch.sqrt(d1 ** 2 + (z3[None, :] - z2[:, None]) ** 2)                       # [N2, N3]
        lr = torch.sqrt(rR ** 2 + (z3 - zr) ** 2)                                        # [N3]
        x3 = (e * lr[None, :] + (z3[None, :] - z2[:, None]) * (z3[None, :] - zr)) / (d1 * rR)
        g23 = _beta_t(tC, tR, x3, fC0, fCn) / (e * lr[None, :]) * tap[:, None] * tap[None, :]
        for s in range(0, N, slab):
            z1 = z1c + u[s:s + slab]                                                     # [n1]
            m = torch.sqrt(rS ** 2 + (z1 - zs) ** 2)
            d = torch.sqrt(d0 ** 2 + (z2[None, :] - z1[:, None]) ** 2)                   # [n1, N2]
            x1 = (m[:, None] * d + (z1[:, None] - zs) * (z1[:, None] - z2[None, :])) / (rS * d0)
            g1 = _beta_t(tS, tA, x1, fA0, fAn) / (m[:, None] * d) * tap[s:s + slab, None]
            x2 = (d[:, :, None] * e[None] + (z2[None, :, None] - z1[:, None, None])
                  * (z2[None, :, None] - z3[None, None, :])) / (d0 * d1)                  # [n1, N2, N3]
            amp = (K * w) * g1[:, :, None] * _beta_t(tB0, tB1, x2, fB0, fBn) * g23[None]
            L = m[:, None, None] + d[:, :, None] + e[None] + lr[None, None, :]
            if cut < math.inf:
                amp = torch.where(L <= cut, amp, torch.zeros_like(amp))
            pos = (L / C_SOUND - t0[i]) / dtb
            i0 = torch.floor(pos)
            fr = (pos - i0).flatten()
            idx = (i % group) * nloc + i0.long().clamp(0, nloc - 2).flatten()
            a = amp.flatten()
            IR.view(-1).index_add_(0, idx, a * (1 - fr))
            IR.view(-1).index_add_(0, idx + 1, a * fr)
        if i % group == group - 1 or i == len(it) - 1:
            s0 = i - i % group
            n = i - s0 + 1
            G = _transform(IR[:n].to(ct), ft, tl, E) * torch.exp(-2j * math.pi * ft[None, :] * t0t[s0:s0 + n, None])
            yield slice(s0, s0 + n), G / sinc2
