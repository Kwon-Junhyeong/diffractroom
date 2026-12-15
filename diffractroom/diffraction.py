"""Edge diffraction by vertical 1.5 pi wedges: Kouyoumjian-Pathak UTD and the second-order Biot-Tolstoy-Medwin
edge-source integral (Svensson's formulation).

Time convention e^{j w t}: a path of length L contributes e^{-j k L}. The UTD functions are written for an array
namespace ``xp`` (``torch`` or ``numpy``), so single and UTD double diffraction run without PyTorch; the BTM
integrals need PyTorch (CPU or GPU).
"""
import math

import numpy as np
from scipy.special import fresnel

from .geometry import C_SOUND, GRAZE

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


def _cot_F(xp, k, L, h, beta, n, sgn):
    """cot((pi + sgn beta) / 2n) F(k L a(beta)): k [F], L, h and beta [P] (float64 arrays) -> [P, F]. When the cot
    argument x is within 1e-6 of a multiple of pi (shadow or reflection boundary) the product takes its
    Kouyoumjian-Pathak limit n [sgn(d) sqrt(2 pi k L) - 4 k L n d e^{j pi/4}] e^{j pi/4}, d = x - m pi. Where the
    boundary passes within GRAZE of the edge (2n |d| h, h = s s' / (s + s') in the plan) sgn(d) = 0, the mean of the
    lit and shadow limits, to go with the half weight the path search gives a reflection at the end of a wall or a
    leg through a corner."""
    x = (math.pi + sgn * beta) / (2 * n)
    d = x - math.pi * np.round(x / math.pi)
    near = np.abs(d) < 1e-6
    s = np.where(2 * n * np.abs(d) * h < GRAZE, 0.0, np.sign(d))
    T = lambda v: torch.as_tensor(v, dtype=k.dtype, device=k.device)[:, None] if _is_torch(xp) else v[:, None]
    kL = k[None, :] * T(L)
    far = F_t(xp, kL * T(a_pm(beta, n, sgn))) / T(np.where(near, 1.0, np.tan(x)))
    e = _E_P4
    nearv = n * (T(s) * xp.sqrt(2 * math.pi * kL) - 4 * kL * n * T(d) * e) * e
    near = torch.as_tensor(near, device=k.device) if _is_torch(xp) else near
    return xp.where(near[:, None], _cast(xp, nearv, far), far)


def utd_D(xp, k, phi, phip, L, sinb0, R0, Rn, n=1.5, delta=None):
    """Kouyoumjian-Pathak UTD coefficient of a wedge of exterior angle n pi with hard faces: k [F] in the namespace
    xp; phi (receiver), phip (source) angles from face 0, distance parameter L and sin of the cone angle sinb0
    (float64 arrays [P]: the angles decide the side of a boundary also in single precision); R0, Rn [P] or [P, F]
    factors of the reflection terms of face 0 and face n (1 = rigid) -> [P, F]. delta [P]: frequency-independent
    term added to the bracket (impedance.delta: Luebbers -> exact impedance wedge)."""
    phi, phip, L, sinb0 = (np.asarray(v, float) for v in (phi, phip, L, sinb0))
    terms = 0
    for idx, beta in enumerate((phi - phip, phi + phip)):
        for sgn in (+1, -1):
            c = _cot_F(xp, k, L, L / sinb0, beta, n, sgn)
            if idx == 0:
                terms = terms + c
            else:
                Rf = Rn if sgn > 0 else R0
                terms = terms + (Rf if Rf.ndim == 2 else Rf[:, None]) * c
    if delta is not None:
        terms = terms + (delta if delta.ndim == 2 else delta[:, None])
    sb = torch.as_tensor(sinb0, dtype=k.dtype, device=k.device) if _is_torch(xp) else sinb0
    return -_E_M4 / (2 * n * xp.sqrt(2 * math.pi * k)[None, :] * sb[:, None]) * terms


BTM_RATIO = 1.15                          # growth of the steps of the refined grids
PHI_MIN = 1e-5                            # rad, smallest angular distance to a singular boundary in _beta_terms


def _beta_terms(th_s, th_r, p, q, r0, rn):
    """The four terms of beta of one edge for the items (float64 arrays [n]), with p, q the plan lengths of its two
    legs: numerators [n, 4] (sin(ph) times the factor of the term: r0 for -th_r, rn for +th_r), 2 sin^2(ph / 2)
    [n, 4], and the width [n] (m) of the peak of beta along the edge.

    ph = nu (pi + a th_s + c th_r) is taken to (-pi, pi]; at ph = 0 the two legs lie on a shadow or reflection
    boundary of the edge. Within GRAZE (m) of it, as for the paths, the term vanishes. The integral
    over the peak of a term does not depend on its width, so |ph| below PHI_MIN is raised to it."""
    h = p * q / (p + q)
    num, den = [], []
    phi = np.full(len(th_s), np.pi)
    for a in (1, -1):
        for c in (1, -1):
            ph = NU_W * (np.pi + a * th_s + c * th_r)
            ph = ph - 2 * np.pi * np.round(ph / (2 * np.pi))
            on = np.abs(ph) * h > GRAZE * NU_W
            ph = np.where(on & (np.abs(ph) < PHI_MIN), np.copysign(PHI_MIN, ph), ph)
            num.append(np.where(on, np.sin(ph), 0.0) * (rn if c == 1 else r0))
            den.append(np.where(on, 2 * np.sin(0.5 * ph) ** 2, 1.0))
            phi = np.where(on, np.minimum(phi, np.abs(ph)), phi)
    return np.stack(num, 1), np.stack(den, 1), phi * h / NU_W


def _beta(num, den, e):
    """beta at the points e = x - 1 >= 0 from num, den [..., 4] of _beta_terms, with cosh(nu eta) - cos(ph) =
    2 sinh^2(nu eta / 2) + 2 sin^2(ph / 2), which keeps its digits near x = 1."""
    eta = torch.log1p(e + torch.sqrt(e * (e + 2.0)))                     # arcosh(1 + e)
    sh = 2.0 * torch.sinh(0.5 * NU_W * eta) ** 2
    return sum(num[..., i] / (sh + den[..., i]) for i in range(4))


def _refinement(widths, dz):
    """First steps a (an eighth of the peak widths, a list of arrays [n]), which of them lie below the step dz, and
    the number K of steps per side in which the finest of them grows to dz."""
    a = [w / 8 for w in widths]
    on = [x < dz for x in a]
    amin = min(np.min(x[o], initial=dz) for x, o in zip(a, on))
    return a, on, int(math.ceil(math.log(dz / amin) / math.log(BTM_RATIO))) + 1 if amin < dz else 0


def _line_grid(u, rows, lines, K, dz):
    """Integration points along one edge for every point rows [n, R, 1] of its neighbour: the uniform grid u [N] and,
    for each line (centre [n, R, 1], first step a [n], on [n]), 2 K points at +-a/2 around the centre and on with
    steps that grow by BTM_RATIO up to dz. Returns the sorted offsets V [n, R, M], the distances of the points from
    the centre of each line and the midpoint weights. An item whose line is off gets copies of the grid point at its
    row instead, which leave the sum unchanged."""
    n, R = rows.shape[:2]
    V = [u.expand(n, R, len(u))]
    own = []
    k = torch.arange(K, dtype=u.dtype, device=u.device)
    for centre, a, on in lines if K else ():
        a = torch.as_tensor(a, dtype=u.dtype, device=u.device)[:, None]
        on = torch.as_tensor(on, device=u.device)[:, None, None]
        step = torch.clamp(a * BTM_RATIO ** k, max=dz)
        off = torch.cumsum(step, 1) - 0.5 * step[:, :1]
        off = torch.cat([-off.flip(1), off], 1)[:, None, :].expand(n, R, 2 * K)
        V.append(torch.where(on, centre + off, rows.expand(n, R, 2 * K)))
        own.append((off, on))
    D = [[v - centre for v in V] for centre, _, _ in lines]
    for j, (off, on) in enumerate(own):
        D[j][j + 1] = torch.where(on, off, D[j][j + 1])                 # exact, also in float32
    D = [torch.cat(x, 2) for x in D]
    if not K:
        return V[0], D, torch.full_like(V[0], dz)
    ids = torch.cat([torch.full_like(v, j) for j, v in enumerate(V)], 2)
    V, order = torch.sort(torch.cat(V, 2), 2)
    D = [torch.gather(x, 2, order) for x in D]
    ids = torch.gather(ids, 2, order)
    step = V[..., 1:] - V[..., :-1]
    for j, x in enumerate(D):                                            # two neighbours around the same line
        step = torch.where((ids[..., 1:] == j + 1) & (ids[..., :-1] == j + 1), x[..., 1:] - x[..., :-1], step)
    return V, D, torch.cat([step[..., :1], 0.5 * (step[..., 1:] + step[..., :-1]), step[..., -1:]], 2)


def _taper(v, span):
    """Cosine taper over the outer 20 % of +-span, zero beyond."""
    t = 0.5 + 0.5 * torch.cos(math.pi * torch.clamp((torch.abs(v) / span - 0.8) / 0.2, 0, 1))
    return torch.where(torch.abs(v) <= span, t, torch.zeros_like(t))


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
    point, where the integrand peaks on a shadow or reflection boundary."""
    fmax = float(np.max(f))
    dz = C_SOUND / (ppw * fmax)
    dtb = 1.0 / (32.0 * fmax)              # binning step; the linear-interpolation loss sinc^2(f dtb) is divided out
    r = span / dz
    u0 = -span + (0.5 * dz if round(r) >= 1 and abs(r - round(r)) < 1e-6 else 0.0)
    u = torch.arange(u0, span + 1e-9, dz, dtype=dt, device=device)
    tap = 0.5 + 0.5 * torch.cos(math.pi * torch.clamp((torch.abs(u) / span - 0.8) / 0.2, 0, 1))
    return dz, dtb, u, tap


def btm2_batch(items, f, span, device, dtype=None, lcut=None, ppw=8.5, chunk=None, kernel=None):
    """Second-order BTM transfer function summed over items, at frequencies f (Hz) -> [F] complex (numpy).

    item = (rS, d0, rR, zs, zr, thS, thA, thB, thR, weight[, fA0, fAn, fB0, fBn]): plan distances source -> A,
    A -> B, B -> receiver (unfolded), heights of the source image and of the receiver, wedge angles (source and B
    seen from A, A and receiver seen from B), weight (1/2 for a middle leg along a shared face, times the reflection
    coefficients) and optionally the factors of the T1 and T2 terms of both edges (absorbing faces).
    lcut: integration points whose path m + d + l is longer than lcut (m) are skipped.

        G2 = nu^2 / (16 pi^2) * weight * int int beta1 beta2 / (m d l) exp(-jk (m + d + l)) dz1 dz2

    The double integral over the two edges is summed on a grid of step dz (span m on both sides of the stationary
    points), refined near a shadow or reflection boundary (_btm2_items), binned in time with linear interpolation and
    Fourier transformed."""
    require_torch()
    dt = dtype or torch.float64
    it = np.asarray(items, float)
    total = np.zeros(len(f), complex)
    if not len(it):
        return total
    if it.shape[1] < 14:
        it = np.concatenate([it[:, :10], np.ones((len(it), 4))], 1)
    for _, G in _btm2_items(it, f, span, device, dt, lcut, ppw, chunk, kernel):
        total += G.sum(0).cpu().numpy().astype(complex)
    return total


def btm2_weighted(items, f, span, device, factor, dtype=None, lcut=None, ppw=8.5, chunk=None, kernel=None):
    """sum_i factor_i(f) G2_i(f): the second-order BTM transfer function of every item (as btm2_batch, with the
    14 columns) times a frequency-dependent factor (a callable: slice of items -> [n, F] complex tensor). Each item
    is binned on its own time axis (from its shortest path) and transformed separately. Returns a [F] complex
    tensor."""
    require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    total = torch.zeros(len(f), dtype=ct, device=device)
    for sl, G in _btm2_items(items, f, span, device, dt, lcut, ppw, chunk, kernel):
        total += (factor(sl) * G).sum(0)
    return total


def btm2_each(items, f, span, device, dtype=None, lcut=None, ppw=8.5, chunk=None, kernel=None):
    """The second-order BTM transfer function of every item (as btm2_weighted): [n, F] complex tensor."""
    require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    out = torch.zeros((len(items), len(f)), dtype=ct, device=device)
    for sl, G in _btm2_items(items, f, span, device, dt, lcut, ppw, chunk, kernel):
        out[sl] = G
    return out


def _btm2_items(items, f, span, device, dt, lcut, ppw, chunk, kernel=None):
    """(slice, G [n, F]) per chunk of items: their second-order BTM transfer functions (see btm2_weighted).

    z1 runs over the uniform edge grid. For each z1, z2 runs over the same grid and, when the source or the receiver is
    close to a singular boundary of edge A or B, also over a refined grid around the line on which the integrand
    peaks (x_A = 1 or x_B = 1, docs/method.md), with midpoint weights over the merged points."""
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    if not len(items):
        return
    it = np.asarray(items, float)
    active = it[:, 9] != 0
    if not active.any():
        return
    dz, dtb, u, tap = _edge_grid(f, span, ppw, dt, device)
    N = len(u)
    H = it[:, 0] + it[:, 1] + it[:, 2]
    t0 = np.hypot(H, it[:, 4] - it[:, 3]) / C_SOUND                                 # per item
    t1 = (H + np.abs(it[:, 4] - it[:, 3]) + 4 * span) / C_SOUND
    if lcut is not None:
        t1 = np.minimum(t1, lcut / C_SOUND)
    nloc = int(np.max(t1 - t0, where=active, initial=0.0) / dtb) + 3
    nA, cA, wA = _beta_terms(it[:, 5], it[:, 6], it[:, 0], it[:, 1], it[:, 10], it[:, 11])
    nB, cB, wB = _beta_terms(it[:, 7], it[:, 8], it[:, 1], it[:, 2], it[:, 12], it[:, 13])
    wA = wA * (it[:, 0] + it[:, 1]) / it[:, 0]                   # for fixed z1, along z2
    # A zero-weight path must not set the refinement depth of the other paths. Keep its row for factor(sl).
    wA[~active] = wB[~active] = np.inf
    (aA, aB), (onA, onB), K = _refinement([wA, wB], dz)
    M = N + 4 * K
    chunk = chunk or max(1, int(4e6 // (N * M)))
    ft = torch.tensor(np.asarray(f, float), dtype=dt, device=device)
    tl = dtb * torch.arange(nloc, dtype=dt, device=device)
    E = _phases(ft, tl)                                                              # [F, nloc] or None
    sinc2 = torch.tensor(np.sinc(np.asarray(f, float) * dtb) ** 2, dtype=dt, device=device)
    t0t = torch.tensor(t0, dtype=dt, device=device)
    lc = math.inf if lcut is None else float(lcut)
    native = torch.float32 if u.is_cuda else torch.float64
    block = _btm2_block
    if kernel is not None and dt == native:
        from functools import partial
        block = partial(_btm2_fused, accumulate=kernel)
    fine = onA | onB
    plain = active & ~fine
    for s0 in range(0, len(it), chunk):
        n = min(chunk, len(it) - s0)
        G = torch.zeros((n, len(ft)), dtype=ct, device=device)
        for sel in (np.nonzero(plain[s0:s0 + n])[0], np.nonzero(fine[s0:s0 + n])[0]):
            if not len(sel):
                continue
            g = s0 + sel
            ir = block(it[g], (nA[g], cA[g], nB[g], cB[g]), (aA[g], aB[g]), (onA[g], onB[g]),
                       K if fine[g[0]] else 0, u, tap, dz, dtb, span, lc, nloc, t0t[g])
            if ir is not None:
                G[torch.as_tensor(sel, device=device)] = _transform(ir.to(ct), ft, tl, E)
        yield slice(s0, s0 + n), G * torch.exp(-2j * math.pi * ft[None, :] * t0t[s0:s0 + n, None]) / sinc2


def _btm_kernel(name, device):
    """Return the optional accumulator for the second-order integral."""
    if name == "torch":
        return None
    if name == "numba":
        if torch.device(device).type != "cpu":
            raise ValueError("btm_kernel='numba' requires device='cpu'")
        try:
            from ._numba_btm import accumulate
        except ImportError as exc:
            raise ImportError("btm_kernel='numba' requires numba") from exc
    elif name == "triton":
        if torch.device(device).type != "cuda" or torch.version.cuda is None:
            raise ValueError("btm_kernel='triton' requires CUDA")
        try:
            from ._triton_btm import accumulate
        except ImportError as exc:
            raise ImportError("btm_kernel='triton' requires Triton with CUDA support") from exc
    else:
        raise ValueError("btm_kernel must be 'torch', 'numba' or 'triton'")
    return accumulate


def _btm2_fused(it, beta, steps, on, K, u, tap, dz, dtb, span, lcut, nloc, t0, accumulate):
    """Pack the geometry, gain and four numerator and denominator pairs per edge into one row per path."""
    n, count = len(it), len(u)
    points = count * (count + 4 * K)
    if u.is_cuda and (n * max(points, nloc, 22) >= 2 ** 31 or points > 65535 * 256):
        return _btm2_block(it, beta, steps, on, K, u, tap, dz, dtb, span, lcut, nloc, t0)
    p = np.column_stack((it[:, :5], it[:, 9], *beta))
    p = torch.as_tensor(np.ascontiguousarray(p), dtype=u.dtype, device=u.device)
    p[:, 5] *= NU_W ** 2 / (16 * math.pi ** 2)
    grid = None
    if K or not u.is_cuda:
        rs, mid, rr = (p[:, j, None, None] for j in range(3))
        rows = u[None, :, None].expand(n, -1, 1)
        lines = [(rows * (rs + mid) / rs, steps[0], on[0]), (rows * rr / (rr + mid), steps[1], on[1])]
        v, (da, db), w = _line_grid(u, rows, lines, K, dz)
        grid = v, da, db, w * _taper(v, span)
    ir = u.new_zeros((n, nloc))
    accumulate(p, u, tap, dz, dtb, lcut, ir, t0, grid, C_SOUND)
    return ir


def _btm2_block(it, beta, steps, on, K, u, tap, dz, dtb, span, lcut, nloc, t0):
    """Binned second-order BTM impulse responses [n, nloc] of the items it (time from t0 [n]), or None when every
    point is cut. beta: num, den of edge A and of edge B (_beta_terms); steps, on, K: the refined grids of z2 around
    the lines x_A = 1 and x_B = 1 (_refinement)."""
    dt, device = u.dtype, u.device
    n = len(it)
    itt = torch.tensor(it[:, :10], dtype=dt, device=device)
    nA, cA, nB, cB = (torch.tensor(x, dtype=dt, device=device) for x in beta)
    rS, d0, rR, zs, zr = (itt[:, i, None, None] for i in range(5))
    H = rS + d0 + rR
    U = u[None, :, None].expand(n, -1, 1)                                   # offsets of z1 and z2 from the
    V, (DA, DB), w = _line_grid(u, U, [(U * (rS + d0) / rS, steps[0], on[0]),    # stationary points
                                       (U * rR / (rR + d0), steps[1], on[1])], K, dz)
    a = (zr - zs) * rS / H + U                                              # z1 - zs
    b = (zr - zs) * d0 / H + V - U                                          # z2 - z1
    c = (zr - zs) * rR / H - V                                              # zr - z2
    m = torch.sqrt(rS ** 2 + a ** 2)
    d = torch.sqrt(d0 ** 2 + b ** 2)
    l = torch.sqrt(rR ** 2 + c ** 2)
    L = m + d + l
    w = w * _taper(V, span) * (dz * tap)[None, :, None]
    keep = ((L <= lcut) & (w != 0)).nonzero(as_tuple=True)
    bi = keep[0]
    if not len(bi):
        return None
    m, a = m.expand_as(V)[keep], a.expand_as(V)[keep]
    b, c, d, l, L = b[keep], c[keep], d[keep], l[keep], L[keep]
    rS, d0, rR = (itt[bi, i] for i in range(3))
    # x - 1 without cancellation: (p b - a q)^2 / ((P Q + a b + p q) p q), P^2 = p^2 + a^2, Q^2 = q^2 + b^2
    eA = (rS * DA[keep]) ** 2 / ((m * d + a * b + rS * d0) * rS * d0)
    eB = ((rR + d0) * DB[keep]) ** 2 / ((d * l + b * c + d0 * rR) * d0 * rR)
    amp = (NU_W ** 2 / (16 * math.pi ** 2) * itt[bi, 9] * _beta(nA[bi], cA[bi], eA) * _beta(nB[bi], cB[bi], eB)
           / (m * d * l) * w[keep])
    pos = (L / C_SOUND - t0[bi]) / dtb
    i0 = torch.floor(pos)
    fr = pos - i0
    i0 = bi * nloc + i0.long().clamp(0, nloc - 2)
    ir = torch.zeros(n * nloc, dtype=dt, device=device)
    ir.index_add_(0, i0, amp * (1 - fr))
    ir.index_add_(0, i0 + 1, amp * fr)
    return ir.view(n, nloc)


def btm3_weighted(items, f, span, device, factor=None, dtype=None, lcut=None, ppw=8.5):
    """sum_i factor_i(f) G3_i(f): the third-order BTM transfer function of every item times a frequency-dependent
    factor (a callable: slice of items -> [n, F] complex tensor; None: 1). Returns a [F] complex tensor.

    item = (rS, d0, d1, rR, zs, zr, thS, thA, thB0, thB1, thC, thR, weight, fA0, fAn, fB0, fBn, fC0, fCn): plan
    distances source -> A, A -> B, B -> C, C -> receiver (unfolded), heights of the source image and of the receiver,
    wedge angles (source and B seen from A, A and C seen from B, B and receiver seen from C), weight (1/2 per middle
    leg along a shared face, times the reflection coefficients) and the factors of the T1 and T2 terms of the three
    edges (absorbing faces). lcut: integration points whose path is longer than lcut (m) are skipped.

        G3 = -nu^3 / (64 pi^3) * weight * int int int beta1 beta2 beta3 / (m d e l) exp(-jk (m + d + e + l)) dz1 dz2 dz3

    the edge-source chain of btm2_batch with one more edge; for every z2 the grids of z1 and z3 are refined near a
    shadow or reflection boundary. Binned in time per item and Fourier transformed."""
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
    C3 = -(NU_W ** 3 / (64 * math.pi ** 3)) * dz                # dz: step of z2
    cut = math.inf if lcut is None else float(lcut)
    rS, d0, d1, rR = it[:, :4].T
    nA, cA, wA = _beta_terms(it[:, 6], it[:, 7], rS, d0, it[:, 13], it[:, 14])
    nB, cB, _ = _beta_terms(it[:, 8], it[:, 9], d0, d1, it[:, 15], it[:, 16])
    nC, cC, wC = _beta_terms(it[:, 10], it[:, 11], d1, rR, it[:, 17], it[:, 18])
    beta = [torch.tensor(x, dtype=dt, device=device) for x in (nA, cA, nB, cB, nC, cC)]
    t0t = torch.tensor(t0, dtype=dt, device=device)
    IR = torch.zeros((group, nloc), dtype=dt, device=device)
    for i in range(len(it)):
        if i % group == 0:
            IR.zero_()
        rS, d0, d1, rR, zs, zr = (float(v) for v in it[i, :6])
        nA, cA, nB, cB, nC, cC = (x[i] for x in beta)
        slope = (zr - zs) / (rS + d0 + d1 + rR)
        (a1,), (on1,), K1 = _refinement([wA[i:i + 1]], dz)
        (a3,), (on3,), K3 = _refinement([wC[i:i + 1]], dz)
        slab = max(1, int(2e6 // ((N + 2 * K1) * (N + 2 * K3))))
        for s in range(0, N, slab):
            U = u[None, s:s + slab, None]                                                # offsets of z2 [1, R, 1]
            V1, (D1,), w1 = _line_grid(u, U, [(U * rS / (rS + d0), a1, on1)], K1, dz)
            V3, (D3,), w3 = _line_grid(u, U, [(U * rR / (rR + d1), a3, on3)], K3, dz)
            U = U[0]
            V1, D1, w1, V3, D3, w3 = (x[0] for x in (V1, D1, w1, V3, D3, w3))            # [R, M1], [R, M3]
            a, b = slope * rS + V1, slope * d0 + U - V1                                  # z1 - zs, z2 - z1
            g, c = slope * d1 + V3 - U, slope * rR - V3                                  # z3 - z2, zr - z3
            m, d = torch.sqrt(rS ** 2 + a ** 2), torch.sqrt(d0 ** 2 + b ** 2)
            e, l = torch.sqrt(d1 ** 2 + g ** 2), torch.sqrt(rR ** 2 + c ** 2)
            # x - 1 of the three edges as in _btm2_block
            gA = (_beta(nA, cA, ((rS + d0) * D1) ** 2 / ((m * d + a * b + rS * d0) * rS * d0)) / (m * d)
                  * w1 * _taper(V1, span) * tap[s:s + slab, None])
            gC = (_beta(nC, cC, ((rR + d1) * D3) ** 2 / ((e * l + g * c + d1 * rR) * d1 * rR)) / (e * l)
                  * w3 * _taper(V3, span))
            d, b, e, g = d[:, :, None], b[:, :, None], e[:, None, :], g[:, None, :]
            eB = (d0 * g - d1 * b) ** 2 / ((d * e + b * g + d0 * d1) * d0 * d1)          # [R, M1, M3]
            amp = (C3 * it[i, 12]) * gA[:, :, None] * _beta(nB, cB, eB) * gC[:, None, :]
            L = m[:, :, None] + d + e + l[:, None, :]
            if cut < math.inf:
                amp = torch.where(L <= cut, amp, torch.zeros_like(amp))
            pos = (L / C_SOUND - t0[i]) / dtb
            i0 = torch.floor(pos)
            fr = (pos - i0).flatten()
            idx = (i % group) * nloc + i0.long().clamp(0, nloc - 2).flatten()
            amp = amp.flatten()
            IR.view(-1).index_add_(0, idx, amp * (1 - fr))
            IR.view(-1).index_add_(0, idx + 1, amp * fr)
        if i % group == group - 1 or i == len(it) - 1:
            s0 = i - i % group
            n = i - s0 + 1
            G = _transform(IR[:n].to(ct), ft, tl, E) * torch.exp(-2j * math.pi * ft[None, :] * t0t[s0:s0 + n, None])
            yield slice(s0, s0 + n), G / sinc2
