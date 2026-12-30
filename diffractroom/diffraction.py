"""UTD coefficients and BTM edge integrals for vertical wedges with exterior angle 3 pi / 2.

With time dependence exp(j omega t), a path of length L has phase factor exp(-j k L).
"""
import math
import sys
from contextvars import ContextVar
from functools import lru_cache

import numpy as np
from scipy.fft import next_fast_len
from scipy.special import fresnel

from .geometry import C_SOUND, GRAZE, grazing_limit

NU_W = 2.0 / 3.0                          # pi divided by the exterior angle
_integration_stats = ContextVar("integration_stats", default=None)
_E_P4 = complex(math.cos(math.pi / 4), math.sin(math.pi / 4))
_E_M4 = complex(math.cos(-math.pi / 4), math.sin(-math.pi / 4))


class _IntegrationStats:
    def __init__(self, preview=False, *, bins_only=False, device=None, frequencies=None):
        self.bins_only = bins_only
        self.device = device
        self.frequencies = frequencies
        self.preview = preview or bins_only
        self.bin_bytes = 0
        self.smallest_bin = math.inf
        self.cut_blocks = 0
        self.batches = 0
        self.blocks = dict(torch=0, numba=0, triton=0)
        self.triple_blocks = self.blocks.copy()
        self.transforms = dict(direct=0, blocked=0, zoom_fft=0)
        self.grids = {name: dict(rows=0, points=0, max_block_points=0) for name in ("btm2", "btm3")}

    def add(self, name, rows, points, peak=None):
        grid = self.grids[name]
        grid["rows"] += int(rows)
        grid["points"] += int(points)
        grid["max_block_points"] = max(grid["max_block_points"], int(points if peak is None else peak))

    def pair(self, rows, first, second, depth, block=None):
        width = rows * (second + 4 * depth)
        self.add("btm2", rows, first * width, width * min(first, block) if block else None)


class _BinCache:
    """Binned impulse responses and wall factors for one microphone batch."""

    min_bytes = 14 * 8 + 3 * 4  # One pair row and the shortest single-precision response

    def __init__(self, limit):
        self.limit = limit
        self.hits = self.face_hits = self.peak = 0
        self.clear()

    def clear(self):
        self.bins = {}
        self.faces = {}
        self.size = self.face_bytes = 0

    def get(self, key):
        entry = self.bins.get(key)
        if entry is not None:
            ir, count = entry
            self.hits += count
            return ir
        return None

    def put(self, key, ir, count=1):
        blocks = ir if isinstance(ir, list) else (ir,)
        size = sum(len(a) for a in key if isinstance(a, bytes))
        size += sum(block.numel() * block.element_size() for block in blocks)
        if self.size - self.face_bytes + size > self.limit:
            return
        # Keep the more expensive edge integrals when space is tight.
        while self.size + size > self.limit:
            _, (_, removed) = self.faces.popitem()
            self.size -= removed
            self.face_bytes -= removed
        self.bins[key] = ir, count
        self.size += size
        self.peak = max(self.peak, self.size)

    def face_terms(self, evaluate, *args):
        arrays = tuple(np.asarray(a) for a in args)
        size = sum(a.nbytes for a in arrays)
        if size > self.limit - self.size + self.face_bytes:
            return evaluate(*args)
        key = (evaluate, *((a.shape, a.dtype, a.tobytes()) for a in arrays))
        cached = self.faces.get(key)
        if cached is not None:
            self.face_hits += 1
            return cached[0]
        terms = evaluate(*args)
        size += sum(a.nbytes for a in terms)
        if self.size + size <= self.limit:
            self.faces[key] = terms, size
            self.face_bytes += size
            self.size += size
            self.peak = max(self.peak, self.size)
        return terms


def require_torch(*, optional=False):
    """Load PyTorch only for a backend that uses it."""
    try:
        import torch
    except ImportError as exc:
        if optional:
            return None
        raise ImportError("this configuration requires PyTorch. For NumPy, set backend='numpy' and "
                          "double_diffraction='utd'") from exc
    return torch


def _is_torch(xp):
    return xp is not np and xp is sys.modules.get("torch")


def _clamp(xp, x, lo, hi):
    return xp.clamp(x, lo, hi) if _is_torch(xp) else np.clip(x, lo, hi)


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
            ct = xp.complex128 if like.dtype == xp.float64 else xp.complex64
            tab = xp.tensor(Fv, dtype=ct, device=like.device)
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

    def small(x):
        return (xp.sqrt(math.pi * x) - 2 * x * e) * e

    def large(x):
        return 1 + 1j / (2 * x) - 3 / (4 * x ** 2)

    low, high = X < 1e-8, X > 1e5
    if xp is np or X.device.type == "cpu":
        if xp is np and not X.ndim:
            out = np.asarray(out)
        if low.any():
            out[low] = small(X[low])
        if high.any():
            out[high] = large(X[high])
        return out
    # Keep mask selection on the device without synchronizing the GPU.
    out = xp.where(low, _cast(xp, small(X), out), out)
    return xp.where(high, _cast(xp, large(X), out), out)


def a_pm(beta, n, sign):
    """a^{+-}(beta) = 2 cos^2((2 pi n N - beta) / 2) of the UTD, N the integer closest to satisfying
    2 pi n N - beta = +-pi."""
    N = np.round((beta + sign * np.pi) / (2 * np.pi * n))
    return 2 * np.cos((2 * np.pi * n * N - beta) / 2) ** 2


def _cot_F(xp, k, L, h, beta, n, sgn, kernel=None):
    """Evaluate the UTD cotangent and transition function product for k [F] and beta, L, h [P].

    The result has shape [P, F]. Within GRAZE of a boundary, use the mean of the two one-sided limits.
    """
    x = (math.pi + sgn * beta) / (2 * n)
    d = x - math.pi * np.round(x / math.pi)
    grazing = 2 * n * np.abs(d) * h <= grazing_limit(h)
    near = (np.abs(d) < 1e-6) | grazing
    s = np.where(grazing, 0.0, np.sign(d))
    if kernel is not None and len(L) * len(k) >= 4096:
        start, step, table = _F_table(xp, k)
        arg = a_pm(beta, n, sgn)
        tangent = np.where(near, 1., np.tan(x))
        if k.is_cuda:
            params = np.column_stack((L, arg, tangent, d, s, near))
            return kernel(k, params, n, start, step, table, _E_P4)
        values = kernel(k.numpy(), L, arg, tangent, d, s, near, n, start, step, table.numpy(), _E_P4)
        return xp.from_numpy(values)
    T = lambda v: xp.as_tensor(v, dtype=k.dtype, device=k.device)[:, None] if _is_torch(xp) else v[:, None]
    kL = k[None, :] * T(L)
    far = F_t(xp, kL * T(a_pm(beta, n, sgn))) / T(np.where(near, 1.0, np.tan(x)))
    if not near.any():
        return far
    if xp is np:
        kL, s, d = kL[near], s[near], d[near]
    e = _E_P4
    nearv = n * (T(s) * xp.sqrt(2 * math.pi * kL) - 4 * kL * n * T(d) * e) * e
    if xp is np:
        far[near] = nearv
        return far
    near = xp.as_tensor(near, device=k.device)
    return xp.where(near[:, None], _cast(xp, nearv, far), far)


def utd_D(xp, k, phi, phip, L, sinb0, R0, Rn, n=1.5, delta=None, *, split=False,
          grazing_distance=None, kernel=None):
    """Return the Kouyoumjian-Pathak wedge coefficient [P, F] for wavenumbers k [F].

    phi and phip are receiver and source angles from face 0 (rad). L and sinb0 have shape [P].
    R0 and Rn are reflection factors [P] or [P, F]. delta is the impedance correction [P].
    With split=True, return the direct and reflected terms separately.
    grazing_distance converts an angular offset into a clearance in the floor plan.
    """
    phi, phip, L, sinb0 = (np.asarray(v, float) for v in (phi, phip, L, sinb0))
    h = L / sinb0 if grazing_distance is None else grazing_distance
    terms = 0
    for idx, beta in enumerate((phi - phip, phi + phip)):
        if split and idx == 1:
            direct, terms = terms, 0
        for sgn in (+1, -1):
            c = _cot_F(xp, k, L, h, beta, n, sgn, kernel)
            if idx == 0:
                terms = terms + c
            else:
                Rf = Rn if sgn > 0 else R0
                terms = terms + (Rf if Rf.ndim == 2 else Rf[:, None]) * c
    sb = xp.as_tensor(sinb0, dtype=k.dtype, device=k.device) if _is_torch(xp) else sinb0
    scale = -_E_M4 / (2 * n * xp.sqrt(2 * math.pi * k)[None, :] * sb[:, None])
    if delta is not None:
        correction = delta if delta.ndim == 2 else delta[:, None]
        if split:
            direct = direct + correction
        else:
            terms = terms + correction
    if split:
        return scale * direct, scale * terms
    return scale * terms


def _utd_pair(xp, k, legs, sinb, edge_a, edge_b, remaining, sphere, shared, kernel=None):
    """Reciprocal UTD product using local and continued path lengths at both edges."""
    x, y, z = legs
    total = x + y + z
    ha = x * y / (x + y) * sinb
    hb = y * z / (y + z) * sinb
    la = x * (y + z) / total * sinb ** 2
    lb = z * (x + y) / total * sinb ** 2
    rho = np.sqrt(y / (x + y) * (total / (y + z)))
    # rho / (1 - rho). Below working precision the two distances round to the same value.
    gap = (x / (x + y)) * (z / (y + z))
    coupling = np.divide(rho * (1 + rho), gap, out=np.zeros_like(gap), where=gap > xp.finfo(k.dtype).eps)
    limited = remaining is not None and np.any(remaining < 2)
    split = limited or (shared and sphere is not None)
    scale = -_E_M4 / (3 * xp.sqrt(2 * math.pi * k)[None, :])

    def column(v):
        if xp is not np:
            v = xp.as_tensor(v, dtype=k.dtype, device=k.device)
        return v[:, None]

    def evaluate(sl):
        sb = sinb[sl]
        size = len(sb)

        def edge(data, h, extended):
            direct_angle, reflected_angle, c0, cn, delta = (v[sl] for v in data)
            lengths = np.concatenate((h[sl] * sb, extended[sl]))
            clearance = np.tile(h[sl], 2)

            def cot(angle, sign):
                return _cot_F(xp, k, lengths, clearance, np.tile(angle, 2), 1.5, sign, kernel)

            plus = cot(direct_angle, 1)
            minus = cot(direct_angle, -1)
            direct = plus[:size] + minus[:size] + column(delta)
            change = (plus[size:] - plus[:size]) + (minus[size:] - minus[:size])
            # A leg on the face makes the direct and reflected angles equal.
            if not shared:
                plus = cot(reflected_angle, 1)
                minus = cot(reflected_angle, -1)
            if sphere is None:
                r0, rn = column(c0), column(cn)
            else:
                r0, rn = sphere(c0, total[sl]), sphere(cn, total[sl])
            reflected = r0 * minus[:size] + rn * plus[:size]
            dr = r0 * (minus[size:] - minus[:size]) + rn * (plus[size:] - plus[:size])
            if not split:
                return direct + reflected, change + dr
            return (direct, reflected), (change, dr)

        def product(a, b):
            if not split:
                return .5 * a * b if shared else a * b
            da, ra = a
            db, rb = b
            direct = da * db
            if not shared:
                return direct + one * (da * rb + ra * db) + two * ra * rb
            # Subtract the common grazing contribution before counting a second reflection.
            cross = da * rb + ra * db - q * direct
            return direct + one * cross + .5 * two * (ra - q * da) * (rb - q * db)

        one = two = q = 1.
        if limited:
            one = column((remaining[sl] >= 1).astype(float))
            two = column((remaining[sl] >= 2).astype(float))
        if shared and sphere is not None:
            q = sphere(np.zeros_like(sb), total[sl])
        a, diff_a = edge(edge_a, ha, la)
        b, diff_b = edge(edge_b, hb, lb)
        return (scale / column(sb)) ** 2 * (product(a, b) + column(coupling[sl]) * product(diff_a, diff_b))

    return evaluate


BTM_RATIO = 1.15                          # Refinement step ratio
PHI_MIN = 1e-5                            # Minimum angular offset (rad)


def _beta_terms(th_s, th_r, p, q, r0, rn):
    """Return the four beta numerators [n, 4], denominator offsets [n, 4] and peak widths [n] in metres.

    Terms within GRAZE of a boundary vanish. PHI_MIN bounds the angular distance for the remaining terms.
    """
    h = p * q / (p + q)
    limit = grazing_limit(p + q) * NU_W
    num, den = [], []
    phi = np.full(len(th_s), np.pi)
    for a in (1, -1):
        for c in (1, -1):
            ph = NU_W * (np.pi + a * th_s + c * th_r)
            ph = ph - 2 * np.pi * np.round(ph / (2 * np.pi))
            on = np.abs(ph) * h > limit
            ph = np.where(on & (np.abs(ph) < PHI_MIN), np.copysign(PHI_MIN, ph), ph)
            num.append(np.where(on, np.sin(ph), 0.0) * (rn if c == 1 else r0))
            den.append(np.where(on, 2 * np.sin(0.5 * ph) ** 2, 1.0))
            phi = np.where(on, np.minimum(phi, np.abs(ph)), phi)
    return np.stack(num, 1), np.stack(den, 1), phi * h / NU_W


def _beta(num, den, e, reflected=None):
    """beta at the points e = x - 1 >= 0 from num, den [..., 4] of _beta_terms, with cosh(nu eta) - cos(ph) =
    2 sinh^2(nu eta / 2) + 2 sin^2(ph / 2), which keeps its digits near x = 1."""
    torch = require_torch()
    eta = torch.log1p(e + torch.sqrt(e * (e + 2.0)))                     # arcosh(1 + e)
    sh = 2.0 * torch.sinh(0.5 * NU_W * eta) ** 2
    total = sum(num[..., i] / (sh + den[..., i]) for i in range(4))
    if reflected is None:
        return total
    return total, reflected[..., 0] / (sh + den[..., 0]) + reflected[..., 1] / (sh + den[..., 3])


def _refinement(widths, dz):
    """First steps a (an eighth of the peak widths, a list of arrays [n]), which of them lie below the step dz, and
    the number K of steps per side in which the finest of them grows to dz."""
    a = [w / 8 for w in widths]
    on = [x < dz for x in a]
    amin = min(np.min(x[o], initial=dz) for x, o in zip(a, on))
    return a, on, int(math.ceil(math.log(dz / amin) / math.log(BTM_RATIO))) + 1 if amin < dz else 0


def _line_offsets(u, a, k, dz):
    torch = require_torch()
    a = torch.as_tensor(a, dtype=u.dtype, device=u.device)[:, None]
    step = torch.clamp(a * BTM_RATIO ** k, max=dz)
    off = torch.cumsum(step, 1) - 0.5 * step[:, :1]
    return torch.cat([-off.flip(1), off], 1)


def _line_grid(u, rows, lines, K, dz):
    """Merge uniform and refined edge grids for rows [n, R, 1].

    Return sorted offsets [n, R, M], distances to each refinement line and midpoint weights.
    """
    torch = require_torch()
    n, R = rows.shape[:2]
    V = [u.expand(n, R, len(u))]
    own = []
    k = torch.arange(K, dtype=u.dtype, device=u.device)
    for centre, a, on in lines if K else ():
        on = torch.as_tensor(on, device=u.device)[:, None, None]
        off = _line_offsets(u, a, k, dz)[:, None, :].expand(n, R, 2 * K)
        V.append(torch.where(on, centre + off, rows.expand(n, R, 2 * K)))
        own.append((off, on))
    D = [[v - centre for v in V] for centre, _, _ in lines]
    for j, (off, on) in enumerate(own):
        D[j][j + 1] = torch.where(on, off, D[j][j + 1])
    D = [torch.cat(x, 2) for x in D]
    if not K:
        return V[0], D, torch.full_like(V[0], dz)
    ids = torch.cat([torch.full_like(v, j) for j, v in enumerate(V)], 2)
    V, order = torch.sort(torch.cat(V, 2), 2)
    D = [torch.gather(x, 2, order) for x in D]
    ids = torch.gather(ids, 2, order)
    step = V[..., 1:] - V[..., :-1]
    for j, x in enumerate(D):
        step = torch.where((ids[..., 1:] == j + 1) & (ids[..., :-1] == j + 1), x[..., 1:] - x[..., :-1], step)
    return V, D, torch.cat([step[..., :1], 0.5 * (step[..., 1:] + step[..., :-1]), step[..., -1:]], 2)


def _taper(v, span):
    """Cosine taper over the outer 20 % of +-span, zero beyond."""
    torch = require_torch()
    t = 0.5 + 0.5 * torch.cos(math.pi * torch.clamp((torch.abs(v) / span - 0.8) / 0.2, 0, 1))
    return torch.where(torch.abs(v) <= span, t, torch.zeros_like(t))


class _ZoomFFT:
    """Bluestein transform on a uniformly spaced frequency band."""

    def __init__(self, n, m, start, step, dtb, ft):
        torch = require_torch()
        ct = torch.complex128 if ft.dtype == torch.float64 else torch.complex64
        j = np.arange(max(n, m), dtype=float)
        # 2 j k = j² + k² - (j - k)² turns the phase product into a convolution.
        chirp = np.exp((-1j * math.pi * dtb * step) * j ** 2)
        offset = np.exp((-2j * math.pi * dtb * start) * j[:n])
        weights = np.concatenate((chirp[n - 1:0:-1], chirp[:m])).conj()
        self.pre = torch.tensor(chirp[:n] * offset, device=ft.device, dtype=ct)
        self.post = torch.tensor(chirp[:m], device=ft.device, dtype=ct)
        kernel = torch.tensor(weights, device=ft.device, dtype=ct)
        self.kernel = torch.fft.fft(kernel, n=next_fast_len(len(weights)))
        self.take = slice(n - 1, n - 1 + m)

    def _block(self, ir):
        torch = require_torch()
        spectrum = torch.fft.fft(ir * self.pre, n=len(self.kernel))
        return torch.fft.ifft(spectrum.mul_(self.kernel))[:, self.take] * self.post

    def apply(self, ir, budget=2 ** 19):
        # Limit the padded FFT workspace when many paths share the same transform.
        rows = max(1, budget // len(self.kernel))
        if len(ir) <= rows:
            return self._block(ir)
        out = ir.new_empty((len(ir), len(self.post)))
        for start in range(0, len(ir), rows):
            out[start:start + rows] = self._block(ir[start:start + rows])
        return out


def _phases(ft, tl, f, dtb, budget=2 ** 24, *, real_trig=False):
    """Prepare the time-to-frequency transform for a group of edge integrals."""
    torch = require_torch()
    n, m = len(tl), len(ft)
    threshold = 2 ** 21 if ft.is_cuda else 2 ** 18
    if min(n, m) >= 128 and n * m >= threshold and ft.device.type in ("cpu", "cuda"):
        f = np.asarray(f, float)
        step = (f[-1] - f[0]) / (m - 1)
        tol = 4 * np.finfo(float).eps * max(f[0], f[-1])
        if (step and min(f[0], f[-1]) >= 0.
                and np.all(np.abs(f - (f[0] + step * np.arange(m))) <= tol)):
            return _ZoomFFT(n, m, f[0], step, dtb, ft)
    if len(ft) * len(tl) > budget:
        return None
    if real_trig:
        angle = (-2 * math.pi * ft[:, None]) * tl[None, :]
        # Adjacent output columns hold the real and imaginary parts at one frequency.
        if n * m < threshold:
            return torch.stack((angle.cos(), angle.sin()), dim=1).reshape(2 * m, n)
        return torch.complex(angle.cos(), angle.sin())
    return torch.exp(-2j * math.pi * ft[:, None] * tl[None, :])


def _transform(ir, ft, tl, E, budget=2 ** 24):
    """Transform one block of binned responses into complex pressure gains."""
    torch = require_torch()
    stats = _integration_stats.get()
    if stats is not None:
        mode = "zoom_fft" if isinstance(E, _ZoomFFT) else "blocked" if E is None else "direct"
        stats.transforms[mode] += 1
    if E is not None and not isinstance(E, _ZoomFFT) and not E.is_complex():
        return torch.view_as_complex((ir @ E.T).reshape(len(ir), len(ft), 2))
    if not ir.is_complex():
        ir = ir.to(torch.complex128 if ft.dtype == torch.float64 else torch.complex64)
    if isinstance(E, _ZoomFFT):
        return E.apply(ir)
    if E is not None:
        return ir @ E.T
    out = torch.empty((ir.shape[0], len(ft)), dtype=ir.dtype, device=ir.device)
    rows = max(1, int(budget // len(tl)))
    for r0 in range(0, len(ft), rows):
        out[:, r0:r0 + rows] = ir @ torch.exp(-2j * math.pi * ft[r0:r0 + rows, None] * tl[None, :]).T
    return out


def _edge_spacing(f, span, ppw, sound_speed):
    """Set the edge steps and the half-open interval shared by the estimator and integrator."""
    fmax = float(np.max(f))
    dz = sound_speed / (ppw * fmax)
    dtb = 1.0 / (32.0 * fmax)              # Bin width (s)
    if span < GRAZE and dz > 2 * span:
        # The midpoint represents the integral of the flat part and both cosine tapers.
        return 1.8 * span, dtb, 0., span
    dz = min(dz, span / 10)              # At least two samples across each 20% taper
    r = span / dz
    u0 = -span + (0.5 * dz if round(r) >= 1 and abs(r - round(r)) < 1e-6 else 0.0)
    return dz, dtb, u0, span + min(1e-9, .25 * dz)


def _edge_grid(f, span, ppw, dt, device, sound_speed=C_SOUND):
    """Centre the triple grid so reflected height images use the same nodes in reverse."""
    torch = require_torch()
    dz, dtb, u0, end = _edge_spacing(f, span, ppw, sound_speed)
    n = math.ceil((end - u0) / dz)
    u = (torch.arange(n, device=device, dtype=dt) - .5 * (n - 1)) * dz
    return dz, dtb, u, _taper(u, span)


def _edge_offsets(u0, end, dz, span, dt, device):
    torch = require_torch()
    u = torch.arange(u0, end, dz, dtype=dt, device=device)
    tap = 0.5 + 0.5 * torch.cos(math.pi * torch.clamp((torch.abs(u) / span - 0.8) / 0.2, 0, 1))
    return u, tap


def btm2_batch(items, f, span, device, dtype=None, lcut=None, ppw=8.5, chunk=None, kernel=None,
               record=None, cache=None, *, sound_speed=C_SOUND, grid_hz=None):
    """Sum second-order BTM transfer functions at frequencies f (Hz) into a complex array [F].

    Each item contains (rS, d0, rR, zs, zr, thS, thA, thB, thR, weight[, fA0, fAn, fB0, fBn]).
    Distances and heights are in metres, wedge angles in radians. lcut limits the integration path length (m).
    record(slice, G) receives each block before summation.
    """
    torch = require_torch()
    dt = dtype or torch.float64
    it = np.asarray(items, float)
    total = np.zeros(len(f), complex)
    if not len(it):
        return total
    if it.shape[1] < 14:
        it = np.concatenate([it[:, :10], np.ones((len(it), 4))], 1)
    for sl, G in _btm2_items(it, f, span, device, dt, lcut, ppw, chunk, kernel, cache, sound_speed=sound_speed,
                             grid_hz=grid_hz):
        if record is not None:
            record(sl, G)
        total += G.sum(0).cpu().numpy().astype(complex)
    return total


def _sum_rows(total, sl, values, ends):
    """Accumulate a row block split at cumulative channel counts."""
    if ends is None:
        total += values.sum(0)
        return
    start = sl.start
    for i in range(ends.searchsorted(start, side="right"), len(ends)):
        stop = min(ends[i], sl.start + len(values))
        if stop > start:
            total[i] += values[start - sl.start:stop - sl.start].sum(0)
        start = stop
        if start == sl.start + len(values):
            break


def _pair_spans(first, second):
    """Match path ranges across two edge grids with different block boundaries."""
    a, b = next(first, None), next(second, None)
    start = 0
    while a is not None and b is not None:
        stop = min(a[0].stop, b[0].stop)
        rows = slice(start, stop)
        left = a[1][start - a[0].start:stop - a[0].start]
        right = b[1][start - b[0].start:stop - b[0].start]
        yield rows, left, right
        start = stop
        if stop == a[0].stop:
            a = next(first, None)
        if stop == b[0].stop:
            b = next(second, None)


def _pair_product(first, second, scale):
    for rows, left, right in _pair_spans(first, second):
        yield rows, (right if scale is None else right * scale(rows)) * left


def _edge_frequencies(f, dt, device):
    torch = require_torch()
    # Restore the delay from the original frequencies, even for single-precision time bins.
    precision = torch.float64 if torch.device(device).type in ("cpu", "cuda") else dt
    freq = torch.tensor(np.ascontiguousarray(f, float), dtype=precision, device=device)
    return freq.to(dt), -2j * math.pi * freq


def _shift_bins(G, exponent, t0, sinc2):
    phase = (exponent[None, :] * t0[:, None]).exp_()
    return G.mul_(phase.to(G.dtype)).div_(sinc2)


class _PairBins:
    def __init__(self, ir, t0, dtb):
        self.ir = ir
        self.t0 = t0
        self.dtb = dtb

    def __getitem__(self, rows):
        return _PairBins(self.ir[rows], self.t0[rows], self.dtb)

    def transform(self, f, ft, exponent, native):
        torch = require_torch()
        t = torch.arange(self.ir.shape[1], device=ft.device, dtype=ft.dtype) * self.dtb
        E = _phases(ft, t, f, self.dtb, real_trig=native and ft.dtype == torch.float64 and ft.device.type == "cpu")
        gain = torch.tensor(np.sinc(np.asarray(f, float) * self.dtb) ** 2, device=ft.device, dtype=ft.dtype)
        G = _transform(self.ir, ft, t, E)
        return _shift_bins(G, exponent, self.t0, gain)


def _sweep_pairs(total, first, second, factor, f, step, dt, native):
    """Finish all frequency blocks for each row of edge integrals before releasing its time bins."""
    ft, exponent = _edge_frequencies(f, dt, total.device)
    bands = [slice(i, i + step) for i in range(0, len(f), step) if f[i:i + step].max() >= 1.]
    joined = ((sl, row, None) for sl, row in first) if second is None else _pair_spans(first, second)
    for rows, left, right in joined:
        for band in bands:
            a = left.transform(f[band], ft[band], exponent[band], native)
            if right is not None:
                b = right.transform(f[band], ft[band], exponent[band], native)
                a = (b if factor is None else b * factor(rows, band)) * a
            elif factor is not None:
                a = factor(rows, band) * a
            total[band] += a.sum(dim=0)
    return total


def btm2_weighted(items, f, span, device, factor, dtype=None, lcut=None, ppw=8.5, chunk=None, kernel=None,
                  record=None, cache=None, channel_ends=None, *, sound_speed=C_SOUND, face_order=None, grid_hz=None,
                  second=None, sweep=None):
    """Sum second-order BTM responses with frequency weights into a complex tensor [F].

    Each item starts with the 14 columns of btm2_batch. factor(slice) returns weights [n, F] when supplied.
    face_order limits the number of reflected edge terms per item. For impedance
    wedges, four optional columns give the reflection factors in face order.
    Reciprocal pairs use six columns per edge after the weight, with four angular
    factors in sign order (++,+-,-+,--) and reflections for the first and last terms.
    channel_ends gives cumulative row counts for separate sums and refinement depths.
    record(slice, values) receives each weighted block before summation.
    For two successive pairs, second holds the uncut downstream integrals in the same row order.
    With sweep frequencies per block, factor(rows, band) weights one band of a single channel.
    Finish all bands of each row before releasing its time bins.
    """
    torch = require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    shape = len(f) if channel_ends is None else (len(channel_ends), len(f))
    total = torch.zeros(shape, dtype=ct, device=device)
    if sweep is not None:
        if record is not None or channel_ends is not None or cache is not None:
            raise ValueError("the frequency sweep requires a single channel without recording or caching")
        if isinstance(sweep, bool) or not isinstance(sweep, (int, np.integer)) or sweep <= 0:
            raise ValueError("sweep must be a positive integer")
        f = np.asarray(f, float)
        grid_hz = max(float(f.max()), grid_hz or 0.)
    band = f if sweep is None else f[:sweep]
    blocks = _btm2_items(items, band, span, device, dt, lcut, ppw, chunk, kernel, cache, channel_ends,
                         sound_speed, face_order, grid_hz, raw=sweep is not None)
    downstream = None
    if second is not None:
        if len(second) != len(items):
            raise ValueError("successive edge pairs must have the same number of rows")
        downstream = _btm2_items(second, band, span, device, dt, None, ppw, chunk, kernel, cache, channel_ends,
                                 sound_speed, None, grid_hz, raw=sweep is not None)
    if sweep is not None:
        return _sweep_pairs(total, blocks, downstream, factor, f, sweep, dt, kernel is not None)
    if downstream is not None:
        blocks = _pair_product(blocks, downstream, factor)
        factor = None
    for sl, G in blocks:
        values = G if factor is None else factor(sl) * G
        if record is not None:
            record(sl, values)
        _sum_rows(total, sl, values, channel_ends)
        del values
    return total


def btm2_each(items, f, span, device, dtype=None, lcut=None, ppw=8.5, chunk=None, kernel=None, cache=None,
              channel_ends=None, *, sound_speed=C_SOUND, grid_hz=None):
    """The second-order BTM transfer function of every item (as btm2_weighted): [n, F] complex tensor."""
    torch = require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    out = torch.zeros((len(items), len(f)), dtype=ct, device=device)
    for sl, G in _btm2_items(items, f, span, device, dt, lcut, ppw, chunk, kernel, cache, channel_ends, sound_speed,
                             grid_hz=grid_hz):
        out[sl] = G
    return out


def _first_edge_depths(it, wA, wB, dz, wavelength, span):
    """Resolve the phase along a narrow peak and the overlap of the two peaks."""
    p, q, r = it[:, :3].T
    # The peak centres separate by (1 + q/p - r/(q+r)) per metre along z1.
    width = (wA + wB) * (p / (p + q + r)) * ((q + r) / q)
    # Along the first peak the slopes of the two legs differ by at most
    # span * (1 / (p + q) + 1 / r). Opposite slopes give the largest phase change.
    h = p + q
    phase_step = .25 * wavelength * np.hypot(1., 2 * h * r / (span * (h + r)))
    projected = np.maximum(phase_step, wA) * (p / h)
    depth = np.zeros(len(it), dtype=int)
    blend = np.zeros((len(it), 3))
    narrow = width < dz
    steep = projected < dz
    if narrow.any():
        scale = dz / width[narrow]
        # Nested offsets run from a gap of dz down to a radius of width / 16.
        level = np.log(16 * scale / (BTM_RATIO - 1)) / math.log(BTM_RATIO)
        depth[narrow] = np.ceil(level).astype(int) + 1
        blend[narrow, 0] = np.minimum(1., np.log(scale) / math.log(BTM_RATIO))
        blend[narrow, 1] = 1 + level - np.ceil(level)
    if steep.any():
        blend[steep, 2] = np.minimum(1., np.log(dz / projected[steep]) / math.log(BTM_RATIO))
    return depth, blend


def _first_edge_grid(u, dz, span, depth, blend, projection):
    """Add points at the peak overlap and along the first peak, v = u (p + q) / p."""
    if not depth and projection is None:
        return None
    torch = require_torch()
    mix = torch.as_tensor(blend, device=u.device, dtype=u.dtype)

    def weights(x):
        v, order = torch.sort(x, dim=1)
        step = (v[:, 1:] - v[:, :-1]) / dz
        w = torch.cat([step[:, :1], .5 * (step[:, 1:] + step[:, :-1]), step[:, -1:]], 1)
        return torch.empty_like(w).scatter_(1, order, w)

    if depth:
        k = torch.arange(depth, dtype=u.dtype, device=u.device)
        off = (dz / (BTM_RATIO - 1)) * BTM_RATIO ** -k
        extra = torch.stack([-off, off], 1).flatten()

    def refine(x, w):
        if not depth:
            return x, w
        v = torch.cat([x, extra.expand(len(x), -1)], 1)
        coarse = torch.nn.functional.pad(weights(v[:, :-2]), (0, 2))
        fine = torch.lerp(coarse, weights(v), mix[:, 1:2])
        return v, torch.lerp(torch.nn.functional.pad(w, (0, 2 * depth)), fine, mix[:, :1])

    if projection is None:
        nodes, w = refine(u[None], torch.ones_like(u[None]))
    else:
        scale = torch.as_tensor(projection, device=u.device, dtype=u.dtype)[:, None]
        x = torch.cat([scale * u, u.expand(len(scale), -1)], 1)
        nodes, w = refine(x, weights(x))
        if np.any(blend[:, 2] < 1):
            _, base = refine(u[None], torch.ones_like(u[None]))
            w = torch.lerp(torch.nn.functional.pad(base, (len(u), 0)), w, mix[:, 2:])
    return nodes, w * _taper(nodes, span)


def _pair_terms(it, edge, order):
    lo = 5 + 2 * edge
    angles = it[:, lo], it[:, lo + 1]
    distances = it[:, edge], it[:, edge + 1]
    j = 10 + 2 * edge
    if order is None and it.shape[1] != 22:
        return (*_beta_terms(*angles, *distances, it[:, j], it[:, j + 1]), None)
    num, den, width = _beta_terms(*angles, *distances, 1., 1.)
    if it.shape[1] == 22:
        # Each edge has four angular factors followed by the two reflected terms.
        k = 10 + 6 * edge
        factors = it[:, k:k + 4]
        reflection = it[:, k + 4:k + 6]
    else:
        r = j + 4 if it.shape[1] == 18 else j
        factors = it[:, [j + 1, j, j + 1, j]]
        reflection = it[:, [r + 1, r]]
    if order is None:
        return num * factors, den, width, None
    # Only terms 0 and 3 include reflections. Keep the regular impedance correction.
    reflected = num[:, [0, 3]] * reflection
    num *= factors
    num[np.ix_(order == 0, [0, 3])] -= reflected[order == 0]
    reflected[order != 1] = 0.
    return num, den, width, reflected


_CUT_POINTS = 16
_CUT_SIZE = 4 * _CUT_POINTS


def _cut_interval(p, q, rise, cut):
    """Centre and half width, relative to the shortest path, of a vertical section of the path ellipse."""
    h = p + q
    direct = np.hypot(h, rise)
    excess = np.maximum(0., (cut - direct) * (cut + direct))
    den = h * h + excess
    centre = rise * (q - p) * excess / (2 * h * den)
    half = cut * np.sqrt(excess * (4 * p * q + excess)) / (2 * den)
    return centre, half


def _short_pairs(it, cut, dz, span):
    """Weight the bounded grid over the last two steps before the length cutoff."""
    weight = np.zeros(len(it))
    if cut is None or not math.isfinite(cut):
        return weight
    p, q, r, zs, zr = it[:, :5].T
    slack = cut - np.hypot(p + q + r, zr - zs)
    rows = (slack >= 0.) & (slack < 2 * dz)
    if rows.any():
        p, q, r, rise = p[rows], q[rows], r[rows], (zr - zs)[rows]
        a, u = _cut_interval(p, q + r, rise, cut)
        b, v = _cut_interval(p + q, r, rise, cut)
        # Keep the bounded grid within the flat part of the cosine taper.
        extent = np.maximum(np.abs(a) + u, np.abs(b) + v)
        t = np.clip(np.minimum(2 - slack[rows] / dz, (.8 - extent / span) / .2), 0., 1.)
        weight[rows] = t * t * (3 - 2 * t)
    return weight


@lru_cache(maxsize=1)
def _cut_rule():
    return np.polynomial.legendre.leggauss(_CUT_POINTS)


def _cut_grid(it, cut, u, widths):
    """Integrate the two height intervals, resolving the angular peaks at both edges."""
    torch = require_torch()
    nodes, weights = _cut_rule()

    def segment(lo, hi, centre, scale):
        # A hyperbolic sine keeps nodes near a narrow peak on either side of its centre.
        a = np.arcsinh((lo - centre) / scale)
        b = np.arcsinh((hi - centre) / scale)
        step = .5 * (b - a)
        t = a + step * (1 + nodes)
        return centre + scale * np.sinh(t), step * weights * scale * np.cosh(t)

    p, q, r, zs, zr = (it[:, j, None] for j in range(5))
    rise = zr - zs
    ca, ha = _cut_interval(p, q + r, rise, cut)
    cb, hb = _cut_interval(p + q, r, rise, cut)
    # For a first-edge offset x, the peaks on the second edge lie at alpha*x and beta*x.
    alpha, beta = (p + q) / p, r / (q + r)
    wa, wb = (w[:, None] for w in widths)
    scale = (wa + wb) * (p / (p + q + r)) * ((q + r) / q)
    # The first peak enters and leaves the allowed interval at the projected extrema of edge B.
    ends = (ca - ha, (cb - hb) / alpha, np.zeros_like(p), (cb + hb) / alpha, ca + ha)
    pieces = [segment(a, b, 0., scale) for a, b in zip(ends[:-1], ends[1:], strict=True)]
    x, wx = (np.concatenate(arrays, axis=1) for arrays in zip(*pieces, strict=True))
    a = rise * p / (p + q + r) + x
    centre, half = _cut_interval(q, r, rise - a, cut - np.hypot(p, a))
    ridge = beta * x
    lo, hi = ridge + centre - half, ridge + centre + half
    left, right = np.minimum(alpha * x, ridge), np.maximum(alpha * x, ridge)
    mid = np.clip(.5 * (left + right), lo, hi)
    la, lb = np.where(x < 0., wa, wb), np.where(x < 0., wb, wa)
    starts = np.stack([lo, np.maximum(left, lo), mid, np.minimum(right, hi)], axis=-1)
    stops = np.concatenate([starts[..., 1:], hi[..., None]], axis=-1)
    peaks = np.stack([left, left, right, right], axis=-1)
    widths = np.stack([la, la, lb, lb], axis=-1)
    v, w = segment(starts[..., None], stops[..., None], peaks[..., None], widths[..., None])
    v = v.reshape(len(it), x.shape[1], -1)
    w = w.reshape(v.shape) * wx[:, :, None]
    return tuple(torch.as_tensor(y, dtype=u.dtype, device=u.device) for y in (x[:, :, None], v, w))


def _bin_layout(it, edges, span, dtb, lcut, speed, dt, active=True, face_order=None):
    """Return the start time of each row and the shared length of its time grid."""
    h = it[:, 0] + it[:, 1] + it[:, 2]
    if edges == 3:
        h = h + it[:, 3]
    rise = it[:, edges + 2] - it[:, edges + 1]
    t0 = np.hypot(h, rise) / speed
    t1 = (h + np.abs(rise) + 2 * edges * span) / speed
    if lcut is not None:
        t1 = np.minimum(t1, lcut / speed)
    duration = t1 - t0
    nloc = int(np.max(duration, where=active, initial=0.) / dtb) + 3
    stats = _integration_stats.get()
    if stats is not None and stats.preview:
        key = it.itemsize * it.shape[1]
        if face_order is not None:
            key += face_order.dtype.itemsize
        sample = 8 if dt == require_torch().float64 else 4
        count = len(it) if active is True else int(active.sum())
        stats.bin_bytes += count * (key + sample * nloc)
        if stats.bins_only:
            # Splitting microphones can shorten the time grid, but never below the shortest active row.
            shortest = max(0, int(np.min(duration, where=active, initial=np.inf) / dtb)) + 3
            stats.smallest_bin = min(stats.smallest_bin, key + sample * shortest)
    return t0, nloc


def _pair_blocks(n, rows, planes=None, grids=None):
    """Limit both output rows and the number of distinct grids sorted on the GPU."""
    start = 0
    if planes is not None:
        for stop in planes[grids::grids]:
            stop = int(stop)
            for offset in range(start, stop, rows):
                yield offset, min(rows, stop - offset)
            start = stop
    for offset in range(start, n, rows):
        yield offset, min(rows, n - offset)


_TORCH_PAIR_POINTS = 1 << 18
_CUDA_GRID_POINTS = 4_000_000


def _pair_stripes(block, args, excluded, outer, step):
    """Split only the first edge so each row keeps its full quadrature on the second edge."""
    total = None
    for start in range(0, outer[0].shape[1], step):
        rows = tuple(x[:, start:start + step] for x in outer)
        value = block(*args, excluded=excluded, outer=rows)
        if value is not None:
            if total is None:
                total = value
            else:
                total.add_(value)
    return total


def _btm2_items(items, f, span, device, dt, lcut, ppw, chunk, kernel=None, cache=None, channel_ends=None,
                sound_speed=C_SOUND, face_order=None, grid_hz=None, raw=False):
    """Yield path slices with their transfer functions or, for raw blocks, their time bins."""
    torch = require_torch()
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    if not len(items):
        return
    it = np.asarray(items, float)
    active = it[:, 9] != 0
    if not active.any():
        return
    stats = _integration_stats.get()
    preview = stats is not None and stats.preview
    peak = max(float(np.max(f)), grid_hz or 0.)
    dz, dtb, u0, end = _edge_spacing(peak, span, ppw, sound_speed)
    packed = None
    t0, nloc = _bin_layout(it, 2, span, dtb, lcut, sound_speed, dt, active, face_order)
    if preview:
        if stats.bins_only:
            return
        N = math.ceil((end - u0) / dz)
    else:
        if not raw:
            ft, exponent = _edge_frequencies(f, dt, device)
            tl = dtb * torch.arange(nloc, dtype=dt, device=device)
            E = _phases(ft, tl, f, dtb, real_trig=kernel is not None and dt == torch.float64 and ft.device.type == "cpu")
            sinc2 = torch.tensor(np.sinc(np.asarray(f, float) * dtb) ** 2, dtype=dt, device=device)
        t0t = torch.tensor(t0, dtype=dt, device=device)
        lc = math.inf if lcut is None else float(lcut)
        # Store complete batches in path order. Subsequent frequency blocks need no edge grids.
        if cache is not None and active.all():
            size = it.nbytes + len(it) * nloc * ft.element_size()
            if face_order is not None:
                size += face_order.nbytes
            if size <= cache.limit:
                order = None if face_order is None else face_order.tobytes()
                ends = None if channel_ends is None else tuple(channel_ends)
                batch_key = (it.tobytes(), "pairs", it.shape, dz, dtb, span, lc, nloc, dt, device, kernel,
                             sound_speed, order, ends, chunk)
                saved = cache.get(batch_key)
                if saved is not None:
                    start = 0
                    # A later sweep can have more frequencies than the one that filled the cache.
                    limit = chunk or max(1, (1 << 18) // len(f))
                    for batch in saved:
                        for ir in batch.split(limit):
                            sl = slice(start, start + len(ir))
                            G = _transform(ir, ft, tl, E)
                            _shift_bins(G, exponent, t0t[sl], sinc2)
                            yield sl, G
                            start = sl.stop
                    return
                if size <= cache.limit - cache.size + cache.face_bytes:
                    packed = []
                    saved_blocks = 0
        u, tap = _edge_offsets(u0, end, dz, span, dt, device)
        N = len(u)
    nA, cA, wA, rA = _pair_terms(it, 0, face_order)
    nB, cB, wB, rB = _pair_terms(it, 1, face_order)
    mix = _short_pairs(it, lcut, dz, span)
    wA = wA * (it[:, 0] + it[:, 1]) / it[:, 0]                   # for fixed z1, along z2
    # Only rows on the ordinary grid affect its refinement depth.
    if mix.any():
        cut_widths = wA.copy(), wB.copy()
    wA[~active | (mix == 1.)] = wB[~active | (mix == 1.)] = np.inf
    (aA, aB), (onA, onB), K = _refinement([wA, wB], dz)
    outer, blend = _first_edge_depths(it, wA, wB, dz, sound_speed / peak, span)
    project = blend[:, 2] > 0
    max_outer = int(outer.max())
    height = int(np.max(N + 2 * outer + N * project))
    points = height * (N + 4 * K)
    if mix.any():
        points = max(points, _CUT_SIZE ** 2)
    grids = max(1, _CUDA_GRID_POINTS // points)
    batch_rows = chunk or max(1, _TORCH_PAIR_POINTS // points)
    planes = None
    target = torch.device(stats.device if preview and stats.device is not None else device)
    cuda = target.type == "cuda"
    fused = kernel is not None and dt == (torch.float32 if cuda else torch.float64)
    block = _btm2_block
    if fused:
        from functools import partial
        block = partial(_btm2_fused, accumulate=kernel)
    if chunk is None and fused:
        # Fused kernels keep the height rows and time bins, without a full grid per image.
        nf = stats.frequencies if preview and stats.frequencies else len(f)
        batch_rows = max(1, min(512, (1 << 18) // max(nloc, height, nf)))
        if cuda:
            batch_rows = min(batch_rows, max(1, (2 ** 31 - 1) // max(nloc, points)))
            if K and min(batch_rows, len(it)) > grids:
                planes, _ = _grid_rows(it, (aA, aB), (onA, onB), K)
    fine = onA | onB
    depths = np.zeros(len(it), dtype=int)
    if K:
        # Refinement depth depends on the narrowest peak within one microphone.
        start = 0
        for stop in channel_ends if channel_ends is not None else (len(it),):
            depth = K if channel_ends is None else _refinement([wA[start:stop], wB[start:stop]], dz)[2]
            depths[start:stop] = depth
            start = stop
        depths[~fine] = 0
    groups = 2 * (depths * (max_outer + 1) + outer) + project
    # Split rows that need the ordinary grid, both grids, or the bounded grid alone.
    groups = 3 * groups + (mix > 0)
    groups[mix == 1.] = 2
    for s0, n in _pair_blocks(len(it), batch_rows, planes, grids):
        G = bins = None
        level = groups[s0:s0 + n]
        valid = active[s0:s0 + n]
        for group in np.unique(level[valid]).tolist():
            ordinary, mode = divmod(group, 3)
            level_id, project_first = divmod(ordinary, 2)
            depth, first = divmod(level_id, max_outer + 1)
            sel = np.flatnonzero(valid & (level == group))
            g = s0 + sel
            height = N * (1 + project_first) + 2 * first
            width = N + 4 * depth
            step = height
            if not fused:
                step = max(1, _TORCH_PAIR_POINTS // (width * len(g)))
            elif cuda:
                step = max(1, _CUDA_GRID_POINTS // width)
            if preview:
                if mode > 0:
                    stats.pair(len(g), _CUT_SIZE, _CUT_SIZE, 0)
                if mode < 2:
                    stats.pair(len(g), height, N, depth, step)
                continue
            rows = it[g]
            ir = None
            if cache is not None and packed is None:
                order = None if face_order is None else face_order[g].tobytes()
                key = (rows.tobytes(), 2, rows.shape, depth, first, project_first, dz, dtb, span, lc,
                       nloc, dt, device, kernel, sound_speed, order, mode)
                ir = cache.get(key)
            if ir is None:
                # The product of reflected terms needs two reflections at the edges.
                excluded = None
                if face_order is not None and np.any(face_order[g] == 1):
                    excluded = np.column_stack((rA[g], rB[g]))
                scale = rows[:, 0] / (rows[:, 0] + rows[:, 1]) if project_first else None
                args = (rows, (nA[g], cA[g], nB[g], cB[g]), (aA[g], aB[g]), (onA[g], onB[g]),
                        depth, u, tap, dz, dtb, span, lc, nloc, t0t[g], sound_speed)
                if mode < 2:
                    outer = _first_edge_grid(u, dz, span, first, blend[g], scale)
                    if stats is not None:
                        stats.pair(len(g), height, N, depth, step)
                    if step < height:
                        if outer is None:
                            outer = u[None], tap[None]
                        ir = _pair_stripes(block, args, excluded, outer, step)
                    else:
                        ir = block(*args, excluded=excluded, outer=outer)
                if mode > 0:
                    widths = tuple(x[g] for x in cut_widths)
                    inner = _btm2_block(*args, excluded=excluded, cut_widths=widths)
                    if mode == 2:
                        ir = inner
                    else:
                        w = torch.as_tensor(mix[g, None], device=device, dtype=dt)
                        if ir is not None:
                            ir.mul_(1 - w)
                        if inner is not None:
                            ir = inner * w if ir is None else ir.addcmul_(inner, w)
                if raw or packed is not None:
                    if not raw:
                        saved_blocks += 1
                    if len(sel) == n and ir is not None:
                        bins = ir
                    else:
                        if bins is None:
                            bins = u.new_zeros((n, nloc))
                        if ir is not None:
                            bins.index_copy_(0, torch.as_tensor(sel, device=device), ir)
                    ir = None
                    continue
                if cache is not None:
                    # A path can pass the length test while all sampled points fall outside it.
                    cache.put(key, u.new_empty(0) if ir is None else ir)
            if ir is None or not ir.numel():
                continue
            if len(sel) == n:
                G = _transform(ir, ft, tl, E)
            else:
                if G is None:
                    G = torch.zeros((n, len(ft)), dtype=ct, device=device)
                G[torch.as_tensor(sel, device=device)] = _transform(ir, ft, tl, E)
        if not preview:
            if raw:
                if bins is None:
                    bins = u.new_zeros((n, nloc))
                sl = slice(s0, s0 + n)
                yield sl, _PairBins(bins, t0t[sl], dtb)
                continue
            if packed is not None:
                packed.append(bins)
                G = _transform(bins, ft, tl, E)
            if G is None:
                G = torch.zeros((n, len(ft)), dtype=ct, device=device)
            else:
                _shift_bins(G, exponent, t0t[s0:s0 + n], sinc2)
            yield slice(s0, s0 + n), G
    if packed is not None:
        cache.put(batch_key, packed, saved_blocks)


def _btm_kernel(name, device, *, triple=False):
    """Return the optional accumulator for a two- or three-edge integral."""
    if name == "torch":
        return None
    torch = require_torch()
    if name == "numba":
        if torch.device(device).type != "cpu":
            raise ValueError("btm_kernel='numba' requires device='cpu'")
        try:
            from . import _numba_btm as backend
        except ImportError as exc:
            raise ImportError("btm_kernel='numba' requires numba") from exc
    elif name == "triton":
        if torch.device(device).type != "cuda" or torch.version.cuda is None:
            raise ValueError("btm_kernel='triton' requires CUDA")
        try:
            from . import _triton_btm as backend
        except ImportError as exc:
            raise ImportError("btm_kernel='triton' requires Triton with CUDA support") from exc
    else:
        raise ValueError("btm_kernel must be 'torch', 'numba' or 'triton'")
    return backend.accumulate_triple if triple else backend.accumulate


def _grid_rows(it, steps, on, K):
    """Adjacent height images can share the same planar quadrature grid."""
    change = np.any(it[1:, :3] != it[:-1, :3], axis=1)
    if K:
        for a, active in zip(steps, on, strict=True):
            change |= (active[1:] != active[:-1]) | (active[1:] & (a[1:] != a[:-1]))
    first = np.r_[0, 1 + np.flatnonzero(change)]
    index = np.empty(len(it), np.int32)
    index[0] = 0
    np.cumsum(change, out=index[1:])
    return first, index


def _sorted_pair_grid(u, rows, lines, K, dz):
    """Sort the second edge and keep the original columns for distances and weights in Triton."""
    torch = require_torch()
    n, height = rows.shape[:2]
    k = torch.arange(K, dtype=u.dtype, device=u.device)
    steps = np.stack([a for _, a, _ in lines], axis=1)
    offsets = _line_offsets(u, steps.ravel(), k, dz).view(n, 2, 2 * K)
    active = torch.as_tensor(np.stack([on for _, _, on in lines], axis=1), device=u.device)
    centres = torch.cat([centre for centre, _, _ in lines], dim=2)
    extra = torch.where(active[:, None, :, None], centres[..., None] + offsets[:, None], rows[..., None])
    v = torch.cat((u.expand(n, height, -1), extra.flatten(2)), dim=2)
    del extra
    values, order = v.sort(dim=2)
    del v
    return values, order.int(), offsets, active, centres


def _btm2_fused(it, beta, steps, on, K, u, tap, dz, dtb, span, lcut, nloc, t0, sound_speed, accumulate,
                excluded=None, outer=None):
    """Pack the geometry, gain and four numerator and denominator pairs per edge into one row per path."""
    torch = require_torch()
    n, count = len(it), len(u)
    first_u, first_tap = (u[None], tap[None]) if outer is None else outer
    points = first_u.shape[1] * (count + 4 * K)
    if u.is_cuda and (n * max(points, nloc, 26) >= 2 ** 31 or points > 65535 * 256):
        return _btm2_block(it, beta, steps, on, K, u, tap, dz, dtb, span, lcut, nloc, t0, sound_speed, excluded, outer)
    columns = (it[:, :5], it[:, 9], *beta)
    p = np.column_stack(columns if excluded is None else (*columns, excluded))
    p = torch.as_tensor(np.ascontiguousarray(p), dtype=u.dtype, device=u.device)
    p[:, 5] *= NU_W ** 2 / (16 * math.pi ** 2)
    grid = None
    if u.is_cuda and not K and outer is not None:
        # The outer grid can differ from the uniform second edge.
        grid = u, tap
    elif K or outer is not None:
        first, index = _grid_rows(it, steps, on, K)
        lengths = torch.as_tensor(it[first, :3], dtype=u.dtype, device=u.device)
        rs, mid, rr = (lengths[:, j, None, None] for j in range(3))
        rows = first_u[:, :, None]
        rows = rows.expand(len(first), -1, 1) if len(rows) == 1 else rows[first]
        lines = [(rows * (rs + mid) / rs, steps[0][first], on[0][first]),
                 (rows * rr / (rr + mid), steps[1][first], on[1][first])]
        if u.is_cuda:
            grid = (*_sorted_pair_grid(u, rows, lines, K, dz), torch.as_tensor(index, device=u.device), span)
        else:
            k = torch.arange(K, dtype=u.dtype)
            centres = [centre[..., 0].numpy() for centre, _, _ in lines]
            offsets = [_line_offsets(u, a, k, dz).numpy() for _, a, _ in lines]
            active = [mask for _, _, mask in lines]
            base = rows[..., 0].contiguous().numpy()
            grid = (u.numpy(), np.r_[first, len(it)], base, *centres, *offsets, *active, span)
    ir = u.new_zeros((n, nloc))
    accumulate(p, first_u, first_tap, dz, dtb, lcut, ir, t0, grid, sound_speed)
    stats = _integration_stats.get()
    if stats is not None:
        stats.blocks["triton" if u.is_cuda else "numba"] += 1
    return ir


def _btm2_block(it, beta, steps, on, K, u, tap, dz, dtb, span, lcut, nloc, t0, sound_speed, excluded=None,
                outer=None, cut_widths=None):
    """Binned second-order BTM impulse responses [n, nloc] of the items it (time from t0 [n]), or None when every
    point is cut. beta: num, den of edge A and of edge B (_beta_terms); steps, on, K: the refined grids of z2 around
    the lines x_A = 1 and x_B = 1 (_refinement)."""
    torch = require_torch()
    first_u, first_tap = (u[None], tap[None]) if outer is None else outer
    stats = _integration_stats.get()
    if stats is not None:
        stats.blocks["torch"] += 1
        if cut_widths is not None:
            stats.cut_blocks += 1
            stats.pair(len(it), _CUT_SIZE, _CUT_SIZE, 0)
    dt, device = u.dtype, u.device
    n = len(it)
    itt = torch.tensor(it[:, :10], dtype=dt, device=device)
    nA, cA, nB, cB = (torch.tensor(x, dtype=dt, device=device) for x in beta)
    rS, d0, rR, zs, zr = (itt[:, i, None, None] for i in range(5))
    H = rS + d0 + rR
    if cut_widths is not None:
        U, V, w = _cut_grid(it, lcut, u, cut_widths)
        DA, DB = V - U * (rS + d0) / rS, V - U * rR / (rR + d0)
    else:
        U = first_u[:, :, None].expand(n, -1, 1)
        V, (DA, DB), w = _line_grid(u, U, [(U * (rS + d0) / rS, steps[0], on[0]),
                                           (U * rR / (rR + d0), steps[1], on[1])], K, dz)
        w = w * _taper(V, span) * (dz * first_tap)[:, :, None]
    a = (zr - zs) * rS / H + U                                              # z1 - zs
    b = (zr - zs) * d0 / H + V - U                                          # z2 - z1
    c = (zr - zs) * rR / H - V                                              # zr - z2
    m = torch.sqrt(rS ** 2 + a ** 2)
    d = torch.sqrt(d0 ** 2 + b ** 2)
    l = torch.sqrt(rR ** 2 + c ** 2)
    L = m + d + l
    keep = (w != 0) if cut_widths is not None else (L <= lcut) & (w != 0)
    if not keep.any():
        return None
    # Rationalize x - 1 to retain small offsets from a shadow boundary.
    eA = (rS * DA) ** 2 / ((m * d + a * b + rS * d0) * rS * d0)
    eB = ((rR + d0) * DB) ** 2 / ((d * l + b * c + d0 * rR) * d0 * rR)
    gain = NU_W ** 2 / (16 * math.pi ** 2) * itt[:, 9, None, None]
    nA, cA, nB, cB = (x[:, None, None, :] for x in (nA, cA, nB, cB))
    if excluded is not None:
        reflected = torch.as_tensor(excluded, dtype=dt, device=device)[:, None, None, :]
        va, ra = _beta(nA, cA, eA, reflected[..., :2])
        vb, rb = _beta(nB, cB, eB, reflected[..., 2:])
        product = gain * (va * vb - ra * rb)
    else:
        product = gain * _beta(nA, cA, eA) * _beta(nB, cB, eB)
    amp = (product / (m * d * l) * w).masked_fill_(~keep, 0.)
    pos = ((L / sound_speed - t0[:, None, None]) / dtb).clamp_min_(0)
    pos.masked_fill_(~keep, 0.)
    i0 = torch.floor(pos)
    fr = pos - i0
    index = i0.long().clamp_(0, nloc - 2).reshape(n, -1)
    ir = torch.zeros((n, nloc), dtype=dt, device=device)
    ir.scatter_add_(1, index, (amp * (1 - fr)).reshape(n, -1))
    ir.scatter_add_(1, index + 1, (amp * fr).reshape(n, -1))
    return ir


def btm3_weighted(items, f, span, device, factor=None, dtype=None, lcut=None, ppw=8.5, record=None, cache=None,
                  channel_ends=None, *, sound_speed=C_SOUND, kernel=None, grid_hz=None):
    """Sum third-order BTM transfer functions with optional frequency weights [n, F] into a complex tensor [F].

    Each item starts with (rS, d0, d1, rR, zs, zr, thS, thA, thB0, thB1, thC, thR, weight).
    Each edge has either two face factors (0, n) or four angular factors in sign order (++,+-,-+,--).
    Distances and heights are in metres, wedge angles in radians. lcut limits the integration path length (m).
    factor(slice) supplies the weights. record(slice, values) receives each weighted block before summation.
    channel_ends gives cumulative row counts for separate sums.
    """
    torch = require_torch()
    dt = dtype or torch.float64
    ct = torch.complex128 if dt == torch.float64 else torch.complex64
    shape = len(f) if channel_ends is None else (len(channel_ends), len(f))
    total = torch.zeros(shape, dtype=ct, device=device)
    for sl, G in _btm3_items(items, f, span, device, dt, lcut, ppw, cache=cache, sound_speed=sound_speed,
                             kernel=kernel, grid_hz=grid_hz):
        values = G if factor is None else factor(sl) * G
        if record is not None:
            record(sl, values)
        _sum_rows(total, sl, values, channel_ends)
        del values
    return total


def _btm3_items(items, f, span, device, dt, lcut, ppw, group=64, cache=None, sound_speed=C_SOUND, kernel=None, grid_hz=None):
    """(slice, G [n, F]) per group of items: their third-order BTM transfer functions (see btm3_weighted)."""
    torch = require_torch()
    if not len(items):
        return
    it = np.asarray(items, float)
    stats = _integration_stats.get()
    peak = max(float(np.max(f)), grid_hz or 0.)
    if stats is not None and stats.preview:
        dz, dtb, u0, end = _edge_spacing(peak, span, ppw, sound_speed)
        _bin_layout(it, 3, span, dtb, lcut, sound_speed, dt)
        if stats.bins_only:
            return
        for start in range(0, len(it), group):
            _triple_grids(it[start:start + group], math.ceil((end - u0) / dz), dz)
        return
    dz, dtb, u, tap = _edge_grid(peak, span, ppw, dt, device, sound_speed)
    t0, nloc = _bin_layout(it, 3, span, dtb, lcut, sound_speed, dt)
    ft, exponent = _edge_frequencies(f, dt, device)
    tl = dtb * torch.arange(nloc, dtype=dt, device=device)
    if dt != (torch.float32 if u.is_cuda else torch.float64):
        kernel = None
    E = _phases(ft, tl, f, dtb, real_trig=kernel is not None and not u.is_cuda)
    sinc2 = torch.tensor(np.sinc(np.asarray(f, float) * dtb) ** 2, dtype=dt, device=device)
    cut = math.inf if lcut is None else float(lcut)
    t0t = torch.tensor(t0, dtype=dt, device=device)
    for start in range(0, len(it), group):
        sl = slice(start, min(start + group, len(it)))
        ir = None
        if cache is not None:
            key = (it[sl].tobytes(), 3, dz, dtb, span, cut, nloc, dt, device, sound_speed, kernel)
            ir = cache.get(key)
        if ir is None:
            ir = _btm3_block(it[sl], u, tap, dz, dtb, span, cut, nloc, t0[sl], sound_speed, kernel)
            if cache is not None:
                cache.put(key, ir)
        G = _transform(ir, ft, tl, E)
        _shift_bins(G, exponent, t0t[sl], sinc2)
        yield sl, G


def _triple_grids(it, N, dz):
    rS, d0, d1, rR = it[:, :4].T

    def terms(j, p, q):
        a = 6 + 2 * j
        if it.shape[1] == 19:
            b = 13 + 2 * j
            return _beta_terms(it[:, a], it[:, a + 1], p, q, it[:, b], it[:, b + 1])
        b = 13 + 4 * j
        num, den, width = _beta_terms(it[:, a], it[:, a + 1], p, q, 1., 1.)
        return num * it[:, b:b + 4], den, width

    nA, cA, wA = terms(0, rS, d0)
    nB, cB, _ = terms(1, d0, d1)
    nC, cC, wC = terms(2, d1, rR)

    grids = []
    stats = _integration_stats.get()
    for i in range(len(it)):
        (a1,), (on1,), K1 = _refinement([wA[i:i + 1]], dz)
        (a3,), (on3,), K3 = _refinement([wC[i:i + 1]], dz)
        slab = max(1, int(2e6 // ((N + 2 * K1) * (N + 2 * K3))))
        if stats is not None:
            plane = (N + 2 * K1) * (N + 2 * K3)
            stats.add("btm3", 1, N * plane, min(slab, N) * plane)
        grids.append((a1, on1, K1, a3, on3, K3, slab))

    return (nA, cA, nB, cB, nC, cC), grids


def _btm3_block(it, u, tap, dz, dtb, span, cut, nloc, t0, sound_speed, kernel=None):
    torch = require_torch()
    dt, device = u.dtype, u.device
    N = len(u)
    C3 = -(NU_W ** 3 / (64 * math.pi ** 3)) * dz
    stats = _integration_stats.get()
    terms, grids = _triple_grids(it, N, dz)
    beta = [torch.tensor(x, dtype=dt, device=device) for x in terms]
    IR = torch.zeros((len(it), nloc), dtype=dt, device=device)
    for i, (a1, on1, K1, a3, on3, K3, slab) in enumerate(grids):
        rS, d0, d1, rR, zs, zr = (float(v) for v in it[i, :6])
        nA, cA, nB, cB, nC, cC = (x[i] for x in beta)
        slope = (zr - zs) / (rS + d0 + d1 + rR)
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
            gA = (_beta(nA, cA, ((rS + d0) * D1) ** 2 / ((m * d + a * b + rS * d0) * rS * d0)) / (m * d)
                  * w1 * _taper(V1, span) * tap[s:s + slab, None])
            gC = (_beta(nC, cC, ((rR + d1) * D3) ** 2 / ((e * l + g * c + d1 * rR) * d1 * rR)) / (e * l)
                  * w3 * _taper(V3, span))
            if kernel is not None and (not u.is_cuda or max(m.numel() * e.shape[1], nloc) < 2 ** 31):
                if stats is not None:
                    stats.triple_blocks["triton" if u.is_cuda else "numba"] += 1
                kernel(m, d, b, gA, e, g, l, gC, nB, cB, d0, d1, float(C3 * it[i, 12]), sound_speed,
                       dtb, cut, float(t0[i]), IR[i])
                continue
            if stats is not None:
                stats.triple_blocks["torch"] += 1
            d, b, e, g = d[:, :, None], b[:, :, None], e[:, None, :], g[:, None, :]
            eB = (d0 * g - d1 * b) ** 2 / ((d * e + b * g + d0 * d1) * d0 * d1)          # [R, M1, M3]
            amp = (C3 * it[i, 12]) * gA[:, :, None] * _beta(nB, cB, eB) * gC[:, None, :]
            L = m[:, :, None] + d + e + l[:, None, :]
            if cut < math.inf:
                amp = torch.where(L <= cut, amp, torch.zeros_like(amp))
            pos = ((L / sound_speed - t0[i]) / dtb).clamp_min_(0)
            i0 = torch.floor(pos)
            fr = (pos - i0).flatten()
            idx = i * nloc + i0.long().clamp(0, nloc - 2).flatten()
            amp = amp.flatten()
            IR.view(-1).index_add_(0, idx, amp * (1 - fr))
            IR.view(-1).index_add_(0, idx + 1, amp * fr)
    return IR
