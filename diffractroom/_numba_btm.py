"""Second-order edge integration on the CPU, with one output row per path."""
import math

import numba as nb
import numpy as np


@nb.njit(inline="always")
def _cbrt_positive(x):
    # For x >= 1, divide the binary exponent and fraction by three for the
    # initial estimate. Two Halley steps and one Newton step refine each lane.
    one = 1023 << 52
    bits = np.float64(x).view(np.int64)
    t = np.int64(one + (bits - one) // 3).view(np.float64)
    cube = t * t * t
    t = t * (cube + 2 * x) / (2 * cube + x)
    cube = t * t * t
    t = t * (cube + 2 * x) / (2 * cube + x)
    return t + (x - t * t * t) / (3 * t * t)


@nb.njit(inline="always")
def _beta_offset(e):
    # sinh(3a) = sinh(a) (exp(2a) + 1 + exp(-2a)), with cosh(3a) = 1 + e.
    s = math.sqrt(e * (e + 2.0))
    t = _cbrt_positive(1.0 + e + s)
    t2 = t * t
    return 2 * (s * t2 / (t2 * (1.0 + t2) + 1.0)) ** 2


@nb.njit(inline="always")
def _beta(p, i, j, e):
    sh = _beta_offset(e)
    a = p[i, j + 4] + sh
    b = p[i, j + 5] + sh
    c = p[i, j + 6] + sh
    d = p[i, j + 7] + sh
    ab = p[i, j] * b + p[i, j + 1] * a
    cd = p[i, j + 2] * d + p[i, j + 3] * c
    return ab / (a * b) + cd / (c * d)


@nb.njit(inline="always")
def _beta_parts(p, i, j, e):
    sh = _beta_offset(e)
    a = p[i, j + 4] + sh
    b = p[i, j + 5] + sh
    c = p[i, j + 6] + sh
    d = p[i, j + 7] + sh
    direct = (p[i, j + 1] * c + p[i, j + 2] * b) / (b * c)
    reflected = (p[i, j] * d + p[i, j + 3] * a) / (a * d)
    return direct, reflected


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _accumulate(p, u, tap, dz, dtb, cut, ir, t0, grid, speed, parts, both):
    for task in nb.prange(len(p) * parts):
        i, part = divmod(np.int64(task), parts)
        rs, mid, rr, zs, zr, gain = p[i, :6]
        h = rs + mid + rr
        z = zr - zs
        if grid is None:
            count = len(u)
        else:
            v, da, db, w, index = grid
            row = index[i]
            count = v.shape[2]
        lengths = np.empty(count, np.float64)
        amplitudes = np.empty(count, np.float64)
        for j in range(part * len(u) // parts, (part + 1) * len(u) // parts):
            a = z * rs / h + u[j]
            m = math.sqrt(rs * rs + a * a)
            if tap[j] == 0.0 or m + mid + rr > cut:
                continue
            if grid is None:
                centre_a = u[j] * (rs + mid) / rs
                centre_b = u[j] * rr / (rr + mid)
            for k in range(count):
                if grid is None:
                    z2 = u[k]
                    diff_a = z2 - centre_a
                    diff_b = z2 - centre_b
                    weight = dz * tap[k]
                else:
                    z2 = v[row, j, k]
                    diff_a = da[row, j, k]
                    diff_b = db[row, j, k]
                    weight = w[row, j, k]
                weight *= dz * tap[j]
                b = z * mid / h + z2 - u[j]
                c = z * rr / h - z2
                leg = math.sqrt(mid * mid + b * b)
                r = math.sqrt(rr * rr + c * c)
                length = m + leg + r
                ea = (rs * diff_a) ** 2 / ((m * leg + a * b + rs * mid) * rs * mid)
                eb = ((rr + mid) * diff_b) ** 2 / ((leg * r + b * c + mid * rr) * mid * rr)
                if both is None:
                    amp = gain * _beta(p, i, 6, ea) * _beta(p, i, 14, eb) / (m * leg * r) * weight
                else:
                    va, ra = _beta_parts(p, i, 6, ea)
                    vb, rb = _beta_parts(p, i, 14, eb)
                    amp = gain * (va * (vb + rb) + ra * (vb + both[i] * rb)) / (m * leg * r) * weight
                lengths[k] = length
                amplitudes[k] = amp if (length <= cut) & (weight != 0.0) else 0.0
            # Bin updates can overlap. Keep them outside the vector loop.
            for k in range(count):
                amp = amplitudes[k]
                if amp == 0.0:
                    continue
                pos = (lengths[k] / speed - t0[i]) / dtb
                lo = math.floor(pos)
                frac = pos - lo
                ix = min(max(lo, 0), ir.shape[1] - 2)
                ir[task, ix] += amp * (1 - frac)
                ir[task, ix + 1] += amp * frac


def accumulate(p, u, tap, dz, dtb, cut, ir, t0, grid, speed):
    buffers = None if grid is None else tuple(x.numpy() for x in grid)
    out = ir.numpy()
    # Split short path batches along the first edge. Each task owns its time bins.
    workers = nb.get_num_threads()
    parts = 1
    if 0 < len(p) < 2 * workers:
        parts = max(1, min(workers // math.gcd(workers, len(p)), len(u) // 16, (8 << 20) // out.nbytes))
    bins = out if parts == 1 else np.zeros((len(p) * parts, out.shape[1]), dtype=out.dtype)
    _accumulate(p.numpy(), u.numpy(), tap.numpy(), dz, dtb, cut, bins, t0.numpy(), buffers, speed, parts,
                p[:, 22].numpy() if p.shape[1] == 23 else None)
    if parts > 1:
        bins.reshape(len(p), parts, -1).sum(axis=1, out=out)
