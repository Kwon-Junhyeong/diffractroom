"""Second-order edge integration on the CPU, with one output row per path."""
import math

import numba as nb


@nb.njit(inline="always")
def _beta(p, i, j, e):
    eta = math.log1p(e + math.sqrt(e * (e + 2.0)))
    sh = 2 * math.sinh(eta / 3.0) ** 2
    total = 0.0
    for k in range(4):
        total += p[i, j + k] / (p[i, j + k + 4] + sh)
    return total


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _accumulate(p, u, tap, dz, dtb, cut, ir, t0, v, da, db, w, speed):
    for i in nb.prange(len(p)):
        rs, mid, rr, zs, zr, gain = p[i, :6]
        h = rs + mid + rr
        z = zr - zs
        for j in range(len(u)):
            a = z * rs / h + u[j]
            m = math.sqrt(rs * rs + a * a)
            for k in range(v.shape[2]):
                weight = w[i, j, k] * (dz * tap[j])
                if weight == 0.0:
                    continue
                b = z * mid / h + v[i, j, k] - u[j]
                c = z * rr / h - v[i, j, k]
                leg = math.sqrt(mid * mid + b * b)
                r = math.sqrt(rr * rr + c * c)
                length = m + leg + r
                if length > cut:
                    continue
                ea = (rs * da[i, j, k]) ** 2 / ((m * leg + a * b + rs * mid) * rs * mid)
                eb = ((rr + mid) * db[i, j, k]) ** 2 / ((leg * r + b * c + mid * rr) * mid * rr)
                amp = gain * _beta(p, i, 6, ea) * _beta(p, i, 14, eb) / (m * leg * r) * weight
                pos = (length / speed - t0[i]) / dtb
                lo = math.floor(pos)
                frac = pos - lo
                ix = min(max(lo, 0), ir.shape[1] - 2)
                ir[i, ix] += amp * (1 - frac)
                ir[i, ix + 1] += amp * frac


def accumulate(p, u, tap, dz, dtb, cut, ir, t0, grid, speed):
    v, da, db, w = grid
    _accumulate(p.numpy(), u.numpy(), tap.numpy(), dz, dtb, cut, ir.numpy(), t0.numpy(),
                v.numpy(), da.numpy(), db.numpy(), w.numpy(), speed)
