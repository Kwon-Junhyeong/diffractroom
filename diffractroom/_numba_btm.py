"""Second- and third-order edge integration on the CPU, with one output row per path."""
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
def _pair_offset(num, den, x, y, same_sign):
    # For slopes sinh(A), sinh(B), num/den = cosh(A-B) - 1. With x = exp(A/3)
    # and y = exp(B/3), the ratio of cosh(2(A-B)/3) - 1 to this is
    # xy(x+y)^2 / (x^2+xy+y^2)^2. Use absolute slopes and handle opposite signs here.
    xy = x * y
    s = x + y if same_sign else 1. + xy
    ss = s * s
    return num * (xy * ss) / (den * (ss - xy) ** 2)


@nb.njit(inline="always")
def _beta(p, sh):
    a = p[4] + sh
    b = p[5] + sh
    c = p[6] + sh
    d = p[7] + sh
    ab = p[0] * b + p[1] * a
    cd = p[2] * d + p[3] * c
    return ab / (a * b) + cd / (c * d)


@nb.njit(inline="always")
def _beta_parts(p, sh, r0, r3):
    a = p[4] + sh
    b = p[5] + sh
    c = p[6] + sh
    d = p[7] + sh
    total = (p[0] * b + p[1] * a) / (a * b) + (p[2] * d + p[3] * c) / (c * d)
    return total, (r0 * d + r3 * a) / (a * d)


@nb.njit(cache=True, error_model="numpy")
def _merge_line(u, base, a, b, off_a, off_b, on_a, on_b, dz, span, v, da, db, w):
    """Merge two refinements into one row of quadrature points."""
    width = len(off_a)
    # Repeated points on an inactive line have zero weight except at the two ends.
    count_a = width if on_a else min(2, width)
    count_b = width if on_b else min(2, width)
    ia = ib = iu = size = 0
    last = -1
    prev = prev_a = prev_b = left = 0.
    # The final step closes the weight of the last point.
    for k in range(len(u) + count_a + count_b + 1):
        x = u[iu] if iu < len(u) else math.inf
        xa = xb = math.inf
        if ia < count_a:
            xa = a + off_a[ia] if on_a else base
        if ib < count_b:
            xb = b + off_b[ib] if on_b else base
        if x <= xa and x <= xb:
            line, dx, dy = 0, x - a, x - b
            iu += 1
        elif xa <= xb:
            line, x = 1, xa
            dx = off_a[ia] if on_a else x - a
            dy = x - b
            ia += 1
        else:
            line, x = 2, xb
            dx = x - a
            dy = off_b[ib] if on_b else x - b
            ib += 1
        # Use local offsets when subtracting two close points on one line.
        gap = x - prev
        if last == line == 1:
            gap = dx - prev_a
        elif last == line == 2:
            gap = dy - prev_b
        if k and abs(prev) < span:
            weight = .5 * (left + gap)
            if not width:
                weight = dz
            elif k == 1:
                weight = gap
            elif x == math.inf:
                weight = left
            if abs(prev) > .8 * span:
                weight *= .5 + .5 * math.cos(math.pi * ((abs(prev) / span - .8) / .2))
            if weight:
                v[size] = prev
                da[size] = prev_a
                db[size] = prev_b
                w[size] = weight
                size += 1
        prev, prev_a, prev_b, left, last = x, dx, dy, gap, line
    return size


@nb.njit(inline="always")
def _pair_interval(nodes, count, mid, rr, rise, shift, m, cut):
    """Find the rows on the second edge inside the path length limit."""
    if count == 0 or not math.isfinite(cut):
        return 0, count
    # The last two legs join (0, shift) to (mid + rr, rise) through (mid, v).
    # Widen the ellipse for rounding. The integrand still tests the exact length.
    pad = 64. * np.finfo(np.float64).eps * (cut + abs(shift) + abs(rise))
    limit = cut - m + pad
    h = mid + rr
    z = rise - shift
    excess = (limit - h) * (limit + h) - z * z
    if excess < 0.:
        return 0, 0
    scale = .5 / (h * h + excess)
    centre = shift + z * (2. * mid * h + excess) * scale
    half = limit * math.sqrt(excess * (4. * mid * rr + excess)) * scale + pad
    left, right = 0, count
    if nodes[0] < centre - half:
        left = np.searchsorted(nodes[:count], centre - half)
    if nodes[count - 1] > centre + half:
        right = np.searchsorted(nodes[:count], centre + half, side="right")
    return left, right


@nb.njit(cache=True, error_model="numpy")
def _pair_row(p, u, tap, dz, j, m, a, lo, hi, v, w, cut, lengths, amplitudes, excluded, grid, factors):
    rs, mid, rr, zs, zr, gain = p[:6]
    pa, pb = p[6:14], p[14:22]
    h = rs + mid + rr
    z = zr - zs
    if grid is None:
        centre_a = u[j] * (rs + mid) / rs
        centre_b = u[j] * rr / (rr + mid)
    else:
        da, db = grid
    if factors is not None:
        x = _cbrt_positive((m + abs(a)) / rs)
        inv_mid, inv_rr = factors
    for n in range(hi - lo):
        k = np.uint64(lo + n)
        if grid is None:
            z2 = u[k]
            diff_a = z2 - centre_a
            diff_b = z2 - centre_b
            weight = dz * tap[k]
        else:
            z2 = v[k]
            diff_a = da[k]
            diff_b = db[k]
            weight = w[k]
        weight *= dz * tap[j]
        b = z * mid / h + z2 - u[j]
        c = z * rr / h - z2
        leg = math.sqrt(mid * mid + b * b)
        r = v[k] if grid is None else math.sqrt(rr * rr + c * c)
        length = m + leg + r
        num_a = (rs * diff_a) ** 2
        num_b = ((rr + mid) * diff_b) ** 2
        den_a = (m * leg + a * b + rs * mid) * rs * mid
        den_b = (leg * r + b * c + mid * rr) * mid * rr
        if factors is None:
            sa, sb = _beta_offset(num_a / den_a), _beta_offset(num_b / den_b)
        else:
            y = _cbrt_positive((leg + abs(b)) * inv_mid)
            t = w[k] if grid is None else _cbrt_positive((r + abs(c)) * inv_rr)
            sa = _pair_offset(num_a, den_a, x, y, (a < 0.) == (b < 0.))
            sb = _pair_offset(num_b, den_b, y, t, (b < 0.) == (c < 0.))
        if excluded is None:
            amp = gain * _beta(pa, sa) * _beta(pb, sb) / (m * leg * r) * weight
        else:
            va, ra = _beta_parts(pa, sa, p[excluded], p[excluded + 1])
            vb, rb = _beta_parts(pb, sb, p[excluded + 2], p[excluded + 3])
            amp = gain * (va * vb - ra * rb) / (m * leg * r) * weight
        lengths[n] = length
        amplitudes[n] = amp if (length <= cut) & (weight != 0.0) else 0.0


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _accumulate(p, offsets, weights, dz, dtb, cut, ir, t0, grid, speed, parts, excluded):
    nodes, first, rows, ca, cb, off_a, off_b, on_a, on_b, span = grid
    uniform = len(first) == 0
    groups = len(p) if uniform else len(first) - 1
    for task in nb.prange(groups * parts):
        row, part = divmod(np.int64(task), parts)
        start = row if uniform else first[row]
        stop = row + 1 if uniform else first[row + 1]
        nr = offsets.shape[1]
        width = nr if uniform else len(nodes) + 2 * off_a.shape[1]
        lengths = np.empty(width, np.float64)
        amplitudes = np.empty(width, np.float64)
        size = 0 if uniform else width
        v, da, db, w = np.empty(width), np.empty(size), np.empty(size), np.empty(width)
        if uniform:
            # The last leg depends only on the second offset. Use the two
            # unused grid buffers for its range and cube root.
            rs, mid, rr, zs, zr = p[start, :5]
            u = offsets[0 if len(offsets) == 1 else start]
            rise = (zr - zs) * rr / (rs + mid + rr)
            inv_rr = 1. / rr
            for k in range(nr):
                c = rise - u[k]
                r = math.sqrt(rr * rr + c * c)
                v[k] = r
                w[k] = _cbrt_positive((r + abs(c)) * inv_rr)
        for j in range(part * nr // parts, (part + 1) * nr // parts):
            # All height images of a path use the same row on the second edge.
            count = nr if uniform else _merge_line(nodes, rows[row, j], ca[row, j], cb[row, j],
                                                   off_a[row], off_b[row], on_a[row], on_b[row],
                                                   dz, span, v, da, db, w)
            for i in range(start, stop):
                u = offsets[0 if len(offsets) == 1 else i]
                tap = weights[0 if len(weights) == 1 else i]
                rs, mid, rr, zs, zr = p[i, :5]
                h = rs + mid + rr
                z = zr - zs
                a = z * rs / h + u[j]
                m = math.sqrt(rs * rs + a * a)
                if tap[j] == 0.0 or m + mid + rr > cut:
                    continue
                lo, hi = _pair_interval(u if uniform else v, count, mid, rr, z * rr / h, u[j] - z * mid / h, m, cut)
                if hi <= lo:
                    continue
                # Opposite steep slopes amplify rounding in the rationalized
                # denominators. Use the original offset when both legs can be steep.
                extent = max(abs(u[0]), abs(u[-1])) if uniform else span
                rise = abs(z) / h
                steep = ((extent + abs(u[j])) > (16 - rise) * mid and
                         (abs(a) > 16 * rs or extent > (16 - rise) * rr))
                # Specialize the inner loop for each grid and offset formula.
                args = p[i], u, tap, dz, j, m, a, lo, hi, v, w, cut, lengths, amplitudes, excluded
                if steep:
                    if uniform:
                        _pair_row(*args, None, None)
                    else:
                        _pair_row(*args, (da, db), None)
                else:
                    factors = 1. / mid, 1. / rr
                    if uniform:
                        _pair_row(*args, None, factors)
                    else:
                        _pair_row(*args, (da, db), factors)
                # Bin updates can overlap. Keep them outside the vector loop.
                for k in range(hi - lo):
                    amp = amplitudes[k]
                    if amp == 0.0:
                        continue
                    pos = max(0., (lengths[k] / speed - t0[i]) / dtb)
                    index = math.floor(pos)
                    frac = pos - index
                    ix = min(max(index, 0), ir.shape[1] - 2)
                    ir[i * parts + part, ix] += amp * (1 - frac)
                    ir[i * parts + part, ix + 1] += amp * frac


# A single array signature keeps uniform and refined grids in one compiled kernel.
_UNIFORM_GRID = ((np.empty(0), np.empty(0, np.int64)) + (np.empty((0, 0)),) * 5
                 + (np.empty(0, np.bool_),) * 2 + (0.,))


def accumulate(p, u, tap, dz, dtb, cut, ir, t0, grid, speed):
    if grid is None:
        grid = _UNIFORM_GRID
    out = ir.numpy()
    # Split short path batches along the first edge. Each task owns its time bins.
    workers = nb.get_num_threads()
    parts = 1
    groups = len(grid[1]) - 1 if len(grid[1]) else len(p)
    if 0 < groups < 2 * workers:
        parts = max(1, min(workers // math.gcd(workers, groups), u.shape[1] // 16, (8 << 20) // out.nbytes))
    bins = out if parts == 1 else np.zeros((len(p) * parts, out.shape[1]), dtype=out.dtype)
    # Pass the first reflected column. A slice has a different stride signature for a single path.
    excluded = 22 if p.shape[1] == 26 else None
    _accumulate(p.numpy(), u.numpy(), tap.numpy(), dz, dtb, cut, bins, t0.numpy(), grid, speed, parts, excluded)
    if parts > 1:
        bins.reshape(len(p), parts, -1).sum(axis=1, out=out)


@nb.njit(cache=True, error_model="numpy")
def _tight_cut(first, third, d1, gain, cut, start, stop):
    """Sample the work saved by trimming rows before evaluating beta."""
    m, d, _, gA = first
    e, _, l, _ = third
    count = e.shape[1]
    skipped = total = 0
    # Inspect at most 31 rows spread across the task, excluding those already
    # rejected by the ordinary first-edge test.
    step = (stop - start + 30) // 31
    for row in range(start + step // 2, stop, step):
        i, j = divmod(row, m.shape[1])
        md = m[i, j] + d[i, j]
        if gain * gA[i, j] == 0.0 or md + d1 > cut:
            continue
        total += count
        left, right = _triple_interval(e, l, i, md, cut, count)
        skipped += count - (right - left)
    return 3 * skipped > total


@nb.njit(inline="always")
def _triple_interval(e, l, i, md, cut, count):
    left, right = 0, count
    while left < right and md + e[i, left] + l[i, left] > cut:
        left += 1
    while right > left and md + e[i, right - 1] + l[i, right - 1] > cut:
        right -= 1
    return left, right


@nb.njit(cache=True, error_model="numpy")
def _triple_part(first, third, p, d0, d1, gain, speed, dtb, cut, t0, start, stop, out):
    if stop <= start:
        return
    # Passing None keeps the full-width vector loop free of length searches.
    if cut < math.inf and _tight_cut(first, third, d1, gain, cut, start, stop):
        e, _, l, _ = third
        first_i = start // first[0].shape[1]
        size = (stop - 1) // first[0].shape[1] - first_i + 1
        lower = np.empty((size, 2))
        for i in range(size):
            lower[i, 0] = e[first_i + i].min()
            lower[i, 1] = l[first_i + i].min()
        _triple_rows(first, third, p, d0, d1, gain, speed, dtb, cut, t0, start, stop, out, lower)
    else:
        _triple_rows(first, third, p, d0, d1, gain, speed, dtb, cut, t0, start, stop, out, None)


@nb.njit(cache=True, error_model="numpy")
def _triple_rows(first, third, p, d0, d1, gain, speed, dtb, cut, t0, start, stop, out, lower):
    m, d, b, gA = first
    e, g, l, gC = third
    count = e.shape[1]
    positions = np.empty(count, np.float64)
    amplitudes = np.empty(count, np.float64)
    first_i = start // m.shape[1]
    for row in range(start, stop):
        i, j = divmod(row, m.shape[1])
        scale = gain * gA[i, j]
        leg, dz = d[i, j], b[i, j]
        md = m[i, j] + leg
        if scale == 0.0 or md + d1 > cut:
            continue
        left, right = 0, count
        if lower is not None:
            # Keep the original addition order, including at the length limit.
            if md + lower[i - first_i, 0] + lower[i - first_i, 1] > cut:
                continue
            left, right = _triple_interval(e, l, i, md, cut, count)
        # Still test interior samples. Refinement and rounding can leave gaps.
        for k in range(left, right):
            eb = (d0 * g[i, k] - d1 * dz) ** 2 / ((leg * e[i, k] + dz * g[i, k] + d0 * d1) * d0 * d1)
            amp = scale * _beta(p, _beta_offset(eb)) * gC[i, k]
            length = md + e[i, k] + l[i, k]
            positions[k] = (length / speed - t0) / dtb
            amplitudes[k] = amp if length <= cut else 0.0
        for k in range(left, right):
            amp = amplitudes[k]
            if amp == 0.0:
                continue
            pos = max(0., positions[k])
            lo = math.floor(pos)
            frac = pos - lo
            ix = min(max(lo, 0), len(out) - 2)
            out[ix] += amp * (1 - frac)
            out[ix + 1] += amp * frac


@nb.njit(parallel=True, cache=True, error_model="numpy")
def _triple_parallel(first, third, p, d0, d1, gain, speed, dtb, cut, t0, bins):
    rows, parts = first[0].size, len(bins)
    for task in nb.prange(parts):
        part = np.int64(task)
        _triple_part(first, third, p, d0, d1, gain, speed, dtb, cut, t0,
                     part * rows // parts, (part + 1) * rows // parts, bins[part])


def accumulate_triple(m, d, b, gA, e, g, l, gC, nB, cB, d0, d1, gain, speed, dtb, cut, t0, out):
    """Add a third-order slab with edge grids [R, M1] and [R, M3] to one response [nloc]."""
    if len(out) < 2:
        return
    first = tuple(x.numpy() for x in (m, d, b, gA))
    third = tuple(x.numpy() for x in (e, g, l, gC))
    # Scalar coefficients keep the inner loop vectorizable.
    p = (*nB.numpy(), *cB.numpy())
    ir = out.numpy()
    rows, count = first[0].size, third[0].shape[1]
    # Budget 8 MiB for private bins and two scratch rows per task.
    parts = min(nb.get_num_threads(), rows, rows * count // 8192, (8 << 20) // (ir.nbytes + 16 * count))
    if parts <= 1:
        _triple_part(first, third, p, d0, d1, gain, speed, dtb, cut, t0, 0, rows, ir)
    else:
        bins = np.zeros((parts, len(ir)), dtype=ir.dtype)
        bins[0] = ir
        _triple_parallel(first, third, p, d0, d1, gain, speed, dtb, cut, t0, bins)
        bins.sum(axis=0, out=ir)


@nb.njit(inline="always")
def _transition(x, pos, table, e):
    if x < 1e-8:
        return (math.sqrt(math.pi * x) - 2 * x * e) * e
    if x > 1e5:
        return 1 + 1j / (2 * x) - 3 / (4 * x ** 2)
    index = min(max(math.floor(pos), 0), len(table) - 2)
    frac = pos - index
    return table[index] * (1 - frac) + table[index + 1] * frac


@nb.njit(parallel=True, cache=True, error_model="numpy")
def cot_transition(k, length, arg, tangent, distance, sign, near, n, start, step, table, e):
    """Evaluate the cotangent product one path at a time on a logarithmic grid."""
    out = np.empty((len(length), len(k)), np.complex128)
    base = (np.log(k) - start) / step
    for i in nb.prange(len(length)):
        if near[i]:
            for j in range(len(k)):
                kl = k[j] * length[i]
                out[i, j] = n * (sign[i] * math.sqrt(2 * math.pi * kl) - 4 * kl * n * distance[i] * e) * e
        else:
            offset = (math.log(length[i]) + math.log(arg[i])) / step
            for j in range(len(k)):
                x = k[j] * length[i] * arg[i]
                out[i, j] = _transition(x, base[j] + offset, table, e) / tangent[i]
    return out
