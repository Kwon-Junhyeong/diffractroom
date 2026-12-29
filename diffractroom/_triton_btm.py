"""Edge integration on CUDA, with one thread per quadrature point."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _beta(nums, dens, e, reflection, SPLIT: tl.constexpr):
    eta = libdevice.log1p(e + libdevice.sqrt_rn(e * (e + 2.0)))
    s = libdevice.sinh(eta * (1.0 / 3.0))
    sh = 2.0 * (s * s)
    total = tl.full(e.shape, 0., tl.float32)
    reflected = tl.full(e.shape, 0., tl.float32)
    for j in tl.static_range(4):
        num = tl.load(nums + j)
        den = tl.load(dens + j)
        total += libdevice.div_rn(num, sh + den)
        if SPLIT and (j == 0 or j == 3):
            reflected += libdevice.div_rn(tl.load(reflection + j // 3), sh + den)
    return total, reflected


@triton.jit
def _refined_point(v, order, offsets, active, centres, plane, i, j, mask, N, M, width, span):
    row = plane * N + i
    ix = row * M + j
    z = tl.load(v + ix, mask, 0.)
    base = M - 2 * width
    col = tl.load(order + ix, mask, 0) - base
    own_a = (col >= 0) & (col < width) & tl.load(active + 2 * plane)
    own_b = (col >= width) & tl.load(active + 2 * plane + 1)
    off = offsets + plane * 2 * width
    delta = tl.load(off + col, mask & (col >= 0), 0.)
    da = tl.where(own_a, delta, z - tl.load(centres + 2 * row, mask, 0.))
    db = tl.where(own_b, delta, z - tl.load(centres + 2 * row + 1, mask, 0.))

    # Points on one line can round to the same height. Use their original separation.
    weight = tl.full(z.shape, 0., tl.float32)
    for side in tl.static_range(-1, 2, 2):
        valid = mask & (j + side >= 0) & (j + side < M)
        other = tl.load(order + ix + side, valid, 0) - base
        same = (own_a & (other >= 0) & (other < width)) | (own_b & (other >= width))
        step = tl.load(v + ix + side, valid, 0.) - z
        fine = tl.load(off + other, valid & same, 0.) - delta
        weight += tl.where(valid, side * tl.where(same, fine, step), 0.)
    weight = tl.where((j == 0) | (j == M - 1), weight, .5 * weight)
    t = (libdevice.div_rn(tl.abs(z), span) - .8) * 5.
    taper = .5 + .5 * libdevice.cos(3.141592653589793 * tl.minimum(1., tl.maximum(0., t)))
    return z, da, db, tl.where(tl.abs(z) <= span, weight * taper, 0.)


@triton.jit
def _bin(coeffs, u, tap, vv, tap_v, order, offsets, active, centres, index, width, span, t0, ir, N, M,
         stride_u, stride_t, bins, dz, dtb, cut, REFINE: tl.constexpr, SPEED: tl.constexpr,
         SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    q = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = q < N * M
    i = q // M
    j = q % M
    ptr = coeffs + row * (26 if SPLIT else 22)
    rs = tl.load(ptr)
    mid = tl.load(ptr + 1)
    rr = tl.load(ptr + 2)
    zs = tl.load(ptr + 3)
    zr = tl.load(ptr + 4)
    gain = tl.load(ptr + 5)
    z1 = tl.load(u + row * stride_u + i, mask, 0.)
    if REFINE:
        plane = tl.load(index + row)
        z2, diff_a, diff_b, w = _refined_point(vv, order, offsets, active, centres, plane, i, j, mask,
                                              N, M, width, span)
    else:
        z2 = tl.load(vv + j, mask, 0.)
        diff_a = z2 - libdevice.div_rn(z1 * (rs + mid), rs)
        diff_b = z2 - libdevice.div_rn(z1 * rr, rr + mid)
        w = dz * tl.load(tap_v + j, mask, 0.)
    w = w * (dz * tl.load(tap + row * stride_t + i, mask, 0.))
    h = rs + mid + rr
    a = libdevice.div_rn((zr - zs) * rs, h) + z1
    b = libdevice.div_rn((zr - zs) * mid, h) + z2 - z1
    c = libdevice.div_rn((zr - zs) * rr, h) - z2
    m = libdevice.sqrt_rn(rs * rs + a * a)
    leg = libdevice.sqrt_rn(mid * mid + b * b)
    r = libdevice.sqrt_rn(rr * rr + c * c)
    length = m + leg + r
    keep = mask & (length <= cut) & (w != 0.)
    xa = rs * diff_a
    xb = (rr + mid) * diff_b
    ea = libdevice.div_rn(xa * xa, (m * leg + a * b + rs * mid) * rs * mid)
    eb = libdevice.div_rn(xb * xb, (leg * r + b * c + mid * rr) * mid * rr)
    ga, ra = _beta(ptr + 6, ptr + 10, ea, ptr + 22, SPLIT)
    gb, rb = _beta(ptr + 14, ptr + 18, eb, ptr + 24, SPLIT)
    if SPLIT:
        product = gain * (ga * gb - ra * rb)
    else:
        product = gain * ga * gb
    amp = libdevice.div_rn(product, m * leg * r) * w
    pos = tl.maximum(0., libdevice.div_rn(libdevice.div_rn(length, SPEED) - tl.load(t0 + row), dtb))
    lo = tl.floor(pos)
    frac = pos - lo
    idx = row * bins + tl.maximum(0, tl.minimum(lo.to(tl.int32), bins - 2))
    tl.atomic_add(ir + idx, amp * (1. - frac), mask=keep, sem="relaxed")
    tl.atomic_add(ir + idx + 1, amp * frac, mask=keep, sem="relaxed")


def accumulate(p, u, tap, dz, dtb, cut, ir, t0, grid, speed):
    n, bins = ir.shape
    refined = grid is not None and len(grid) > 2
    if refined:
        v, order, offsets, active, centres, index, span = grid
        tap_v = None
        width = offsets.size(-1)
    else:
        v, tap_v = (u, tap) if grid is None else grid
        order = offsets = active = centres = index = None
        width, span = 0, 0.
    m = v.size(-1)
    with torch.cuda.device(u.device):
        launch = (n, triton.cdiv(u.shape[1] * m, 256))
        stride_u = u.stride(0) if len(u) > 1 else 0
        stride_t = tap.stride(0) if len(tap) > 1 else 0
        _bin[launch](p, u, tap, v, tap_v, order, offsets, active, centres, index, width, float(span), t0, ir,
                     u.shape[1], m, stride_u, stride_t, bins, dz, dtb, float(cut), refined, speed,
                     p.shape[1] == 26, 256, enable_fp_fusion=False)


@triton.jit
def _bin_triple(m, d, b, ga, e, g, l, gc, num, den, d0, d1, gain, speed, dtb, cut, t0, out,
                points, left, right, bins, BLOCK: tl.constexpr):
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = q < points
    i = q // right
    j = i // left * right + q % right
    first = tl.load(m + i, mask, 0.)
    second = tl.load(d + i, mask, 0.)
    third = tl.load(e + j, mask, 0.)
    last = tl.load(l + j, mask, 0.)
    u = tl.load(b + i, mask, 0.)
    v = tl.load(g + j, mask, 0.)
    a = tl.load(ga + i, mask, 0.)
    c = tl.load(gc + j, mask, 0.)
    length = first + second + third + last
    keep = mask & (length <= cut) & (a != 0.) & (c != 0.)
    x = d0 * v - d1 * u
    eb = libdevice.div_rn(x * x, (second * third + u * v + d0 * d1) * d0 * d1)
    gb, _ = _beta(num, den, eb, num, False)
    amp = gain * a * gb * c
    pos = tl.maximum(0., libdevice.div_rn(libdevice.div_rn(length, speed) - t0, dtb))
    lo = tl.floor(pos)
    frac = pos - lo
    idx = tl.maximum(0, tl.minimum(lo.to(tl.int32), bins - 2))
    tl.atomic_add(out + idx, amp * (1. - frac), mask=keep, sem="relaxed")
    tl.atomic_add(out + idx + 1, amp * frac, mask=keep, sem="relaxed")


def accumulate_triple(m, d, b, gA, e, g, l, gC, nB, cB, d0, d1, gain, speed, dtb, cut, t0, out):
    points = m.numel() * e.shape[1]
    with torch.cuda.device(out.device):
        _bin_triple[(triton.cdiv(points, 256),)](
            m, d, b, gA, e, g, l, gC, nB, cB, d0, d1, gain, speed, dtb, cut, t0, out,
            points, m.shape[1], e.shape[1], len(out), 256, enable_fp_fusion=False)


@triton.jit
def _cot_transition(k, factors, table, out, size, nf, n, start, step, real, imag, last, BLOCK: tl.constexpr):
    q = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = q < size
    data = factors + 6 * (q // nf)
    length = tl.load(data, mask, 1.)
    argument = tl.load(data + 1, mask, 1.)
    tangent = tl.load(data + 2, mask, 1.)
    delta = tl.load(data + 3, mask, 1.)
    sign = tl.load(data + 4, mask, 1.)
    near = tl.load(data + 5, mask, 1.) != 0.
    kl = tl.load(k + q % nf, mask, 1.) * length
    x = kl * argument
    p = libdevice.div_rn(libdevice.log(tl.minimum(1.e5, tl.maximum(1.e-8, x))) - start, step)
    j = tl.minimum(last, tl.maximum(0, tl.floor(p).to(tl.int32)))
    frac = p - j
    re = (1. - frac) * tl.load(table + 2 * j) + frac * tl.load(table + 2 * j + 2)
    im = (1. - frac) * tl.load(table + 2 * j + 1) + frac * tl.load(table + 2 * j + 3)
    # Continue the table with the small-argument and asymptotic expansions of F.
    small = libdevice.sqrt_rn(3.141592653589793 * x)
    re = tl.where(x < 1.e-8, (small - 2. * x * real) * real + 2. * x * imag * imag, re)
    im = tl.where(x < 1.e-8, (small - 2. * x * real) * imag - 2. * x * imag * real, im)
    re = tl.where(x > 1.e5, 1. - libdevice.div_rn(3., 4. * x * x), re)
    im = tl.where(x > 1.e5, libdevice.div_rn(1., 2. * x), im)
    a = n * (sign * libdevice.sqrt_rn(6.283185307179586 * kl) - 4. * kl * n * delta * real)
    b = n * (-4. * kl * n * delta * imag)
    re = tl.where(near, a * real - b * imag, libdevice.div_rn(re, tangent))
    im = tl.where(near, a * imag + b * real, libdevice.div_rn(im, tangent))
    tl.store(out + 2 * q, re, mask)
    tl.store(out + 2 * q + 1, im, mask)


def cot_transition(k, params, n, start, step, table, e):
    """Evaluate the cotangent product with one thread per path and frequency."""
    with torch.cuda.device(k.device):
        inputs = torch.as_tensor(params, device=k.device, dtype=k.dtype)
        out = k.new_empty((len(inputs), len(k), 2))
        count = len(k) * len(inputs)
        _cot_transition[(triton.cdiv(count, 256),)](
            k.contiguous(), inputs, torch.view_as_real(table), out, count, len(k),
            float(n), start, step, e.real, e.imag, len(table) - 2, 256, enable_fp_fusion=False)
        return torch.view_as_complex(out)
