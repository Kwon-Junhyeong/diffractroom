"""Sample precomputed impulse responses without copying the neighbouring responses."""
import math

import numba as nb
import numpy as np


@nb.njit(cache=True)
def interpolate(h, i, j, k, u, v, w, out):
    for m in range(len(out)):
        out[m, :] = 0.
        for a in range(k.shape[1]):
            for b in range(j.shape[1]):
                for c in range(i.shape[1]):
                    weight = w[m, a] * v[m, b] * u[m, c]
                    if weight == 0.:
                        continue
                    row = h[k[m, a], j[m, b], i[m, c]]
                    for t in range(len(row)):
                        out[m, t] += weight * row[t]


@nb.njit(cache=True, nogil=True)
def mix_rows(h, rows, weights, out):
    for m in range(len(out)):
        out[m, :] = 0.
        for j in range(rows.shape[1]):
            weight = weights[m, j]
            if weight != 0.:
                row = h[rows[m, j]]
                for t in range(len(row)):
                    out[m, t] += weight * row[t]


@nb.njit(cache=True)
def _window(t, radius):
    phase = 2. * abs(t) / radius - 1.
    return 1. if phase <= 0. else .5 + .5 * math.cos(math.pi * min(1., phase))


# I0(8.6 sqrt(x)) on [0, 1]. The remaining terms sum to less than 1e-16.
_KAISER = np.array([(4.3 ** k / math.factorial(k)) ** 2 for k in range(25)])


@nb.njit(cache=True, nogil=True)
def delay_kernel(weights, shifts, half):
    whole = np.rint(shifts).astype(np.intp)
    kernel = np.empty((len(shifts), 2 * half + 1))
    for i in range(len(shifts)):
        fraction = shifts[i] - whole[i]
        sine = math.sin(math.pi * fraction) / math.pi
        total = 0.
        for j in range(-half, half + 1):
            t = fraction - j
            x = 1. - (t / half) ** 2
            value = 0.
            if x > 0.:
                window = _KAISER[-1]
                for k in range(len(_KAISER) - 2, -1, -1):
                    window = window * x + _KAISER[k]
                sinc = 1. if t == 0. else (-sine if j % 2 else sine) / t
                value = sinc * window
            kernel[i, j + half] = value
            total += value
        scale = weights[i] / total
        for j in range(kernel.shape[1]):
            kernel[i, j] *= scale
    return whole, kernel


@nb.njit(cache=True, nogil=True)
def align_rows(out, h, query, ids, weights, shifts, centres, radius, whole, kernel):
    n = h.shape[1]
    for i in range(len(query)):
        m = query[i]
        time = centres[m] + shifts[i]
        first = math.ceil(max(0., min(n, time - radius)))
        stop = math.floor(max(-1., min(n - 1, time + radius))) + 1
        for t in range(first, stop):
            out[m, t] -= weights[i] * _window(t - time, radius) * h[ids[i], t]

    size = min(n, math.ceil(min(n, 2 * radius)) + 2)
    moved = np.empty(size, np.float64)
    mixed = np.empty(size, np.float64)
    i = 0
    while i < len(query):
        m = query[i]
        time = centres[m]
        first = math.ceil(max(0., min(n, time - radius)))
        stop = math.floor(max(-1., min(n - 1, time + radius))) + 1
        width = stop - first
        mixed[:width] = 0.
        while i < len(query) and query[i] == m:
            moved[:width] = 0.
            row = h[ids[i]]
            base = first + whole[i] - kernel.shape[1] // 2
            if base >= 0 and base + width + kernel.shape[1] - 1 <= n:
                for j in range(kernel.shape[1]):
                    part = row[base + j:base + j + width]
                    gain = kernel[i, j]
                    for k in range(width):
                        moved[k] += gain * part[k]
            else:
                for j in range(kernel.shape[1]):
                    start = base + j
                    gain = kernel[i, j]
                    for k in range(max(0, -start), min(width, n - start)):
                        moved[k] += gain * row[start + k]
            for k in range(width):
                mixed[k] += moved[k]
            i += 1
        for k in range(width):
            out[m, first + k] += _window(first + k - time, radius) * mixed[k]
