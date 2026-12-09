"""Diffuse reverberation tail: a diffusion-equation energy envelope on the occupancy grid and multichannel noise with
the coherence of a diffuse field.

Envelope: the acoustic energy density w(x, y, t) on the free cells, extruded over the height H, obeys

    dw/dt = D lap(w) - (2 h / H) w,        D = lambda c / 3, lambda = 4 V / S (mean free path)

with the Jing-Xiang exchange coefficient h = c alpha / (2 (2 - alpha)) for the walls (flux -D dw/dn = h w through a
free/solid cell edge) and for the floor and ceiling (volume sink 2 h / H); alpha is the random-incidence absorption
of xi. Explicit finite volumes; the source is a unit energy pulse in its cell at t = 0. The energy density of the
impulse response is |h|^2 = 4 pi c w, with two corrections fitted to the FDTD of random floor plans
(docs/validation.md): level -2.3 dB and time axis stretched by 1.1.

Noise: K plane waves from directions uniform on the sphere, each an independent white noise; microphone m receives
sum_k n_k(t - u_k . r_m / c) / sqrt(K), so that the pair coherence is sinc(k d) as in a diffuse field. The noise is
scaled by the square root of the envelope and faded in over t_join .. t_join + fade.
"""
import math

import numpy as np

from .geometry import C_SOUND
from .impedance import random_incidence_absorption

LEVEL_DB = -2.3
STRETCH = 1.1


def _cell(xy, cell):
    """(row, column) of the cell holding the plan point xy (grid frame, m)."""
    return int(xy[1] / cell), int(xy[0] / cell)


def diffusion_energy(occ, cell, H, src_xy, rec_xy, alpha, t_end):
    """Energy density at the cells of rec_xy (grid frame, m) for a unit energy pulse at src_xy: (w [n, R], dt,
    info dict with V, S, lam, D, h); w[k] is the density at the time k dt, and the last row is at t_end or later."""
    free = np.asarray(occ) == 0
    area = free.sum() * cell ** 2
    edges = (np.sum(free[:, 1:] != free[:, :-1]) + np.sum(free[1:, :] != free[:-1, :])) * cell
    V, S = area * H, 2 * area + edges * H
    lam = 4 * V / S
    D = lam * C_SOUND / 3
    h = C_SOUND * alpha / (2 * (2 - alpha))
    fx = free[:, 1:] & free[:, :-1]                    # open edges between free cells
    fy = free[1:, :] & free[:-1, :]
    wall_x = free[:, 1:] != free[:, :-1]               # free/solid edges
    wall_y = free[1:, :] != free[:-1, :]
    nwall, nopen = np.zeros(free.shape), np.zeros(free.shape)
    for cnt, ex, ey in ((nwall, wall_x, wall_y), (nopen, fx, fy)):
        cnt[:, 1:] += ex
        cnt[:, :-1] += ex
        cnt[1:, :] += ey
        cnt[:-1, :] += ey
    nwall *= free
    sink = 2 * h / H
    # explicit scheme: stable below 0.25 cell^2 / D, and every cell must keep a share of its energy over a step
    # (with strong absorption, a low ceiling or large cells the losses alone would empty it)
    top = float(np.max(D * nopen / cell ** 2 + h * nwall / cell + sink, where=free, initial=0.0))   # largest loss rate
    dt = 0.2 * cell ** 2 / D if top == 0 else min(0.2 * cell ** 2 / D, 1.0 / top)
    n = int(math.ceil(t_end / dt)) + 1
    w = np.zeros(free.shape)
    w[_cell(src_xy, cell)] = 1.0 / (cell ** 2 * H)
    ri, rj = np.array([_cell(p, cell) for p in rec_xy], int).reshape(-1, 2).T
    out = np.zeros((n, len(ri)))
    for k in range(n):
        out[k] = w[ri, rj]
        flux = np.zeros(free.shape)
        gx = (w[:, 1:] - w[:, :-1]) * fx
        gy = (w[1:, :] - w[:-1, :]) * fy
        flux[:, :-1] += gx
        flux[:, 1:] -= gx
        flux[:-1, :] += gy
        flux[1:, :] -= gy
        w = w + dt * (D * flux / cell ** 2 - h * nwall * w / cell - sink * w)
        w *= free
        np.maximum(w, 0.0, out=w)                      # at the step limit a cell may empty: rounding below 0
    return out, dt, dict(V=V, S=S, lam=lam, D=D, h=h)


def envelope(occ, cell, H, src_xy, centres_xy, alpha, t_end):
    """|h|^2 energy density (per second) at each centre on the time grid of the diffusion model: (e [n, A], dt)."""
    w, dt, _ = diffusion_energy(occ, cell, H, src_xy, centres_xy, alpha, t_end / STRETCH)
    return 4 * math.pi * C_SOUND * w * 10 ** (LEVEL_DB / 10) / STRETCH, dt * STRETCH


def diffuse_noise(mics_xyz, fs, n, rng, K=256):
    """[M, n] noise with diffuse-field coherence between microphones (plane waves from K random directions)."""
    u = rng.normal(size=(K, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = np.fft.rfftfreq(n, 1 / fs)
    N = np.fft.rfft(rng.normal(size=(K, n)), axis=1)                          # [K, F]
    tau = (np.asarray(mics_xyz, float) @ u.T) / C_SOUND                       # [M, K]
    X = np.stack([np.sum(N * np.exp(-2j * np.pi * f[None, :] * t[:, None]), axis=0) for t in tau]) / math.sqrt(K)
    return np.fft.irfft(X, n, axis=1)


def tail_ir(occ, cell, H, src_xy, arrays_xyz, xi, fs, n, t_join, fade=0.01, seed=None, at_mics=False):
    """Late part of the impulse responses of every array: list of [M_a, n] arrays, referenced like the transfer
    functions (source pulse of unit energy at 1 m). arrays_xyz: list of [M_a, 3] microphone positions (grid frame);
    the envelope is taken at the plan centre of each array, or at each microphone with at_mics or when the centre
    falls in a solid cell. All arrays hear one diffuse field, so microphones at the same point get the same noise.
    The fade-in is a raised cosine over t_join .. t_join + fade (a step at t_join for fade 0).
    seed: anything numpy.random.default_rng takes."""
    if xi is None:
        raise ValueError("the diffuse tail needs absorbing surfaces (xi); rigid rooms do not decay")
    if not (math.isfinite(t_join) and math.isfinite(fade) and fade >= 0):
        raise ValueError("t_join must be a finite time and fade a finite length of at least 0, s")
    rng = np.random.default_rng(seed)
    alpha = random_incidence_absorption(xi)
    occ = np.asarray(occ)
    where = []                                         # per array: its centre [1, 2] or its microphones [M_a, 2]
    for m in arrays_xyz:
        xy = np.asarray(m, float)[:, :2]
        c = xy.mean(axis=0)
        i, j = _cell(c, cell)
        free = 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and occ[i, j] == 0
        where.append(xy if at_mics or not free else c[None, :])
    e, dt = envelope(occ, cell, H, src_xy, np.concatenate(where), alpha, n / fs)
    t = np.arange(n) / fs
    te = np.arange(e.shape[0]) * dt
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - t_join) / fade, 0, 1))
    else:
        ramp = (t >= t_join).astype(float)
    sizes = [len(m) for m in arrays_xyz]
    noise = np.split(diffuse_noise(np.concatenate([np.asarray(m, float) for m in arrays_xyz]), fs, n, rng),
                     np.cumsum(sizes)[:-1])
    out, col = [], 0
    for nz, w in zip(noise, where):
        env = np.stack([np.interp(t, te, e[:, col + k], right=0.0) for k in range(len(w))])  # |h|^2 per second
        col += len(w)
        out.append(nz * np.sqrt(env / fs) * ramp)                                 # unit-variance noise -> energy
    return out


def schroeder_t20(e, dt, t_from):
    """T20 (s) from the backward integral of the energy e(t) (samples dt), fitted on -5..-25 dB below the level at
    t_from; nan when the decay is too short."""
    i0 = int(t_from / dt)
    edc = np.cumsum(e[::-1])[::-1]
    edc = 10 * np.log10(edc / edc[i0] + 1e-30)
    t = np.arange(len(e)) * dt
    sel = (t >= t_from) & (edc <= -5) & (edc >= -25)
    if sel.sum() < 10:
        return float("nan")
    k = np.polyfit(t[sel], edc[sel], 1)[0]
    return -60.0 / k
