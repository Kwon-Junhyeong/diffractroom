"""Generate a diffuse reverberation tail from a grid diffusion model and spatially correlated noise.

The envelope uses the Jing and Xiang boundary condition. See docs/method.md, "Diffuse tail".
"""
import math
from decimal import Decimal, localcontext

import numpy as np
from scipy import ndimage

from .geometry import C_SOUND, ON_WALL, _sound_speed, _wall_distance
from .impedance import random_incidence_absorption
from .model import _measurement

# Envelope calibration from docs/method.md, "Diffuse tail".
LEVEL_DB = -2.3
STRETCH = 1.1


def _cell(xy, cell):
    """(row, column) of the cell holding the plan point xy (grid frame, m)."""
    return math.floor(xy[1] / cell), math.floor(xy[0] / cell)


def _source_region(occ, cell, src_xy):
    labels, _ = ndimage.label(np.asarray(occ) == 0)
    i, j = _cell(src_xy, cell)
    if not (0 <= i < labels.shape[0] and 0 <= j < labels.shape[1] and labels[i, j]):
        raise ValueError("the diffusion source must be in a free cell")
    return labels == labels[i, j]


def diffusion_energy(occ, cell, H, src_xy, rec_xy, alpha, t_end, *, sound_speed=C_SOUND):
    """Energy density at the cells of rec_xy (grid frame, m) for a unit energy pulse at src_xy: (w [n, R], dt,
    info dict with V, S, lam, D, h for the source region); w[k] is the density at k dt, up to at least t_end."""
    region = _source_region(occ, cell, src_xy)
    return _diffusion_energy(region, cell, H, src_xy, rec_xy, alpha, t_end, _sound_speed(sound_speed))


def _cell_weights(xy, cell, free, offset):
    """Bilinear weights on free neighbours reachable inside a two-by-two block."""
    row, col = _cell(xy, cell)
    i, j = (row, col) - offset
    if not (0 <= i < free.shape[0] and 0 <= j < free.shape[1] and free[i, j]):
        return np.zeros(4, int), np.zeros(4, int), np.zeros(4)
    y, x = xy[1] / cell - (row + .5), xy[0] / cell - (col + .5)
    a, b = i + (1 if y >= 0 else -1), j + (1 if x >= 0 else -1)
    ii, jj = np.array([i, a, i, a]), np.array([j, j, b, b])
    y, x = abs(y), abs(x)
    weights = np.array([(1 - y) * (1 - x), y * (1 - x), (1 - y) * x, y * x]) * free[ii, jj]
    if not (free[a, j] or free[i, b]):
        weights[3] = 0.
    return ii, jj, weights / weights.sum()


def _diffusion_energy(region, cell, H, src_xy, rec_xy, alpha, t_end, sound_speed,
                      planes=None, walls=None, bilinear=False):
    # Keep a solid rim for the wall flux, including at the edge of the input grid.
    rows, cols = ndimage.find_objects(region, max_label=1)[0]
    free = np.pad(region[rows, cols], 1)
    offset = np.array([rows.start, cols.start]) - 1
    area = free.sum() * cell ** 2
    edges = (np.sum(free[:, 1:] != free[:, :-1]) + np.sum(free[1:, :] != free[:-1, :])) * cell
    V, S = area * H, 2 * area + edges * H
    lam = 4 * V / S
    D = lam * sound_speed / 3
    h = sound_speed * alpha / (2 * (2 - alpha))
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
    loss = h * nwall
    if walls is not None:
        segments, values = walls
        rates = np.zeros(len(values))
        finite = np.isfinite(values)
        if finite.any():
            a = random_incidence_absorption(values[finite])
            rates[finite] = sound_speed * a / (2 * (2 - a))
        # Each face removes energy from the free cells on its inward side.
        boundary = np.zeros(region.shape)
        for wall, rate in zip(segments, rates, strict=True):
            start = np.rint(wall.p0 / cell).astype(int)
            stop = np.rint(wall.p1 / cell).astype(int)
            start[wall.n < 0] -= 1
            stop[wall.n > 0] += 1
            boundary[start[1]:stop[1], start[0]:stop[0]] += rate
        loss = np.pad(boundary[rows, cols], 1) * free
    sink = 2 * h / H
    if planes is not None:
        sink = sum(sound_speed * a / (2 * (2 - a)) for a in planes) / H
    if walls is not None and not sink and not loss.any():
        raise ValueError("the source region needs an absorbing surface for a diffuse tail")
    # The explicit step must satisfy both the diffusion limit and the local energy loss bound.
    top = float(np.max(D * nopen / cell ** 2 + loss / cell + sink, where=free, initial=0.0))
    dt = 0.2 * cell ** 2 / D if top == 0 else min(0.2 * cell ** 2 / D, 1.0 / top)
    n = int(math.ceil(t_end / dt)) + 1
    w = np.zeros(free.shape)
    if bilinear:
        si, sj, sw = _cell_weights(src_xy, cell, free, offset)
        w[si, sj] = sw / (cell ** 2 * H)
        samples = [_cell_weights(p, cell, free, offset) for p in rec_xy]
        ri, rj, weights = (np.array([p[j] for p in samples], dtype).reshape(-1, 4)
                           for j, dtype in enumerate((int, int, float)))
    else:
        w[tuple(_cell(src_xy, cell) - offset)] = 1.0 / (cell ** 2 * H)
        receivers = np.array([_cell(p, cell) for p in rec_xy], int).reshape(-1, 2)
        # Receivers outside the bounding box sample the silent rim.
        ri, rj = np.clip(receivers - offset, 0, np.array(free.shape) - 1).T
    out = np.zeros((n, len(ri)))
    for k in range(n):
        out[k] = np.sum(w[ri, rj] * weights, axis=1) if bilinear else w[ri, rj]
        flux = np.zeros(free.shape)
        gx = (w[:, 1:] - w[:, :-1]) * fx
        gy = (w[1:, :] - w[:-1, :]) * fy
        flux[:, :-1] += gx
        flux[:, 1:] -= gx
        flux[:-1, :] += gy
        flux[1:, :] -= gy
        w = w + dt * (D * flux / cell ** 2 - loss * w / cell - sink * w)
        w *= free
        np.maximum(w, 0.0, out=w)                      # Roundoff at the stability limit
    return out, dt, dict(V=V, S=S, lam=lam, D=D, h=h)


def envelope(occ, cell, H, src_xy, centres_xy, alpha, t_end, *, sound_speed=C_SOUND):
    """|h|^2 energy density (per second) at each centre on the time grid of the diffusion model: (e [n, A], dt)."""
    region = _source_region(occ, cell, src_xy)
    return _envelope(region, cell, H, src_xy, centres_xy, alpha, t_end, _sound_speed(sound_speed))


def _envelope(region, cell, H, src_xy, centres_xy, alpha, t_end, sound_speed, planes=None, walls=None, bilinear=False):
    w, dt, _ = _diffusion_energy(region, cell, H, src_xy, centres_xy, alpha, t_end / STRETCH,
                                  sound_speed, planes, walls, bilinear)
    return 4 * math.pi * sound_speed * w * 10 ** (LEVEL_DB / 10) / STRETCH, dt * STRETCH


def _band_taper(f, fmin, fmax):
    roll = 0.5 + 0.5 * np.cos(np.pi * np.clip((f - 0.9 * fmax) / (0.1 * fmax), 0, 1))
    if fmin > 0:
        roll *= 0.5 - 0.5 * np.cos(np.pi * np.clip(f / fmin, 0, 1))
    roll[f == 0] = 0
    return roll


def diffuse_noise(mics_xyz, fs, n, rng, K=256, band=None, *, sound_speed=C_SOUND):
    """[M, n] noise with diffuse-field coherence between microphones (plane waves from K random directions)."""
    u = rng.normal(size=(K, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    f = np.fft.rfftfreq(n, 1 / fs)
    N = np.fft.rfft(rng.normal(size=(K, n)), axis=1)                          # [K, F]
    if band is not None:
        N *= _band_taper(f, *band)
    tau = (np.asarray(mics_xyz, float) @ u.T) / _sound_speed(sound_speed)     # [M, K]
    X = np.stack([np.sum(N * np.exp(-2j * np.pi * f[None, :] * t[:, None]), axis=0) for t in tau]) / math.sqrt(K)
    return np.fft.irfft(X, n, axis=1)


def tail_ir(occ, cell, H, src_xy, arrays_xyz, xi, fs, n, t_join, fade=0.01, seed=None, at_mics=False, band=None,
            *, sound_speed=C_SOUND, arrival_times=None, planes=None, walls=None, bilinear=False):
    """Return a diffuse tail [M_a, n] for each array of microphone positions [M_a, 3] in grid coordinates.

    Arrays share the same noise field. Use the centre envelope only when the centre and all microphones
    can reach the source and at_mics is false. The raised cosine fade lasts fade seconds
    and starts at t_join or the microphone's arrival time, whichever is later.
    When supplied, arrival_times gives seconds per microphone in each array.
    """
    if walls is None and xi is None and (planes is None or all(v is None for v in planes)):
        raise ValueError("the diffuse tail needs absorbing surfaces (xi); rigid rooms do not decay")
    if not (math.isfinite(t_join) and math.isfinite(fade) and fade >= 0):
        raise ValueError("t_join must be a finite time and fade a finite length of at least 0, s")
    rng = np.random.default_rng(seed)

    def absorption(value):
        return 0. if value is None else random_incidence_absorption(value)

    alpha = absorption(xi)
    if planes is not None:
        planes = tuple(absorption(v) for v in planes)
    occ = np.asarray(occ)
    region = _source_region(occ, cell, src_xy)
    where = []                                         # [1, 2] or [M_a, 2]
    for m in arrays_xyz:
        xy = np.asarray(m, float)[:, :2]
        if not np.isfinite(xy).all() or any(_wall_distance(occ, cell, *p, ON_WALL) < ON_WALL for p in xy):
            raise ValueError("each microphone must be in free space")
        c = xy.mean(axis=0)
        shared = (not at_mics and _wall_distance(occ, cell, *c, ON_WALL) >= ON_WALL
                  and region[_cell(c, cell)] and all(region[_cell(p, cell)] for p in xy))
        where.append(c[None, :] if shared else xy)
    e, dt = _envelope(region, cell, H, src_xy, np.concatenate(where), alpha, n / fs,
                      _sound_speed(sound_speed), planes, walls, bilinear)
    t = np.arange(n) / fs
    te = np.arange(e.shape[0]) * dt

    def ramp(start):
        if fade == 0:
            return t >= start
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((t - start) / fade, 0, 1))

    common = ramp(t_join)
    sizes = [len(m) for m in arrays_xyz]
    positions = np.concatenate([np.asarray(m, float) for m in arrays_xyz])
    field = diffuse_noise(positions, fs, n, rng, band=band, sound_speed=sound_speed)
    noise = np.split(field, np.cumsum(sizes)[:-1])
    out, col = [], 0
    for nz, w in zip(noise, where):
        env = np.stack([np.interp(t, te, e[:, col + k], right=0.0) for k in range(len(w))])  # |h|^2 per second
        col += len(w)
        samples = nz * np.sqrt(env / fs)
        if arrival_times is None:
            samples *= common
        else:
            for row, start in zip(samples, arrival_times[len(out)], strict=True):
                row *= common if start <= t_join else ramp(start)
        out.append(samples)
    return out


def _boundary_length(row, level):
    # Put the samples over a common power of two so even the smallest echo
    # contributes to the integer energy sum at the cutoff.
    indices = np.flatnonzero(row)
    if row.dtype.kind == "f":
        fractions = [row[i].as_integer_ratio() for i in indices]
        scale = max(b for a, b in fractions)
        energy = [(a * (scale // b)) ** 2 for a, b in fractions]
    else:
        energy = [int(row[i]) ** 2 for i in indices]
    # Adjacent dB values can round to the same ratio in double precision.
    db = Decimal.from_float(float(level))
    with localcontext() as ctx:
        ctx.prec = 34 + max(0, -db.adjusted())
        limit = Decimal(10) ** (db / 10)
    num, den = limit.as_integer_ratio()
    budget = sum(energy) * num // den
    for i, value in zip(reversed(indices), reversed(energy)):
        if value > budget:
            return int(i) + 1
        budget -= value
    return 0


def response_length(responses, *, tail_db):
    """Find a common cutoff for impulse responses by their remaining energy.

    Parameters
    ----------
    responses : array_like, shape (..., N)
        Real impulse responses with time along the last axis.
    tail_db : float
        Negative upper limit on discarded energy in dB relative to the total
        energy of each response. At -40 dB each retains at least 99.99%.

    Returns
    -------
    int
        Shortest prefix length in samples that meets the limit for every
        response. Silent responses impose no limit. Returns zero for silence.

    Notes
    -----
    The limit applies to the supplied responses. The error after convolution
    depends on the signal. Use the full recordings for decay measurements.
    """
    h = _measurement(responses, "responses")
    if not h.ndim or not h.size or h.dtype.kind not in "fiu":
        raise ValueError("responses must contain real impulse responses")
    level = _measurement(tail_db, "tail_db")
    if level.ndim or level.dtype.kind not in "fi" or not np.isfinite(level) or level >= 0:
        raise ValueError("tail_db must be a finite negative number")
    ratio = 10. ** (float(level) / 10)
    # Allow for rounding in the exponent and in both cumulative energy sums.
    tol = (h.shape[-1] + abs(float(level)) + 4) * np.finfo(float).eps * 2
    keep = 0
    for idx in np.ndindex(h.shape[:-1]):
        energy = np.abs(h[idx][::-1], dtype=np.result_type(h.dtype, float))
        peak = energy.max()
        if not np.isfinite(peak):
            raise ValueError("responses must contain only finite samples")
        if not peak:
            continue
        if ratio < np.finfo(float).tiny or ratio == 1.:
            cut = _boundary_length(h[idx], level)
        else:
            with np.errstate(under="ignore"):
                energy /= peak
                np.square(energy, out=energy)
            np.cumsum(energy, out=energy)
            limit = ratio * energy[-1]
            k = int(energy.searchsorted(limit, side="right"))
            if any(math.isclose(v, limit, rel_tol=tol) for v in energy[max(k - 1, 0):k + 1]):
                cut = _boundary_length(h[idx], level)
            else:
                cut = len(energy) - k
        keep = max(keep, cut)
    return keep


def _energy_samples(e, dt):
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a finite positive sample interval in seconds")
    if np.iscomplexobj(e):
        raise ValueError("expected real energy samples")
    e = np.asarray(e, dtype=float)
    if e.ndim != 1 or not len(e) or not np.isfinite(e).all() or e.min() < 0:
        raise ValueError("energy must be a nonempty vector of finite nonnegative samples")
    return e


def clarity(e, dt, *, arrival, early=.05):
    """Early-to-late energy ratio in dB for one impulse response.

    Parameters
    ----------
    e : array_like, shape (N,)
        Energy samples of one channel. Filter to the desired band before squaring.
    dt : float
        Sample interval in seconds.
    arrival : float
        Time of the first arrival in seconds from the start of the recording.
    early : float, optional
        Early interval in seconds, 0.05 for C50 or 0.08 for C80.

    Returns
    -------
    float
        Ratio in dB, or NaN if either interval is empty or has zero energy. The arrival
        and interval length are rounded to the nearest sample. The first sample after
        the early interval belongs to the late part.
    """
    e = _energy_samples(e, dt)
    if not math.isfinite(arrival) or arrival < 0:
        raise ValueError("arrival must be finite and nonnegative")
    if not math.isfinite(early) or early <= 0:
        raise ValueError("early must be a finite positive duration")
    if arrival >= len(e) * dt or early >= len(e) * dt:
        return math.nan
    start = round(arrival / dt)
    split = start + round(early / dt)
    if not start < split < len(e):
        return math.nan

    def level(x):
        peak = x.max()
        if not peak:
            return math.nan
        return 10 * (math.log10(peak) + math.log10(np.sum(x / peak)))

    return level(e[start:split]) - level(e[split:])


def _decay_curve(e, dt):
    e = _energy_samples(e, dt)
    peak = e.max()
    edc = np.cumsum(e[::-1] / peak)[::-1] if peak else e
    with np.errstate(divide="ignore"):
        return np.arange(len(e)) * dt, 10 * np.log10(edc)


def decay_fit(e, dt, start, stop):
    """Fit the slope of the backward-integrated energy over a time interval.

    Parameters
    ----------
    e : array_like, shape (N,)
        Energy samples from one channel, e.g. a squared bandpass-filtered impulse response.
    dt : float
        Sample interval in seconds.
    start, stop : float
        First and last times to include, in seconds from the start of the recording.

    Returns
    -------
    dict or None
        Slope in dB/s (slope), time for a 60 dB drop in seconds (decay_time) and coefficient
        of determination (r_squared). Returns None if there are fewer than three samples,
        the integrated energy reaches zero in the interval or the level does not fall.
    """
    t, level = _decay_curve(e, dt)
    if not 0 <= start < stop <= math.nextafter(len(t) * dt, math.inf):
        raise ValueError("decay interval must satisfy 0 <= start < stop <= duration")
    use = (t >= math.nextafter(start, -math.inf)) & (t <= math.nextafter(stop, math.inf))
    return _decay_fit(t[use], level[use])


def _decay_fit(x, y):
    if len(x) < 3 or not np.isfinite(y[-1]) or y[0] <= y[-1]:
        return None
    x -= x.mean()
    y -= y.mean()
    xy, xx = np.sum(x * y), np.sum(x * x)
    slope = float(xy / xx)
    r2 = xy * xy / (xx * np.sum(y * y))
    return dict(slope=slope, decay_time=-60. / slope, r_squared=min(1., float(r2)))


def schroeder_t20(e, dt, t_from):
    """T20 (s) from the backward integral of energy sampled every dt seconds.

    Fit the slope between 5 and 25 dB below the level at t_from. Return NaN if the
    recording is silent or there are fewer than ten samples in the fit.
    """
    t, level = _decay_curve(e, dt)
    if not math.isfinite(t_from) or t_from < 0:
        raise ValueError("t_from must be finite and nonnegative")
    if t_from >= len(t) * dt:
        return float("nan")
    ref = level[t.searchsorted(math.nextafter(t_from, math.inf), side="right") - 1]
    if not np.isfinite(ref):
        return float("nan")
    sel = (t >= t_from) & (level <= ref - 5) & (level >= ref - 25)
    if sel.sum() < 10:
        return float("nan")
    result = _decay_fit(t[sel], level[sel])
    return result["decay_time"] if result is not None else float("nan")
