"""Kirchhoff diffraction by one thin planar screen."""
import numpy as np
from scipy.fft import fft, next_fast_len
from scipy.spatial import ConvexHull, QhullError

from .geometry import C_SOUND, _sound_speed
from .model import _frequencies, _measurement
from .room import MicArray, _mic_input

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _roundoff(points, dtype, normal):
    if dtype.kind != "f":
        return 0.
    spacing = np.spacing(np.abs(points).astype(dtype)).astype(float)
    return .5 * (spacing @ abs(normal))


def _extend_to_image(p):
    """Join a vertical rectangle to its reflection across z = 0."""
    error = "rigid_floor requires four vertices of a vertical rectangle with its bottom edge at z = 0"
    floor = p[:, 2] == 0
    start = np.flatnonzero(floor & np.roll(floor, -1))
    if len(p) != 4 or len(start) != 1 or np.any(p[:, 2] < 0):
        raise ValueError(error)
    p = np.roll(p, -start[0], axis=0)
    tol = 64 * np.finfo(float).eps * np.ptp(p, axis=0).max()
    if abs(p[2, 2] - p[3, 2]) > tol or np.any(abs(p[2:, :2] - p[1::-1, :2]) > tol):
        raise ValueError(error)
    height = p[2:, 2].mean()
    p[2:, :2] = p[1::-1, :2]
    p[:, 2] = [-height, -height, height, height]
    return p


def _screen(vertices, rigid_floor=False):
    raw = _measurement(vertices, "vertices")
    p = np.asarray(raw, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("vertices must be at least three finite (x, y, z) positions in metres")
    if rigid_floor:
        p = _extend_to_image(p)
    origin = p.mean(axis=0)
    p = p - origin
    normal = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    scale = _norm(p).max()
    tol = 64 * np.finfo(float).eps * scale
    error = "vertices must follow the perimeter of a strictly convex polygon, each vertex once"
    if _norm(normal) <= tol * scale or _norm(p[1] - p[0]) <= tol:
        raise ValueError(error)
    normal /= _norm(normal)
    tol += 2 * np.max(_roundoff(raw, raw.dtype, normal))
    height = p @ normal
    if np.any(abs(height) > tol):
        raise ValueError("screen vertices must lie in one plane")
    p -= height[:, None] * normal
    u = (p[1] - p[0]) / _norm(p[1] - p[0])
    try:
        order = ConvexHull(np.column_stack((p @ u, p @ np.cross(normal, u)))).vertices
    except QhullError:
        raise ValueError(error) from None
    if len(order) != len(p) or np.any((np.roll(order, -1) - order) % len(p) != 1):
        raise ValueError(error)
    return origin, p, normal, tol


def _spans(vertices, src, rec, axis, wavelength):
    """Resolve the phase and the distances to both endpoints of the direct ray."""
    end = np.roll(vertices, -1, axis=0)
    edge = end - vertices
    length = _norm(edge)
    direction = edge / length[:, None]
    transverse = _norm(np.cross(axis, direction))
    mid = (vertices + end) * .5
    half = length * .5
    while True:
        a, b = mid - src, mid - rec
        split = 2 * half > np.minimum(_norm(a), _norm(b))
        # The path length is convex along a straight edge. Its largest
        # absolute derivative occurs at one of the two endpoints.
        offset = half[:, None] * direction
        for sign in (-1., 1.):
            x, y = a + sign * offset, b + sign * offset
            slope = x / _norm(x)[:, None] + y / _norm(y)[:, None]
            split |= half * abs((direction * slope).sum(axis=1)) > wavelength
        # Beyond either endpoint the projected edge can pass close to the ray axis.
        dot_max = (a * b).sum(axis=1) + half * (half + abs(((a + b) * direction).sum(axis=1)))
        split |= (dot_max > 0) & (2 * half * transverse > _norm(np.cross(axis, a)))
        if not split.any():
            return mid, half, direction
        if len(half) + split.sum() > 65536:
            raise ValueError("screen needs too many integration points at this frequency and scale")
        half[split] *= .5
        offset = half[split, None] * direction[split]
        right = mid[split] + offset
        mid[split] -= offset
        mid = np.vstack((mid, right))
        half = np.r_[half, half[split]]
        direction = np.vstack((direction, direction[split]))
        transverse = np.r_[transverse, transverse[split]]


def _uniform_band(k, excess, amplitude):
    """Sum the edge contributions at equally spaced wavenumbers."""
    count = len(k)
    centre = count // 2
    step = (k[-1] - k[0]) / (count - 1)
    size = next_fast_len(2 * count)
    angle = step * excess
    cells = np.rint(angle * (size / (2 * np.pi)))
    offset = (angle - (2 * np.pi / size) * cells) * count
    bins = cells.astype(np.intp) % size
    phase = -1j * k[centre] * excess
    gains = amplitude * np.exp(phase)

    # The nearest FFT bin leaves a phase error of at most pi/4 over
    # the centred band. The 17th-order remainder is below 5e-17.
    grid = np.empty((17, size), complex)
    for order, row in enumerate(grid):
        row.real = np.bincount(bins, gains.real, minlength=size)
        row.imag = np.bincount(bins, gains.imag, minlength=size)
        gains *= offset / (order + 1)
    # On the direct ray, the weight can grow as the phase vanishes.
    # Subtract the constant term in the zero bin before the transform.
    zero = bins == 0
    grid[0, 0] = np.expm1(phase[zero]) @ amplitude[zero] - amplitude[~zero].sum()
    coeff = fft(grid, overwrite_x=True)
    n = np.arange(count) - centre
    factor = (-1j / count) * n
    result = np.zeros(count, complex)
    for row in coeff[::-1]:
        result *= factor
        result += row[n]
    return result


def _edge_spectrum(k, excess, amplitude):
    if len(k) >= 128 and len(k) * len(excess) >= 32768:
        step = (k[-1] - k[0]) / (len(k) - 1)
        deviation = np.max(abs(k - (k[0] + step * np.arange(len(k)))))
        if deviation <= 4 * np.finfo(float).eps * k.max():
            bands = np.array_split(k, (len(k) + 2047) // 2048)
            return np.concatenate([_uniform_band(band, excess, amplitude) for band in bands])

    result = np.zeros(len(k), complex)
    block = max(1, (1 << 18) // len(excess))
    for i in range(0, len(k), block):
        part = result[i:i + block]
        phase = k[i:i + block, None] * excess
        part.imag = -(np.sin(phase) @ amplitude)
        phase *= .5
        np.sin(phase, out=phase)
        part.real = -(phase * phase) @ (2 * amplitude)
    return result


def _response(vertices, src, rec, k, wavelength):
    distance = _norm(rec - src)
    axis = (rec - src) / distance
    mid, half, direction = _spans(vertices, src, rec, axis, wavelength)
    area = np.cross(mid - src, direction) @ axis
    weights = ((area * half)[:, None] * _WEIGHTS).ravel() / (4 * np.pi)
    step = (half[:, None] * _NODES)[:, :, None] * direction[:, None, :]
    points = (mid[:, None, :] + step).reshape(-1, 3)
    a, b = points - src, points - rec
    r, s = _norm(a), _norm(b)
    rs = r * s
    dot = (a * b).sum(axis=1)
    rho2 = _norm(np.cross(axis, a)) ** 2

    # In the boundary integral, subtract the winding term before evaluating
    # (1 + cos(angle)) / rho². Its limit on the direct ray is finite.
    base = np.empty_like(rs)
    near = dot <= 0
    base[near] = distance**2 / (rs[near] * (rs[near] - dot[near]))
    base[~near] = (1 + dot[~near] / rs[~near]) / rho2[~near]
    total = r + s + distance
    excess = 2 * rs * base * rho2 / total
    factor = weights * (2 * distance**2 / (rs * total))
    # Evaluate (exp(-ikx) - 1) / x with its limit -ik on the ray.
    amplitude = np.divide(factor, excess, out=np.zeros_like(factor), where=excess > 0)
    on_ray = factor[excess == 0].sum()
    response = _edge_spectrum(k, excess, amplitude)
    response += 1 - weights @ base - 1j * k * on_ray
    return response * np.exp(-1j * k * distance) / distance


def screen_transfer(source, array, freqs, vertices, *, sound_speed=C_SOUND, rigid_floor=False):
    """Transfer functions across one thin opaque screen.

    The Kirchhoff approximation integrates over the perimeter of a flat
    convex polygon. The result includes the direct sound. The screen has
    no thickness, transmission or material parameters. With a rigid floor,
    the screen extends to its mirror image and the pressures from the
    source and its image add coherently.

    Parameters
    ----------
    source : array_like, shape (3,)
        Point source position (x, y, z) in metres.
    array : MicArray or array_like, shape (M, 3) or (3,)
        Microphones on the opposite side of the screen plane from the source.
    freqs : array_like, shape (F,)
        Frequencies in Hz, in output order. Values below 1 Hz give zero.
    vertices : array_like, shape (N, 3)
        Corners in metres around the perimeter, in either direction.
        Supply each corner once. Consecutive sides must not be collinear.
    sound_speed : float, optional
        Speed of sound in m/s.
    rigid_floor : bool, optional
        Include reflection from an infinite rigid floor at z = 0. The screen
        must be a vertical rectangle with its bottom edge on the floor.
        The source and microphones must be at or above the floor. By default
        the screen is in free space.

    Returns
    -------
    ndarray of complex128, shape (M, F)
        Pressure relative to the free-field amplitude at 1 m, as in Room.transfer.
    """
    if not isinstance(rigid_floor, (bool, np.bool_)):
        raise ValueError("rigid_floor must be True or False")
    speed = _sound_speed(sound_speed)
    f = _frequencies(freqs)
    raw = _measurement(source, "source")
    src = np.asarray(raw, float)
    if src.shape != (3,) or not np.isfinite(src).all():
        raise ValueError("source must be a finite (x, y, z) position in metres")
    positions, dtype, error = _mic_input(array)
    mics = MicArray(positions).positions
    if rigid_floor and (src[2] < 0 or np.any(mics[:, 2] < 0)):
        raise ValueError("source and microphones must be at or above the rigid floor (z >= 0)")
    origin, p, normal, tol = _screen(vertices, rigid_floor)
    src_tol = tol + _roundoff(src, raw.dtype, normal)
    mic_tol = tol + (_roundoff(mics, dtype, normal) if error is None else np.asarray(error) @ abs(normal))
    src = src - origin
    mics = mics - origin
    if src @ normal > 0:
        normal, p = -normal, p[::-1]
    if src @ normal >= -src_tol or np.any(mics @ normal <= mic_tol):
        raise ValueError("source and microphones must be on opposite sides of the screen plane")
    out = np.zeros((len(mics), len(f)), complex)
    active = f >= 1.
    if active.any():
        k = 2 * np.pi * f[active] / speed
        wavelength = speed / f.max()
        if rigid_floor:
            image = src * [1., 1., -1.]
        for i, rec in enumerate(mics):
            pressure = _response(p, src, rec, k, wavelength)
            if rigid_floor:
                pressure += _response(p, image, rec, k, wavelength)
            out[i, active] = pressure
    return out
