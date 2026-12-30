"""Search for reflection and diffraction paths and sum their complex transfer functions.

Wall reflections unfold in the floor plan. Floor and ceiling reflections use source images along z.
"""
import math
from functools import partial
from numbers import Number

import numpy as np
from scipy.special import wofz

from . import impedance
from .diffraction import _btm_kernel, _integration_stats, _sum_rows, _utd_pair
from .diffraction import btm2_batch, btm2_each, btm2_weighted, btm3_weighted, require_torch, utd_D
from .geometry import C_SOUND, _sound_speed, grazing_limit
from .paths import Leg, PathFinder
from .presets import _image_order

_COMPONENTS = ("spec", "d1", "d2", "d3", "d4")
FC_WEIGHT = 550.0                     # Face weighting frequency (Hz)
SB_FADE = math.radians(10.0)          # Shadow boundary fade (rad)
GRAZING_ANGLE = math.radians(1.)           # One angular interval of the impedance table
UTD_GRAZING = math.sin(GRAZING_ANGLE)


def _smoothstep(t):
    u = np.clip(t, 0., 1.)
    return u * u * (3 - 2 * u)


def _batch_weights(factor, paths, frequencies):
    """Evaluate UTD coefficients in larger batches than the edge quadrature permits."""
    batch = max(1, (1 << 17) // frequencies)
    start = stop = 0
    values = None

    def apply(sl):
        nonlocal start, stop, values
        if sl.stop > stop:
            start = sl.start
            stop = min(paths, max(sl.stop, start + batch))
            values = factor(slice(start, stop))
        return values[sl.start - start:sl.stop - start]

    return apply


def _single_delta(phi, phip, eta, w0, wn):
    """Average the regular term over source reversal and the choice of reference face."""
    end = 1.5 * np.pi
    a = np.stack((phi, phip, end - phi, end - phip))
    b = a[[1, 0, 3, 2]]
    u, v = np.stack((w0, w0, wn, wn)), np.stack((wn, wn, w0, w0))
    return impedance._mixed_delta(a, b, eta, u, v).mean(axis=0)


def _estimating():
    stats = _integration_stats.get()
    return stats is not None and stats.preview


def _once(paths, pair_length):
    """Keep the shortest pair assignment per chain, preserving search order and breaking ties by first match."""
    best = {}
    for p in paths:
        key = (p[1], tuple(map(id, p[2])))
        s = pair_length(p[0], p[2])
        if key not in best or s < best[key][0] - 1e-12:
            best[key] = (s, p)
    return [v[1] for v in best.values()]


def z_images(zs, H, mz):
    """(height, number of floor and ceiling reflections) of every image of a source at height zs with up to 2 mz + 1
    reflections, whichever of the two planes comes first."""
    if mz is None:
        return [(zs, 0)]
    out = [(2 * (mz + 1) * H - zs, 2 * mz + 1)]
    for m in range(-mz, mz + 1):
        out.append((2 * m * H + zs, 2 * abs(m)))
        out.append((2 * m * H - zs, abs(2 * m - 1)))
    return out


def _plane_hits(images, count):
    # Reflections alternate. An odd image below the floor has one more floor hit.
    floor = count // 2 + (images < 0) * (count % 2)
    return floor, count - floor


def _path_legs(path):
    if isinstance(path, Leg):
        return (path,)
    if isinstance(path[-1], Leg):
        return path[len(path) // 2:]
    return path[2]


def _endpoint_vectors(group, point, *, receiving=False, ends=None):
    """Unfold the path at the source or microphone, looking into the room."""
    vectors = np.zeros((len(group), 2))
    if ends is not None:
        point = np.repeat(point, np.diff(ends, prepend=0), axis=0)
    for i, path in enumerate(group):
        legs = _path_legs(path)
        end = legs[-1] if receiving else legs[0]
        image = end.virt_a if receiving else end.virt_b
        if end.length:
            origin = point if ends is None else point[i]
            vectors[i] = (image - origin[:2]) * (sum(leg.length for leg in legs) / end.length)
    return vectors


def _has_mask(values):
    if isinstance(values, (list, tuple)):
        return any(_has_mask(row) for row in values)
    return np.ma.is_masked(values)


def _measurement(values, name):
    if _has_mask(values):
        raise ValueError(f"{name} contains masked values")
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real values")
    return raw


def _real_numbers(values, raw):
    # A mixed Python sequence can lose its booleans during array conversion.
    if isinstance(values, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in values):
        return False
    if raw.dtype.kind in "fiu":
        return True
    return raw.dtype.kind == "O" and all(isinstance(x, Number) and not isinstance(x, (bool, np.bool_))
                                         and not np.iscomplexobj(x) for x in raw.flat)


def _grid_axis(values, name):
    if _has_mask(values):
        raise ValueError(f"{name} contains masked coordinates")
    raw = np.asarray(values)
    message = f"{name} must be a nonempty 1D array of finite real coordinates"
    if raw.ndim != 1 or not raw.size or not _real_numbers(values, raw):
        raise ValueError(message)
    try:
        axis = raw.astype(float)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(axis).all():
        raise ValueError(message)
    return axis


def _frequencies(freqs):
    """Keep a one-dimensional frequency array in the supplied order."""
    raw = _measurement(freqs, "freqs")
    if raw.ndim > 1:
        raise ValueError("freqs must be a 1D array of real frequencies in Hz")
    if not _real_numbers(freqs, raw):
        raise ValueError("freqs must contain real frequencies in Hz")
    try:
        f = np.atleast_1d(np.asarray(raw, float))
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("freqs must contain finite frequencies in Hz") from exc
    if not np.all(np.isfinite(f)):
        raise ValueError("freqs must contain finite frequencies in Hz")
    # Reversed views and packed record columns can have strides unsupported by PyTorch.
    return f if f.strides[0] == f.itemsize else f.copy()


def _pattern_gains(pattern, xy, rise, freqs, name):
    """Pressure gain for each height image at the stationary path direction."""
    directions = np.column_stack((xy, rise))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    values = pattern(directions, freqs.copy())
    if _has_mask(values):
        raise ValueError(f"{name} returned masked pressure gains")
    gain = np.asarray(values)
    if gain.ndim == 1:
        gain = gain[:, None]
    n, nf = len(directions), len(freqs)
    if gain.ndim > 2 or (gain.ndim and (gain.shape[0] not in (1, n) or gain.shape[1] not in (1, nf))):
        raise ValueError(f"{name} must return a scalar or pressure gains of shape "
                         "(N,), (N, 1), (1, F) or (N, F)")
    if not np.issubdtype(gain.dtype, np.number) or not np.isfinite(gain).all():
        raise ValueError(f"{name} must return finite pressure gains")
    gain = np.ascontiguousarray(gain, dtype=complex)
    # NumPy ignores strides on length-one axes when checking contiguity.
    return gain.copy() if any(s < 0 or s % gain.itemsize for s in gain.strides) else gain


def _plane_impedance(value, default, name):
    if value is None:
        return default
    raw = _measurement(value, name)
    if raw.ndim or raw.dtype.kind not in "fiu" or not raw > 0 or (np.isfinite(raw) and not np.isfinite(float(raw))):
        raise ValueError(f"{name} must be positive or infinity for a rigid surface")
    return None if np.isposinf(raw) else float(raw)


class _ReceiverLegs:
    """Corner-to-receiver legs shared by sources in one render."""

    def __init__(self):
        self.entries = {}
        self.remaining = 8192

    def find(self, pf, ci, receiver, order, near, slack, limit):
        key = (ci, *receiver, order, limit)
        if key in self.entries:
            return self.entries[key]
        corner = pf.g.corners[ci]
        legs = pf.legs(corner.pos, receiver, order, exclude_first=corner.faces,
                       near=near, slack=slack, max_len=limit)
        cost = 1 + len(legs)
        if cost <= self.remaining:
            self.entries[key] = legs
            self.remaining -= cost
        return legs


class Model:
    """Plan paths and transfer functions from a source to receivers.

    A transfer function G(f) multiplies the source spectrum referenced to 1 m: the free field is e^{-jkL} / L (time
    convention e^{j w t}). `Room` builds the model from a preset (`presets.model_kwargs`).

    Parameters
    ----------
    geo : Geometry
        Walls and corners of the plan.
    H : float
        Height of the ceiling above the floor, m.
    max_order : int, optional
        Wall reflections of a specular path.
    max_order_diff : int, optional
        Wall reflections per leg of a diffraction path.
    max_len : float, optional
        Longest plan path length searched, m.
    mz : int or None, optional
        Include up to `2 * mz + 1` reflections between the floor and ceiling.
        At `mz=0`, include the source and its first floor and ceiling images.
        At `mz=None`, omit floor and ceiling reflections.
    xi : float or None, optional
        Real specific impedance Z / (rho c) of walls, floor and ceiling (locally reacting); None for rigid surfaces.
    floor_xi, ceiling_xi : float or None, optional
        Impedance of each horizontal surface. None inherits xi and infinity means rigid.
    wall_reflection : {"plane", "spherical"}, optional
        Vertical wall model for specular paths, single diffraction and UTD pairs.
    btm : bool, optional
        Second-order BTM for corner pairs whose middle leg runs without reflection along a face both share or is
        shorter than btm_near, UTD for the others; False: UTD for every pair and no third- or fourth-order paths.
    btm_near : float, optional
        Middle leg below which a pair is integrated by BTM, m.
    blend_shadow_boundaries : bool, optional
        Blend BTM pairs into UTD near incident shadow boundaries.
    btm_span : float, optional
        Half length of the edge integration around the stationary points, m.
    btm_ppw : float, optional
        Edge grid points per wavelength at the highest frequency.
    btm_grid_hz : float, optional
        Minimum frequency used to set the BTM grid spacing and time bins, Hz.
    btm_margin : float, optional
        BTM points arriving up to lmax + btm_margin are summed, m (all BTM terms but the second pair of a
        fourth-order chain of two pairs, which is summed whole).
    order3 : bool, optional
        Third-order diffraction through a close pair and a far corner (unfolded leg at least d3_far); needs btm.
    mod3 : int, optional
        Wall reflections per leg of third- and fourth-order paths.
    d3_far : float, optional
        Shortest leg to a far corner, m.
    order4 : bool, optional
        Fourth-order chains (`_paths4`); needs btm.
    triples : bool, optional
        Chains through three close corners (both links free and shorter than d3_far) by third-order BTM, alone and,
        with order4, with a far corner (`_paths_triples`); needs btm and order3.
    reflected_triples : bool, optional
        Include a single reflection back to one edge before or after diffraction at its neighbour.
    pairs : {"face", "close", "relative"}, optional
        Pair corners on a shared face. Both "close" and "relative" also pair edges
        with a direct link shorter than d3_far. The relative rule can admit a
        shorter gap to an adjacent corner or pair if the gap is longer than
        each adjacent pair is wide.
    device : str or torch.device, optional
        Torch device; default cuda when available.
    backend : {"torch", "numpy"}, optional
        Default "torch" when PyTorch is installed; "numpy" computes UTD only (btm=False).
    use_numba : bool, optional
        Compiled path search; default when numba is installed.
    btm_kernel : {"torch", "numba", "triton"}, optional
        Second- and third-order edge integrals. The default is "torch". "numba" runs on the CPU in float64
        and "triton" on CUDA in float32. PyTorch handles float32 on the CPU and float64 on CUDA.
    sound_speed : float, optional
        Speed of sound in m/s, default 343.
    shortest_fifth : bool, optional
        Include the shortest path when it has five bends. Requires BTM.
    shortest_only : bool, optional
        Use one shortest plan route per microphone, retaining the height images.

    Raises
    ------
    ValueError
        If pairs or backend is unknown, or BTM is asked of the numpy backend.
    ImportError
        If BTM or the torch backend is asked for without PyTorch, or use_numba=True without numba.
    """

    def __init__(self, geo, H, max_order=6, max_order_diff=3, max_len=16.0, mz=4, xi=None, btm=True,
                 btm_near=3.0, btm_span=4.0, btm_ppw=8.5, btm_margin=3.0, order3=True, mod3=1, d3_far=3.0,
                 order4=False, triples=False, pairs="face", device=None, backend=None, use_numba=None,
                 btm_kernel="torch", sound_speed=C_SOUND, shortest_fifth=False, wall_reflection="plane",
                 match_reflection_order=False, reflected_triples=False, btm_grid_hz=None,
                 blend_shadow_boundaries=False, floor_xi=None, ceiling_xi=None, shortest_only=False):
        if not isinstance(shortest_only, (bool, np.bool_)):
            raise ValueError("shortest_only must be a boolean")
        self.shortest_only = bool(shortest_only)
        if not isinstance(wall_reflection, str) or wall_reflection not in ("plane", "spherical"):
            raise ValueError("wall_reflection must be 'plane' or 'spherical'")
        self.wall_reflection = wall_reflection
        if not isinstance(match_reflection_order, (bool, np.bool_)):
            raise ValueError("match_reflection_order must be a boolean")
        self.match_reflection_order = bool(match_reflection_order)
        self.sound_speed = _sound_speed(sound_speed)
        self.g, self.H, self.xi = geo, float(H), xi
        self.floor_xi = _plane_impedance(floor_xi, xi, "floor_xi")
        self.ceiling_xi = _plane_impedance(ceiling_xi, xi, "ceiling_xi")
        self.mz = _image_order(mz, "mz")
        self.pf = PathFinder(geo, max_order, max_len, use_numba=use_numba)
        self.mod = max_order_diff
        self.btm, self.btm_near, self.btm_span = bool(btm), btm_near, btm_span
        if not isinstance(blend_shadow_boundaries, (bool, np.bool_)):
            raise ValueError("blend_shadow_boundaries must be a boolean")
        if blend_shadow_boundaries and not self.btm:
            raise ValueError("blend_shadow_boundaries requires BTM pairs")
        self.blend_shadow_boundaries = bool(blend_shadow_boundaries)
        self.btm_ppw, self.btm_margin = btm_ppw, btm_margin
        if btm_grid_hz is not None:
            if (isinstance(btm_grid_hz, (bool, np.bool_)) or np.ndim(btm_grid_hz) != 0
                    or np.asarray(btm_grid_hz).dtype.kind not in "fiu" or np.ma.is_masked(btm_grid_hz)
                    or not 1 <= float(btm_grid_hz) < math.inf):
                raise ValueError("btm_grid_hz must be a finite frequency of at least 1 Hz")
            btm_grid_hz = float(btm_grid_hz)
        self.btm_grid_hz = btm_grid_hz
        self.order3, self.mod3, self.d3_far = bool(order3), mod3, d3_far
        self.order4, self.triples = bool(order4), bool(triples)
        if not isinstance(reflected_triples, (bool, np.bool_)):
            raise ValueError("reflected_triples must be a boolean")
        if reflected_triples and not (self.btm and self.order3 and self.mod and self.mod3):
            raise ValueError("reflected_triples requires third-order BTM and at least one reflection per leg")
        self.reflected_triples = bool(reflected_triples)
        if shortest_fifth and not self.btm:
            raise ValueError("shortest_fifth requires BTM")
        self.shortest_fifth = shortest_fifth
        self.components = _COMPONENTS + ("d5",) if shortest_fifth else _COMPONENTS
        if pairs not in ("face", "close", "relative"):
            raise ValueError("third_order_pairs must be 'face', 'close' or 'relative'")
        self.pairs = pairs
        self._to_c, self._mids = {}, {}       # Source and corner leg caches
        if backend is None:
            backend = "torch" if self.btm or require_torch(optional=True) is not None else "numpy"
        if backend not in ("torch", "numpy"):
            raise ValueError("backend must be 'torch' or 'numpy'")
        if backend == "torch":
            torch = require_torch()
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        else:
            if self.btm:
                raise ValueError("the numpy backend computes UTD only. Set double_diffraction='utd' "
                                 "or backend='torch' for BTM")
            self.device = "cpu"
        self.backend = backend

        if btm_kernel != "torch" and not self.btm:
            raise ValueError("btm_kernel requires double_diffraction='btm' or 'hybrid'")
        self.btm_kernel = btm_kernel
        self._configure_integrals()
        if backend == "torch" and device is not None and torch.device(device).type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable. Use the CPU or install PyTorch with CUDA support.")

    def _grid_frequency(self, peak):
        if self.btm and peak >= 1.:
            return max(float(peak), self.btm_grid_hz or 0.)
        return None

    def _configure_integrals(self):
        self._length_tol = 8 * math.ulp(self.g.cell * max(self.g.occ.shape))
        self._accumulate = _btm_kernel(self.btm_kernel, self.device)
        self._accumulate_triple = _btm_kernel(self.btm_kernel, self.device, triple=True)

    def __setstate__(self, state):
        self.wall_reflection = "plane"
        self.btm_grid_hz = None
        self.blend_shadow_boundaries = False
        self.match_reflection_order = False
        self.reflected_triples = False
        self.shortest_only = False
        self.floor_xi = self.ceiling_xi = state["xi"]
        self.__dict__.update(state)
        self._configure_integrals()

    def _mid_legs(self, ca, cb, Lp, order=None):
        """Return cached legs from ca to cb up to Lp (m), extending the search if needed."""
        # Double diffraction supplies its own order. Longer chains obey both limits on each leg.
        order = min(self.mod, self.mod3) if order is None else order
        key = (ca, cb, order)
        got = self._mids.get(key)
        if got is None or got[0] < Lp:
            A, B = self.g.corners[ca], self.g.corners[cb]
            if got is not None:
                self._close_key = None
            got = self._mids[key] = (Lp, self.pf.legs(A.pos, B.pos, order, exclude_first=A.faces,
                                                       exclude_last=B.faces, max_len=Lp))
        return got[1] if got[0] == Lp else [lg for lg in got[1] if lg.length <= Lp]

    def _far(self, lg):
        """Test whether the leg meets the distance threshold for a UTD corner."""
        return lg.length >= self.d3_far - self._length_tol

    def _separates(self, gap, first, second=None):
        """Allow a shorter direct gap if it exceeds each adjacent pair's width."""
        if self._far(gap):
            return True
        if self.pairs != "relative" or gap.walls or (second is None and self.triples and self.order3):
            return False
        width = first.length if second is None else max(first.length, second.length)
        return gap.length > width + self._length_tol

    def _along(self, ca, cb, lg):
        A, B = self.g.corners[ca], self.g.corners[cb]
        return bool(not lg.walls and A.faces & B.faces)

    def _pairs(self, Lp, active):
        """Collect pairs on a shared face and, when enabled, other direct links below d3_far."""
        faces = {}
        for c in active:
            for face in self.g.corners[c].faces:
                faces.setdefault(face, []).append(c)
        shared = {(a, b) for ends in faces.values() for a in ends for b in ends if a != b}
        out = [(ca, cb, lm) for ca, cb in sorted(shared) for lm in self._mid_legs(ca, cb, Lp) if not lm.walls]
        if self.pairs != "face":
            have = {(ca, cb, id(lm)) for ca, cb, lm in out}
            out += [(ca, cb, lm) for ca, links in enumerate(self._close_links(Lp, active)) for cb, lm in links
                    if (ca, cb, id(lm)) not in have]
        return out

    def _fourth_angles(self, paths):
        """Reuse the incident and outgoing angles of legs shared by fourth-order paths."""
        incoming = [{} for _ in self.g.corners]
        outgoing = [{} for _ in self.g.corners]
        angles = np.empty((len(paths), 4, 2))
        for row, (_, corners, legs) in enumerate(paths):
            for j, c in enumerate(corners):
                before, after = legs[j], legs[j + 1]
                a, b = incoming[c], outgoing[c]
                left, right = id(before), id(after)
                if left not in a:
                    a[left] = self.g.corners[c].phi(*before.virt_a)
                if right not in b:
                    b[right] = self.g.corners[c].phi(*after.virt_b)
                angles[row, j, 0] = a[left]
                angles[row, j, 1] = b[right]
        return angles

    def _pair_weight(self, ca, cb, lm):
        """1/2 for a pair whose middle leg runs along the face both corners share, else 1."""
        return 0.5 if self._along(ca, cb, lm) else 1.0

    def _paths3(self, to_c, from_c, Lp, pairs):
        """Third-order paths: (1, (c0, ca, cb), (l0, l1, lm, l3)) = S -> c0 (far, UTD) -> ca -> cb (close pair, see
        _pairs) -> R, and (2, (ca, cb, c2), (l0, lm, l2, l3)) = S -> ca -> cb -> c2 (far) -> R."""
        nC = len(self.g.corners)
        short = lambda legs: [lg for lg in legs if len(lg.walls) <= self.mod3]
        out = []
        for ca, cb, lm in pairs:
            for c0 in range(nC):
                if c0 in (ca, cb) or not to_c[c0] or not from_c[cb]:
                    continue
                for l1 in short(self._mid_legs(c0, ca, Lp)):
                    if not self._separates(l1, lm):
                        continue
                    for l0 in short(to_c[c0]):
                        h = l0.length + l1.length + lm.length
                        if h > Lp:
                            continue
                        out += [(1, (c0, ca, cb), (l0, l1, lm, l3)) for l3 in short(from_c[cb])
                                if h + l3.length <= Lp]
            for c2 in range(nC):
                if c2 in (ca, cb) or not from_c[c2] or not to_c[ca]:
                    continue
                for l2 in short(self._mid_legs(cb, c2, Lp)):
                    if not self._separates(l2, lm):
                        continue
                    for l0 in short(to_c[ca]):
                        h = l0.length + lm.length + l2.length
                        if h > Lp:
                            continue
                        out += [(2, (ca, cb, c2), (l0, lm, l2, l3)) for l3 in short(from_c[c2])
                                if h + l3.length <= Lp]
        return _once(out, lambda t, legs: legs[2].length if t == 1 else legs[1].length)

    D4_ANCHOR = {"PP": 0, "PCC": 0, "CPC": 1, "CCP": 2}     # First BTM corner index
    D4_FAR = {"PCC": (2, 3), "CPC": (0, 3), "CCP": (0, 1)}  # UTD corner indices

    def _corner_bounds(self, src2, rec2):
        """Lower bounds on distance to, from and between corners for one source and receiver."""
        g = self.g
        P = g._cpos
        skey = (float(src2[0]), float(src2[1]))
        if getattr(self, "_ds_key", None) != skey:
            self._ds_key, self._ds = skey, g.corner_distances(src2, use_numba=self.pf.use_numba)
        DS, DR = self._ds, g.corner_distances(rec2, use_numba=self.pf.use_numba)
        dist = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        return DS, DR, dist

    def _paths4(self, to_c, from_c, Lp, L4, pairs, bounds):
        """Find fourth-order paths up to L4 (m) with close pairs P and far corners C.

        Each entry holds the pattern (PP, PCC, CPC or CCP), four corner indices and five legs.
        """
        nC = len(self.g.corners)
        DS, DR, dist = bounds
        short = lambda legs: [lg for lg in legs if len(lg.walls) <= self.mod3]
        to_c = [short(legs) for legs in to_c]
        from_c = [short(legs) for legs in from_c]
        has_to = np.array([bool(legs) for legs in to_c])
        has_from = np.array([bool(legs) for legs in from_c])
        links = [{} for _ in range(nC)]
        distant = [{} for _ in range(nC)]
        out = []

        def mid(a, b):
            row = links[a]
            if b not in row:
                row[b] = self._mid_legs(a, b, Lp)
            return row[b]

        def far(a, b):
            row = distant[a]
            if b not in row:
                row[b] = [lg for lg in mid(a, b) if self._far(lg)]
            return row[b]

        def tails(c, h):
            return [lg for lg in from_c[c] if h + lg.length <= L4]

        def after(c, h, used, need_from, pair=None):
            """Find the next isolated corner within the path length bound."""
            ok = h + dist[c] + DR <= L4
            if need_from:
                ok &= has_from
            for c2 in np.flatnonzero(ok):
                if c2 in used:
                    continue
                c2 = int(c2)
                for lg in far(c, c2) if pair is None else mid(c, c2):
                    if (pair is None or self._separates(lg, pair)) and h + lg.length + DR[c2] <= L4:
                        yield c2, lg

        targets = [(a, b, leg) for a, b, leg in pairs if from_c[b]]
        starts = np.array([a for a, _, _ in targets], dtype=int)
        widths = np.array([leg.length for _, _, leg in targets])
        remaining = np.array([DR[b] for _, b, _ in targets])
        for ca, cb, lm in pairs:
            if DS[ca] + lm.length + DR[cb] > L4:
                continue
            for l0 in to_c[ca]:
                h1 = l0.length + lm.length
                if h1 + DR[cb] > L4:
                    continue
                for i in np.flatnonzero(h1 + dist[cb, starts] + widths + remaining <= L4):
                    cc, cd, lm2 = targets[i]
                    if cc in (ca, cb) or cd in (ca, cb):
                        continue
                    for lg in mid(cb, cc):
                        if not self._separates(lg, lm, lm2):
                            continue
                        h2 = h1 + lg.length + lm2.length
                        if h2 + DR[cd] <= L4:
                            out += [("PP", (ca, cb, cc, cd), (l0, lm, lg, lm2, l4)) for l4 in tails(cd, h2)]
                for c2, l2 in after(cb, h1, (ca, cb), False, lm):
                    for c3, l3 in after(c2, h1 + l2.length, (ca, cb, c2), True):
                        h3 = h1 + l2.length + l3.length
                        out += [("PCC", (ca, cb, c2, c3), (l0, lm, l2, l3, l4)) for l4 in tails(c3, h3)]
            ok0 = has_to & (DS + dist[:, ca] + lm.length + DR[cb] <= L4)
            for c0 in np.flatnonzero(ok0):
                c0 = int(c0)
                if c0 in (ca, cb):
                    continue
                for l0 in to_c[c0]:
                    for l1 in far(c0, ca):
                        h = l0.length + l1.length + lm.length
                        if h + DR[cb] > L4:
                            continue
                        for c3, l2 in after(cb, h, (c0, ca, cb), True):
                            out += [("CPC", (c0, ca, cb, c3), (l0, l1, lm, l2, l4))
                                    for l4 in tails(c3, h + l2.length)]
                    h0 = l0.length
                    ok1 = h0 + dist[c0] + dist[:, ca] + lm.length + DR[cb] <= L4
                    for c1 in np.flatnonzero(ok1):
                        c1 = int(c1)
                        if c1 in (c0, ca, cb):
                            continue
                        for l1 in far(c0, c1):
                            for l2 in mid(c1, ca):
                                if not self._separates(l2, lm):
                                    continue
                                h = h0 + l1.length + l2.length + lm.length
                                if h + DR[cb] <= L4:
                                    out += [("CCP", (c0, c1, ca, cb), (l0, l1, l2, lm, l4)) for l4 in tails(cb, h)]
        pair_links = {"PP": (1, 3), "PCC": (1,), "CPC": (2,), "CCP": (3,)}
        return _once(out, lambda pat, legs: sum(legs[i].length for i in pair_links[pat]))

    def _close_links(self, Lp, active):
        """Per corner the (corner, leg) pairs it reaches by a free leg shorter than d3_far (and up to Lp)."""
        key = (Lp if Lp < self.d3_far else math.inf, self.mod, self.mod3, self.d3_far, tuple(active))
        if getattr(self, "_close_key", None) != key:
            P = self.g._cpos[active]
            close = [[] for _ in self.g.corners]
            for ca, (x, y) in zip(active, P):
                dist = np.hypot(P[:, 0] - x, P[:, 1] - y)
                for j in np.flatnonzero(dist < self.d3_far - self._length_tol):
                    cb = active[j]
                    if cb != ca:
                        close[ca] += [(cb, lg) for lg in self._mid_legs(ca, cb, Lp)
                                      if not lg.walls and not self._far(lg)]
            self._close_key, self._close = key, close
        return self._close

    def _paths_triples(self, to_c, from_c, Lp, L4, bounds, active):
        """Return third- and fourth-order paths through three corners linked by direct legs shorter than d3_far.

        Fourth-order paths add a far corner before (CT) or after (TC) the triple.
        """
        nC = len(self.g.corners)
        DS, DR, dist = bounds
        short = lambda legs: [lg for lg in legs if len(lg.walls) <= self.mod3]
        far = lambda legs: [lg for lg in legs if len(lg.walls) <= self.mod3 and self._far(lg)]
        close = self._close_links(Lp, active)
        t3, t4 = [], []
        for ca in range(nC):
            for cb, l1 in close[ca]:
                for cc, l2 in close[cb]:
                    core = l1.length + l2.length
                    if cc == ca or DS[ca] + core + DR[cc] > L4:
                        continue
                    for l0 in short(to_c[ca]):
                        h = l0.length + core
                        if h + DR[cc] > L4:
                            continue
                        t3 += [(3, (ca, cb, cc), (l0, l1, l2, l3)) for l3 in short(from_c[cc]) if h + l3.length <= L4]
                        if not self.order4:
                            continue
                        for c3 in np.flatnonzero(h + dist[cc] + DR <= L4):
                            c3 = int(c3)
                            if c3 in (ca, cb, cc) or not from_c[c3]:
                                continue
                            for lg in far(self._mid_legs(cc, c3, Lp)):
                                h2 = h + lg.length
                                t4 += [("TC", (ca, cb, cc, c3), (l0, l1, l2, lg, l4)) for l4 in short(from_c[c3])
                                       if h2 + l4.length <= L4]
                    if not self.order4 or not from_c[cc]:
                        continue
                    for c0 in np.flatnonzero(DS + dist[:, ca] + core + DR[cc] <= L4):
                        c0 = int(c0)
                        if c0 in (ca, cb, cc) or not to_c[c0]:
                            continue
                        for l0 in short(to_c[c0]):
                            for lg in far(self._mid_legs(c0, ca, Lp)):
                                h = l0.length + lg.length + core
                                if h + DR[cc] > L4:
                                    continue
                                t4 += [("CT", (c0, ca, cb, cc), (l0, lg, l1, l2, l4)) for l4 in short(from_c[cc])
                                       if h + l4.length <= L4]
        return t3, t4

    def _reflected_triples(self, to_c, from_c, pairs, limit):
        """A wall reflection connects two visits to one end of a shared face."""
        out = []
        for a, b, middle in pairs:
            if not self._along(a, b, middle) or self._far(middle):
                continue
            if not to_c[a] or not from_c[b]:
                continue
            for corner in (a, b):
                for loop in self._mid_legs(corner, corner, limit):
                    if len(loop.walls) != 1 or self._far(loop):
                        continue
                    if corner == a:
                        chain, links = (a, a, b), (loop, middle)
                    else:
                        chain, links = (a, b, b), (middle, loop)
                    for start in to_c[a]:
                        length = start.length + middle.length + loop.length
                        if length > limit or len(start.walls) > self.mod3:
                            continue
                        for end in from_c[b]:
                            if length + end.length <= limit and len(end.walls) <= self.mod3:
                                out.append((3, chain, (start, *links, end)))
        return out

    def pair_kind(self, ca, cb, lm):
        """0: UTD; 1: BTM (middle leg, unfolded, shorter than btm_near: close corners, or a corner and the image of
        a close corner in a wall between them); 2: BTM along a shared face."""
        if not self.btm:
            return 0
        if self.shares_face(ca, cb, lm):
            return 2
        return 1 if lm.length < self.btm_near - self._length_tol else 0

    def shares_face(self, ca, cb, lm):
        """Test whether the unreflected middle leg follows a shared face."""
        A, B = self.g.corners[ca], self.g.corners[cb]
        return bool(not lm.walls and A.faces & B.faces)

    def _chain_legs(self, src, rec, chain, limit):
        points = [src, *(self.g.corners[i].pos for i in chain), rec]
        legs = []
        for a, b in zip(points, points[1:]):
            direct = self.pf.legs(a, b, max_order=0, max_len=limit)
            if not direct or (chain and not direct[0].length):
                return None
            legs.append(direct[0])
        return tuple(legs)

    def _chain_pattern(self, ids, legs):
        """Choose the edge groups for one unreflected third- or fourth-order path."""
        far = [self._far(leg) for leg in legs[1:-1]]
        face = [self.shares_face(a, b, leg) for a, b, leg in zip(ids, ids[1:], legs[1:-1])]
        pair = [shared or (self.pairs != "face" and not distant) for shared, distant in zip(face, far)]
        if len(ids) == 3:
            if self.triples and not any(far):
                return 3
            layouts = ((2, (0,), self._separates(legs[2], legs[1])),
                       (1, (1,), self._separates(legs[1], legs[2])))
        else:
            if self.triples and self.order3 and far == [True, False, False]:
                return "CT"
            if self.triples and self.order3 and far == [False, False, True]:
                return "TC"
            layouts = (("PP", (0, 2), self._separates(legs[2], legs[1], legs[3])),
                       ("PCC", (0,), far[2] and self._separates(legs[2], legs[1])),
                       ("CPC", (1,), far[0] and far[2]),
                       ("CCP", (2,), far[0] and self._separates(legs[2], legs[3])))
        # The full search visits shared faces first, then other pairs in corner order.
        choices = []
        for kind, indices, separated in layouts:
            if separated and all(pair[i] for i in indices):
                i = indices[0]
                choices.append(((not face[i], ids[i:i + 2]), kind, sum(legs[j + 1].length for j in indices)))
        best, cost = None, math.inf
        for _, kind, value in sorted(choices, key=lambda x: x[0]):
            if value < cost - 1e-12:
                best, cost = kind, value
        return best

    def shortest_paths(self, src, rec, limit, route=None):
        """Return the model contribution of one shortest plan route, without wall images."""
        out = {kind: [] for kind in self.components}
        length, chain = route if route is not None else self.g.shortest_path(src, rec, use_numba=self.pf.use_numba)
        if chain is None or length > limit:
            return out
        n = len(chain)
        if (n > 5 or (n == 5 and not self.shortest_fifth) or (n == 4 and not self.order4)
                or (n == 3 and not self.order3) or (n > 2 and not self.btm)):
            return out
        legs = self._chain_legs(src, rec, chain, limit)
        if legs is None or sum(leg.length for leg in legs) > limit:
            return out
        ids = tuple(chain)
        if not n:
            out["spec"].append(legs[0])
        elif n <= 2:
            out[f"d{n}"].append(ids + legs)
        else:
            pattern = 5 if n == 5 else self._chain_pattern(ids, legs)
            if pattern is not None:
                out[f"d{n}"].append((pattern, ids, legs))
        return out

    def _shortest_fifth(self, src, rec, limit):
        length, chain = self.g.shortest_path(src, rec, use_numba=self.pf.use_numba)
        if chain is None or len(chain) != 5 or length > limit:
            return []
        legs = self._chain_legs(src, rec, chain, limit)
        return [(5, tuple(chain), legs)] if legs else []

    def _active_corners(self, src, rec, limit):
        """A path through a corner is at least the sum of its two straight distances."""
        x, y = self.g._cpos.T
        lower = np.hypot(x - src[0], y - src[1]) + np.hypot(x - rec[0], y - rec[1])
        return np.flatnonzero(lower <= limit + 1e-9).tolist()

    def paths(self, src2, rec2, near=None, slack=0.1, lmax=None, max_len=None, receiver_legs=None):
        """Group plan paths by diffraction order for two grid positions in metres.

        max_len bounds plan length. lmax bounds 3D length for fourth-order paths.
        Receivers within slack of near can share image trees.
        """
        g, pf = self.g, self.pf
        src2, rec2 = np.asarray(src2, float), np.asarray(rec2, float)
        Lp = pf.max_len if max_len is None else float(max_len)
        if self.shortest_only:
            return self.shortest_paths(src2, rec2, Lp if lmax is None else min(Lp, lmax))
        out = {"spec": [], "d1": [], "d2": []}
        out["spec"] = pf.legs(src2, rec2, near=near, slack=slack, max_len=Lp)
        active = self._active_corners(src2, rec2, Lp)
        order = max(self.mod, pf.max_order) if self.match_reflection_order else self.mod
        skey = (float(src2[0]), float(src2[1]), order)
        if skey not in self._to_c or self._to_c[skey][0] < Lp:
            self._to_c = {skey: (Lp, {})}
        Ls, cache = self._to_c[skey]
        to_c, from_c = [()] * len(g.corners), [()] * len(g.corners)
        for ci in active:
            cn = g.corners[ci]
            if ci not in cache:
                cache[ci] = pf.legs(src2, cn.pos, order, exclude_last=cn.faces, max_len=Ls)
            to_c[ci] = cache[ci] if Ls == Lp else [lg for lg in cache[ci] if lg.length <= Lp]
            if receiver_legs is None:
                from_c[ci] = pf.legs(cn.pos, rec2, order, exclude_first=cn.faces, near=near, slack=slack, max_len=Lp)
            else:
                from_c[ci] = receiver_legs.find(pf, ci, rec2, order, near, slack, Lp)
            for l1 in to_c[ci]:
                for l2 in from_c[ci]:
                    if self.match_reflection_order and len(l1.walls) + len(l2.walls) > pf.max_order:
                        continue
                    if l1.length + l2.length <= Lp:
                        out["d1"].append((ci, l1, l2))
        pair_order = pf.max_order if self.match_reflection_order else self.mod
        receivers = [ci for ci in active if from_c[ci]]
        end_pos = g._cpos[receivers]
        last = np.array([min(leg.length for leg in from_c[ci]) for ci in receivers])
        # Use one bound for every microphone covered by the same image tree.
        tail = last
        if near is not None:
            tail = np.maximum(0., np.hypot(end_pos[:, 0] - near[0], end_pos[:, 1] - near[1]) - slack)
        for ca in active:
            if not to_c[ca]:
                continue
            # Bound the middle leg before searching for images between the two corners.
            x, y = g._cpos[ca]
            first = min(leg.length for leg in to_c[ca])
            lower = first + np.hypot(end_pos[:, 0] - x, end_pos[:, 1] - y) + last
            for index in np.flatnonzero(lower <= Lp + 1e-9):
                cb = receivers[index]
                if ca == cb and pair_order == 0:
                    continue
                middle_limit = min(Lp, Lp - first - tail[index] + 1e-9)
                for lm in self._mid_legs(ca, cb, middle_limit, pair_order):
                    if ca == cb and not lm.walls:
                        continue
                    for l1 in to_c[ca]:
                        if l1.length + lm.length > Lp:
                            continue
                        if self.match_reflection_order:
                            remaining = pair_order - len(l1.walls) - len(lm.walls)
                            if remaining < 0:
                                continue
                        for l3 in from_c[cb]:
                            if self.match_reflection_order and len(l3.walls) > remaining:
                                continue
                            if l1.length + lm.length + l3.length <= Lp:
                                out["d2"].append((ca, cb, l1, lm, l3))
        if order > self.mod:
            for ci in active:
                to_c[ci] = [leg for leg in to_c[ci] if len(leg.walls) <= self.mod]
                from_c[ci] = [leg for leg in from_c[ci] if len(leg.walls) <= self.mod]
        if self.shortest_fifth:
            out["d5"] = self._shortest_fifth(src2, rec2, Lp if lmax is None else min(Lp, lmax))
        if not self.btm or not (self.order3 or self.order4):
            return out
        pairs = self._pairs(Lp, active) if len(active) >= 3 or self.reflected_triples else []
        returns = self._reflected_triples(to_c, from_c, pairs, Lp) if self.reflected_triples else []
        if len(active) < 3 or (not pairs and not self.triples):
            if self.order3:
                out["d3"] = returns
            if self.order4:
                out["d4"] = []
            return out

        if self.order3:
            out["d3"] = self._paths3(to_c, from_c, Lp, pairs) + returns
        if self.order4 or self.triples:
            L4 = Lp if lmax is None else min(Lp, lmax)
            bounds = self._corner_bounds(src2, rec2)
            if self.order4:
                out["d4"] = self._paths4(to_c, from_c, Lp, L4, pairs, bounds)
            if self.triples and self.order3:
                t3, t4 = self._paths_triples(to_c, from_c, Lp, L4, bounds, active)
                out["d3"] += t3
                if self.order4:
                    out["d4"] += t4
        return out

    @staticmethod
    def first_length(src, rec, paths):
        """Shortest 3D length (m) of the paths, source at its own height (no floor or ceiling reflection)."""
        first = min((lg.length for lg in paths["spec"]), default=math.inf)
        for _, l1, l2 in paths["d1"]:
            first = min(first, l1.length + l2.length)
        for _, _, l1, lm, l3 in paths["d2"]:
            first = min(first, l1.length + lm.length + l3.length)
        for kind in ("d3", "d4", "d5"):
            for _, _, legs in paths.get(kind, ()):
                first = min(first, sum(lg.length for lg in legs))
        return float(np.hypot(first, rec[2] - src[2]))

    _wall_xi = None
    _corner_xi = None

    def _edge_impedance(self, ci):
        return self.xi if self._corner_xi is None else self._corner_xi[np.asarray(ci, int)]

    def _refl_np(self, c, xi=None):
        """Plane-wave reflection coefficient (xi c - 1) / (xi c + 1) at incidence cosines c."""
        c = np.asarray(c, float)
        if xi is None:
            xi = self.xi
        if xi is None:
            return np.ones_like(c)
        return (xi * c - 1.0) / (xi * c + 1.0)

    def _vertical_gain(self, cosine, images, count):
        if self.floor_xi == self.ceiling_xi == self.xi:
            return self._refl_np(cosine) ** count

        def gain(xi, hits):
            if xi is None:
                return 1.
            x = xi * cosine
            return ((x - 1.) / (x + 1.)) ** hits

        floor, ceiling = _plane_hits(images, count)
        return gain(self.floor_xi, floor) * gain(self.ceiling_xi, ceiling)

    def _refl_prod(self, C, frac):
        """Product of the wall reflection coefficients: C [P, M] in-plane incidence cosines (nan = none), frac [P, Z]
        horizontal fraction of the 3D direction -> [P, Z]."""
        if (self.xi is None and self._wall_xi is None) or C.shape[1] == 0:
            return np.ones(frac.shape)
        Cx = C[:, None, :] * frac[:, :, None]
        xi = None if self._wall_xi is None else 1.
        return np.prod(np.where(np.isnan(Cx), 1.0, self._refl_np(np.nan_to_num(Cx), xi)), axis=2)

    def _legs_arrays(self, groups):
        """Pack incidence cosines, path weights and flags for unreflected paths."""
        cos = [sum((lg.cos_in for lg in legs), ()) for legs in groups]
        M = max((len(c) for c in cos), default=0)
        C = np.full((len(groups), M), np.nan)
        for i, c in enumerate(cos):
            C[i, :len(c)] = c
            if self._wall_xi is not None and c:
                walls = [k for leg in groups[i] for k in leg.walls]
                # Fold impedance into each cosine. Rigid reflections contribute unity.
                C[i, :len(c)] *= self._wall_xi[walls]
        w = np.array([math.prod(lg.weight for lg in legs) for legs in groups], float)
        noref = np.array([not any(lg.walls for lg in legs) for legs in groups], bool)
        return C, w, noref

    def _graze(self, ph, php, sb):
        """Return grazing masks for faces 0 and n. Grazed faces are treated as rigid."""
        g0 = (np.abs(np.sin(php)) * sb < 1e-6) | (ph < 1e-6)
        gn = (np.abs(np.sin(1.5 * np.pi - ph)) * sb < 1e-6) | (np.abs(php - 1.5 * np.pi) < 1e-6)
        return g0, gn

    def face_W(self, c, d, xi=None):
        """Return the face weight in [0, 1] at FC_WEIGHT for incidence cosine c and distance d (m)."""
        k = 2 * np.pi * FC_WEIGHT / self.sound_speed
        if xi is None:
            xi = self.xi
        w = np.sqrt(1j * k * np.asarray(d, float) / 2) * (np.asarray(c, float) + 1.0 / xi)
        F = 1 + 1j * np.sqrt(np.pi) * w * wofz(w)
        return np.clip(np.abs(1 - F), 0.0, 1.0)

    def edge_weights(self, ph, php, sb, ci, s_in, s_out):
        """Return weights (W0, Wn) for the wedge faces.

        Each face takes the smaller weight of its visible sides. The face length caps the distance.
        """
        ph, php, sb = (np.asarray(v, float) for v in (ph, php, sb))
        xi = self._edge_impedance(ci)
        fl = self.g.face_len[np.asarray(ci, int)]
        s_in, s_out = np.asarray(s_in, float), np.asarray(s_out, float)
        g0, gn = self._graze(ph, php, sb)
        big = np.ones_like(ph)
        # Face 0 is visible below pi and face n above pi/2.
        w0s = np.where(php < np.pi, self.face_W(np.abs(np.sin(php)) * sb, np.minimum(fl[:, 0], s_in), xi), big)
        w0r = np.where(ph < np.pi, self.face_W(np.abs(np.sin(ph)) * sb, np.minimum(fl[:, 0], s_out), xi), big)
        wns = np.where(php > 0.5 * np.pi, self.face_W(np.abs(np.sin(1.5 * np.pi - php)) * sb,
                                                      np.minimum(fl[:, 1], s_in), xi), big)
        wnr = np.where(ph > 0.5 * np.pi, self.face_W(np.abs(np.sin(1.5 * np.pi - ph)) * sb,
                                                     np.minimum(fl[:, 1], s_out), xi), big)
        W0 = np.where(g0, 0.0, np.minimum(w0s, w0r))
        Wn = np.where(gn, 0.0, np.minimum(wns, wnr))
        return W0, Wn

    def utd_faces(self, ph, php, sb, ci, s_in, s_out):
        """(R0, Rn, delta) of the UTD with the face weights: R = 1 + W (R_plane - 1) and the Malyuzhinets correction
        mixed bilinearly over the four face states, eta' = 1 / (xi sin beta)."""
        ph, php, sb = (np.asarray(v, float) for v in (ph, php, sb))
        if self.xi is None or _estimating():
            one = np.ones_like(ph)
            return one, one, np.zeros_like(ph)
        xi = self._edge_impedance(ci)
        W0, Wn = self.edge_weights(ph, php, sb, ci, s_in, s_out)
        eta = 1.0 / (xi * np.maximum(sb, 1e-3))
        R0 = 1 + W0 * (self._refl_np(np.abs(np.sin(php)) * sb, xi) - 1)
        Rn = 1 + Wn * (self._refl_np(np.abs(np.sin(1.5 * np.pi - ph)) * sb, xi) - 1)
        dl = impedance._mixed_delta(ph, php, eta, W0, Wn)
        return R0, Rn, dl

    def _single_faces(self, ph, php, sb, ci, s_in, s_out):
        """Single-edge reflection factors or spherical incidence cosines and the regular term."""
        if self.xi is None or _estimating():
            one = np.ones_like(ph)
            return one, one, np.zeros_like(ph)
        xi = self._edge_impedance(ci)
        faces = self.g.face_len[ci]
        spherical = self.wall_reflection == "spherical"

        def face(incident, outgoing, side):
            a = np.abs(np.sin(incident)) * sb
            b = np.abs(np.sin(outgoing)) * sb
            length = faces[:, side]
            w = np.minimum(self.face_W(a, np.minimum(length, s_in), xi),
                           self.face_W(b, np.minimum(length, s_out), xi))
            cosine = (s_in * a + s_out * b) / (s_in + s_out)
            if spherical:
                return cosine, w

            near = sb * np.sin(np.minimum(np.minimum(incident, outgoing), .5 * np.pi))
            w *= _smoothstep(near / UTD_GRAZING)
            # At the reflection boundary the specular and diffracted fields must use the same coefficient.
            h = sb * s_in * s_out / (s_in + s_out)
            margin = grazing_limit(h)
            offset = h * (incident + outgoing - np.pi)
            shadow = np.abs(np.pi - np.abs(incident - outgoing))
            width = np.minimum(length * cosine / sb, h * (shadow + SB_FADE))
            # Negative offsets put the reflection on the face side of the corner.
            # Keep both ends of a short face at the specular coefficient where their transitions overlap.
            overlap = np.clip(h * SB_FADE - width, 0., width)
            x = sb * s_in * np.cos(incident)
            y = sb * s_out * np.cos(outgoing)
            # On the face extension, the shift cannot exceed the distance beyond the nearer end.
            beyond = np.minimum(-np.minimum(x, y), np.maximum(x, y) - length)
            overlap *= np.clip(beyond / length, 0., 1.)
            inside = self.g._paired_faces[ci, side] & (offset < 0.)
            gap = np.where(inside, np.maximum(-offset - overlap, 0.), np.abs(offset))
            # Reserve the tolerance at each end of the projected face.
            t = (gap - margin) / np.maximum(width - 2 * margin, margin)
            # The regular term uses the mean of the two plane-wave reflection factors.
            specular = self._refl_np(cosine, xi)
            mean = .5 * (self._refl_np(a, xi) + self._refl_np(b, xi))
            far = 1 + w * (mean - 1)
            return specular + _smoothstep(t) * (far - specular), w

        r0, w0 = face(php, ph, 0)
        rn, wn = face(1.5 * np.pi - php, 1.5 * np.pi - ph, 1)
        eta = 1. / (xi * np.maximum(sb, 1e-3))
        regular = _single_delta(ph, php, eta, w0, wn)
        gap = np.pi - np.abs(ph - php)
        return r0, rn, regular * (1 - np.exp(-(gap / SB_FADE) ** 2))

    def _btm_out(self, php, ph):
        """Regularize outgoing angles near the extensions of absorbing faces.

        The offset from pi/2 or pi is capped at 1e-4 rad and 1% of the distance to the nearest boundary.
        """
        ph, php = np.asarray(ph, float), np.asarray(php, float)
        if self.xi is None:
            return ph
        gap = np.min([np.abs(np.abs(ph - php) - np.pi), np.abs(ph + php - np.pi), np.abs(ph + php - 2 * np.pi)], 0)
        near = np.where(np.abs(ph - np.pi) < 1.0, np.pi, 0.5 * np.pi)
        offset = np.minimum(1e-4, 0.01 * gap)
        # Preserve the side of the boundary and leave resolved angles alone.
        move = (gap > 1e-7) & (np.abs(ph - near) < offset)
        return np.where(move, near + np.copysign(offset, ph - near), ph)

    def _edge_factors(self, u, v, ci, si, so, sb):
        """Four angular factors and the two reflected terms at one impedance wedge."""
        if _estimating():
            return (np.ones_like(u),) * 6
        end = 1.5 * np.pi
        xi = self._edge_impedance(ci)
        eta = 1. / (xi * np.maximum(sb, 1e-3))
        lengths = self.g.face_len[ci]
        fade = 1 - np.exp(-((np.abs(u - v) - np.pi) / SB_FADE) ** 2)

        def face(incident, outgoing, side):
            def weight(angle, cosine, distance):
                w = self.face_W(cosine, np.minimum(lengths[:, side], distance), xi)
                # The weight tends to one beyond the face extension.
                return w + (1 - w) * _smoothstep((angle - np.pi) / SB_FADE)

            p = sb * np.abs(np.sin(incident))
            q = sb * np.abs(np.sin(outgoing))
            w = np.minimum(weight(incident, p, si), weight(outgoing, q, so))
            near = sb * np.sin(np.minimum(np.minimum(incident, outgoing), .5 * np.pi))
            w *= _smoothstep(near / UTD_GRAZING)
            rr = self._refl_np((si * p + so * q) / (si + so), xi)
            return w, 1 + fade * w * (rr - 1)

        w0, r0 = face(u, v, 0)
        wn, rn = face(end - u, end - v, 1)
        factors = impedance._pair_factors(u, v, eta, w0, wn, fade)
        return factors + (rn, r0)

    def _pair_faces(self, s, a, b, r, sb, ca, cb, x, y, z):
        return self._edge_factors(s, a, ca, x, y, sb) + self._edge_factors(b, r, cb, y, z, sb)

    def btm_faces(self, tS, tA, tB, tR, sinb, ca, cb, sS, s0, sR):
        """Return two factors per edge for higher orders and rigid pairs."""
        tS, tA, tB, tR, sinb = (np.asarray(v, float) for v in (tS, tA, tB, tR, sinb))
        if self.xi is None or _estimating():
            one = np.ones_like(tS)
            return (one,) * 4
        out = []
        for php, ph, ci, si, so in ((tS, tA, ca, sS, s0), (tB, tR, cb, s0, sR)):
            W0, Wn = self.edge_weights(ph, php, sinb, ci, si, so)
            eta = 1.0 / (self._edge_impedance(ci) * np.maximum(sinb, 1e-3))
            factors = impedance._tpm(ph, php, eta)
            # The face correction vanishes at the incident shadow boundary, where T1 tends to 1.
            dsb = np.abs(np.abs(ph - php) - np.pi)
            fade = 1 - np.exp(-(dsb / SB_FADE) ** 2)
            for both, first, last in factors:
                T = (1 - W0) * (1 - Wn) + W0 * (1 - Wn) * first + (1 - W0) * Wn * last + W0 * Wn * both
                out.append(1 + fade * (T - 1))
        return tuple(out)

    def _face_functions(self, cache):
        functions = self.utd_faces, self.btm_faces, self._single_faces
        if cache is None or self.xi is None:
            return functions
        return tuple(partial(cache.face_terms, fn) for fn in functions)

    def _triple_items(self, sel, A, hs, m, zi, zr, zfac, cache):
        """Build third-order BTM items for the selected paths and height images.

        Return the items, sin(beta) [P, Z] and a function that selects the masked entries.
        """
        g = self.g
        Ht = hs.sum(1)[:, None]
        sinb = Ht / np.hypot(Ht, (zr - zi)[None, :])
        C, w, _ = self._legs_arrays([gs for _, _, gs in sel])
        half = np.array([0.5 ** sum(self._along(cs[i - 1], cs[i], gs[i]) for i in range(1, len(cs)))
                         for _, cs, gs in sel])
        r = (w * half)[:, None] * self._refl_prod(C, sinb) * zfac(sinb)
        P_ = lambda x: np.broadcast_to(np.asarray(x, float)[:, None], m.shape)[m]
        ia = np.arange(len(sel))
        X = np.cumsum(hs, 1)
        ang_in = lambda j: [g.corners[sel[n_][1][j[n_]]].phi(*sel[n_][2][j[n_]].virt_a) for n_ in ia]
        ang_out = lambda j: [g.corners[sel[n_][1][j[n_]]].phi(*sel[n_][2][j[n_] + 1].virt_b) for n_ in ia]
        tS, tA, tB0, tB1, tC, tR = ang_in(A), ang_out(A), ang_in(A + 1), ang_out(A + 1), ang_in(A + 2), ang_out(A + 2)
        # Sum the last leg from the receiver to retain short distances near a corner.
        tail = np.cumsum(hs[:, ::-1], 1)
        lengths = (X[ia, A], hs[ia, A + 1], hs[ia, A + 2], tail[ia, hs.shape[1] - A - 4])
        distances = [P_(d) for d in lengths]
        angles, factors = [], []
        sb = sinb[m]
        edge = self._edge_factors if cache is None else partial(cache.face_terms, self._edge_factors)
        for j, (u, v) in enumerate(((tS, tA), (tB0, tB1), (tC, tR))):
            u, v = P_(self._btm_out(v, u)), P_(self._btm_out(u, v))
            angles.extend((u, v))
            if self.xi is None:
                factors.extend((np.ones_like(u), np.ones_like(u)))
            else:
                ci = P_([sel[n][1][A[n] + j] for n in ia]).astype(int)
                factors.extend(edge(u, v, ci, distances[j] / sb, distances[j + 1] / sb, sb)[:4])
        items = np.stack([*distances, np.broadcast_to(zi[None, :], m.shape)[m], np.full(len(sb), zr),
                          *angles, r[m], *factors], 1)
        return items, sinb, P_

    def _fifth_images(self, row, f, k, zi, zr, nzr, lmax, cache, grid_hz):
        """Approximate one five-bend path, retaining a row per admissible height image."""
        torch = require_torch()
        utd_faces, btm_faces, _ = self._face_functions(cache)
        _, ids, legs = row
        corners = [self.g.corners[i] for i in ids]
        incoming = [c.phi(*leg.virt_a) for c, leg in zip(corners, legs[:-1], strict=True)]
        outgoing = [c.phi(*leg.virt_b) for c, leg in zip(corners, legs[1:], strict=True)]
        h = [leg.length for leg in legs]
        total = math.fsum(h)
        length = np.hypot(total, zr - zi)
        keep = length <= lmax
        if not keep.any():
            return None
        length, zi = length[keep], zi[keep]
        sb = total / length
        weight = math.prod(leg.weight for leg in legs)
        for j in range(1, 5):
            weight *= self._pair_weight(ids[j - 1], ids[j], legs[j])
        rise = np.abs(zr - zi)
        refl = self._vertical_gain(rise / length, zi, nzr[keep])

        def tensor(values):
            return torch.as_tensor(values, device=k.device, dtype=k.dtype)

        def column(value):
            return np.full(len(zi), value)

        field = tensor(weight * refl / length)[:, None] * torch.exp(-1j * tensor(length)[:, None] * k)

        def propagate(steps, indices, src, rec):
            # Minimize the sum of the two within-pair distances. Average ties.
            costs = (steps[2] + steps[4], steps[1] + steps[4], steps[1] + steps[3])
            terms = []
            for cost, layout in zip(costs, ((1, 2, 2), (2, 1, 2), (2, 2, 1)), strict=True):
                if cost > min(costs) + 1e-9:
                    continue
                values = field
                i = 0
                for width in layout:
                    a, b = math.fsum(steps[:i + 1]), steps[i + 1]
                    ph, php, ci = column(rec[i]), column(src[i]), column(indices[i])
                    if width == 1:
                        if _estimating():
                            i += 1
                            continue
                        left, right = a / sb, b / sb
                        R0, Rn, dl = utd_faces(ph, php, sb, ci, left, right)
                        L = left * right / (left + right) * sb ** 2
                        D = utd_D(torch, k, ph, php, L, sb, tensor(R0), tensor(Rn), delta=tensor(dl))
                        relative = D * tensor(np.sqrt((left + right) / (left * right)))[:, None]
                    else:
                        c = steps[i + 2]
                        # In the unfolded room each pair depends only on the height difference.
                        far = rise * ((a + b + c) / total)
                        second = column(src[i + 1])
                        angles = (php, self._btm_out(php, ph), second, self._btm_out(second, column(rec[i + 1])))
                        faces = btm_faces(*angles, sb, ci, column(indices[i + 1]), a / sb, b / sb, c / sb)
                        items = np.stack([column(a), column(b), column(c), column(0.), far, *angles,
                                          column(1.), *faces], axis=1)
                        G = btm2_each(items, f, self.btm_span, k.device, dtype=k.dtype, ppw=self.btm_ppw,
                                      kernel=self._accumulate, cache=cache, sound_speed=self.sound_speed,
                                      grid_hz=grid_hz)
                        # Divide out the free field already present in the accumulated path.
                        distance = tensor((a + b + c) / sb)[:, None]
                        relative = G * distance * torch.exp(1j * distance * k)
                    values = values * relative
                    i += width
                terms.append(values)
            return sum(terms) / len(terms)

        forward = propagate(h, ids, incoming, outgoing)
        reverse = propagate(h[::-1], ids[::-1], outgoing[::-1], incoming[::-1])
        return (forward + reverse) * 0.5, keep

    def _check_dtype(self, dtype):
        if self.backend != "torch" or dtype is None:
            return
        torch = require_torch()
        if dtype is not torch.float32 and dtype is not torch.float64:
            raise ValueError("dtype must be torch.float32 or torch.float64")

    def transfer(self, f, src, rec, paths, lmax=np.inf, dtype=None, chunk_elems=1.5e6, collect=None,
                 cache=None, source_directivity=None, receiver_directivity=None):
        """Return complex transfer functions [F] by path kind for two 3D grid positions (m).

        lmax limits path length. The BTM integration extends to lmax + btm_margin.
        collect(path, values) receives each height image before summation and frequency masking.
        Both directivity functions receive unit vectors pointing into the room in grid coordinates.

        Raises
        ------
        ValueError
            If the torch backend receives a dtype other than torch.float32 or torch.float64.
        """
        f = _frequencies(f)
        if receiver_directivity is not None and not callable(receiver_directivity):
            raise ValueError("receiver_directivity must be callable")
        receiver = None if receiver_directivity is None else (rec, (receiver_directivity,))

        def record(kind, group, rows, images, values):
            for i, row in zip(rows, values, strict=True):
                collect(group[i], row)

        return self._transfer_channels(f, src, rec[2], (paths,), lmax, dtype, chunk_elems,
                                       record if collect is not None else None, cache,
                                       source_directivity, receiver=receiver)

    def _sweep_paths(self, paths):
        """Separate edge pairs without splitting a shared refinement grid."""
        pairs, other = {}, dict(paths)
        for name in ("d2", "d3", "d4"):
            group = paths.get(name)
            if not group or (name == "d2" and self.blend_shadow_boundaries):
                continue
            part, rest = [], []
            for path in group:
                if name == "d2":
                    pair = self.pair_kind(path[0], path[1], path[3])
                elif name == "d3":
                    pair = path[0] in (1, 2)
                else:
                    pair = path[0] in ("PP", "PCC", "CPC", "CCP")
                (part if pair else rest).append(path)
            if part:
                pairs[name], other[name] = part, rest
        return pairs, other

    def _transfer_channels(self, f, source, zr, channels, lmax, dtype, chunk_elems=1.5e6, collect=None, cache=None,
                           source_directivity=None, grid_hz=None, receiver=None, sweep=None):
        """Sum paths for receivers at one height, keeping each channel separate."""
        self._check_dtype(dtype)
        preview = _estimating()
        if self.backend == "torch":
            xp = torch = require_torch()
            dev = torch.device("cpu" if preview else self.device)
            dt = dtype or (torch.float64 if torch.device(self.device).type == "cpu" else torch.float32)
            ct = torch.complex128 if dt == torch.float64 else torch.complex64
            T = lambda x: torch.tensor(x, dtype=dt, device=dev)
            TC = lambda x: torch.tensor(x, dtype=ct, device=dev)
            zeros = lambda n: torch.zeros(n, dtype=ct, device=dev)
            to_np = lambda v: v.cpu().numpy().astype(complex)
        else:
            xp, dev, dt = np, None, None
            T = lambda x: np.asarray(x, np.float64)
            TC = lambda x: np.asarray(x, np.complex128)
            zeros = lambda n: np.zeros(n, np.complex128)
            to_np = lambda v: np.asarray(v, complex)
        fa = np.asarray(f, float)
        nf = len(fa)
        # A batch shares either a pattern across positions or the integrals at one position.
        patterns = receiver[1] if receiver is not None else ()
        count = max(len(patterns), len(channels))
        shape = (len(channels), nf) if len(channels) > 1 else nf
        peak = fa.max() if nf else 0.
        if peak < 1.0:
            return {key: np.zeros((count, nf) if count > 1 else nf, complex) for key in self.components}
        grid_hz = self._grid_frequency(grid_hz if grid_hz is not None else peak)
        utd_faces, btm_faces, single_faces = self._face_functions(cache)
        wavenumber = np.maximum(2 * np.pi * fa / self.sound_speed, 1e-6)
        k = T(wavenumber)
        # Rounding either factor of kL can shift the phase of long paths before they cancel.
        wide_phase = xp is not np and dt == torch.float32 and dev.type in ("cpu", "cuda")
        phase_k = torch.as_tensor(wavenumber, device=dev) if wide_phase else k
        transition = None
        if not preview and self.btm_kernel == "numba" and dt == torch.float64:
            from ._numba_btm import cot_transition
            transition = cot_transition
        elif not preview and self.btm_kernel == "triton" and dt == torch.float32:
            from ._triton_btm import cot_transition
            transition = cot_transition
        rows = max(1, int(chunk_elems // max(nf, 1)))
        Z = np.array(z_images(source[2], self.H, self.mz), float)
        zi, nzr = Z[:, 0], Z[:, 1]
        dzv = zr - zi
        directional = source_directivity is not None or receiver is not None
        if directional:
            active = fa >= 1.
            pattern_freqs = fa if active.all() else fa[active]
            # Odd reflection counts reverse the vertical direction at the source.
            rise = np.where(nzr % 2, -dzv, dzv)
        parts = {key: zeros(shape) for key in self.components}
        if len(patterns) > 1:
            extra = {key: zeros((len(patterns) - 1, nf)) for key in self.components}
        g = self.g
        lc = lmax + self.btm_margin if np.isfinite(lmax) else None

        def zfac(frac):
            return self._vertical_gain(np.sqrt(np.clip(1 - frac ** 2, 0, None)), zi, nzr)

        def select(kind, labels=None):
            groups = [p.get(kind, ()) for p in channels]
            if labels is not None:
                groups = [[p for p in group if p[0] in labels] for group in groups]
            if len(groups) == 1:
                return groups[0], None
            return [p for group in groups for p in group], np.cumsum([len(group) for group in groups])

        def reduction(kind, group, ends, mask, keep=None, channel=None):
            if collect is None and ends is None and not directional:
                return {}
            # Rows index (path, height image) in mask order.
            ids, images = np.nonzero(mask)
            if keep is not None:
                ids, images = ids[keep], images[keep]
            options = {} if ends is None else dict(channel_ends=np.searchsorted(ids, ends))
            if source_directivity is not None:
                xy = _endpoint_vectors(group, source)
            if receiver is not None:
                point = receiver[0]
                if channel is not None and len(channels) > 1:
                    point = point[channel]
                incoming = _endpoint_vectors(group, point, receiving=True, ends=ends)

            def gains(pattern, vectors, heights, sl, name):
                gain = _pattern_gains(pattern, vectors[ids[sl]], heights[images[sl]], pattern_freqs, name)
                if len(pattern_freqs) != nf and gain.shape[-1] > 1:
                    full = np.zeros((len(gain), nf), complex)
                    full[:, active] = gain
                    gain = full
                return TC(gain)

            def add(sl, matrix):
                if source_directivity is not None:
                    matrix *= gains(source_directivity, xy, rise, sl, "source_directivity")
                if receiver is not None:
                    for j, pattern in enumerate(patterns[1:]):
                        values = matrix
                        if pattern is not None:
                            values = matrix * gains(pattern, incoming, -dzv, sl, "receiver_directivity")
                        extra[kind][j] += values.sum(0)
                    if patterns[0] is not None:
                        matrix *= gains(patterns[0], incoming, -dzv, sl, "receiver_directivity")
                if collect is not None:
                    collect(kind, group, ids[sl], images[sl], to_np(matrix))

            if collect is not None or directional:
                options["record"] = add
            return options

        def phase_sum(amp, L, extra=None, record=None, channel_ends=None):
            out = zeros(shape)
            for s0 in range(0, len(amp), rows):
                a = T(amp[s0:s0 + rows])
                lengths = L[s0:s0 + rows]
                Lc = torch.as_tensor(lengths, dtype=torch.float64, device=dev) if wide_phase else T(lengths)
                term = xp.exp(-1j * phase_k[None, :] * Lc[:, None])
                if wide_phase:
                    term = term.to(ct)
                term = a[:, None] * term
                if extra is not None:
                    term = term * extra(slice(s0, s0 + rows))
                if record is not None:
                    record(slice(s0, s0 + rows), term)
                _sum_rows(out, slice(s0, s0 + rows), term, channel_ends)
            return out

        def utd_t(phs, phps, Ls, sbs, sl, R0p, Rnp, dlp, band=slice(None)):
            return utd_D(xp, k[band], phs[sl], phps[sl], Ls[sl], sbs[sl], T(R0p[sl]), T(Rnp[sl]),
                         delta=T(dlp[sl]), kernel=transition)

        sphere = None
        if not preview and self.xi is not None and getattr(self, "wall_reflection", "plane") == "spherical":
            sphere = impedance.spherical_reflection(xp, k, self.xi)

        def wall_factors(C, frac, length, mask, extra=None):
            if sphere is None:
                return self._refl_prod(C, frac), extra
            if not C.shape[1]:
                return 1., extra
            ids = np.nonzero(mask)[0]
            cosines = C[ids] * frac[mask][:, None]
            distances = length[mask]

            def factors(sl):
                value = 1. if extra is None else extra(sl)
                for c in cosines[sl].T:
                    value = value * sphere(c, distances[sl])
                return value

            return 1., factors

        Pz = np.broadcast_to
        sp, ends = select("spec")
        if sp and not preview:
            lp = np.array([lg.length for lg in sp])
            C, w, _ = self._legs_arrays([(lg,) for lg in sp])
            L = np.hypot(lp[:, None], dzv[None, :])
            frac = lp[:, None] / L
            m = L <= lmax
            gain, factors = wall_factors(C, frac, L, m)
            amp = w[:, None] * gain * zfac(frac) / L
            parts["spec"] += phase_sum(amp[m], L[m], factors, **reduction("spec", sp, ends, m))
        d1, ends = select("d1")
        if d1 and not preview:
            ds = np.array([l1.length for _, l1, _ in d1])
            dr = np.array([l2.length for _, _, l2 in d1])
            ph = np.array([g.corners[ci].phi(*l2.virt_b) for ci, _, l2 in d1])
            php = np.array([g.corners[ci].phi(*l1.virt_a) for ci, l1, _ in d1])
            C, w, _ = self._legs_arrays([(l1, l2) for _, l1, l2 in d1])
            dsr = (ds + dr)[:, None]
            m = np.hypot(dsr, dzv[None, :]) <= lmax
            sinb0 = dsr / np.hypot(dsr, dzv[None, :])
            spv = np.hypot(ds[:, None], dzv[None, :] * ds[:, None] / dsr)
            sv = np.hypot(dr[:, None], dzv[None, :] * dr[:, None] / dsr)
            Lu = sv * spv * sinb0 ** 2 / (sv + spv)
            length = sv + spv
            phm, phpm = Pz(ph[:, None], m.shape)[m], Pz(php[:, None], m.shape)[m]
            sb, Lum = sinb0[m], Lu[m]
            cim = Pz(np.array([ci for ci, _, _ in d1])[:, None], m.shape)[m]
            reflect = None
            if self.match_reflection_order:
                # A reflection at the diffracting face adds one bounce to the two legs.
                orders = np.array([len(a.walls) + len(b.walls) for _, a, b in d1])
                reflect = Pz(orders[:, None] < self.pf.max_order, m.shape)[m]
            if sphere is None:
                R0, Rn, dl = single_faces(phm, phpm, sb, cim, spv[m], sv[m])
                if reflect is not None:
                    R0, Rn = R0 * reflect, Rn * reflect

                def single(sl):
                    return utd_t(phm, phpm, Lum, sb, sl, R0, Rn, dl)
            else:
                c0, cn, dl = single_faces(phm, phpm, sb, cim, spv[m], sv[m])
                distances = length[m]

                def single(sl):
                    r0, rn = sphere(c0[sl], distances[sl]), sphere(cn[sl], distances[sl])
                    if reflect is not None:
                        mask = T(reflect[sl].astype(float))[:, None]
                        r0, rn = r0 * mask, rn * mask
                    return utd_D(xp, k, phm[sl], phpm[sl], Lum[sl], sb[sl], r0, rn,
                                 delta=T(dl[sl]), kernel=transition)

            gain, factors = wall_factors(C, sinb0, length, m, single)
            amp = w[:, None] * gain * zfac(sinb0) / np.sqrt(sv * spv * length)
            parts["d1"] += phase_sum(amp[m], length[m], factors, **reduction("d1", d1, ends, m))
        d2, ends = select("d2")
        btm_rows = []
        if d2:
            kinds = np.array([self.pair_kind(ca, cb, lm) for ca, cb, _, lm, _ in d2])
            along = np.array([self.shares_face(ca, cb, lm) for ca, cb, _, lm, _ in d2])
            cA = np.array([ca for ca, _, _, _, _ in d2])
            cB = np.array([cb for _, cb, _, _, _ in d2])
            h1 = np.array([l1.length for _, _, l1, _, _ in d2])[:, None]
            h2 = np.array([lm.length for _, _, _, lm, _ in d2])[:, None]
            h3 = np.array([l3.length for _, _, _, _, l3 in d2])[:, None]
            pa = np.array([g.corners[ca].phi(*lm.virt_b) for ca, _, _, lm, _ in d2])
            pap = np.array([g.corners[ca].phi(*l1.virt_a) for ca, _, l1, _, _ in d2])
            pb = np.array([g.corners[cb].phi(*l3.virt_b) for _, cb, _, _, l3 in d2])
            pbp = np.array([g.corners[cb].phi(*lm.virt_a) for _, cb, _, lm, _ in d2])
            C, w, noref = self._legs_arrays([(l1, lm, l3) for _, _, l1, lm, l3 in d2])
            Hh = h1 + h2 + h3
            dzr = dzv[None, :]
            m = np.hypot(Hh, dzr) <= lmax
            s1, s2, s3 = (np.hypot(h, dzr * h / Hh) for h in (h1, h2, h3))
            sinb = Hh / np.hypot(Hh, dzr)
            kd = Pz(kinds[:, None], m.shape)
            if self.blend_shadow_boundaries:
                # Match the single-edge UTD transition at either incident shadow boundary.
                gap = np.minimum(np.abs(np.abs(pa - pap) - np.pi), np.abs(np.abs(pb - pbp) - np.pi))
                t = _smoothstep((gap - GRAZING_ANGLE) / (SB_FADE - GRAZING_ANGLE))
                mix = Pz(np.where(kinds > 0, t, 0.)[:, None], m.shape)
                use_utd, mb = mix < 1, m & (mix > 0)
            else:
                mix = None
                use_utd, mb = kd == 0, m & (kd > 0)
            remaining = None
            if self.match_reflection_order:
                orders = np.array([len(a.walls) + len(b.walls) + len(c.walls) for _, _, a, b, c in d2])
                remaining = Pz((self.pf.max_order - orders)[:, None], m.shape)
            for shared in (True, False):
                mu = m & use_utd & (along[:, None] == shared)
                if preview or not mu.any():
                    continue
                x, y, z = s1[mu], s2[mu], s3[mu]
                sb = sinb[mu]
                budget = None if remaining is None else remaining[mu]

                def edge(inner, outer, corner, left, right):
                    a, b, ci = (Pz(v[:, None], m.shape)[mu] for v in (inner, outer, corner))
                    r0, rn, delta = single_faces(a, b, sb, ci, left, right)
                    if not shared:
                        return a - b, a + b, r0, rn, delta
                    # Measure the outer angle from the shared face at either end.
                    angle = np.where(a == 0., b, 1.5 * np.pi - b)
                    return angle, angle, np.where(a == 0., r0, rn), np.where(a == 0., rn, r0), delta

                a = edge(pa, pap, cA, x, y + z)
                b = edge(pbp, pb, cB, z, x + y)
                pair = _utd_pair(xp, k, (x, y, z), sb, a, b, budget, sphere, shared, transition)
                gain, factors = wall_factors(C, sinb, s1 + s2 + s3, mu, pair)
                amp = w[:, None] * gain * zfac(sinb)
                spread = 1 / np.sqrt(x * y * z * (x + y + z))
                if mix is not None:
                    spread *= 1 - mix[mu]
                parts["d2"] += phase_sum(amp[mu] * spread, x + y + z, factors, **reduction("d2", d2, ends, mu))
            if mb.any():
                r = w[:, None] * self._refl_prod(C, sinb) * zfac(sinb)
                cols = [Pz(x, m.shape)[mb] for x in (h1, h2, h3)]
                cols.append(Pz(zi[None, :], m.shape)[mb])
                cols.append(np.full(int(mb.sum()), zr))
                angles = (pap, pa, pbp, pb)
                if self.xi is not None:
                    angles = (self._btm_out(pa, pap), self._btm_out(pap, pa),
                              self._btm_out(pb, pbp), self._btm_out(pbp, pb))
                for x in angles:
                    cols.append(Pz(x[:, None], m.shape)[mb])
                shared = kd[mb] == 2
                weight = np.where(shared, 0.5, 1.0)
                if remaining is not None:
                    # Count coincident paths along a shared face once.
                    left = remaining[mb]
                    weight[shared & (left == 0)] = 1.0
                    weight[shared & (left == 1)] = 2.0 / 3.0
                if mix is not None:
                    weight *= mix[mb]
                cols.append(weight * r[mb])
                faces = btm_faces
                if self.xi is not None:
                    faces = self._pair_faces if cache is None else partial(cache.face_terms, self._pair_faces)
                cols.extend(faces(*cols[5:9], sinb[mb], Pz(cA[:, None], m.shape)[mb],
                                  Pz(cB[:, None], m.shape)[mb], s1[mb], s2[mb], s3[mb]))
                cols.append(Pz(noref[:, None], m.shape)[mb].astype(float))
                btm_rows = np.stack(cols, 1)
        if len(btm_rows):
            # The last column distinguishes paths with and without wall reflections.
            for flag in (0.0, 1.0):
                keep = btm_rows[:, -1] == flag
                sub = btm_rows[keep, :-1]
                if len(sub):
                    options = dict(dtype=dt, lcut=lc, ppw=self.btm_ppw, kernel=self._accumulate,
                                   cache=cache, sound_speed=self.sound_speed, grid_hz=grid_hz,
                                   **reduction("d2", d2, ends, mb, keep))
                    if remaining is not None:
                        options["face_order"] = remaining[mb][keep]
                    if ends is None and remaining is None and sweep is None:
                        parts["d2"] += TC(btm2_batch(sub, fa, self.btm_span, dev, **options))
                    else:
                        parts["d2"] += btm2_weighted(sub, fa, self.btm_span, dev, None, sweep=sweep, **options)
        d3, ends = select("d3", (1, 2)) if self.order3 and self.btm else ([], None)
        if d3 and np.any(np.hypot(np.array([sum(lg.length for lg in legs) for _, _, legs in d3])[:, None],
                                  dzv[None, :]) <= lmax):
            hs = np.array([[lg.length for lg in legs] for _, _, legs in d3])          # plan lengths [P, 4]
            Ht = hs.sum(1)[:, None]
            dzr = dzv[None, :]
            m = np.hypot(Ht, dzr) <= lmax
            sinb = Ht / np.hypot(Ht, dzr)                                              # [P, Z]
            C, w, _ = self._legs_arrays([legs for _, _, legs in d3])
            half = np.array([0.5 if self._along(*((cs[0], cs[1]) if t == 1 else (cs[1], cs[2])),
                                                legs[1] if t == 1 else legs[2]) else 1.0 for t, cs, legs in d3])
            pw = np.array([self._pair_weight(*((cs[1], cs[2], legs[2]) if t == 1 else (cs[0], cs[1], legs[1])))
                           for t, cs, legs in d3])
            r = (pw * w * half)[:, None] * self._refl_prod(C, sinb) * zfac(sinb)
            cor = lambda i: g.corners[i]
            rS, d0, rR, tS, tA, tB, tR, ph, php, iin, iout, cf, cpa, cpb = ([] for _ in range(14))
            for t, cs, legs in d3:
                if t == 1:
                    c0, ca, cb = cs
                    l0, l1, lm, l3 = legs
                    rS.append(l0.length + l1.length), d0.append(lm.length), rR.append(l3.length)
                    tS.append(cor(ca).phi(*l1.virt_a)), tR.append(cor(cb).phi(*l3.virt_b))
                    php.append(cor(c0).phi(*l0.virt_a)), ph.append(cor(c0).phi(*l1.virt_b))
                    iin.append(0), iout.append(1)
                    cf.append(c0), cpa.append(ca), cpb.append(cb)
                else:
                    ca, cb, c2 = cs
                    l0, lm, l2, l3 = legs
                    rS.append(l0.length), d0.append(lm.length), rR.append(l2.length + l3.length)
                    tS.append(cor(ca).phi(*l0.virt_a)), tR.append(cor(cb).phi(*l2.virt_b))
                    php.append(cor(c2).phi(*l2.virt_a)), ph.append(cor(c2).phi(*l3.virt_b))
                    iin.append(2), iout.append(3)
                    cf.append(c2), cpa.append(ca), cpb.append(cb)
                tA.append(cor(ca).phi(*lm.virt_b)), tB.append(cor(cb).phi(*lm.virt_a))
            tA, tR = self._btm_out(tS, tA), self._btm_out(tB, tR)
            P3 = lambda x: np.broadcast_to(np.asarray(x, float)[:, None], m.shape)[m]
            sb = sinb[m]
            hin = P3(hs[np.arange(len(d3)), iin])
            hout = P3(hs[np.arange(len(d3)), iout])
            s_in, s_out = hin / sb, hout / sb
            Lu = s_in * s_out / (s_in + s_out) * sb ** 2
            phm, phpm = P3(ph), P3(php)
            R0, Rn, dl = utd_faces(phm, phpm, sb, P3(cf).astype(int), s_in, s_out)
            corr = np.sqrt((s_in + s_out) / (s_in * s_out))
            items = np.stack([P3(rS), P3(d0), P3(rR), np.broadcast_to(zi[None, :], m.shape)[m],
                              np.full(int(m.sum()), zr), P3(tS), P3(tA), P3(tB), P3(tR), r[m],
                              *btm_faces(P3(tS), P3(tA), P3(tB), P3(tR), sb, P3(cpa).astype(int),
                                         P3(cpb).astype(int), P3(rS) / sb, P3(d0) / sb, P3(rR) / sb)], 1)

            def fac(sl, band=slice(None)):
                return T(corr[sl])[:, None] * utd_t(phm, phpm, Lu, sb, sl, R0, Rn, dl, band)

            if sweep is None:
                fac = _batch_weights(fac, len(items), nf)
            parts["d3"] = btm2_weighted(items, fa, self.btm_span, dev, fac, dtype=dt, lcut=lc, sweep=sweep,
                                        ppw=self.btm_ppw, kernel=self._accumulate, cache=cache,
                                        sound_speed=self.sound_speed, grid_hz=grid_hz,
                                        **reduction("d3", d3, ends, m)).to(ct)
        for group in (("PP",), ("PCC", "CPC", "CCP")):
            if not (self.order4 and self.btm):
                break
            sel, ends = select("d4", group)
            if not sel:
                continue
            hs = np.array([[lg.length for lg in gs] for _, _, gs in sel])               # plan legs [P, 5]
            Ht = hs.sum(1)[:, None]
            dzr = dzv[None, :]
            m = np.hypot(Ht, dzr) <= lmax
            if not m.any():
                continue
            X = np.cumsum(hs, 1)                                                         # X[:, i]: at corner i
            sinb = Ht / np.hypot(Ht, dzr)
            C, w, _ = self._legs_arrays([gs for _, _, gs in sel])
            ia = np.arange(len(sel))
            A = np.array([self.D4_ANCHOR[pat] for pat, _, _ in sel])
            half = np.ones(len(sel))
            for n_, (pat, cs, gs) in enumerate(sel):
                for i in {1, 2, 3} - {A[n_] + 1} - ({3} if pat == "PP" else set()):
                    if self._along(cs[i - 1], cs[i], gs[i]):
                        half[n_] *= 0.5
            pw = np.array([self._pair_weight(cs[A[n_]], cs[A[n_] + 1], gs[A[n_] + 1])
                           for n_, (_, cs, gs) in enumerate(sel)])
            r = (pw * w * half)[:, None] * self._refl_prod(C, sinb) * zfac(sinb)
            angles = self._fourth_angles(sel)
            tS, tA = angles[ia, A].T
            tB, tR = angles[ia, A + 1].T
            tA, tR = self._btm_out(tS, tA), self._btm_out(tB, tR)
            rS, d0, rR = X[ia, A], hs[ia, A + 1], Ht[:, 0] - X[ia, A + 1]
            P4 = lambda x: np.broadcast_to(np.asarray(x, float)[:, None], m.shape)[m]
            sb = sinb[m]
            cpa = np.array([sel[n_][1][A[n_]] for n_ in ia])
            cpb = np.array([sel[n_][1][A[n_] + 1] for n_ in ia])
            items = np.stack([P4(rS), P4(d0), P4(rR), np.broadcast_to(zi[None, :], m.shape)[m],
                              np.full(int(m.sum()), zr), P4(tS), P4(tA), P4(tB), P4(tR), r[m],
                              *btm_faces(P4(tS), P4(tA), P4(tB), P4(tR), sb, P4(cpa).astype(int),
                                         P4(cpb).astype(int), P4(rS) / sb, P4(d0) / sb, P4(rR) / sb)], 1)
            if group == ("PP",):
                zl = np.broadcast_to(zi[None, :], m.shape) + (zr - zi[None, :]) * X[:, 1:2] / Ht   # [P, Z]
                u = (*angles[:, 2].T, *angles[:, 3].T)
                u = u[0], self._btm_out(u[0], u[1]), u[2], self._btm_out(u[2], u[3])
                c2 = np.array([sel[n_][1][2] for n_ in ia])
                c3 = np.array([sel[n_][1][3] for n_ in ia])
                g2, g3, g4 = hs[:, 2], hs[:, 3], hs[:, 4]
                pw2 = [self._pair_weight(sel[n_][1][2], sel[n_][1][3], sel[n_][2][3]) for n_ in ia]
                loc = np.stack([P4(g2), P4(g3), P4(g4), zl[m], np.full(int(m.sum()), zr), *(P4(x) for x in u),
                                P4(pw2),
                                *btm_faces(*(P4(x) for x in u), sb, P4(c2).astype(int), P4(c3).astype(int),
                                           P4(g2) / sb, P4(g3) / sb, P4(g4) / sb)], 1)
                Ll = T(np.hypot(P4(g2 + g3 + g4), zr - zl[m]))

                def fac(sl, band=slice(None)):
                    # Remove the free field already included in the first pair.
                    length = Ll[sl, None]
                    return length * torch.exp(1j * k[None, band] * length)
            else:
                loc = None
                slots = []
                for j in (0, 1):
                    ii = np.array([self.D4_FAR[sel[n_][0]][j] for n_ in ia])
                    hin = np.where(ii < A, X[ia, ii], hs[ia, ii])
                    hout = np.where(ii < A, hs[ia, ii + 1], Ht[:, 0] - X[ia, ii])
                    s_in, s_out = P4(hin) / sb, P4(hout) / sb
                    incident, outgoing = angles[ia, ii].T
                    php_, ph_ = P4(incident), P4(outgoing)
                    cj = P4([sel[n_][1][ii[n_]] for n_ in ia]).astype(int)
                    R0, Rn, dl = utd_faces(ph_, php_, sb, cj, s_in, s_out)
                    slots.append((ph_, php_, s_in * s_out / (s_in + s_out) * sb ** 2, R0, Rn, dl,
                                  np.sqrt((s_in + s_out) / (s_in * s_out))))

                def fac(sl, band=slice(None), slots=slots, sb=sb):
                    out_ = None
                    for ph_, php_, Lu_, R0, Rn, dl, corr_ in slots:
                        t = T(corr_[sl])[:, None] * utd_t(ph_, php_, Lu_, sb, sl, R0, Rn, dl, band)
                        out_ = t if out_ is None else out_ * t
                    return out_
                if sweep is None:
                    fac = _batch_weights(fac, len(items), nf)
            parts["d4"] = parts["d4"] + btm2_weighted(items, fa, self.btm_span, dev, fac, dtype=dt, lcut=lc, second=loc,
                                                      ppw=self.btm_ppw, kernel=self._accumulate, cache=cache, sweep=sweep,
                                                      sound_speed=self.sound_speed, grid_hz=grid_hz,
                                                      **reduction("d4", sel, ends, m)).to(ct)
        for kind, labels, anchor in (("d3", (3,), 0), ("d4", ("CT", "TC"), None)):
            sel, ends = select(kind, labels)
            if not (sel and (self.triples or self.reflected_triples) and self.btm):
                continue
            hs = np.array([[lg.length for lg in gs] for _, _, gs in sel])
            Ht = hs.sum(1)[:, None]
            m = np.hypot(Ht, dzv[None, :]) <= lmax
            if not m.any():
                continue
            A = np.array([anchor if anchor is not None else (1 if p[0] == "CT" else 0) for p in sel])
            items, sinb, P_ = self._triple_items(sel, A, hs, m, zi, zr, zfac, cache)
            fac = None
            if kind == "d4":
                ia = np.arange(len(sel))
                X = np.cumsum(hs, 1)
                ii = np.where(A == 1, 0, 3)
                hin = np.where(ii < A, X[ia, ii], hs[ia, ii])
                hout = np.where(ii < A, hs[ia, ii + 1], Ht[:, 0] - X[ia, ii])
                sb = sinb[m]
                s_in, s_out = P_(hin) / sb, P_(hout) / sb
                cor = lambda n_, i, lg, end: g.corners[sel[n_][1][i]].phi(*(lg.virt_a if end == "a" else lg.virt_b))
                php_ = P_([cor(n_, ii[n_], sel[n_][2][ii[n_]], "a") for n_ in ia])
                ph_ = P_([cor(n_, ii[n_], sel[n_][2][ii[n_] + 1], "b") for n_ in ia])
                cj = P_([sel[n_][1][ii[n_]] for n_ in ia]).astype(int)
                R0, Rn, dl = utd_faces(ph_, php_, sb, cj, s_in, s_out)
                Lu = s_in * s_out / (s_in + s_out) * sb ** 2
                corr = np.sqrt((s_in + s_out) / (s_in * s_out))

                def fac(sl, ph_=ph_, php_=php_, Lu=Lu, sb=sb, R0=R0, Rn=Rn, dl=dl, corr=corr):
                    return T(corr[sl])[:, None] * utd_t(ph_, php_, Lu, sb, sl, R0, Rn, dl)
            parts[kind] = parts[kind] + btm3_weighted(items, fa, self.btm_span, dev, fac, dtype=dt, lcut=lc,
                                                      ppw=self.btm_ppw, kernel=self._accumulate_triple, cache=cache,
                                                      sound_speed=self.sound_speed, grid_hz=grid_hz,
                                                      **reduction(kind, sel, ends, m)).to(ct)
        if self.shortest_fifth:
            for i, paths in enumerate(channels):
                for row in paths.get("d5", ()):
                    result = self._fifth_images(row, fa, k, zi, zr, nzr, lmax, cache, grid_hz)
                    if result is None:
                        continue
                    values, keep = result
                    if collect is not None or directional:
                        reduction("d5", [row], None, keep[None, :], channel=i)["record"](slice(None), values)
                    if len(channels) > 1:
                        parts["d5"][i] += values.sum(0)
                    else:
                        parts["d5"] += values.sum(0)
        if len(patterns) > 1:
            parts = {key: xp.concatenate((v[None, :], extra[key])) for key, v in parts.items()}
        if count > 1:
            values = to_np(xp.stack(list(parts.values())))
            values[..., fa < 1.0] = 0
            return dict(zip(parts, values, strict=True))
        out = {}
        for key, v in parts.items():
            v = to_np(v)
            v[fa < 1.0] = 0
            out[key] = v
        return out
