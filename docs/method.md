# Method

This page lists the models and the formulas the package evaluates. Time convention e^{jωt}: a path of length L
contributes e^{−jkL}, k = ω/c, c = 343 m/s. Every transfer function G(f) multiplies the source spectrum referenced to
1 m, so that the free field is e^{−jkL}/L.

Code: `geometry.py` (walls and convex corners of the grid), `paths.py` and `_numba_paths.py` (path search),
`diffraction.py` (UTD and BTM), `impedance.py` (impedance correction), `model.py` (evaluation of all paths and
floor/ceiling images at once), `tail.py` (diffuse tail), `room.py` (interface), `stream.py` (`Auralizer`).

## Geometry

The floor plan is an occupancy grid of square cells (rows along y, columns along x). Walls are vertical and run from
the floor (z = 0) to the ceiling (z = H). Every boundary between a free and a solid cell is part of a wall; collinear
boundaries are merged into straight wall segments whose normal points into the free space. A grid vertex with exactly
one solid cell among its four neighbours is a convex corner: a vertical wedge of exterior angle nπ with n = 3/2. Its
angle φ is measured from one face (face 0) through the free space to the other face (face n) at φ = 3π/2.

A segment is in line of sight when the midpoint of every piece between its crossings with the grid lines lies in a
free cell (a point on a grid line is free when a cell on either side is, so legs along a face are not blocked).

## Paths

All legs are straight in the plan once unfolded by the image method (Allen and Berkley 1979; Borish 1984). The image
tree of a point is pruned: each image must lie behind its wall, within the maximum path length, and the wall must
meet the beam of the previous image through the part of the previous wall it can see. Every candidate is traced back
and its pieces checked for line of sight.

| kind | path | parameters |
|---|---|---|
| specular | S → walls* → R | `max_reflections` |
| single diffraction | S → walls* → C → walls* → R | `diffraction_reflections` per leg |
| double diffraction | S → walls* → Ca → walls* → Cb → walls* → R | as above; Ca = Cb needs a wall in between |
| third order | S → C0 → Ca → Cb → R or S → Ca → Cb → C2 → R | (Ca, Cb) share a face (with `third_order_pairs="close"` also: closer than `third_order_far`, free leg); leg to the far corner ≥ `third_order_far`; `third_order_reflections` per leg |
| fourth order (`fourth_order`) | pairs P and far corners C in the orders P P, P C C, C P C, C C P | as third order; every leg between two units ≥ `third_order_far` |
| three close corners (`close_triples`) | S → Ca → Cb → Cc → R; with `fourth_order` also a far corner before or after (C T, T C) | both links free and shorter than `third_order_far` |

A reflection on a face of a corner right before or after that corner is excluded: the wedge coefficient holds it.
A reflection at the end of a wall, and a leg through a corner, count with weight 1/2 when the line passes within 10⁻⁷
m of the wall end or corner; farther on the solid side the leg is blocked. Such a path lies on a shadow or reflection
boundary, where the geometrical field is half its value, and the diffraction term supplies the rest. In a concave
corner, which does not diffract, a line through the corner keeps one of the two orders of its walls, as a line beside
the corner does.

**Floor and ceiling.** Rigid or absorbing horizontal planes at z = 0 and z = H are unfolded into images of the source
at heights 2mH + z_s (2|m| reflections) and 2mH − z_s (|2m − 1| reflections), up to 2 `floor_ceiling_order` + 1
reflections. Walls are vertical, so each plan path combines with every image; the 3D length is √(L_plan² + Δz²) and
every leg keeps the slope of the unfolded path.

**Reflection coefficients.** Walls, floor and ceiling are locally reacting with a real specific impedance ξ = Z/(ρc):

    R(cos θ) = (ξ cos θ − 1) / (ξ cos θ + 1)

with θ the angle of incidence in 3D (the in-plane cosine of a wall reflection times the horizontal fraction of the
path). A specular path contributes

    G = w ∏ R_i e^{−jkL} / L.

## Single diffraction: UTD

Kouyoumjian and Pathak (1974), hard faces, spherical incidence. For a corner at plan distances r_s and r_r from the
(unfolded) source and receiver, the diffraction point lies on the edge where the unfolded path is straight; s' and s
are the 3D legs, β₀ the angle between the legs and the edge (sin β₀ = (r_s + r_r)/√((r_s + r_r)² + Δz²)), and

    G = w ∏R_i · D(φ, φ'; L) · e^{−jk(s + s')} / √(s s' (s + s')),       L = s s' sin²β₀ / (s + s')

    D = −e^{−jπ/4} / (2n √(2πk) sin β₀) · [ C(π + β⁻) + C(π − β⁻) + R_n C(π + β⁺) + R_0 C(π − β⁺) + Δ ]

    C(π ± β) = cot((π ± β)/2n) F(kL a^±(β)),      β^∓ = φ ∓ φ',      a^±(β) = 2 cos²((2πnN^± − β)/2)

N^± is the integer that most nearly satisfies 2πnN^± − β = ±π, and F is the transition function

    F(X) = 2j √X e^{jX} ∫_{√X}^∞ e^{−jτ²} dτ,

evaluated through Fresnel integrals (tabulated in log X for the vectorized code, relative error about 10⁻⁸).
Where a cotangent argument lies within 10⁻⁶ of a multiple of π (a shadow or reflection boundary) the product takes
its limit

    cot(x) F(kLa) → n [ sgn(δ) √(2πkL) − 4kLnδ e^{jπ/4} ] e^{jπ/4},      δ = x − mπ,

with sgn(δ) = 0 where the boundary passes within 10⁻⁷ m of the edge (the mean of both sides, matching the half weight
of the path search). The angles are computed in double precision also when the fields are in single.
R_0 and R_n multiply the reflection terms of the two faces (1 for rigid faces); Δ corrects them for absorbing faces
(below).

## Double diffraction

**UTD.** For corners far apart, the product of two UTD coefficients with the distance parameters and spreading of
the unfolded path (legs s₁, s₂, s₃):

    G = w ∏R_i D_A(L₁) D_B(L₂) e^{−jk(s₁+s₂+s₃)} / s₁ · √(s₁ / (s₂(s₁+s₂))) · √((s₁+s₂) / (s₃(s₁+s₂+s₃)))
    L₁ = s₁s₂ sin²β / (s₁+s₂),      L₂ = s₃(s₁+s₂) sin²β / (s₁+s₂+s₃)

When the middle leg runs along the face the two corners share (a wall end, a door jamb), it lies on a shadow boundary
of both corners and the pair gets weight 1/2, as in BTM below; this matters only where such a pair is computed by UTD
(`double_diffraction="utd"`), since the other settings integrate it by BTM.

**Second-order BTM.** For close corners (the two corners of a 0.2 m wall end or door jamb, or a middle leg shorter
than `btm_near`; with `double_diffraction="btm"` for every pair) the UTD fails: one corner lies in the transition
region of the other. These pairs use the second-order edge-source integral of Biot and Tolstoy (1957) and Medwin
(1981) in the formulation of Svensson, Fred and Vanderkooy (1999):

    G₂ = ν²/(16π²) · w ∏R_i · ∫∫ β_A β_B / (m d l) · e^{−jk(m + d + l)} dz₁ dz₂,      ν = π/θ_W = 2/3

with m, d, l the distances source → point z₁ on edge A → point z₂ on edge B → receiver, and

    β(θ_S, θ_R, x) = Σ_{a,c = ±1} sin(ν(π + aθ_S + cθ_R)) / ( cosh(ν η) − cos(ν(π + aθ_S + cθ_R)) ),      η = arcosh x
    x_A = (m d + (z₁ − z_S)(z₁ − z₂)) / (r_S d₀),      x_B = (d l + (z₂ − z₁)(z₂ − z_R)) / (d₀ r_R)

(r_S, d₀, r_R: plan distances). When the middle leg runs along the face the two corners share, the pair gets weight
1/2. The integral is summed on a grid of step Δ = c/(`btm_ppw` f_max) over ±`btm_span` around the stationary points
with a cosine taper on the outer 20 %; when the span is within 10⁻⁶ of a whole number (one or more) of steps, the grid
is moved by half a step so that no point falls on a stationary point. The contributions are binned in time with step
1/(32 f_max) and linear interpolation, Fourier transformed, and divided by the interpolation loss sinc²(f Δt). Points
arriving later than the cut length plus `btm_margin` are skipped.

**Near a shadow or reflection boundary.** Let φ be the distance of ν(π + aθ_S + cθ_R) to the nearest multiple of 2π,
zero on a boundary of the edge. The term peaks along the line x = 1, on which the path runs straight across the edge:

    x_A = 1:  v = u (r_S + d₀)/r_S,      x_B = 1:  v = u r_R/(r_R + d₀)

with u, v the distances of z₁, z₂ from the stationary points. Along z₂ the peak is φ d₀/ν wide for edge A and
φ d₀ r_R/(ν(d₀ + r_R)) for edge B: a fraction of a millimetre when the face between the corners is short and the source
or the receiver lies close to its extension. The uniform grid misses such a peak or hits it by chance. For every z₁
the points z₂ are therefore the uniform grid and, around each of the two lines, points whose distance grows from 1/16
of the peak width in steps 1.15 times larger each, up to Δ; the merged points have midpoint weights. Pairs whose
peaks are wider than 8 Δ keep the uniform grid. Near the lines

    x − 1 = (p b − q a)² / ((P Q + a b + p q) p q),      P² = p² + a²,  Q² = q² + b²

(p, q the plan lengths of the two legs of the edge and a, b the rises along them) and cosh(νη) − cos ψ = 2
sinh²(νη/2) + 2 sin²(ψ/2) keep the digits that single precision would lose. The integral over a peak does not depend
on its width, so φ is not taken below 10⁻⁵ rad. A term whose boundary passes within 10⁻⁷ m of the edge is dropped,
the mean of its two sides.

Check: a rigid room spans 0.2-12.2 m in x and y and is 2.5 m high; a wall along y = 6.0-6.2 m runs from its left wall
to x = 6.0 m. The source is at (3, 9, 1.4) m and the receivers are at (6.0 + δ, 3, 1.2) m, on both sides of the
boundary x = 6.0 m that the two edges of the wall end share (`fast`, `lmax` = 8 m). At 500, 1000 and 1700 Hz the
magnitude of the whole transfer function with the default `btm_ppw` = 8.5 is within 0.02 dB of that with
`btm_ppw` = 34 for |δ| from 1 mm to 1.5 m, in double and in single precision.

## Third-order diffraction

A far corner C followed (or preceded) by a close pair (Ca, Cb) along their shared face: UTD at C times the
second-order BTM of the pair, in which the wave diffracted at C is replaced by a point source on the unfolded path.
The spreading is corrected by √((s_in + s_out)/(s_in s_out)) (s_in, s_out: the 3D legs at C), and the path has
weight 1/2 when the pair's leg runs along the face both corners share, and another 1/2 when the leg to C also runs
along a shared face. The close pair is a wall end or one jamb of a door (two corners sharing a face); with
`third_order_pairs="close"` it may also be two corners without a shared face joined by a free leg shorter than
`third_order_far`, such as the two jambs of one door. A reflection close to the end of a wall is completed by the
diffraction at that end; when the path then bends at two more corners, that completion is such a pair followed by
a far corner (or the reverse).

## Fourth-order diffraction

Chains of four corners made of close pairs P (as in third order) and far corners C: P P (two doors), P C C, C P C and
C C P, every leg between two units at least `third_order_far` long. The first pair of the chain is integrated by
second-order BTM on the unfolded legs; each far corner enters by its UTD coefficient with the spreading correction of
third order, its legs being the unfolded path to the end of the chain on one side and the leg to the next unit on the
other; a second pair enters by its own second-order BTM transfer function from the first pair's far corner to the
receiver, divided by the free field over the same legs. In the ray limit this is the exact cascade. A chain that
more than one pattern describes is kept once, in the reading whose pair legs are shortest. The search is bounded by
the shortest free paths from the source and to the receiver to every corner (`Geometry.corner_distances`).

The shortest geometric path can fall outside these patterns. Check `Room.first_arrival` for
`modelled=False`. With `close_triples=True`, a fourth-order path can also combine three close
corners with a distant corner. Floor and ceiling images of that path can reinforce or cancel its
first arrival, so recovering the arrival time alone does not guarantee an accurate early level.

## Three close corners: third-order BTM

When three corners follow each other closer than `third_order_far` (down a one-cell slit and around the end of its
wall, for example), neither corner can be read as far, and UTD at the middle one fails. Such chains are integrated as
a whole (`close_triples`):

    G₃ = −ν³/(64π³) · w ∏R_i · ∫∫∫ β_A β_B β_C / (m d e l) · e^{−jk(m + d + e + l)} dz₁ dz₂ dz₃

with e the distance from z₂ on edge B to z₃ on edge C, β_B evaluated with x_B = (d e + (z₂ − z₁)(z₂ − z₃))/(d₀ e₀),
and each leg between two corners along a face they share weighted 1/2. The taper, binning and cut are those of
the second-order integral. z₂ runs over the uniform grid, and for every z₂ the points z₁ and z₃ are refined around
the lines x_A = 1 and x_C = 1. With `fourth_order` a far corner before or after
the three enters by its UTD coefficient as in third order. The integral costs N³ instead of N² points per path
(N ≈ 150 with the "fast" span and grid). For this cost and a mixed result deep in the shadow (fewer arrays off by
more than 3 dB, a larger largest error; [validation](validation.md#random-floor-plans)) the presets leave it off.

## Absorbing faces

**Malyuzhinets correction of the UTD.** Luebbers' heuristic (1984), R_0 and R_n as the plane-wave reflection
coefficients of the faces, overestimates the field diffracted into the shadow of a 3π/2 wedge with absorbing faces.
The exact far-field coefficient of the impedance wedge (Malyuzhinets 1958) in the form of Tiberio, Pelosi and Manara
(1985) multiplies the four cotangent terms by two factors T₁, T₂. The package adds to the bracket

    Δ(φ, φ') = [T₁ (c(π − β⁻) + c(π − β⁺)) + T₂ (c(π + β⁻) + c(π + β⁺))]
             − [c(π − β⁻) + c(π + β⁻) + R_0 c(π − β⁺) + R_n c(π + β⁺)],         c(x) = cot(x/2n)

    T₁ = W(φ − Φ − π)/W(φ' − Φ),  T₂ = W(φ − Φ + π)/W(φ' − Φ),  W(a) = q(a + Φ; t_n) q(a − Φ; t_0),  Φ = 3π/4
    q(x; t) = ψ(x + π/2 − t) ψ(x − π/2 + t) / (ψ(x + π/2) ψ(x − π/2)),       sin t = η' = 1/(ξ sin β)

with ψ the Malyuzhinets function of half-angle Φ. Both brackets have the same residues on the shadow and reflection
boundaries, so Δ is finite and frequency independent. It is tabulated on a 1° grid of (φ, φ') for η' up to 0.95 and
the three face combinations (both faces, face 0 only, face n only) and interpolated linearly (`impedance.py`; the
table ships with the package); steeper paths (η' above 0.95) take its last value. The BTM terms of absorbing edges
are multiplied term by term by the same T₁ (terms with −θ_R) and T₂ (terms with +θ_R), faded out within about 10° of
the incident shadow boundary, where the edge field is half the incident wave whatever the faces. T₁ and T₂ are
tabulated as products with their cotangent sums; near the reflection boundary of face 0 the product (T₁ − 1)(c(π −
β⁻) + c(π − β⁺)) is itself singular, like (R_0 − 1) c(π − β⁺), so the table holds its regular part and the singular
term is added back exactly.

**Face weights.** A wedge face that is short (a 0.2 m jamb or wall end) or seen at grazing incidence acts as a
rigid face: the exact coefficient assumes infinitely long faces. Each face gets one weight from the spherical-wave
boundary loss factor of outdoor sound propagation (e.g. Attenborough, Li and Horoshenkov 2007),

    W = clip(|1 − F(w)|, 0, 1),      F(w) = 1 + j√π w e^{−w²} erfc(−jw),      w = √(jkd/2) (cos θ + 1/ξ),

at 550 Hz, with d the face length (at most the leg on that side) and θ the incidence angle from the source or the
receiver side (the smaller weight counts). A face along which a leg runs exactly, or on which the source or receiver
lies, has W = 0. The reflection factors become R = 1 + W (R_plane − 1), the correction Δ is mixed bilinearly over the
four face states (W₀W_n Δ(both) + W₀(1 − W_n) Δ(face 0) + (1 − W₀)W_n Δ(face n)), and the BTM factors T are mixed
the same way, so that single, double and third-order terms treat each face alike.

## Diffuse tail

**Envelope.** The late energy density w(x, y, t) on the free cells, extruded over the height H, follows the
diffusion equation of room acoustics (Valeau, Picaut and Hodgson 2006)

    ∂w/∂t = D ∇²w − (2h/H) w,      D = λc/3,      λ = 4V/S,

with the exchange coefficient of Jing and Xiang (2008), h = cα/(2(2 − α)), as the flux −D ∂w/∂n = h w through
every free/solid cell edge and as a volume sink 2h/H for the floor and ceiling. α is the random-incidence (Paris)
absorption of ξ, α = ∫₀^{π/2} (1 − R(cos θ)²) sin 2θ dθ. The scheme is explicit (time step 0.2 Δx²/D, or shorter
if in one step the exchange and the losses of some cell would take more than its energy: strong absorption, a low
ceiling or large cells) with a unit energy pulse in the source cell. The energy density of the impulse response is
|h|² = 4πc w, scaled by −2.3 dB with the time axis stretched by 1.1, two constants fitted to FDTD (see
validation.md).

**Noise.** K = 256 plane waves from directions uniform on the sphere, each an independent white noise; microphone m
receives Σ_k n_k(t − u_k·r_m/c)/√K (fractional delays in the frequency domain), so that the coherence of a
microphone pair at distance d is sin(kd)/(kd), as in a diffuse field (Cook et al. 1955). All microphones of one
call, of every array, hear the same plane waves. The noise is scaled by √(|h|²/f_s) and faded in with a raised cosine
from `t_join` over `fade`.

## Impulse responses

`Room.rir` evaluates G on the FFT grid of twice the requested length (so that late contributions do not wrap
around), applies zero-phase raised-cosine tapers below `fmin` and over the top 10 % below `fmax`, and takes the
inverse FFT. A direct path of length L becomes a band-limited pulse of spectrum 1/L (its sampled peak is lower).

## References

- J. B. Allen and D. A. Berkley, "Image method for efficiently simulating small-room acoustics," J. Acoust. Soc. Am.
  65(4), 943-950 (1979).
- J. Borish, "Extension of the image model to arbitrary polyhedra," J. Acoust. Soc. Am. 75(6), 1827-1836 (1984).
- R. G. Kouyoumjian and P. H. Pathak, "A uniform geometrical theory of diffraction for an edge in a perfectly
  conducting surface," Proc. IEEE 62(11), 1448-1461 (1974).
- M. A. Biot and I. Tolstoy, "Formulation of wave propagation in infinite media by normal coordinates with an
  application to diffraction," J. Acoust. Soc. Am. 29(3), 381-391 (1957).
- H. Medwin, "Shadowing by finite noise barriers," J. Acoust. Soc. Am. 69(4), 1060-1064 (1981).
- U. P. Svensson, R. I. Fred and J. Vanderkooy, "An analytic secondary source model of edge diffraction impulse
  responses," J. Acoust. Soc. Am. 106(5), 2331-2344 (1999).
- A. Asheim and U. P. Svensson, "An integral equation formulation for the diffraction from convex plates and
  polyhedra," J. Acoust. Soc. Am. 133(6), 3681-3691 (2013). Used in the validation to check higher-order
  diffraction at a door; not part of the package.
- G. D. Malyuzhinets, "Excitation, reflection and emission of surface waves from a wedge with given face
  impedances," Sov. Phys. Dokl. 3, 752-755 (1958).
- R. Tiberio, G. Pelosi and G. Manara, "A uniform GTD formulation for the diffraction by a wedge with impedance
  faces," IEEE Trans. Antennas Propag. 33(8), 867-873 (1985).
- R. J. Luebbers, "Finite conductivity uniform GTD versus knife edge diffraction in prediction of propagation path
  loss," IEEE Trans. Antennas Propag. 32(1), 70-76 (1984).
- K. Attenborough, K. M. Li and K. Horoshenkov, Predicting Outdoor Sound (Taylor & Francis, 2007).
- V. Valeau, J. Picaut and M. Hodgson, "On the use of a diffusion equation for room-acoustic prediction," J. Acoust.
  Soc. Am. 119(3), 1504-1513 (2006).
- Y. Jing and N. Xiang, "On boundary conditions for the diffusion equation in room-acoustic prediction: Theory,
  simulations, and experiments," J. Acoust. Soc. Am. 123(1), 145-153 (2008).
- R. K. Cook, R. V. Waterhouse, R. D. Berendt, S. Edelman and M. C. Thompson, "Measurement of correlation
  coefficients in reverberant sound fields," J. Acoust. Soc. Am. 27(6), 1072-1077 (1955).
