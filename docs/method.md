# Method

diffractroom searches for paths on the floor plan and evaluates each path in three dimensions.
At each microphone it sums the complex pressures from the paths, including floor and ceiling images.
`Room.transfer` returns this sum at the requested frequencies. `Room.rir` transforms it into a
band-limited impulse response and can add a diffuse tail.

All pressures refer to the free field at 1 m. With the time convention $e^{j\omega t}$, a direct path
of length $L$ has transfer function $G(f) = e^{-jkL}/L$, where $k = 2\pi f/c$.
Each room uses a uniform sound speed $c$ (`sound_speed`, default 343 m/s). It sets the
propagation delay $L/c$, the wavelength used for diffraction integrals and the time scale
of the diffuse tail. The normalized impedance $\xi$ stays fixed when $c$ changes.
With a fixed response duration, the default path length limit can change with $c$.
Set `lmax` in metres to compare the same paths. The limit includes the endpoint.
`Room` allows for rounding in the coordinate transform and the path length. It uses
eight units in the last place at the larger of the room coordinate scale and the limit.
The minimum separation between a point source and a microphone is the grazing
tolerance (0.1 µm) plus the coordinate rounding allowance.

[Path search](#paths) &emsp; [Single diffraction](#single-diffraction-utd) &emsp;
[Double diffraction](#double-diffraction) &emsp; [Diffuse tail](#diffuse-tail) &emsp;
[Impulse responses](#impulse-responses) &emsp; [Moving sources and microphones](#moving-sources-and-microphones)

## Geometry

`Room` takes positions in world coordinates. The grid's positive x axis points at
`room.yaw` radians counterclockwise from world +x. `room.origin` is the world position
of the grid's lower left corner after padding and fitting. `room.to_grid` and
`room.to_world` convert positions in metres and leave height unchanged. Path vertices,
arrival azimuths and directions passed to directivity functions use the world axes.

For wall segments the grid orientation determines where the rasterizer places
corners. A straight wall oblique to both grid axes becomes a staircase, and each
convex step can diffract sound. Aligning the grid with the wall before rasterization
prevents those steps. Changing `yaw` on an existing image rotates its cells together
and retains any steps already in the image.

`Room.from_segments` keeps the world axes by default. With `yaw="auto"` it tries
the wall directions modulo a right angle. For each segment, the shorter of its
two projections onto the grid axes estimates the distance covered by steps.
The selected direction minimizes the sum of those distances. It lies between
−45° inclusive and 45° exclusive. The grid anchor and cell size stay fixed.
An oblique partition can still form steps, and the rasterized walls can narrow
a door. Check `room.route_clearance` before using the plan for a moving array.

`Room.from_segments` widens each centre line by the specified thickness, with
a minimum of one cell. Applying it to both faces of a solid wall can narrow an
opening. `Room.from_wall_outlines` instead fills cells whose centres lie inside
the section. Each array describes a solid with closed loops of matching endpoints.
Nested loops make holes. Separate arrays are combined by union. A narrow section
can vanish between cell centres. If a whole solid disappears, the loader raises
`ValueError`. Check thin partitions on the original mesh as well.

`Room.from_ros_map` uses all three values of the YAML origin. To read the grid
separately, `load_ros_map(path, return_yaw=True)` returns the occupancy grid, cell
size, origin pair and yaw.

`Room.route_clearance` measures the closest approach to a wall along each straight move.
For a 3D trajectory it also checks the floor and ceiling. Contact gives zero clearance,
including a corner that a sound ray can graze. For a rotating array, supply intermediate
poses to approximate the arc of each microphone with straight segments.

On a ROS map, `keep_connected` permits a detour between points.
`keep_route` requires the straight segments between successive points to remain clear.
The loader marks every input pixel touched by a disc of radius `route_radius` moving
along the segments. It rejects any grid alignment that puts a marked pixel in a solid
or partial cell. The radius applies in the horizontal plane. Use `route_clearance` with
3D positions to check the floor and ceiling.

When several routes share a map, the loader checks the union of their swept areas.
It never joins the end of one route to the start of another. The routes may occupy
separate rooms unless `keep_connected` is also set. If `cell` lists several spacings,
the loader tries each distinct spacing from largest to smallest. At each spacing it
tries whole-pixel shifts of the origin in row order, starting at the map origin.

`Room.line_of_sight` checks the direct sound path in the floor plan. It accepts
paired trajectories or one fixed position and an array of positions. With a source
trajectory of shape `(N, 3)` and microphone positions of shape `(N, M, 3)`, pass
`sources[:, None, :]` and `microphones` to get a visibility mask of shape `(N, M)`.

`Room.visibility_intervals` finds when a source and one microphone have a clear direct
path. Both move at constant velocity between successive times. A single position
keeps either device fixed. Omit `times` to space the positions uniformly from 0 to 1.
The method returns pairs of start and end times. It ignores isolated instants of
visibility or obstruction.

Between two poses the horizontal positions $a(t)$ and $b(t)$ are linear in time.
The direct path can change when the segment passes a wall corner $v$. The determinant
of $a(t)-v$ and $b(t)-v$ is at most quadratic in $t$. The solver keeps roots with $v$
between the two points and tests a ray between successive crossings. It samples away
from tangencies. Unlike a single visibility query, the test allows only roundoff at
a wall edge so a near miss cannot turn a brief opening into a longer one.

To preserve a clear line between a source and a microphone at a given instant, add
the two horizontal positions as a separate route with zero radius. Use this only
when the segment has positive clearance. A sound ray can graze a corner that a
route must avoid. Compare the clear intervals on both maps. If a direct path
disappears, add the segment at the midpoint of the lost interval and fit again.
Recheck the entire trajectory
because a different grid origin can block a previously clear path.

With `max_detour`, the loader compares the shortest horizontal paths between each pair
of `keep_connected` positions on the input and candidate grids. It accepts the first
alignment whose paths lengthen by at most `max_detour` metres. If none meets the limit,
the loader raises `ValueError`. The bound applies to path length. A change in the number
or spacing of corners can still affect diffraction. The number of pairs grows
quadratically with the number of distinct positions.

The floor plan is an occupancy grid of square cells (rows along y, columns along x). Walls are vertical and run from
the floor (z = 0) to the ceiling (z = H). Every boundary between a free and a solid cell is part of a wall; collinear
boundaries are merged into straight wall segments whose normal points into the free space. A grid vertex with exactly
one solid cell among its four neighbours is a convex corner: a vertical wedge of exterior angle nπ with n = 3/2. Its
angle φ is measured from one face (face 0) through the free space to the other face (face n) at φ = 3π/2.

A segment is in line of sight when the midpoint of every piece between its crossings with the grid lines lies in a
free cell (a point on a grid line is free when a cell on either side is, so legs along a face are not blocked).

`mesh_first_hit` tests the segment in the original 3D mesh before rasterization.
It counts contact at either endpoint and along a face. For a segment in the plane
of a triangle, clipping against the three edges gives the first contact. A segment
entirely inside a closed object can miss every face. The test gives no transmission
coefficient and does not add paths over furniture to the floor-plan model.

## Paths

All legs are straight in the plan once unfolded by the image method (Allen and Berkley 1979; Borish 1984). The image
tree of a point is pruned: each image must lie behind its wall, within the maximum path length, and the wall must
meet the beam of the previous image through the part of the previous wall it can see. Every candidate is traced back
and its pieces checked for line of sight.

For a source $S$, receiver $R$ and path length limit $L$, a corner $C$ can contribute
only if the horizontal distances satisfy $|S-C|+|C-R|\leq L$. For a two-edge path,
the search also adds the shortest available first and last legs to the straight
distance between the corners. If this sum exceeds $L$, it skips the image search
between them. Moving the receiver can bring new corners within the limit.

| kind | path | parameters |
|---|---|---|
| specular | S → walls* → R | `max_reflections` |
| single diffraction | S → walls* → C → walls* → R | `diffraction_reflections` per leg |
| double diffraction | S → walls* → Ca → walls* → Cb → walls* → R | as above; Ca = Cb needs a wall in between |
| third order | S → C0 → Ca → Cb → R or S → Ca → Cb → C2 → R | (Ca, Cb) share a face (with `third_order_pairs="close"` also: closer than `third_order_far`, free leg); leg to the far corner ≥ `third_order_far`; `third_order_reflections` per leg |
| fourth order (`fourth_order`) | pairs P and far corners C in the orders P P, P C C, C P C, C C P | as third order; every leg between two units ≥ `third_order_far` |
| shortest path with five bends (`shortest_fifth`) | two pairs and one single corner | one shortest path per receiver, without wall reflections in the plan |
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

## Source directivity

`source_directivity(directions, freqs)` receives two NumPy arrays. Each row of
`directions` is a unit vector from the source along the first leg in world coordinates.
`freqs` contains the frequencies in Hz for the current block. For $N$ directions and
$F$ frequencies, return a scalar or finite real or complex pressure gains of shape
`(N,)`, `(N, 1)`, `(1, F)` or `(N, F)`. A one-dimensional result always indexes directions.

The model weights each path before adding its complex pressure to the total. A wall
reflection changes the horizontal departure direction. Each floor or ceiling image
sets its own elevation, with the vertical direction reversed for an odd number of
reflections. For a finite edge integral the model uses the direction of the shortest
path through the edges for that image. A narrow beam can vary over the integration
points, which this approximation omits. The diffuse tail is unchanged.

`Auralizer` uses the same pattern for all sources. Keep it fixed while reusing cached
responses. A zero gain can silence a path without changing its geometric arrival time.

## Single diffraction (UTD)

The uniform theory of diffraction (UTD) follows Kouyoumjian and Pathak (1974) for hard faces and spherical incidence.
For a corner at plan distances r_s and r_r from the
(unfolded) source and receiver, the diffraction point lies on the edge where the unfolded path is straight; s' and s
are the 3D legs, β₀ the angle between the legs and the edge (sin β₀ = (r_s + r_r)/√((r_s + r_r)² + Δz²)), and

    G = w ∏R_i · D(φ, φ'; L) · e^{−jk(s + s')} / √(s s' (s + s')),       L = s s' sin²β₀ / (s + s')

    D = −e^{−jπ/4} / (2n √(2πk) sin β₀) · [ C(π + β⁻) + C(π − β⁻) + R_n C(π + β⁺) + R_0 C(π − β⁺) + Δ ]

    C(π ± β) = cot((π ± β)/2n) F(kL a^±(β)),      β^∓ = φ ∓ φ',      a^±(β) = 2 cos²((2πnN^± − β)/2)

N^± is the integer that most nearly satisfies 2πnN^± − β = ±π, and F is the transition function

    F(X) = 2j √X e^{jX} ∫_{√X}^∞ e^{−jτ²} dτ,

evaluated through Fresnel integrals (tabulated in log X for the vectorized code, relative error about 10⁻⁸).
At a shadow or reflection boundary the product uses the expansion below when the cotangent
argument is within 10⁻⁶ of a multiple of π or the ray is within 10⁻⁷ m of the edge.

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

The Numba CPU kernel computes path lengths and amplitudes for a row of second-edge
points together. It then adds them to the time bins in order, since several points
can contribute to the same bin.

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

## Shortest path with five bends

`shortest_fifth=True` adds one path when the shortest route to a microphone turns at five
corners. The search can return a different route for each microphone. If several routes
tie, it keeps the one returned by `Geometry.shortest_path`. The option requires BTM and
is off in all presets.

The approximation divides the five corners into two disjoint pairs and one single corner.
It minimizes the sum of distances within the pairs and averages tied partitions. Each pair
uses the second-order BTM integral. The single corner uses UTD. Each calculation uses the
accumulated incoming distance and the distance to the next corner or receiver. The factors
are relative to free propagation over those distances. A shared face contributes a factor
of one half, including when it connects two groups.

For each floor or ceiling image within `lmax`, the model averages the two complex responses
obtained by traversing the path in opposite directions. The length limit applies to the
image path. Each pair integrates over its own `btm_span` without a further length cut.
The result is an approximation to fifth-order diffraction. It omits alternative five-bend
routes and five-bend paths with wall reflections. If an endpoint moves across a shadow
boundary and the shortest path changes from five bends to four or six, the entire
`d5` term disappears. The transfer function can change abruptly even when the path
length changes smoothly.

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

### Spherical reflections

With `wall_reflection="spherical"`, the Weyl–van der Pol approximation gives the
reflection coefficient of a spherical wave at a locally reacting plane. For the
$e^{-jkL}$ convention, the coefficient is

$$
Q = R + (1-R) F(w)^*, \qquad
w = \sqrt{jkL/2}\,(\cos\theta+1/\xi).
$$

Here $R$ is the plane-wave coefficient, $L$ is the unfolded path length and the
asterisk denotes complex conjugation. The model evaluates $Q$ at each frequency.
For multiple wall reflections it uses the same total length for every factor.

At one edge the two legs have lengths $s_1$ and $s_2$. For each face, let $c_1$
and $c_2$ be the absolute direction cosines of the legs with respect to its normal.
The reflection terms in the diffraction coefficient use

$$
\cos\theta = \frac{s_1 c_1 + s_2 c_2}{s_1+s_2}.
$$

At the reflection boundary both cosines equal the incidence cosine of the
specular path. The two contributions then use the same $Q$. The regular
correction averages $\Delta$ in both directions and uses the smaller face
weight of the two legs, including along the extension of a wall.

This extension to a wedge is an approximation. It applies to vertical walls on
specular paths and paths with one diffracting edge. Floor and ceiling reflections,
higher diffraction orders and the diffuse tail keep their default models.

## Diffuse tail

Only cells connected to the source through open edges contribute to the volume V and surface
area S. A corner contact does not connect two rooms. A microphone in a separate room receives
no diffuse energy. An array shares the envelope at its centre if the centre is clear of walls
and both the centre and every microphone can reach the source. Otherwise each microphone
samples its own envelope.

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

### Clarity

`diffractroom.tail.clarity(e, dt, arrival=t)` compares the energy in the first 50 ms after
the sound arrives with the energy in the rest of the recording. The result is C50 in dB.
Set `early=0.08` for C80. Pass squared samples of one channel, filtered to the band of interest.
Both the sample interval `dt` and the arrival time `t` are in seconds.

Use the time of the first arrival in the recording. Use zero only if the response starts
at that arrival. Samples before `t` are excluded. The sample at the split belongs to the late
interval. If either interval has no energy, the result is NaN. Truncating the decay raises
the ratio, so use recordings long enough to capture the tail.

### Decay time

Use the energy of one channel. For an impulse response, filter it to the frequency band of
interest before squaring the samples. Set `dt` to the sampling interval in seconds.

`diffractroom.tail.decay_fit(e, dt, start, stop)` integrates the energy backwards from the
end of the recording, then fits a straight line in decibels between `start` and `stop`
in seconds. Pass the full recording for each fit so that later energy contributes to both.
The result contains `slope` in dB/s, `decay_time` in seconds for a 60 dB drop, and `r_squared`.
The function returns `None` if the interval has fewer than three samples, the level stays flat
or the integrated energy reaches zero. It does not subtract background noise.

`diffractroom.tail.schroeder_t20(e, dt, t_from)` fits the part of the same curve between
5 and 25 dB below its level at `t_from`. This interval can shift across two decay rates
as a door opens. Use the same time intervals across recordings to compare the slopes directly.

## Impulse responses

`Room.rir` uses an FFT at least twice the requested length. The padding covers the path length limit,
height images and edge integration delays. The early response and the diffuse plane waves use the same
zero-phase raised-cosine tapers below `fmin` and over the top 10 % below `fmax`. The tail envelope and
fade follow the filtering, so some energy can extend outside the band. A direct path of length L becomes
a band-limited pulse of spectrum 1/L (its sampled peak is lower).

## Moving sources and microphones

`Auralizer.step(n)` uses overlap-save convolution with the previous input samples. When the response
changes, it filters the same input with both responses and fades between the outputs over one block.
For sample $i$ in the block, starting at zero, the new output has weight $(i+0.5)/n$.

**Small moves.** The renderer checks the segment from each previous position to its new
position before reusing a response within `tol`. A wall across a segment, a change in
direct visibility or a close pass by the source requires an update. For a close pass,
the minimum source-to-microphone distance along the segment is at most half the
relative displacement. The renderer also skips interpolation along such a segment.
In background mode, the previous response can still play until the update finishes.
The transition then lasts one block.

**Grid limits.** A microphone at the source has no finite direct pressure in this model.
Grid samples at that position are excluded. If the interpolation region comes within half
a grid step of the source or crosses a contact between diagonally touching rooms, the renderer tries a
smaller set of neighbours. When that fails it skips grid interpolation. Near the source,
compare the result with `Room.rir` at the requested position.

**Known route.** For each microphone, the renderer shifts the two impulse responses to a common
first arrival before mixing them. It interpolates the arrival delay by distance along the segment.
It splits the route at turns and wall extensions. With `split_on_visibility=True`, it also
keeps both supplied poses around a change in direct or wall-reflected paths. A change between
two samples can go undetected. Changes confined to diffraction do not split the route.

When both devices move, `preload_source_route` pairs each source position with an
array pose. Interpolation requires a common fraction of the segment for the source and
every microphone. The longest displacement must fit within `tol`. The renderer uses
neighbours from the last paired route for that source while both responses remain cached.

**Response grid.** The renderer interpolates the impulse response samples along x, y and z.
The default uses linear weights. Cubic interpolation uses four equally spaced points per axis
where available. An axis of three equally spaced points uses a quadratic. Irregular spacing or
an invalid neighbour can reduce the interpolation to linear. A cell with an invalid endpoint
cannot supply a response. With `method="quintic"`, a centred six-point Lagrange polynomial
replaces the cubic on axes with three equally spaced points on either side of the query.
The renderer uses the cubic rules when either outer point is unavailable. In three dimensions
the six-point rule can read 216 responses per microphone.

`ResponseGrid` applies the same weights to measured responses. It maps each combination of
coordinates to the corresponding row of the input array, so the rows can be in any order.
The grid shares the array. Keep it unchanged while sampling. With single-precision coordinates,
the sampler allows for rounding at recorded positions and when checking equal spacing.
On irregular axes it uses linear weights wherever the required evenly spaced neighbours
are missing. `ResponseGrid.sample` operates on each time sample separately.

**First arrivals in measured responses.** `ResponseGrid.sample_aligned` uses the
source position, sampling rate and speed of sound to align the first arrivals.
Without a room it assumes clear paths. Pass `room=room` to use the shortest path
around walls to the target and to each microphone with nonzero weight. The room
supplies the speed of sound unless you set `sound_speed`. If the target and all
its neighbours are unreachable, the sampler uses ordinary interpolation.
Mixing reachable and unreachable positions raises `ValueError`. Keep separate
grids for regions divided by a wall.

For a target path length $d$ and a recorded path length $d_i$, the sampler reads the recorded
response at $t + (d_i-d)/c$. It uses a 33-tap Kaiser-windowed sinc for fractional delays
and extends recordings with zeros. The output window is centred at $d/c$ plus
`time_offset`, the common recording delay in seconds. The default `half_width` is
2 ms. Within 1 ms of the centre the sampler uses the aligned arrivals. From 1 to
2 ms a raised cosine fades out their contribution.

For closely spaced microphones the same window removes the original arrivals
from the ordinary interpolation. If a recorded arrival falls in the taper,
the removal window moves towards that arrival. Once the delay difference reaches
`half_width` the window is centred on the recorded arrival. This keeps the
original arrival from appearing twice. Reflections within a selected window
can also shift. Check the result against recordings at intermediate positions.

For large errors near a corner, compare `Room.rir` at adjacent positions before interpolating.
A reflection can enter or leave the path set as the source moves. Check the reflection orders
on the diffraction legs and repeat with a longer `lmax`. This limit selects paths. The frequency
tapers in `Room.rir` have zero phase, so a change in the path set can affect samples before
`lmax / room.sound_speed`. Compare both waveform and energy over the same interval.

**Moving window.** With `window`, the initial grid covers the current source or all microphones.
With `lookahead`, it also covers those positions translated by the specified displacement.
The window size stays fixed. Only the initial placement uses this displacement.
The renderer estimates the time to the boundary from successive positions and the audio block
duration. It estimates preparation time from recent calls to `Room.rir` and the number of new
positions or rows. A worker copies overlapping responses and prepares the samples needed at the
predicted crossing first. If motion takes the source or array beyond both windows, the worker
prepares a new window around the current positions. A pending playback request takes priority
over filling that window. The worker can reuse the playback response when the source position
and all microphone positions match the requested batch in channel order. While a response is
being computed, a newer request can replace one that has yet to start.
If the centred cubic needs a sample still in progress, the renderer
can use four points with the query in the outer interval. It never extrapolates beyond the grid.

Interpolation requires one end of the path to stay fixed and excludes the diffuse tail.
If the target response is late, playback normally keeps the previous response. For a source
or a single microphone moving along one grid axis, it can advance to the last grid line before
the target. This requires a ready response within `tol` and a clear segment from the previous
position to the target.

`response(name)` reports the positions used in the last nonempty block. Its `position_error`
is the largest Euclidean distance in metres between a source or microphone and its requested
position in that block. During a fade, `previous=True` measures the outgoing response against
the same target. To isolate interpolation error, compare the response with `Room.rir` at the
applied positions. To include the effect of motion, use the requested positions instead.
See [playback options](../examples/README.md#moving-sources-and-arrays).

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
