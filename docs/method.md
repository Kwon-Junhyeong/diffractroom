# Method

diffractroom searches for paths on the floor plan and evaluates each path in three dimensions.
At each microphone it sums the complex pressures from the paths, including floor and ceiling images.
`Room.transfer` returns this sum at the requested frequencies. `Room.rir` transforms it into a
band-limited impulse response and can add a diffuse tail.

Use caution near a row of closely spaced obstacles. Even with a clear direct
path, the diffracted waves can interfere with it. At wavelengths comparable
to the obstacle spacing, increasing the diffraction order alone may leave
large errors in the predicted pressure.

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

The earliest path can pass more than one edge, even in a single doorway. In these four
rooms, `first_arrival` returns `d1` through `d4` according to the number of edges along
the orange path.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="fig/diffraction_paths_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="fig/diffraction_paths_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="fig/diffraction_paths_dark.png">
    <img alt="Four first arrivals around a corner, through one doorway, through two doorways and around staggered walls. The paths encounter one to four edges." src="fig/diffraction_paths.png" width="850">
  </picture>
</p>

Unfolding the reflections by the image method makes each leg straight in plan
(Allen and Berkley 1979, Borish 1984). Each image must lie behind its wall and
within the path length limit. The visible part of a wall bounds the beam from
its image to the next wall. If the beam touches just one endpoint, the search
keeps that point so a path can reflect at two successive wall ends. The solver
traces each candidate back and checks every segment for line of sight.

For a source $S$, receiver $R$ and path length limit $L$, a corner $C$ can contribute
only if the horizontal distances satisfy $|S-C|+|C-R|\leq L$. For a two-edge path,
the search also adds the shortest available first and last legs to the straight
distance between the corners. If this sum exceeds $L$, it skips the image search
between them. Otherwise the middle leg can use only the length left after
the first and last legs. For a group of microphones, the search bounds the
last leg from below by the distance to the group centre minus its radius,
or zero if the corner lies inside the group. Moving the receiver can bring
new corners within the limit.

| kind | path | parameters |
|---|---|---|
| specular | S → walls* → R | `max_reflections` |
| single diffraction | S → walls* → C → walls* → R | `diffraction_reflections` per leg |
| double diffraction | S → walls* → Ca → walls* → Cb → walls* → R | as above; Ca = Cb needs a wall in between |
| third order | S → C0 → Ca → Cb → R or S → Ca → Cb → C2 → R | Ca and Cb share a face. The close and relative settings also admit direct links shorter than `third_order_far`. See [spacing](#relative-spacing). |
| fourth order (`fourth_order`) | pairs P and far corners C in the orders P P, P C C, C P C, C C P | Same pair rule as third order. Both orders limit wall reflections per leg to `third_order_reflections`. |
| shortest path with five bends (`shortest_fifth`) | two pairs and one single corner | one shortest path per receiver, without wall reflections in the plan |
| three close corners (`close_triples`) | S → Ca → Cb → Cc → R; with `fourth_order` also a far corner before or after (C T, T C) | both links free and shorter than `third_order_far` |

A wedge coefficient already includes reflections at its two faces. The path search
excludes those reflections immediately before and after the edge.

With `shortest_only=True`, the model tests the ordered corners of one shortest
route against the same diffraction rules. Each leg in the plan is straight.
The model applies the same height images and diffraction formulas as in
the full search. The integration grid can differ because the narrowest
peak among the paths at a microphone sets the refinement depth.

### Relative spacing

By default the gap between a pair and an adjacent corner, between two pairs,
or between two isolated corners must be at least `third_order_far`. Lengths
are measured in the floor plan. Set `third_order_pairs="relative"` to allow
two exceptions for a gap without wall reflections.

- For a pair and a single corner, the gap can be shorter than the threshold
  if it exceeds the distance between the paired edges. At fourth order this
  applies to a pair at either end of the path. The link between the two
  remaining corners must still meet the threshold. With `third_order=True`
  and `close_triples=True`, the three-edge integral takes precedence.
- For two pairs at fourth order, the gap must exceed both within-pair distances
  if it falls below the threshold.

Wall reflections on other legs still follow the usual limits. The rule changes
which paths enter the sum. It does not change the diffraction coefficients.

### Reflections at a wedge

With `match_reflection_order=True`, `max_reflections` limits the total number of wall
reflections on a path with one or two edges. Each reflected term in a wedge coefficient
uses one reflection. For two edges, write each coefficient as a direct part $D$ and a
reflected part $R$. With one reflection left after counting the walls on all three
legs, the product is $D_a(D_b + R_b) + R_a D_b$. With none left, only $D_a D_b$
contributes. The second-order integral evaluates these terms on the same grid.
The [shared-face UTD product](#double-diffraction) accounts for coincident terms separately.
Floor and ceiling images and paths with three or more edges keep their own limits.

For an impedance wedge, the two terms of the Biot–Tolstoy–Medwin (BTM)
coefficient that share a face factor can be large and opposite in sign near
the extension of a face. The model keeps their regular impedance correction
in $D$. It computes $R$ from the plane-wave reflection coefficient at each
face, using the mean of the incoming and outgoing incidence cosines weighted
by leg length. The face weights and shadow-boundary taper also apply to $R$.

The solver obtains incidence angles from the unfolded direction and the wall
normals. This avoids dividing by the distance between two nearly coincident
reflection points.

A reflection at the end of a wall and a leg through a corner count with weight 1/2 when the line passes within 10⁻⁷
m of the wall end or corner. Farther on the solid side the leg is blocked. Such a path lies on a shadow or reflection
boundary, where the geometrical field is half its value, and the diffraction term supplies the rest. In a concave
corner, which does not diffract, a line through the corner keeps one of the two orders of its walls, as a line beside
the corner does.

**Floor and ceiling.** Rigid or absorbing horizontal planes at z = 0 and z = H are unfolded into images of the source
at heights 2mH + z_s (2|m| reflections) and 2mH − z_s (|2m − 1| reflections), up to 2 `floor_ceiling_order` + 1
reflections. Walls are vertical, so each plan path combines with every image; the 3D length is √(L_plan² + Δz²) and
every leg keeps the slope of the unfolded path. Order 0 keeps the source and its first
image in each plane. With `floor_ceiling_order=None` only the source height enters the calculation.

Vertical reflections alternate between the floor and ceiling. An even number gives equal counts.
For an odd number, an image below the floor has one extra floor reflection. An image above
the ceiling has one extra ceiling reflection. Each image includes the product of the two
reflection coefficients raised to their respective counts, also for diffracted paths.

**Reflection coefficients.** Each surface has a real normalized impedance ξ = Z/(ρc). For a locally reacting plane,

    R(cos θ) = (ξ cos θ − 1) / (ξ cos θ + 1)

with θ the angle of incidence in 3D (the in-plane cosine of a wall reflection times the horizontal fraction of the
path). For a wall with a specified impedance the solver uses that value
at every reflection on the segment. Both faces of a diffracting edge share one impedance
in the wedge coefficients. A specular path contributes

    G = w ∏ R_i e^{−jkL} / L.

## Directivity

Both `source_directivity(directions, freqs)` and `receiver_directivity(directions, freqs)`
receive two NumPy arrays. At the source, each row of `directions` points along the first
leg. At the microphone it points back along the last leg, towards the incident sound.
Both are unit vectors in world coordinates.
`freqs` contains the frequencies in Hz for the current block. For $N$ directions and
$F$ frequencies, return a scalar or finite real or complex pressure gains of shape
`(N,)`, `(N, 1)`, `(1, F)` or `(N, F)`. A one-dimensional result always indexes directions.

For a unit axis $u$ and direction $d$, `cardioid` returns the pressure gain
$\alpha + (1-\alpha) u^\top d$. A dipole ($\alpha=0$) reverses polarity
at the rear. Each path contributes its complex pressure multiplied by both gains.
The diffuse tail is unchanged.

The first and last path segments determine the horizontal directions. For
each floor or ceiling image, unfold the path from the source image to the
microphone. At the microphone, look back towards the image. At the source,
reverse the vertical component for an odd number of horizontal reflections.
For diffracted paths the model uses the shortest route through the edges for
each image. A finite edge integral spans other directions. In particular,
a null on the shortest route can suppress a contribution that would remain
if the gains varied over the integration points.

`Auralizer` uses `source_directivity` as the default for simulated sources.
`add_source` can override it for one source. The cache and interpolation grids
distinguish functions by object identity. A zero gain can silence a path without
changing its geometric arrival time. Recorded responses already include the
directivity of the measured source and microphone.

## Screens on a rigid floor

`screen_transfer` uses the Kirchhoff approximation for a thin opaque polygon.
For a vertical rectangle in contact with an infinite rigid floor, the image
construction extends the rectangle below the floor. Its lower edge at the
floor becomes an interior line, with no diffraction from that line.

Write $K(s,r)$ for the complex pressure across the extended screen and
$s'=(s_x,s_y,-s_z)$ for the image of the source. The pressure above the
floor is $K(s,r)+K(s',r)$. This field is even in receiver height, so its
normal derivative vanishes at the floor. A source on the floor and its
image coincide and give twice the pressure of one source. This construction
does not account for panel thickness, transmission or an absorbing floor.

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

**UTD.** In a one-way calculation the distance at the second edge includes
the path to the first. Reversing the path then changes the pressure. The
two-edge model uses a symmetric approximation for every pair evaluated by
UTD, including distant pairs in `hybrid` mode.

Let $x,y,z$ be the unfolded leg lengths, $s=x+y+z$ and $b=\sin\beta$.
For path weight $w$, wall reflection factors $R_i$ and a pair coefficient
$C$, the transfer function is

$$
G = w\left(\prod_i R_i\right)\frac{C e^{-jks}}{\sqrt{xyzs}}.
$$

Evaluate each edge coefficient with the adjacent legs and again with the
path continued through the other edge. The four distance parameters are

$$
L_A=\frac{xyb^2}{x+y},\quad L_B=\frac{yzb^2}{y+z},\quad
L'_A=\frac{x(y+z)b^2}{s},\quad L'_B=\frac{(x+y)zb^2}{s}.
$$

Write $A,A',B,B'$ for the corresponding coefficients. The local clearance
sets the grazing tolerance for both evaluations. The face factors use the
continued lengths $(x,y+z)$ and $(x+y,z)$. With $\rho=\sqrt{ys/((x+y)(y+z))}$,

$$
C=P(A,B)+\frac{\rho}{1-\rho}P(A'-A,B'-B).
$$

The jump at a shadow boundary scales as $\sqrt{L}$. Since
$L_A/L'_A=L_B/L'_B=\rho^2$, crossing the boundary at B leaves the jump of
B multiplied by the continued coefficient $A'$. Reversing the path gives
the same relation at A. Other paths can still enter or leave the calculation
at the same position.

For separate edges $P$ is the ordinary product, subject to the
[reflection limit](#paths). The product changes when the middle leg
runs along a shared face.

The direct and reflected parts coincide on a rigid shared face. To count
the common term once, let $q=1$ for the plane model or $q=Q(0,s)$ for the
spherical model, with zero incidence cosine. Let $D_i$ and $R_i$ denote
the direct and reflected parts of each argument of $P$. With $j$ reflections
left, use

$$
\begin{aligned}
P_0 &= D_A D_B, \\
P_1 &= P_0 + D_A R_B + R_A D_B - qP_0, \\
P_2 &= P_1 + \tfrac12(R_A-qD_A)(R_B-qD_B).
\end{aligned}
$$

Use $P_2$ for two or more reflections or no total limit. For $q=1$ this is
half the ordinary product.

**Shadow boundaries.** A single diffraction path can appear or disappear when
a ray grazes a second edge. Near this boundary the two-edge UTD product uses
the same transition function as the single-edge field. The BTM integral can
give a different jump in pressure.

With `blend_shadow_boundaries=True` in `hybrid` mode, the model measures how
far the two rays at each edge depart from a straight line in the floor plan.
It uses the smaller angle for the pair. Within 1° the pair uses UTD alone.
From 1° to 10°, the complex pressure changes from UTD to BTM with a BTM weight
of $t^2(3-2t)$, where $t$ increases linearly from 0 to 1. Both methods run
in this interval. Beyond 10° the original BTM weight is unchanged.
Only the incident shadow sets the weight. The angle limits are fixed modeling
choices. The switch at `btm_near` and higher orders are unchanged. At the end
of a thin wall, a path through the same edges in reverse order can disappear
at the same position. The resulting jump can increase with blending.
At a doorway the last leg of a two-edge path can also lose visibility
at a third edge. Blending leaves the visibility test unchanged. Check
the path lengths against `lmax` before comparing different door widths.

**Second-order BTM.** In `hybrid` mode, pairs along a shared face and pairs with
a middle leg shorter than `btm_near` use the integral unless blended as above.
With `double_diffraction="btm"` all pairs use the integral. The model follows the
edge-source formulation of Svensson, Fred and Vanderkooy (1999) based on
Biot and Tolstoy (1957) and Medwin (1981).

    G₂ = ν²/(16π²) · w ∏R_i · ∫∫ β_A β_B / (m d l) · e^{−jk(m + d + l)} dz₁ dz₂,      ν = π/θ_W = 2/3

with m, d, l the distances source → point z₁ on edge A → point z₂ on edge B → receiver, and

    β(θ_S, θ_R, x) = Σ_{a,c = ±1} sin(ν(π + aθ_S + cθ_R)) / ( cosh(ν η) − cos(ν(π + aθ_S + cθ_R)) ),      η = arcosh x
    x_A = (m d + (z₁ − z_S)(z₁ − z₂)) / (r_S d₀),      x_B = (d l + (z₂ − z₁)(z₂ − z_R)) / (d₀ r_R)

(r_S, d₀, r_R are plan distances.) A middle leg along a shared face normally gives
the pair weight 1/2. With `match_reflection_order=True` the weight depends on
how many wall reflections remain after the three legs. It is 1 for zero, 2/3
for one and 1/2 for two or more. On a rigid face the direct and reflected
terms at each edge coincide. These weights retain one copy of the direct
term and, when permitted, one copy of its reflection. The model uses the same
weights for impedance faces to preserve the rigid limit.

The grid extends ±`btm_span` from each stationary point. Here f_max is the highest
requested frequency or `btm_grid_hz`, whichever is higher. The step Δ is the smaller
of c/(`btm_ppw` f_max) and `btm_span`/10, so each 20 % cosine taper has at least
two samples. For a span below the geometric tolerance and shorter than half the
nominal step, a midpoint sample carries the integrated taper weight. When the span
is within 10⁻⁶ of a whole number of steps the grid shifts by half a step. The contributions are binned in time with step
1/(32 f_max) and linear interpolation, Fourier transformed, and divided by the interpolation loss sinc²(f Δt). Points
arriving later than the cut length plus `btm_margin` are skipped.

For a pair of edges, a tight length limit can leave no grid points inside the
allowed region. Within one step Δ of that limit, the solver finds the allowed
heights on each edge from the ellipse of constant path length. It integrates
over these intervals with a 16-point Gauss–Legendre rule on each subinterval.
The nodes cluster near the two angular peaks. The solver blends back to the
regular grid between Δ and 2Δ, or as the interval reaches the cosine taper.
This calculation uses PyTorch on the selected device. With a compiled kernel,
the profile reports `"length cutoff"` for this fallback.

For large, uniformly spaced frequency bands, a zoom FFT evaluates the Fourier sum
of the time bins. Bluestein's algorithm expresses the phase product as a
convolution, so the transform needs no full matrix of frequencies by arrival
times. Short or irregular sweeps use direct summation, in blocks when the
matrix would exceed the memory limit.

For each point on the first edge, the Numba CPU kernel builds one row of
quadrature points on the second edge. Height images with the same horizontal
geometry and refinement share that row. The kernel computes path lengths and
amplitudes across the row, then updates the time bins in order because several
points can contribute to one bin.

**Near a shadow or reflection boundary.** Let φ be the distance of ν(π + aθ_S + cθ_R) to the nearest multiple of 2π,
zero on a boundary of the edge. The term peaks along the line x = 1, on which the path runs straight across the edge:

    x_A = 1:  v = u (r_S + d₀)/r_S,      x_B = 1:  v = u r_R/(r_R + d₀)

with u, v the distances of z₁, z₂ from the stationary points. Along z₂ the peak is φ d₀/ν wide for edge A and
φ d₀ r_R/(ν(d₀ + r_R)) for edge B: a fraction of a millimetre when the face between the corners is short and the source
or the receiver lies close to its extension. The uniform grid misses such a peak or hits it by chance. For every z₁
the points z₂ are therefore the uniform grid and, around each of the two lines, points whose distance grows from 1/16
of the peak width in steps 1.15 times larger each, up to Δ; the merged points have midpoint weights. Pairs whose
peaks are wider than 8 Δ keep the uniform grid along z₂.

Two narrow peaks can overlap over less than one step along z₁. Their overlap width
is the sum of the two widths along z₂ divided by the difference between the slopes
above. Where it falls below Δ, the first grid gains points on both sides of u = 0.
For a short source leg the phase along the first line can also vary by more than
π per step. In that case the grid includes points projected from the second edge
by u = v r_S/(r_S + d₀). New points gain weight gradually as the geometry changes.

Near the lines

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

For a corner C before or after a pair (Ca, Cb), the model multiplies the UTD coefficient at C
by the second-order BTM response of the pair. The wave diffracted at C becomes a point source on the unfolded path.
The spreading is corrected by √((s_in + s_out)/(s_in s_out)) (s_in, s_out: the 3D legs at C), and the path has
weight 1/2 when the pair's leg runs along the face both corners share, and another 1/2 when the leg to C also runs
along a shared face. The [pairing rule](#relative-spacing) determines which paths qualify.

## Fourth-order diffraction

Four corners can form two pairs (P P) or a pair and two isolated corners (P C C, C P C or C C P).
The [relative spacing rule](#relative-spacing) admits shorter middle gaps in
P P, P C C and C C P. When several patterns describe the same path, the model
keeps the one with the shortest total length inside pairs. The search uses
distances from the source and receiver to each corner as lower bounds
(`Geometry.corner_distances`).

The model integrates the first pair by second-order BTM on the unfolded legs.
For each isolated corner it uses the UTD coefficient with the spreading
correction of third order. One leg runs to the next group of edges and the
other extends to the end of the chain. For a second pair the model multiplies
by its second-order BTM response from the last corner of the first pair to the
receiver, divided by the free-field response along those legs. Reversing the
path can change the result of this approximation.

For two successive pairs the engine computes both responses in blocks of paths.
The two integrals can use different grids and block sizes. The engine multiplies
the rows that refer to the same path and height image, then adds their contribution
to the receiver. This avoids keeping the response of the second pair at every
frequency for every path. The path list itself still grows with the number of
corners, the reflection order and the path length limit.

The shortest geometric path can fall outside these patterns. Check `Room.first_arrival` for
`modelled=False`. With `third_order=True` and `close_triples=True`, a fourth-order path can also combine three close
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

With `reflected_triples=True`, a path can visit one end of a shared face twice.
For edges A and B, the sequences are A → A → B and A → B → B. A single wall reflection
connects the two visits to the same edge. Its round trip and the shared face must
each be shorter than `third_order_far`. The integral uses the unfolded distance
for the reflected leg. The result contributes to `d3` even when `close_triples` is off.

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
the three face combinations (both faces, face 0 only, face n only). The model uses the same linear interpolation
weights for all three combinations. Paths with η' above 0.95 use the last value. The UTD correction stays in its
stored single precision. Interpolation uses double precision. The first BTM calculation at an absorbing edge
loads a separate table for the pole correction.

The BTM terms of absorbing edges
are multiplied term by term by the same T₁ (terms with −θ_R) and T₂ (terms with +θ_R), faded out within about 10° of
the incident shadow boundary, where the edge field is half the incident wave whatever the faces. T₁ and T₂ are
tabulated as products with their cotangent sums; near the reflection boundary of face 0 the product (T₁ − 1)(c(π −
β⁻) + c(π − β⁺)) is itself singular, like (R_0 − 1) c(π − β⁺), so the table holds its regular part and the singular
term is added back exactly. The cotangent sums can vanish on the extension of
a face. Near that line, the outgoing angle stays on its original side at a distance
of at least the smaller of $10^{-4}$ rad and 1% of the angular distance to the nearest
shadow or reflection boundary. Angles within $10^{-7}$ rad of a boundary stay fixed.
In two- and three-edge integrals the same rule applies to the incoming angle.

For two- and three-edge integrals the model averages the four angular factors in $\beta$ over both
propagation directions and both choices of reference face before integration.
Reversing propagation exchanges the two angle differences. Changing the reference
face reverses both signs. The angular factors are reciprocal, but exchanging
the inner and outer integration grids can still change the result slightly.
For three edges the middle grid is centred on the shortest path. The two
outer grids exchange roles when source and receiver are swapped.
Paths that combine a pair integral with a distant edge still use directional
factors and need not be reciprocal.

**Face weights.** A wedge face that is short (a 0.2 m jamb or wall end) or seen at grazing incidence acts as a
rigid face: the exact coefficient assumes infinitely long faces. Each face gets one weight from the spherical-wave
boundary loss factor of outdoor sound propagation (e.g. Attenborough, Li and Horoshenkov 2007),

    W = clip(|1 − F(w)|, 0, 1),      F(w) = 1 + j√π w e^{−w²} erfc(−jw),      w = √(jkd/2) (cos θ + 1/ξ),

at 550 Hz, with d the face length (at most the leg on that side) and θ the incidence angle from the source or the
receiver side (the smaller weight counts). A face along which a leg runs exactly, or on which the source or receiver
lies, has W = 0. The reflection factors become R = 1 + W (R_plane − 1), the correction Δ is mixed bilinearly over the
four face states (W₀W_n Δ(both) + W₀(1 − W_n) Δ(face 0) + (1 − W₀)W_n Δ(face n)), and the BTM factors T are mixed
the same way.

In the second-order BTM integral, a leg that passes beyond the extension of
a face stops limiting its weight gradually over 10°. The weight also falls
to zero as either leg approaches grazing incidence along the face.
At a shadow boundary the single-edge UTD field and the two-edge integral
can still differ enough to produce a level change during motion.

### Single diffraction at a wall end

For single diffraction and each edge of a UTD pair, the model uses both
legs even along the extension of a face. It averages the regular correction
over the two propagation directions and both choices of reference face. The correction fades to zero at the incident
shadow boundary with the same 10° taper as the BTM factors.

At a reflection boundary the specular path appears or disappears. Its change
in pressure cancels the jump in the reflected term of the edge coefficient
when both use the same reflection factor. Near the boundary the plane-wave
model uses the length-weighted incidence cosine $c$. Away from the boundary
it averages the reflection coefficients of the two legs, as in the regular
correction.

Let $u$ and $v$ be the two plan angles measured from that face, $s_1$ and
$s_2$ the leg lengths, $b=\sin\beta_0$ and $l$ the face length. Define
$h=b s_1 s_2/(s_1+s_2)$. The model estimates the distance $d$ to the
reflection boundary and limits the width $B$ of the correction on long
walls. The angular limit uses the distance to the incident shadow boundary
plus the 10° taper.

$$
d=h\lvert u+v-\pi\rvert,\qquad
B=\min\left(\frac{lc}{b},h\left(\left\lvert\pi-\lvert u-v\rvert\right\rvert+\frac{\pi}{18}\right)\right).
$$

If both ends diffract and $u+v<\pi$, use the projections $x=b s_1\cos u$
and $y=b s_2\cos v$ measured along the face from the current edge. When
the projections lie beyond opposite ends, $a$ is the smaller clearance.
The two edges retain the specular coefficient over a common interval.
The interval shrinks as either projection approaches an end.

$$
a=\max(0,\min(-\min(x,y),\max(x,y)-l)),\qquad
D=\min\!\left(B,\max(0,h\pi/18-B)\right)\min(1,a/l).
$$

Replace $d$ by $\max(0,d-D)$ in the reflection weight below.

Write $P(t)=t^2(3-2t)$ with the argument clipped to $[0,1]$. As a leg
approaches the face, its weight $W$ is multiplied by
$P(b\sin(\min(u,v,\pi/2))/\sin(1^\circ))$. With the resulting weight
$W_g$ and the wall-end tolerance $e$, define

$$
c_1=b\lvert\sin u\rvert,\qquad c_2=b\lvert\sin v\rvert,\qquad
c=\frac{s_1c_1+s_2c_2}{s_1+s_2},\qquad
t=P\left(\frac{d-e}{\max(B-2e,e)}\right).
$$

The reflection factor for this face is

$$
R=(1-t)R_{\rm plane}(c)+t\left[1+W_g\left(
\frac{R_{\rm plane}(c_1)+R_{\rm plane}(c_2)}{2}-1\right)\right].
$$

This interpolation is a finite-face approximation. At very shallow angles
the tolerances of the two ends can overlap and the response can still jump.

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
correction uses the smaller face weight of the two legs.

This extension to a wedge is an approximation. It applies to vertical walls on
specular paths, single diffraction and UTD pairs. The BTM integrals,
higher orders, floor and ceiling reflections and the diffuse tail keep
their default models.

## Diffuse tail

Only cells connected to the source through open edges contribute to the volume V and surface
area S. A corner contact does not connect two rooms. A microphone in a separate room receives
no diffuse energy. An array shares the envelope at its centre if the centre is clear of walls
and both the centre and every microphone can reach the source. Otherwise each microphone
samples its own envelope.

**Envelope.** The late energy density w(x, y, t) on the free cells, extruded over the height H, follows the
diffusion equation of room acoustics (Valeau, Picaut and Hodgson 2006)

    ∂w/∂t = D ∇²w − ((h_floor + h_ceiling)/H) w,      D = λc/3,      λ = 4V/S,

with the exchange coefficient of Jing and Xiang (2008), h = cα/(2(2 − α)), as the flux −D ∂w/∂n = h w through
each wall edge. Each wall segment, the floor and the ceiling have their own h.
A rigid surface has h = 0. Equal impedances recover the sink 2h/H. Here α is the random-incidence
(Paris) absorption of ξ, α = ∫₀^{π/2} (1 − R(cos θ)²) sin 2θ dθ. The scheme is explicit (time step 0.2 Δx²/D, or shorter
if in one step the exchange and the losses of some cell would take more than its energy: strong absorption, a low
ceiling or large cells) with a unit energy pulse in the source cell.

With `tail_sampling="bilinear"`, the pulse is shared between up to four neighbouring
cell centres. The weights sum to one over the free cells of the source region.
A diagonal cell contributes only when at least one of the two shared neighbours
is open. Sampling uses the same weights at each receiver. The energy density of
the impulse response is
|h|² = 4πc w, scaled by −2.3 dB with the time axis stretched by 1.1, two constants fitted to FDTD (see
validation.md).

**Noise.** K = 256 plane waves from directions uniform on the sphere, each an independent white noise; microphone m
receives Σ_k n_k(t − u_k·r_m/c)/√K (fractional delays in the frequency domain), so that the coherence of a
microphone pair at distance d is sin(kd)/(kd), as in a diffuse field (Cook et al. 1955). All microphones of one
call, of every array, hear the same plane waves. The noise is scaled by √(|h|²/f_s).
At each microphone, the raised cosine fade starts at the later of `t_join` and
the travel time along the shortest path, including the height difference.
The fade lasts `fade` seconds. A microphone with no path to the source receives
no diffuse sound. This timing applies to the tail, before it is added to the
band-limited early response.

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
All sources share the same fade weights. The renderer sums their spectra before
the inverse transform, once per microphone for each side of the fade.

For a long response and a short block, the renderer divides the response into
equal parts of $w$ samples, padding the end with zeros if needed. Part $j$ acts
on the input delayed by $jw$ samples. Each transform spans at least $w+n-1$
samples. The renderer sums the products over all parts, then discards the first
$w-1$ samples of the inverse transform. Both sides of a fade use the same input
history, including when the block size changes.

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

`ResponseGrid.estimate_time_offset` finds the largest absolute sample in the
search window of each recording. For a peak at sample $k_i$ and straight-line
distance $r_i$, the estimated offset is the median of $k_i/f_s-r_i/c$.
A positive offset places the alignment window later in the recording.
The estimate excludes silent windows and, with a room, blocked direct paths.
A strong reflection can move the peak away from the direct arrival.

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

During playback, `variable_delay=True` also adjusts the delay between successive
microphone positions. Let $d_0$ and $d_1$ be the arrival times in samples.
At sample $i$ of an $N$-sample block, $w=(i+1/2)/N$. The renderer shifts the
windowed part of each response to $(1-w)d_0+wd_1$ before mixing the two
contributions with weights $1-w$ and $w$. It uses a 33-tap Kaiser-windowed
sinc with 4,096 fractional steps per sample. The rest of each response keeps
its original delay. This assumes the delay varies linearly over the block.

With `precompute=True` the renderer instead stores the full convolution of
each recorded response with the input signal. For fixed input $x$, responses
$h_j$ and spatial weights $a_j$, linearity gives

$$
x * \left(\sum_j a_j h_j\right) = \sum_j a_j (x * h_j).
$$

The renderer reads the current block from the stored signals, applies each
position's weights and crossfades the results. Alignment changes the delays
of individual arrivals, so this shortcut requires `align=False`.

With `use_numba=True` on `ResponseGrid`, registration compiles the interpolation loops.
The loops traverse each recorded response in time order and accumulate directly
into the output. For fractional delays the compiled loop evaluates the Kaiser
window once per filter tap and reuses it across the selected samples.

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
