# Validation

We compared diffractroom with 3D finite-difference time-domain (FDTD) simulations and
responses measured through three doors in two buildings.

| Comparison | Results |
| --- | --- |
| Sound level and arrival direction on random floor plans | [Fast preset](#simulated-responses) and [errors by split and wall condition](../benchmark/README.md#fast-preset-in-040) |
| Sound through doors in two buildings | [Measured level and azimuth errors](#measurements) |
| Effect of diffraction order and path length | [Single features](#scenes-with-one-feature) and [random floor plans](#random-floor-plans) |
| Effect of higher orders in the three rooms | [Doorway maps](#doorway-maps) |
| CPU and GPU performance | [Speed](#speed) |

To evaluate a model on the random plans, download the [benchmark data](https://doi.org/10.5281/zenodo.25121120)
and follow the [evaluation instructions](../benchmark/README.md#evaluation).
The [timing script](../examples/README.md#timing) generates its own scenes.

## Fast preset

This section reports results for version 0.4.0.
The results from [Setup](#setup) through [Diffuse tail](#diffuse-tail) use 0.1.0
unless a section specifies a later version.

### Simulated responses

Of the 3,555 arrays on the [random floor plans](../benchmark/README.md#fast-preset-in-040), 2,590 were out of
sight. With rigid walls the median absolute level error there was 0.28 dB (90th percentile 1.73 dB). With ξ = 18 it
was 0.36 dB (2.01 dB). The early direction was within 5° at 2,391 and 2,407 arrays, respectively.
All arrays received sound. The largest errors occurred on `deep-dev`, up to 15.68 dB with rigid walls.

On the [independent FDTD data set](#an-independent-fdtd-data-set), the median absolute level error was 0.09 dB
for all 965 receivers in view and 1.06 dB for all 1,868 out of sight. The mean error out of sight was +1.10 dB.
We used Numba in float64 and stored the complex responses as complex64. The random plans and the measured
scenes used Triton in float32.

### Measurements

We used the [measured responses](#measured-responses) with rigid walls and fitted the gain on pairs in view.
The first three rows use the 0.1 m wall and an orientation offset fitted in view for each scene. The two directions
through the kitchen door share one calibration. The last row uses the calibrated seven-microphone array and a
2.34 m ceiling. The table gives absolute errors out of sight from 1.5 ms before to 3 ms after the detected onset.

| Scene | Pairs | Level median / p90 (dB) | Azimuth median / p90 (°) |
|---|---:|---:|---:|
| Meeting room and hallway | 103 | 0.64 / 2.72 | 3.06 / 8.45 |
| Office to kitchen | 47 | 0.76 / 2.15 | 2.54 / 9.05 |
| Kitchen to office | 46 | 3.38 / 5.71 | 17.84 / 49.19 |
| The Office | 667 | 1.22 / 3.89 | 7.00 / 14.00 |

The model produced sound at every pair in the table. In The Office, 802 of 834 pairs passed the repeatability
check. The early azimuth was within 5° at 273 of the 667 pairs out of sight, with no additional yaw correction.
Including the 32 excluded pairs raised the median absolute level error out of sight from 1.22 to 1.25 dB
and the 90th percentile from 3.89 to 4.52 dB. The gain fitted in view was unchanged.

Window placement affects the level error. At 59 pairs in The Office the measured onset preceded the alignment
point by more than 1 ms. On the other 608 pairs out of sight, the median absolute error was 1.23 dB with detected
onsets and 1.48 dB with windows anchored to the measurement alignment point and the model's first arrival.

## Setup

- **Reference.** 3D FDTD on a grid of 1.67 cm (some scenes also 1.11 cm, 1.0 cm and 0.74 cm, to estimate and
  extrapolate the grid error), rooms 2.5 m high, walls, floor and ceiling rigid or locally reacting with ξ = 18
  (random-incidence absorption 0.32). The floor plans are occupancy grids of 0.2 m cells, as in the engine.
- **Source and receivers.** The source stands 1.4 m above the floor. Each receiver is a 4-microphone square array
  (side 66.7 mm) 0.2 m above the floor. The radiated spectrum of the FDTD source was measured in a separate free-field
  run and applied to the engine's transfer functions, so only the propagation is compared.
- **Window.** From 1.5 ms before the first arrival to 10 ms after it. In the scenes with one feature the windows of
  the corner, the wall end and the door end 1 ms before the first image of the outer walls where that comes earlier,
  so that only the feature contributes; the Z corridor and the absorbing corner, whose walls are all modelled, use the
  full 10 ms, and the door at 0.5-4 kHz runs from 0.8 ms before the first arrival to 0.5 ms before the first echo
  through the door. Before the windows both signals are band-limited alike with tapered edges, to 100-1700 Hz
  (100-3200 Hz for the corner at 300-2600 Hz, 100-6000 Hz for the door at 0.5-4 kHz): the engine's through the source
  spectrum, the FDTD's by filtering with the same taper. A few numbers come from an evaluation that band-limited only
  the engine's signal, among them those of the choice of the presets; they are marked.
- **Metrics.** Level difference engine − FDTD in bands of 200-1500 Hz (the broadband value is quoted unless stated),
  error of the inter-microphone phase differences (magnitude-weighted median over the six pairs), and the
  direction of arrival found by SRP-PHAT at 200-1500 Hz, in the full window and in an early window ending 3 ms after
  the first arrival.
- **Silent.** A model is silent at an array when it has no path up to 4.5 m beyond the first arrival, the paths the
  comparison keeps: the band-limited signal of any such path reaches into the window, even of one that arrives after
  it. The measured data sets below have their own rules, given with them.

## Scenes with one feature

These scenes isolate one mechanism. The engine column gives the package ("fast" unless stated), evaluated on the FDTD
references of the scenes with both signals band-limited as above; the row of the edge-diffraction term compares
formulas, not FDTD. Largest error over the nine arrays of each scene.

| scene | model | band | engine vs FDTD | image sources alone |
|---|---|---|---|---|
| one convex corner of a solid block | UTD | 200-1500 Hz | direction ≤ 1°, level ≤ 0.2 dB, phase difference ≤ 0.5° | no sound in the shadow; near the boundary 14° and 2.9 dB off |
| same corner, finer grid | UTD | 300-2600 Hz | level ≤ 0.18 dB (≤ 0.24 dB at 1.5-2.6 kHz), phase difference ≤ 0.64°, direction ≤ 1°; the same comparison without the block, which leaves only the error of the FDTD itself: 0.17 dB (0.20 dB), 0.44°, 1° | same |
| the edge-diffraction term alone | UTD against exact BTM | 500 Hz-20 kHz | ≤ 0.11 dB, ≤ 0.6°, smaller at higher frequencies | - |
| both ends of a thin plate (3 m long, one 1.67 cm cell thick, computed on cells of that size) | UTD single + second-order BTM for the two corners of each end | 200-1500 Hz | with the default BTM grid (8.5 points per wavelength) up to 4.4 dB behind the plate and 1.2 dB outside its shadow; with 25 points per wavelength ≤ 0.5 dB behind it and ≤ 0.17 dB outside | no sound behind the plate |
| end of a 0.2 m wall (close corner pair) | UTD single + second-order BTM | 200-1500 Hz | level ≤ 0.3 dB, phase difference ≤ 0.23°, direction ≤ 1°; with UTD for the pair, up to 2.7 dB | no sound behind the wall |
| 1.0 m door in a 0.2 m wall (four corners) | UTD single + BTM for every corner pair | 200-1500 Hz | level ≤ 0.4 dB (per band ≤ 0.72 dB, the largest at 350-600 Hz at the array deepest in the shadow), phase difference ≤ 0.63°, direction ≤ 1° | sound only at the 2 of 9 arrays that see the source through the door, there 2.6 dB and 3° off |
| Z-shaped corridor, 2 m wide, corners 3.6 m apart (grid-extrapolated) | image sources + UTD single + double diffraction, up to 3 reflections per leg | 200-1500 Hz | "fast", which computes this pair by UTD (corners more than 3 m apart): 0.74 dB, 2.7°; "accurate", BTM for every pair: ≤ 0.33 dB, ≤ 1.3°; first-arrival direction ≤ 1°; without reflections in the diffraction legs 6-14 dB off at seven of the nine arrays | between the bends within 1.1 dB at two arrays and 10.6-12.0 dB too low at two; past the second bend 28.8 and 31.0 dB too low at two and no sound at three |
| the same door in a 6.2 m room, two grids extrapolated | as for the door | 500-4000 Hz | up to 3 kHz ≤ 0.3 dB per band, ≤ 0.12 dB broadband, phase difference ≤ 1.1°, early direction ≤ 2°; 3-4 kHz ±0.7 dB (limit of the FDTD extrapolation); without double diffraction no sound behind the jambs, or 1.6 dB off | - |

The general path search, which reads walls and corners off the map without knowing where the door is, reproduces a
model built for this door alone within 0.15 dB per band and 0.04 dB broadband, with FDTD differences of −0.38 to
+0.03 dB and directions within 1°.

**Absorbing walls (ξ = 18).** Around one corner the engine with the Malyuzhinets correction of the UTD is within
0.15 dB at all nine arrays (0.19 dB for the same corner with rigid walls); the same engine without the correction
(Luebbers' heuristic) is up to 0.48 dB too high in the deep shadow. In the absorbing corridor (grid-extrapolated) the
largest error of the nine arrays is 0.83 dB with "fast" (UTD for the pair) and 0.62 dB with "accurate".

## Random floor plans

12 m × 12 m windows of the procedural generator (`floorplan.random_floorplan`), nine arrays each, FDTD grid 1.67 cm.
The component and sweep tables use the first sixteen plans (seeds 101, 111, 202, 222, 303, 333, 404, 444, 505, 555,
606, 666, 707, 777, 808, 888; 144 arrays: 51 with and 93 without a line of sight to the source); the preset table uses
all plans of the benchmark ([benchmark/README.md](../benchmark/README.md)): those sixteen ("dev"), seeds
1001-1080 ("val", used to compare the presets and to find the absorbing-wedge correction), seeds 1081-1200 ("test"),
and 59 plans whose arrays were placed deep in the shadow, behind three or more corners at 295 of their 530 arrays out
of sight ("deep-dev", seeds 2001-2020, and "deep-test", seeds 2022-2060); these 275 plans hold 2475 arrays, 1820 of
them without a line of sight. Test and deep-test were used only to confirm the choice of the presets (below). A sixth
split, "final" (seeds 9001-9120, 1080 arrays, 770 without a line of sight), was generated with the generator and
placement rule of test after the presets were fixed and evaluated once (below).

Every configuration below is the engine with some parts switched off or changed; the window is the same for all: it
starts 1.5 ms before the first arrival given by the geometry, the shortest free path around the walls
(`Room.first_arrival`), whether or not the engine computes that path. "fast" and "accurate" hold that path at all but
20 of the 2590 arrays out of sight (4 behind three corners, 8 behind four, 8 behind five; 3 of the 20 in final). A
window that starts at the shortest path of the engine would start late where the first sound bends at more corners
than the engine computes: with the flags of "quick", at 93 of the 1290 arrays out of sight of dev, val and test (2 of
them on the sixteen plans above), by up to 2.2 m (6.4 ms). Numbers: absolute broadband level difference over the
arrays without a line of sight (median / 90th percentile / maximum, dB) and the number of those arrays whose early
direction is within 5° of the FDTD.

**Components, rigid walls** (cumulative, the path kinds of "fast" added one after another; image sources: 4 wall
reflections, floor/ceiling order 2; diffraction legs up to 3 reflections):

| model | NLOS level error median / p90 / max | early direction within 5° |
|---|---|---|
| image sources alone | silent at 36 of 93 arrays, 17 more are more than 20 dB too low | 8 / 93 |
| + single diffraction (UTD) | median 1.04 dB; silent at 5 arrays, 6 more are more than 20 dB too low | 55 / 93 |
| + double diffraction, UTD | 0.49 / 2.47 / 4.21 | 73 / 93 |
| + double diffraction, BTM for pairs along a shared face or closer than 3 m | 0.31 / 1.96 / 4.28 | 79 / 93 |
| + third order: a close pair and a far corner at least 1.5 m away | 0.23 / 0.89 / 3.48 | 88 / 93 |
| + fourth order ("fast") | 0.23 / 0.85 / 3.65 | 88 / 93 |

With a line of sight "fast" is within 0.12 / 0.22 / 0.33 dB and all 51 directions are within 5°. The rows come from
one computation per array with the path kinds switched off in turn. "accurate" (6 wall reflections, floor/ceiling
order 4, BTM for every pair) gives 0.24 / 0.87 / 3.53 dB and 89 / 93 on these plans.

**Sweeps around "accurate" with the flags of "quick"** (6 wall reflections, floor/ceiling order 4, third order through a
pair on one face and a far corner at least 3 m away, no fourth order; 0.24 / 0.96 / 3.29 dB on these plans in the
evaluation that band-limited only the engine's signal; rigid walls, NLOS median / p90 / max, dB): 2 wall reflections
0.33 / 1.57 / 5.05, 4 or 8 the same as 6; 0, 1, 2 reflections per diffraction leg 4.35 / 12.23 / 23.05, 0.49 / 2.84 /
7.89, 0.31 / 1.61 / 5.98 (3 is the default, 4 the same); floor/ceiling order 1: 0.26 / 0.98 / 3.28, orders 2 and 6 the
same as 4; BTM grid 5 or 6 points per wavelength 0.25 / 1.08 / 3.29 and 0.24 / 1.08 / 3.29, 12 the same as 8.5; BTM span
±2 m 0.24 / 0.93 / 3.31; float64 instead of float32 the same.

**Presets** ("fast" and "accurate" with the flags chosen below, "quick" with those the choice started from; evaluated
with `benchmark/evaluate.py`; dev and val: 96 plans, 577 NLOS and 287 LOS arrays; test: 120 plans, 713 NLOS and 367
LOS arrays; final: 120 plans, 770 NLOS and 310 LOS arrays; deep-dev: 20 plans, 179 NLOS arrays; deep-test: 39 plans,
351 NLOS arrays):

| walls | preset | plans | NLOS median / p90 / max (dB) | NLOS signed mean | NLOS direction within 5° | NLOS arrays > 3 dB / > 6 dB | LOS median / p90 / max |
|---|---|---|---|---|---|---|---|
| rigid | quick | dev + val | 0.27 / 1.43 / 10.64 | +0.08 dB | 514 / 577 | 17 / 6 | 0.11 / 0.23 / 1.67 |
| rigid | quick | test | 0.27 / 1.66 / 20.06 | +0.18 dB | 637 / 713 | 33 / 9 | 0.10 / 0.25 / 0.88 |
| rigid | quick | final | 0.30 / 1.96 / 9.75 | +0.28 dB | 681 / 770 | 41 / 11 | 0.10 / 0.23 / 1.98 |
| rigid | quick | deep-dev | 0.74 / 6.23 / 21.18 | −0.61 dB | 126 / 179 | 35 / 21 | |
| rigid | quick | deep-test | 0.57 / 3.47 / 15.19 | −0.36 dB | 246 / 351 | 44 / 19 | |
| rigid | fast | dev + val | 0.26 / 1.39 / 10.50 | +0.08 dB | 538 / 577 | 13 / 3 | 0.10 / 0.23 / 1.50 |
| rigid | fast | test | 0.24 / 1.25 / 10.58 | +0.18 dB | 671 / 713 | 23 / 4 | 0.10 / 0.25 / 0.88 |
| rigid | fast | final | 0.28 / 1.64 / 8.52 | +0.29 dB | 714 / 770 | 38 / 7 | 0.10 / 0.23 / 2.10 |
| rigid | fast | deep-dev | 0.51 / 4.56 / 15.68 | −0.23 dB | 156 / 179 | 27 / 14 | |
| rigid | fast | deep-test | 0.45 / 2.42 / 10.96 | +0.04 dB | 310 / 351 | 23 / 8 | |
| rigid | accurate | dev + val | 0.25 / 1.22 / 10.39 | +0.06 dB | 539 / 577 | 14 / 4 | 0.11 / 0.23 / 1.52 |
| rigid | accurate | test | 0.23 / 1.24 / 10.45 | +0.17 dB | 668 / 713 | 24 / 4 | 0.10 / 0.24 / 0.88 |
| rigid | accurate | final | 0.27 / 1.50 / 8.27 | +0.27 dB | 715 / 770 | 32 / 7 | 0.10 / 0.23 / 2.07 |
| rigid | accurate | deep-dev | 0.52 / 4.46 / 16.31 | −0.28 dB | 156 / 179 | 25 / 14 | |
| rigid | accurate | deep-test | 0.46 / 2.28 / 10.90 | −0.00 dB | 309 / 351 | 24 / 8 | |
| ξ = 18 | quick | dev + val | 0.32 / 1.56 / 8.62 | +0.32 dB | 523 / 577 | 20 / 4 | 0.10 / 0.32 / 1.62 |
| ξ = 18 | quick | test | 0.35 / 2.11 / 19.08 | +0.38 dB | 639 / 713 | 36 / 12 | 0.10 / 0.33 / 1.43 |
| ξ = 18 | quick | final | 0.39 / 2.05 / 9.03 | +0.51 dB | 682 / 770 | 40 / 11 | 0.11 / 0.32 / 3.37 |
| ξ = 18 | quick | deep-dev | 0.99 / 5.80 / 16.38 | +0.05 dB | 129 / 179 | 39 / 16 | |
| ξ = 18 | quick | deep-test | 0.70 / 4.01 / 12.68 | +0.22 dB | 252 / 351 | 44 / 19 | |
| ξ = 18 | fast | dev + val | 0.29 / 1.53 / 6.18 | +0.33 dB | 544 / 577 | 19 / 1 | 0.10 / 0.33 / 1.51 |
| ξ = 18 | fast | test | 0.32 / 1.58 / 9.11 | +0.38 dB | 675 / 713 | 26 / 5 | 0.10 / 0.33 / 1.43 |
| ξ = 18 | fast | final | 0.36 / 1.90 / 7.16 | +0.51 dB | 714 / 770 | 39 / 9 | 0.11 / 0.32 / 3.43 |
| ξ = 18 | fast | deep-dev | 0.79 / 3.85 / 11.72 | +0.35 dB | 157 / 179 | 29 / 8 | |
| ξ = 18 | fast | deep-test | 0.61 / 2.52 / 10.89 | +0.58 dB | 314 / 351 | 29 / 8 | |
| ξ = 18 | accurate | dev + val | 0.30 / 1.60 / 6.20 | +0.34 dB | 546 / 577 | 18 / 1 | 0.10 / 0.32 / 1.51 |
| ξ = 18 | accurate | test | 0.33 / 1.62 / 8.34 | +0.40 dB | 674 / 713 | 29 / 5 | 0.10 / 0.32 / 1.42 |
| ξ = 18 | accurate | final | 0.36 / 1.86 / 7.18 | +0.53 dB | 714 / 770 | 39 / 8 | 0.11 / 0.32 / 3.40 |
| ξ = 18 | accurate | deep-dev | 0.78 / 3.86 / 12.35 | +0.33 dB | 156 / 179 | 28 / 9 | |
| ξ = 18 | accurate | deep-test | 0.62 / 2.52 / 10.82 | +0.58 dB | 315 / 351 | 30 / 8 | |

On the test plans the errors are those of dev and val (rigid median 0.24 against 0.26 dB, 90th percentile 1.25 against
1.39 dB); the mean bias is larger there (+0.18 against +0.08 dB). Deep in the shadow the median grows 1.9 to 2.7 times
and the 90th percentile 1.6 to 3.7 times ("fast" and "accurate"; with "quick" up to 3.1 and 4.4 times); deep-dev, on
which fourth order and the presets were chosen, is the harder of the two (8 of its 179 arrays hear first a path around
four corners that the engine does not compute, above). "accurate" is not better than "fast" on the splits of the choice
and its confirmation, where the counts beyond 3 dB differ by at most 3 arrays either way; on final it has 32 arrays
beyond 3 dB against 38 and a 90th percentile of 1.50 against 1.64 dB with rigid walls, and the same count (39) with
ξ = 18. "quick" has about the median of "fast" on dev, val and test (rigid 0.27 against 0.24-0.26 dB) but a longer tail
(up to 20.1 dB on test, 33 arrays beyond 3 dB against 23) and fewer early directions within 5° (637 against 671 on test,
rigid); deep in the shadow its median is 0.57-0.99 dB, and it leaves two arrays of deep-test silent (below). With a line
of sight 284 (rigid) and 286 (ξ = 18) of the 287 early directions are within 5° on dev and val, 364 and 362 of 367 on
test ("fast" and "accurate"). Per split and wall condition the median inter-microphone phase difference error of
"fast" and "accurate" is 1.7-2.3° without a line of sight on dev, val and test, 2.0-2.4° on final and 3.0-3.8° deep in
the shadow ("quick": 2.1-2.5°, 2.5-2.7° and 4.3-4.7°), and 0.9-1.2° with a line of sight. Over all 1820 arrays out of
sight "fast" has a median error of 0.29 dB (rigid) and 0.39 dB (ξ = 18) and an early direction within 5° at 1675 and
1690 of them. An evaluation that band-limits only the engine's signal gives medians within a few hundredths of a dB of
these and, in most rows, fewer early directions within 5° (for instance 657 instead of 671 for "fast" on test, rigid,
and 1650 instead of 1675 over the 1820 arrays). Image sources alone, with the orders of "accurate", are silent at 507
of the 1290 NLOS arrays of dev, val and test and put 202 more than 20 dB too low (rigid; with the deep splits, 882 and
241 of 1820).

Final was generated after the presets were fixed, because test had served to confirm them. The engine files, the
evaluation above and the comparison with test were written down before its first plan was generated, and it was
evaluated once. Out of sight "fast" is 0.04 dB above test in the median with both wall conditions; the 2.5th and 97.5th
percentiles of 1000 resamples of whole plans of each split put this difference at −0.03 to +0.08 dB (rigid) and −0.03
to +0.11 dB (ξ = 18), which include zero, the condition written down for final to agree with test. The share of arrays
beyond 3 dB is 4.9 % and 5.1 % against 3.2 % and 3.6 % on test (differences −1.3 to +4.9 and −1.7 to +4.4 percentage
points). Image sources alone are silent at 351 of its 770 arrays out of sight and put 106 more than 20 dB too low.
"quick" gives 0.30 / 1.96 / 9.75 dB (rigid) and 0.39 / 2.05 / 9.03 dB (ξ = 18) there, with 681 and 682 early
directions within 5°.

**Window and direction threshold.** With the level window ending 3 or 5 ms after the first arrival instead of 10 ms,
"fast" has a median error out of sight on test of 0.16 and 0.22 dB (rigid) and 0.32 and 0.33 dB (ξ = 18); image
sources alone, at the 443 arrays where they are not silent, 36.9 and 33.9 dB against 3.3 dB in the 10 ms window
(rigid). With absorbing walls the short windows widen the tail of "fast": in the 3 ms window the 90th percentile on
test is 2.77 dB with 53 arrays beyond 3 dB (1.58 dB and 26 in the 10 ms window), on deep-test 4.66 dB with 76 (2.52
dB and 29). Within 10° instead of 5°, the early directions of "fast" agree at 694 (rigid) and 703 (ξ = 18) of the
713 arrays of test, those of image sources at 84 and 79.

**Without the impedance correction.** "fast" with the Malyuzhinets term of the UTD switched off (Luebbers' heuristic
alone) and the Tiberio-Pelosi-Manara factors of the BTM terms set to 1, which computes those terms as between rigid
faces, has, with ξ = 18 out of sight, a median error of 0.59 dB on dev (0.29 dB with the correction), 0.57 dB on val
(0.30 dB) and 0.63 dB on test (0.32 dB), a mean of +0.87 dB on test (+0.38 dB) and 33 arrays beyond 3 dB (26). The
change thus holds the absorption of the faces in the BTM terms as well as the correction. Per array the absolute error
grows by a median of 0.26 dB on test (90th percentile 0.92 dB); the early directions agree at 673 arrays instead of
675. With a line of sight the change is small:
on test the median error goes from 0.10 to 0.12 dB and the 90th percentile from 0.33 to 0.37 dB, and 7 arrays change by
more than 0.5 dB.

**Choice of the presets.** Fourth order, the shorter leg to the far corner and the close pairs that share no face
were adopted by a rule written down before any test result of them was seen. The decision was taken with an
evaluation that band-limited the engine's signal but not the FDTD's; the numbers of this paragraph, of the table
below and of the paragraph after it are those of the decision and differ slightly from the preset table above (with
both signals band-limited the chosen flags give the values of that table, for instance 671 instead of 657 early
directions within 5° on test, rigid). Each candidate changed the flags of "quick" (no fourth order, far corners from
3 m, close pairs only on one face) in "fast": fourth order added; fourth order with far corners from 1.5 m; fourth
order with close pairs that share no face; all three changes, which are the flags of "fast" now. The last two were
added after a first look at val plans 1005 and 1007 and before any result of theirs on the decision sets. A candidate
passed if, against the flags of "quick", on dev + val and on deep-dev (above), with rigid and with absorbing walls,
at most one more array out of sight was off by more than 3 dB and the upper end of the 95 % interval of the median
paired change of the absolute error (plans resampled) was at most +0.05 dB. All four passed; the rule then took the
one with the most early directions within 5° over the four sets (flags of "quick" 1273; fourth order 1293, with far
corners from 1.5 m 1375, with close pairs 1296; all three 1383), and the chosen flags had to pass the same criteria
again on test and deep-test, which they did. "fast" and "accurate" carry them; the evaluation of "accurate" with them
came afterwards and played no part in the choice.

| split | walls | "quick" flags: arrays > 3 dB | "fast" flags | "quick" flags: directions within 5° | "fast" flags | median paired change of \|error\| [95 %] |
|---|---|---|---|---|---|---|
| dev + val (decision) | rigid | 17 | 13 | 509 / 577 | 532 | 0.00 [0.00, 0.00] dB |
| dev + val (decision) | ξ = 18 | 20 | 19 | 511 / 577 | 538 | 0.00 [0.00, 0.00] dB |
| deep-dev (decision) | rigid | 35 | 29 | 124 / 179 | 153 | −0.02 [−0.09, 0.00] dB |
| deep-dev (decision) | ξ = 18 | 39 | 28 | 129 / 179 | 160 | 0.00 [−0.03, +0.02] dB |
| test (confirmation) | rigid | 31 | 23 | 619 / 713 | 657 | 0.00 [0.00, 0.00] dB |
| test (confirmation) | ξ = 18 | 36 | 24 | 630 / 713 | 671 | 0.00 [0.00, 0.00] dB |
| deep-test (confirmation) | rigid | 46 + 2 silent | 24 | 244 / 351 | 308 | −0.01 [−0.04, 0.00] dB |
| deep-test (confirmation) | ξ = 18 | 44 + 2 silent | 29 | 250 / 351 | 313 | −0.01 [−0.02, 0.00] dB |

Most arrays do not change (the first sound bends at one or two corners), hence the medians of zero; the changes are
at the arrays behind three or more corners. On test, where the first sound bends at four or more corners (14
arrays), the median error went from 3.27 to 0.93 dB (rigid); on deep-test (50 arrays) from 3.60 dB (over the 48 that
the flags of "quick" do not leave silent) to 1.23 dB. The largest gains: two arrays of deep-test that the flags of
"quick" left silent (seeds 2045 and 2047, array 0) get sound; seed 1113, array 8 of test went from −20.0 to −5.8 dB
(rigid), seed 1021, array 1 (two doors) from −9.8 to −2.4 dB. The absolute error grew by at most 1.7 dB on dev, val,
test and deep-dev (e.g. seed 1007, array 6: +0.8 → +2.2 dB) and by up to 3.7 dB on deep-test (seed 2033, array 2:
+7.1 → +10.7 dB with ξ = 18).

**Three close corners.** Integrating chains of three corners closer than `third_order_far` as a whole
(`close_triples`, [method](method.md#three-close-corners-third-order-btm)) agrees in the ray limit (one link long)
with the cascade of second-order BTM and UTD within 0.7 dB and 4° at 300-1500 Hz. Added to "fast" on deep-dev (179
arrays out of sight; evaluation that band-limited only the engine's signal), it lowered the arrays off by more than
3 dB from 29 to 25 (rigid; ξ = 18: 28 either way) and raised the early directions within 5° from 153 to 159 (ξ = 18:
160 to 163), mostly behind four or more corners, but the largest error grew from 15.7 to 17.3 dB and the evaluation
took more than ten times as long. Two validation plans took nine times as long with fourth order and the three close
corners on as with neither; fourth order alone added about 10 % on the deep-shadow plans. The presets leave the three
close corners off; this was not checked on the test plans.

**Grid check.** Three checks used a second FDTD grid of 1.11 cm. Eight of the sixteen dev plans (seeds 101, 202, 303,
404, 505, 606, 707, 808; 46 NLOS arrays): the median NLOS error of "fast" (rigid, 200-1500 Hz) is 0.19 dB against the
1.67 cm grid, 0.13 dB against the finer one and 0.11 dB extrapolated to zero grid spacing (90th percentile 0.62 dB,
assuming second-order convergence); with a line of sight the remaining error extrapolates to a median of 0.01 dB,
i.e. it is FDTD grid error. Eight val plans recomputed because the engine's errors were large there (seeds 1005,
1007, 1008, 1009, 1014, 1023, 1025, 1036; 52 NLOS arrays): the error out of sight changed between the grids by a
median of 0.17 dB (p90 0.45 dB), and the errors of 5-11 dB changed by at most 0.32 dB, so they are errors of the
engine. In these two checks the source and the microphones lie at cell centres, which are up to 1.4 cm apart on the
two grids along each plan axis, so the change includes that shift. The third check, fixed before it was run, recomputed eight test plans
(seeds 1081-1088, rigid) with the source and all microphones on grid points that both grids share: at the 43 NLOS
arrays the median error of "fast" is 0.13 dB on the coarse grid, 0.07 dB on the fine grid and 0.05 dB extrapolated
(90th percentile 0.62 dB), while the FDTD level itself changes by a median of 0.06 dB; with a line of sight (29
arrays) the extrapolated median is 0.01 dB. Moving the microphones from the shared grid points to the cell centres of
the benchmark changes the coarse-grid errors by a median of 0.03 dB.

**Above 1.5 kHz.** On the 24 plans with both grids, "fast" (rigid) was also evaluated in bands up to 2.6 kHz,
with each grid's source spectrum and positions. On the eight dev plans the median NLOS error at 1.5-2.6 kHz is
0.23 dB on the finer grid and 0.20 dB extrapolated (0.13 and 0.11 dB at 200-1500 Hz), and 45 of the 46 early
directions at 1.5-2.6 kHz are within 5°. At 2-2.6 kHz the error changes by a median of 0.43 dB between the grids,
and by 0.52 dB at shared grid points, where only the grid changes, so the reference is less certain there. On the
eight val plans with large errors the error grows with frequency (mean −1.1 dB at 1.5-2.6 kHz) and 37 of their 52
directions agree. With a line of sight the extrapolated median error is at most 0.05 dB up to 2 kHz and 0.15 dB at
2-2.6 kHz. On the eight test plans with shared grid points the extrapolated median NLOS error is 0.05 dB at
200-1500 Hz and 0.14 dB at 1.5-2.6 kHz, and on the finer grid 42 and 36 of the 43 early directions are within 5°.

**Where the engine is off by more than 3 dB.** With "fast" and "accurate" 13-19 of the 577 NLOS arrays of dev and
val, 23-29 of the 713 of test, 25-29 of the 179 of deep-dev and 23-30 of the 351 of deep-test; 86-105 of all 1820
(5-6 %): 36-47 of the 1290 placed where paths around one or two corners reach them (3-4 %) and 49-58 of the 530
placed deep in the shadow (9-11 %) (with the flags of "quick", in the evaluation of the choice: 17-20 and 31-36 on
dev + val and test, table above). A gap one or two cells wide on the path of the first sound accounts for part of
them: those arrays are off by more than 3 dB seven times as often as the others ("fast", rigid: 24 of the 92 that pass
such a gap, 62 of the other 1728; dev + val 6 of 26, test 7 of 36, deep-dev 7 of 18, deep-test 4 of 12; ξ = 18: 17 of
92 against 86 of 1728). Four of the largest (seeds 1005, 1007, 1009, 1023) were examined by comparing the energy over
time and the single paths with the FDTD; all four involve walls or gaps one cell (0.2 m) wide, which the generator
produces and which real door jambs match in size. Four mechanisms were identified:

- *Slits narrower than a wavelength.* Two rooms joined only by a one-cell gap 2.5 m long (seed 1009, array 3): the
  engine matches the first 6 ms within 2 dB, then the FDTD energy grows by 10-20 dB while the engine's stays flat; the
  broadband level is 10.5 dB too low ("fast", rigid). The gap rings like a duct; the field inside an aperture narrower
  than the wavelength is a waveguide field (e.g. Sgard et al. 2007; Mechel 1986), which edge diffraction of separate
  wedges does not reproduce. Twelve scenes with a slit 0.2, 0.4, 0.6 or 1.0 m wide through a wall 0.2, 1.0 or 2.6 m
  thick between two rooms (4 m × 6 m with the source off the axis of the slit, 5 m × 6 m with ten arrays 1.2 and 2.4 m
  from its exit at −60° to 60°, 3 of the 120 in sight of the source; FDTD, window and band of the benchmark) measure
  the dependence. "fast", rigid walls: through the 1.0 m slits every array is within −0.35 to +0.45 dB; through the
  0.4 and 0.6 m slits the medians are −1.10 to +0.38 dB
  (−0.67 to +1.15 dB with ξ = 18) and one array is 5.1 dB too low (0.4 m slit, 2.6 m wall); through one cell the
  medians are +1.58, −0.23 and +1.39 dB for the three wall thicknesses (+2.09, −0.37 and +1.72 dB with ξ = 18), the
  arrays −3.0 to +4.5 dB. The early direction is within 5° at 9 or 10 of the 10 arrays of every scene; "accurate" is
  within 0.11 dB of "fast" in the medians. Image sources alone are silent at 9 or 10 arrays of 10 behind the one-cell
  slit.
- *Mirror reflections off short faces.* The strongest path of seed 1005, array 4 bends at one corner and then reflects
  off the 0.2 m end face of a one-cell wall (a door jamb) and off a room wall; at one microphone it alone carried 8.4 dB
  more energy than the FDTD signal in the window, in the evaluation that band-limited only the engine's signal.
  The array is 6.7 dB too loud with the flags of "quick" and 4.7 dB with those of "fast" (rigid; the close pairs
  without a shared face take part of the excess). A face shorter than the wavelength does not reflect like a mirror.
  Dropping the reflections off faces shorter than 0.3 m is not a fix: with the flags of "quick" it
  broke the balance between those reflections and the edge terms of their ends and raised the NLOS 90th percentile
  from 1.83 to 2.47 dB (rigid, first 56 plans). A consistent treatment of finite faces is needed (e.g. Calamia 2009).
- *More than three diffractions.* At seed 1021, array 1 the sound leaves the source room through one door and enters the
  array's room through another, bending at four corners: without fourth order the engine is 9.8 dB too low (ξ = 18: 8.6
  dB); with the presets, which include it, 2.4 dB (1.1 dB). Paths around five or more corners are left out; the first
  sound of 8 arrays of the benchmark (3 of them in final) takes one. See also Torres et al. 2001 on when higher orders
  can be dropped and Asheim and Svensson 2013 for all orders.
- *Many reflections in a diffraction leg.* Seed 1023, array 4 (6.4 dB too low, "fast", rigid) looks like a path through
  two doors, but fourth order does not change it. The FDTD is 5-11 dB stronger 8-9 ms after the first arrival, where the
  sound bounces between the walls of a corridor before and after bending at two corners, and the engine keeps 3 wall
  reflections per diffraction leg. With the flags of "quick", 4 and 6 reflections per leg made the array +5.2 and +2.2
  dB: the series of reflections converges slowly and not monotonically. On the 17 plans that have an array beyond 3 dB,
  6 reflections per leg lowered the median NLOS error from 0.65 to 0.52 dB (rigid) but left 17 arrays beyond 3 dB and
  made others worse (seed 1025, array 1: +2.5 → +5.2 dB), so the presets keep 3.

Path length: the comparison keeps the paths up to 4.5 m beyond the first arrival, and the plan path search extends to
that cut where it is longer than `max_length` (16 m). A search that stops at 16 m misses paths beyond first arrivals of
11.5 m: at the 76 arrays out of sight of dev, val and test whose cut exceeds 16 m it leaves 10 arrays more than 3 dB too
low instead of 4 and a median error of 1.39 instead of 1.01 dB ("accurate" with the flags of "quick", rigid, window from
the engine's shortest path, evaluation that band-limited only the engine's signal), e.g. seed 1058, array 0: −11.6
instead of −0.3 dB; with ξ = 18, 4 arrays instead of 0. On absorbing walls the NLOS arrays keep a mean bias of
+0.33 dB (dev and val), +0.38 dB (test) and +0.58 dB (deep-test) with "fast".

**Arrays placed without the engine.** The arrays of the benchmark were placed where paths of the engine reach them (dev,
val, test, final) or along the shortest free path (deep splits). To see whether this favours the engine, 20 further
plans (seeds 6001-6020) received nine arrays each at random positions that only keep 0.3 m from
the walls and 1.0 m from the source and from each other, with no condition on sight or paths: 61 of the 180 arrays see
the source, and of the 119 out of sight 45, 45 and 29 lie behind one, two and three or more corners. At these 119 arrays
"fast" is within 0.31 / 2.43 / 13.67 dB (rigid; 10 arrays beyond 3 dB, 99 early directions within 5°) and 0.37 / 3.60 /
10.98 dB with ξ = 18 (14 beyond 3 dB, 105 directions); image sources alone leave 65 of them silent. The median is close
to that of test, but the tail is heavier (8 % of the arrays beyond 3 dB against 3 %), and it comes from the arrays
behind three or more corners: their median error is 1.67 dB (90th percentile 7.69 dB, 9 of 29 beyond 3 dB), against 0.22
and 0.28 dB behind one and two corners. With a line of sight the median is 0.09 dB.

### Arrival coverage and level error

We repeated the rigid-wall calculation on these 20 plans with the `fast` preset in 0.10.0.
The path limit was 4.5 m beyond the first arrival at the array centre. We compared
levels with FDTD at 200 to 1,500 Hz from 1.5 ms before that arrival to 10 ms after it.

Of the 29 arrays behind three or more corners, nine had a level error above 3 dB.
At eight of those nine, the model included the first path at all four microphones.
For example, on plan 6017 at array 6, the model underestimated the level by 13.67 dB
even though every microphone received the first path. The azimuth estimated from
the four signals was within 3° of the FDTD estimate.

On plan 6018 at array 5, the estimated direction depended on how many later
paths were included. With the limit set 1.65 m beyond the first arrival,
the estimate was 185°. Increasing that allowance to 4.5 m moved the estimate
to 120°. The FDTD estimate was 186°. Both runs included the first path at
all four microphones. The shorter limit omits paths that arrive within the
10 ms window, so its agreement in direction can be misleading.

The [arrival records](guide.md#arrival-records) distinguish a missing
path from a channel with zero gain. They do not bound the error in level or direction.

## Switching between models and reciprocity

The presets switch between models at fixed lengths: in "fast" a pair of corners that share no face is integrated by
BTM when its unfolded middle leg is shorter than 3 m, and a far corner joins a chain only beyond 1.5 m (3 m in
"quick"). Two sweeps across these limits were computed with the FDTD of the benchmark (rigid walls, three arrays per
step) and evaluated with "fast" and three variants.

- *Z-shaped corridor*, middle leg from 1.70 to 4.18 m: the error of "fast" stays within 0.17 dB of BTM for every pair
  and its double-diffraction component within 0.37 dB at the sampled steps, with no visible step at the switch to
  UTD at 3 m. Over all steps the four settings ("fast", BTM only, UTD only, "accurate") differ by at most 0.40 dB
  (median 0.09 dB), and the error grows with the length of the corridor alike for all of them (−2.8 to +1.0 dB),
  which points to the limited number of reflections in its legs rather than to the switch.
- *Chicane of two thin walls*, first sound around four corners, middle leg from 0.89 to 3.30 m: below 1.5 m "fast"
  has no path around all four corners and stays within −1.7 to +1.9 dB (−0.4 to +1.2 dB above), while UTD for the
  wall-end pairs is off by up to 2.9 dB.
- *Arc of 39 arrays around a 0.2 m wall end*: the errors of "fast" lie between −0.37 and +0.09 dB with rigid walls;
  UTD for the pair along the end face is off by up to −6.0 and +4.2 dB. With absorbing walls (ξ = 18) the error of
  "fast" falls from −0.15 to −1.20 dB as the array approaches the plane of the end face and jumps to +0.08 dB where
  the first path starts to run along it: the impedance correction of a 0.2 m end face is weighted, not exact
  ([method](method.md)). Treating faces up to 0.25 m as rigid removes the step on the arc but failed the rule of the
  choice of the presets on the 577 absorbing NLOS arrays of dev and val (arrays beyond 3 dB 19 → 22, median
  0.29 → 0.44 dB), so the engine keeps the weights.

Exchanging source and receiver should leave a transfer function unchanged. The transfer function between the source
and every array centre of these sweeps was computed both ways; per path kind, the relative difference
‖G_cs − G_sc‖² / ‖G_sc‖² (in dB, the norm over the frequencies of 200-1500 Hz) and the largest difference of the
two energies ("in level"). With rigid walls image sources and single diffraction are reciprocal to rounding (−136 dB
or less), third-order chains to −85 dB, double diffraction to a median of −37 dB (at most −25 dB, 0.29 dB in level)
and fourth-order chains to a median of −18 dB (at most −13 dB, 0.69 dB in level); the relative difference of the
whole response is at most −27.6 dB (0.14 dB in level). With absorbing walls single diffraction, whose face weights
depend on the legs, is non-reciprocal up to −4 dB at arrays that graze the end face (4.2 dB in level), while the
relative difference of the whole response is at most −26.7 dB. On the 65 NLOS arrays of twelve test plans the whole
response of "fast" is reciprocal to a median of −43.6 dB with rigid walls (at most −14.6 dB, 0.52 dB in level) and
−30.2 dB with ξ = 18 (at most −12.1 dB, 0.74 dB). Its least reciprocal parts are the fourth-order chains (up to
1.7 dB in level with rigid walls and 1.8 dB with ξ = 18) and, in double diffraction, the far pairs computed by UTD:
"accurate", which integrates every pair, reaches a median of −85 dB for double diffraction with rigid walls against
−37 dB for "fast".

## Measured responses

### Meeting room to hallway

The [README figure](../README.md#comparison-with-measurements) compares diffractroom 0.10.0
with the omnidirectional channel of `roomToHallway_srcRoom_noLOS` from
[McKenzie, Schlecht and Pulkki, version 1.4](https://doi.org/10.5281/zenodo.7848561)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The drawing shows a cutaway
of the doorway and the shortest path to the receiver at 4 m. The loudspeaker is at
(1.30, 2.67, 1.50) m. The receiver moves from (0, 0, 1.55) to (5, 0, 1.55) m in 5 cm steps.

We used the `fast` preset, a 5 cm grid, rigid surfaces and a 10 cm partition.
For each receiver, we kept paths up to 4.5 m longer than the shortest one.
We filtered both responses from 100 to 1700 Hz, with full weight from 200 to 1500 Hz.
The early level is 10 times the base-10 logarithm of the sum of squared samples
from 1.5 ms before the detected onset to 3 ms after it. Both signals use an 8 kHz sample rate.

We used all four loudspeaker positions for calibration. The direct segment was clear for
297 of the 404 pairs. We added the median measured minus simulated level over these
pairs (5.79 dB) to every simulated level. The median measured level over the same pairs
defines 0 dB. We applied the same gain to the calculation with image sources alone.
The measured responses start at the first arrival, so their time axes cannot verify
absolute travel times.

On the track shown, the microphone crosses the doorway at 2.50 m. The direct path
to the loudspeaker first intersects the wall at the 2.70 m sample. From there
to 5 m, 47 microphone positions lie in the acoustic shadow. With the same path
length limit, the Image Source Method (ISM) returned an all-zero impulse response
at 41 of these positions. We show the measured levels and the calculation with
diffraction in the graph.

With diffraction, all 47 responses were nonzero. The median absolute level error
over these positions was 1.32 dB and the largest was 3.41 dB at 2.85 m.
At the illustrated position (4 m), the measured level was −14.90 dB and
diffractroom predicted −14.00 dB. ISM alone returned no response there.
The largest difference on the full track was 5.37 dB at 2.05 m, where the
loudspeaker was still in view.

### Comparison across rooms

The following comparison uses a different visibility criterion. It groups a pair
with the direct paths if the shortest path adds at most 5 mm. This includes four
additional pairs close to the shadow boundary.

Spatial room impulse responses measured along a path from a meeting room through a door into a hallway (McKenzie,
Schlecht and Pulkki, ICASSP 2021; data: Zenodo 7848561 version 1.4, CC BY 4.0): responses of a 32-capsule spherical
array in fourth-order spherical harmonics, of which the first-order channels are used, at 101 positions 5 cm apart, from
2.5 m inside the meeting room to 2.5 m inside the hallway, for four loudspeaker positions. Two of them are out of sight
of part of the path (103 source-receiver pairs); at the other 301 pairs the source is in view.

- **Scene.** The plan was read off the drawing of the dataset (door 0.8 m wide with the leaf open, rooms 2.8 m high;
  the drawing gives no wall thickness, so the wall is taken as 0.1 m thick, and 0.2 m in a sensitivity run below) and
  computed with rigid walls and "accurate", all path kinds summed. The model's ambisonic channels come from the
  pressure at the array centre and its gradient over ±1 cm. A pair counts as out of sight when the shortest path of
  the engine is more than 5 mm longer than the straight line.
- **Window.** From 1.5 ms before to 3 ms after the first arrival, 100-1700 Hz with raised-cosine tapers below 200 Hz
  and above 1500 Hz (full weight 200-1500 Hz): level of the omnidirectional channel and direction of the
  pseudo-intensity vector. The first arrival is the first sample at 20 % of the local maximum, searched within 2 ms
  of the alignment point of the measured response and of the shortest path of the model.
- **Calibration.** The level of the loudspeaker and the orientation of the measured array are unknown. One gain and
  one orientation offset per model were fitted on the pairs in sight (median), and the pairs out of sight are
  evaluated with them. A model has no sound at a pair when the early level of its omnidirectional channel is below
  −200 dB.

| model | out of sight: no sound in the window | level error median / p90 | mean | direction error median / p90 |
|---|---|---|---|---|
| image sources alone | 73 of 103 | the other 30: 45.6 / 48.5 dB too low | −43.2 dB (the 30) | 11.0° / 57.0° (30 pairs) |
| + single diffraction | 0 | 1.73 / 3.09 dB | +1.76 dB | 2.7° / 8.8° |
| + double diffraction | 0 | 0.63 / 2.73 dB | +0.72 dB | 3.0° / 8.5° |
| the engine (+ third and fourth order) | 0 | 0.63 / 2.72 dB | +0.71 dB | 3.0° / 8.5° |

In this scene of one door third-order paths change the medians out of sight by at most 0.01 dB and 0.05°,
fourth-order paths not at all. In sight the engine is within 0.61 / 1.84 dB and 1.9° / 7.5°. The mean error out of
sight comes from the source in the meeting room heard in the hallway (+1.53 dB over 46 pairs); the source in the
hallway heard in the meeting room is within +0.04 dB (57 pairs). With "fast" the medians out of sight change by at
most 0.02 dB and 0.1°. With walls of ξ = 124 (random-incidence absorption 0.06) the level error is 0.57 / 2.55 dB,
mean +0.49 dB; with a 0.2 m wall 0.84 / 1.98 dB and the direction 4.1° / 10.0° (106 pairs out of sight).

The onsets are detected because the data set aligns every response separately, so the measured responses share no
clock with each other or with the model. Anchoring the windows instead at the data set's alignment point
(measurement) and at the geometric first arrival (model) gives a median level error out of sight of 2.61 dB (mean
+2.18 dB) and a median direction error of 3.1°: the band-limited model signal rises a median of 0.5 ms before the
geometric arrival in view and 1.0 ms before it out of sight, so fixed windows take different parts of the model
response in and out of sight, and the gain fitted in view does not carry over; the directions, which do not depend on
the gain, barely change.

**Second door.** The same data set leads from an office into a kitchen through a door 0.9 m wide, its leaf open into
the office (rooms 2.9 m high); the plan was read off its drawing in the same way, and an object drawn in the office,
presumably a desk, is not modelled. Of the 404 source-receiver pairs of the four loudspeaker positions, 93 are out of
sight: 47 with the receiver in the kitchen and the source in the office, and 46 with the receiver in the office and
the source in the kitchen. With one gain and one orientation fitted on the 311 pairs in view (medians 0.91 dB and 3.5°
there), "accurate" is within a median of 0.82 dB (90th percentile 2.18 dB) and 2.6° (9.3°) at the 47 kitchen pairs,
but 3.43 dB (5.73 dB) and 18.6° (49.1°) at the 46 office pairs. Both groups lie at similar depths in the shadow (the
shortest free path is a median of 0.45 and 0.35 m longer than the straight line), so the depth does not explain the
difference; the office side holds that object and the open door leaf, whose position was taken from the drawing;
we used the original plan for the level comparison. Image sources alone leave 79 of the
93 pairs silent. Single diffraction alone gives 2.91 dB and 4.0° at the kitchen pairs and 2.44 dB and 15.8° at the
office pairs; double diffraction brings the kitchen pairs to 0.81 dB, while at the office pairs it lowers the mean
error from +2.04 to +0.13 dB but raises the median absolute error to 3.43 dB; third- and fourth-order paths change
these medians by at most 0.01 dB. "fast" gives 0.82 dB and 2.6° at the kitchen pairs and 3.38 dB and 19.2° at the
office pairs. With fixed anchors as above, the 93 pairs give 2.91 dB (mean +1.44 dB) and 6.4°.

![Plan of the meeting room and the hallway with the receiver line and the two loudspeakers; for each loudspeaker the early level along the line (measured, the engine and image sources alone) and the direction (measured and the engine)](fig/measured_path.png)

(a) The meeting room and the hallway in the frame of the data set (the hallway is cut), the receiver line, the two
loudspeakers that are out of sight of part of it and, dashed, the line from each through the edge that hides the
line beyond it: the jamb for the loudspeaker in the meeting room, the end of the open door leaf (the bar on the
hallway side of the door) for the one in the hallway. (b, c) Early level and (d, e) direction along the line for
each of them ("accurate", rigid walls, one gain and one orientation per model fitted at the positions in view; levels
relative to the largest measured one; directions counterclockwise from the line, 0° towards its 5 m end); shaded:
out of sight, dotted: the door. The navy bars under (b) and (c) mark the 73 positions out of sight where image
sources alone are silent; at the other 30 they are 16-50 dB too low and below the axis, as at the first three
positions counted as in view in (c), where the model's door leaf blocks the straight line but the path around it is
less than 5 mm longer.

**A second building.** "The Office" of Treybig, Stolz and Werner (data: Zenodo 22702503, CC BY-NC-SA 4.0) was
measured with seven microphones, one at the centre and six 5 cm from it on three orthogonal axes, 1.61 m above the
floor on a robot that drove along four lines through an office and the hallway in front of it (278 positions), for
three loudspeakers in the office at the same height.

- **Scene.** The office (4.1 m × 4.1 m) joins a hallway 40 m long and 2.3 m wide through a door 0.86 m wide in a
  0.26 m wall. The office and the door were read off the drawing of the data set, the hallway off that of a companion
  data set in the same building (Zenodo 13987509); the reflection of the far wall of the hallway measured in view
  arrives where 2.3 m puts it, while the drawing of this data set scales to 1.94 m. All surfaces are rigid, and
  furniture is not modelled. The plan has one
  height: 2.34 m, the suspended ceiling of the hallway, where every position out of sight stands; the office ceiling,
  3.28 m in the measured responses, is a sensitivity run.
- **Array.** The direct sound at the 123 pairs in view with a clear direct sound (300-6000 Hz) turns the array 5.3°
  from the robot's recorded heading (4.6-5.9° on the four lines) and delays the outer channels by fixed amounts of
  −7.6 to +19.3 µs. We applied both corrections to every pair.
- **Repeatability.** For each pair we took the lowest correlation between repeats across the seven channels
  at 200-1500 Hz, from 1.5 ms before to 10 ms after the alignment point.
  We excluded 32 of 834 pairs below 0.96 from scoring, leaving 135 in view and 667 out of sight in the hallway.
- **Window.** On the seven channels at 200-1500 Hz: the energy and the SRP-PHAT azimuth from 1.5 ms before to 3 ms after
  the onset (the window of the first data set), and the energy and the phase differences of the 21 microphone pairs over
  10 ms (the window of the random plans). The measured onset is searched from 10 ms before the alignment point of the
  data set, since at 59 pairs out of sight the sound through the door starts more than 1 ms before it. One gain per
  model is fitted in view; the array is calibrated, so no orientation is fitted.

Image sources alone leave 422 of the 667 pairs out of sight silent (no path arrives before the end of the 10 ms window)
and are off by a median of 25.9 dB at the others (mean −23.7 dB). "accurate" (ceiling 2.34 m) gives sound to all of
them, with a median absolute early level error of 1.22 dB (90th percentile 3.89 dB, 94 pairs beyond 3 dB, mean +1.00
dB); in view the median is 1.14 dB. Single diffraction alone gives 4.73 dB and double diffraction 1.23 dB; third- and
fourth-order paths and "fast" change the median by at most 0.02 dB. The error does not depend on the depth: 1.20 dB
behind one corner (504 pairs) and 1.27 dB behind two (163). The early azimuth of the engine is within 5° of the measured
one at 276 of the 667 pairs (median difference 7°). Most of this difference lies in the measured azimuth: in view the
engine's azimuth lies a median of 0.0° from the loudspeaker direction and the measured one 5.9° clockwise of it after
the calibration from the direct sound at 300-6000 Hz, 8.1-8.4° on lines 1, 3 and 4 along the hallway and 0.3° on line 2
through the door, so that no single turn of the array removes it at 200-1500 Hz. With one orientation offset fitted in
view, as for the first data set (here −6°), 518 of the 667 pairs agree within 5°. The phase differences of the
microphone pairs differ from the measured ones by a median of 11.3° out of sight and 12.4° in view. Over the 10 ms
window the median level error is 3.40 dB. With the office ceiling (3.28 m) for the whole plan the median early error is
2.07 dB, and with the hallway 1.94 m wide as drawn 1.40 dB (663 pairs out of sight). With the windows at fixed anchors,
at the 608 pairs out of sight whose measured onset is at most 1 ms before the alignment point, it is 1.51 dB.

### Microphone orientation

We estimated the azimuth of the early sound in the two [McKenzie et al. rooms](https://doi.org/10.5281/zenodo.7848561)
with diffractroom 0.8.0. We used the `fast` preset, rigid walls and a path limit
4.5 m beyond the shortest path. The reference was the measured azimuth in the
onset-aligned window above. We fitted one orientation offset per scene and
method using only positions in sight.

The gradient estimate uses pressure samples 1 cm to either side of the
microphone on each axis. The [dipole estimate](guide.md#directivity) uses
three orthogonal dipoles at the centre. Both use the same centre pressure.
The table gives the median and 90th percentile of absolute azimuth error
at positions out of sight.

| Source to receiver | Pairs | Gradient | Dipoles |
|---|---:|---:|---:|
| Hallway to meeting room | 57 | 3.10° / 7.40° | 2.73° / 7.00° |
| Meeting room to hallway | 46 | 2.41° / 8.72° | 2.07° / 10.58° |
| Kitchen to office | 46 | 17.84° / 49.19° | 18.91° / 50.18° |
| Office to kitchen | 47 | 2.53° / 9.05° | 3.23° / 5.66° |

The dipoles need only one receiver position. Both estimates had their largest
errors with the source in the kitchen. Of the 46 positions out of sight in
the office, 16 exceeded 30° with the gradient and 17 with the dipoles.
These measurements test the estimated direction of the sound. They give
no calibration for the polar pattern of a particular microphone.

**Which way to point a cardioid.** We formed pairs of opposing cardioids from
the measured and simulated first-order channels. We aligned the measured array
with the floor plan using the median difference between measured and geometric
azimuths at positions in sight. Along the line of travel, the simulation and
measurements agreed on which cardioid received more early energy at all
196 positions out of sight.

Across the line of travel, the simulation picked the opposite direction at
27 of 46 positions with the source in the kitchen and the receiver in the office.
There were no reversals in the other three groups. The `accurate` preset
gave the same 27 reversals. Moving the open door leaf sideways by 5 cm or
changing its length by 5 cm gave 18 to 26 reversals across four variants.
With the original geometry and the fixed time windows described above,
17 reversals remained.

At 12 of the 27 reversals the measured energy difference between the two
cardioids was at least 3 dB. We repeated the comparison in 0.9.0 and found
the same 27 reversals. Removing the door leaf from the model left
7 reversals, all below 3 dB. In a separate rigid-wall FDTD simulation
with a 16.7 mm grid, removing the leaf reduced the count from 30 to 8.
These comparisons measure sensitivity to the floor plan. They do not
establish the position of the door during recording.

## A screen on a rigid floor

The [BRAS measurements](https://doi.org/10.14279/depositonce-6726.3) include
16 source and receiver pairs around a freestanding barrier (scene RS5).
We modelled it as a 4.75 m wide, 2.066 m high screen on a rigid floor.
We used the loudspeaker's on-axis response. A level correction of −0.92 dB
derived from the five unobstructed pairs was applied to all 16 pairs.

For each pair the comparison started 0.5 ms before the first arrival and
ended 0.3 ms before the earliest arrival around either side of the screen.
For a window of length $T$ seconds we compared energy from the higher of
500 Hz and $2/T$ Hz to 8 kHz.

The mean absolute level difference was 0.91 dB for the 11 obstructed pairs.
Extending the window by 3 ms raised it to 1.07 dB. The five pairs used for
calibration had a mean absolute difference of 1.02 dB in the original window.
These measurements cover one screen and floor arrangement.

## An independent FDTD data set

The Extended Room Transition Dataset (Götz, Schlecht and Pulkki; data: Zenodo 12169116 version 1.0, CC BY 4.0) holds
2833 responses of a 3D FDTD simulation of the meeting room and the hallway above, on a simplified
grid-aligned plan with a 1.0 m door without leaf; in its first variant the walls of the two rooms have absorption
coefficients 0.12 and 0.042. This plan was computed with "fast" and the energy compared from 1.5 ms before to 10 ms
after the geometric first arrival at 200-1500 Hz, with the source spectrum identified from the direct sound of the data
set and no fitted gain. As the engine takes one impedance per scene, each receiver was computed with the impedance of
its own room on every surface, converted from the absorption coefficient at normal incidence (ξ = 31.3 and 93.2). In
view (242 receivers, every fourth) the median absolute error is 0.09 dB (mean +0.08 dB). Out of sight (1868 receivers in
the hallway around the jambs) it is 1.05 dB with a mean of +1.11 dB, and 0.88 dB with "accurate" at every second of
them (934). The bias depends on the impedance the engine is given: with the meeting-room value on every surface
instead, computed at the same 934, the mean error there behind two corners (above the door in the plan) goes from
+1.70 to +0.24 dB and behind one corner from +0.65 to −1.23 dB, so one impedance per scene cannot settle where in that
range the engine lies; rigid walls give +2.00 dB. Image sources alone have no path to 1569 of the 1868 receivers out
of sight. At 1.5-2.6 kHz the medians are 0.15 dB in view and 0.64 dB (mean +0.70 dB) at the same 934 out of sight.

## Diffuse tail

Three random plans (seeds 202, 707, 101) were computed with FDTD for 0.4 s with ξ = 18. After 60 ms their T20 is
mostly 0.25-0.30 s, 10-30 % longer than the Eyring value of the whole plan as one room, while the late energy
(60-300 ms) differs by ±4-8 dB between arrays of the same plan, highest in the source's room.

- The diffusion equation on the occupancy grid gives T20 about 10 % shorter than the FDTD (hence the stretch 1.1)
  and an absolute late energy 2.3-2.4 dB higher on all three plans (hence −2.3 dB).
- The RMS error of the late level between arrays is 1.9-2.0 dB, against 0.7-3.3 dB for a tail of the same level
  everywhere; the diffusion model is clearly better only on the plan with strong coupling between rooms.
- The synthetic noise reproduces the pair coherence sinc(kd) within ±0.01-0.05 (500 Hz: 0.938 against 0.939; 1 kHz:
  0.774 against 0.769). In a 6 m × 6 m room the synthetic tail has T20 = 0.32 s, against 0.31 s for Eyring × 1.1.

An empty flat room is not diffuse: in a 12 m × 6 m × 2.5 m box (ξ = 18) the FDTD T20 after 60 ms is 1.4-3 times the
Eyring value, because modes running parallel to floor and ceiling decay slowly when the absorption of a locally
reacting surface vanishes at grazing incidence. The diffusion tail does not reproduce this; furnished rooms are
expected to be closer to diffuse, and level and decay should be calibrated on recordings.

## Doorway maps

The maps use the same three rooms as the [README](../README.md)
opening animation. The source and receivers are 1.5 m above the floor. The source is at (1.7, 4.4) m
on an 8.8 m by 6.2 m plan with a ceiling height of 2.5 m. Path lengths are limited to 13 m.

At each position we sum the complex pressures of the included paths before computing the mean squared
magnitude over 250 to 1600 Hz in 25 Hz steps. Levels are in dB relative to direct sound at 1 m.
We use the same 4,704 positions on a 5 cm grid in the upper-right room for every order. The level exceeds
−60 dB at 691 positions for ISM, 3,981 with first-order diffraction and 4,704 with second-order diffraction.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="fig/diffraction_orders_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="fig/diffraction_orders_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="fig/diffraction_orders_dark.png">
    <img alt="Three maps show the sound level with ISM and with first- and second-order diffraction. Two close-ups show where adding third- and fourth-order paths lowers the level in blue or raises it in orange." src="fig/diffraction_orders.png" width="850">
  </picture>
</p>

The close-ups subtract the previous cumulative level at each position. With third-order paths included,
the level falls at 3,799 positions. With fourth-order paths added, it falls at 1,455. The colours saturate
at ±4 dB. The median absolute changes use the full range. These changes describe the effect of including
more paths. They do not measure agreement with a recording.

## Speed

### Four impulse responses in 0.7.0

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="fig/devices_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="fig/devices_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="fig/devices_dark.png">
    <img alt="The Numba and Triton waveforms overlap at the first microphone. In 0.7.0 the median times for four responses were 37.60 s with PyTorch and 4.19 s with Numba on CPU, and 2.78 s with PyTorch and 0.37 s with Triton on CUDA." src="fig/devices.png" width="740">
  </picture>
</p>

We measured the time from loading
[plan.png](../examples/plan.png) with `Room.from_image` to receiving four waveforms from `room.rir`.
Each run builds the room and searches for paths. The 460 by 400 pixel plan spans 9.2 m.
The source was at (1.7, 6.6, 1.4) m. Four microphones formed a square with 6.67 cm sides
centred at (7.0, 4.75, 1.2) m. We used the `fast` preset, `xi=18`, a 10 m path limit and a
2 kHz upper frequency limit. Each response spans 50 ms at 16 kHz.

| Device | Edge integrals | Median | Range |
| --- | --- | ---: | ---: |
| CPU | PyTorch | 37.60 s | 33.19 to 40.54 s |
| CPU | Numba | 4.19 s | 3.79 to 4.60 s |
| CUDA | PyTorch | 2.78 s | 2.66 to 2.91 s |
| CUDA | Triton | 0.37 s | 0.34 to 0.40 s |

All four settings used Numba for path search. The CPU ran in float64 on four cores of a Core i5-13500
and the GPU in float32 on a GeForce RTX 4060 Ti. Other CPU cores were in use. We used Python 3.10.12,
PyTorch 2.10.0, Numba 0.62.1, Triton 3.6.0 and CUDA 12.8. We warmed up each setting twice, varied
the order over ten timed rounds and synchronized CUDA before and after each GPU run.

For each microphone we divided the largest absolute sample difference by the peak absolute amplitude
of its PyTorch CPU response. The largest difference across all settings and runs was 0.00148%.
The plot shows the first microphone from 15 to 26 ms in the first timed round.

### Repeated frequency sweeps in 0.7.0

We prepared paths from one source to four microphones across a doorway with `Room.prepare`.
The first call to `transfer` used 100 to 600 Hz. The second applied a cardioid source pattern
and used either the same frequencies or 700 to 1350 Hz. Both bands used 50 Hz steps.
We set `btm_grid_hz=1400` so both bands used the same integration grid.

| Second call | `reuse=False` | `reuse=True` |
| --- | ---: | ---: |
| Change directivity | 11.02 ms | 2.22 ms |
| Change directivity and frequency band | 11.47 ms | 2.27 ms |

These are medians of nine paired runs on one Core i5-13500 thread with the Numba kernel.
We alternated the order and cleared the cache before each pair of calls. The first call took
about 11 ms in both modes. Reuse kept 44,960 bytes of arrays and keys across the four channels.
The complex responses matched exactly in both bands.

### Moving microphones in 0.7.0

We moved four microphones by different distances during playback of four sources on response grids using
`variable_delay=True`. The test used synthetic responses with a direct arrival and a delayed reflection.
A 128-sample block at 48 kHz lasts 2.67 ms. We timed `set_array` and `step` together on one Core i5-13500
core over 240 blocks per version, with two runs per version in opposite order.

| Block length | 0.6.0 median | 0.7.0 median | 0.7.0 maximum |
| --- | ---: | ---: | ---: |
| 128 samples | 2.85 ms | 1.70 ms | 1.85 ms |
| 512 samples | 3.72 ms | 2.83 ms | 3.10 ms |

The sampled waveforms matched. With another job on the same physical core, 89 of the 240 short blocks
in 0.7.0 exceeded 2.67 ms. Block duration, channel count and CPU load all affect playback.

### Four impulse responses in 0.6.0

The 0.6.0 test used the same plan, source, array and acoustic settings as the four-response test
above, with the default PyTorch kernels. CPU placement and background load can vary between measurements.
Compare kernels within the same test.

We used Python 3.10.12, PyTorch 2.10.0 with four CPU threads and CUDA 12.8. After two warm-up runs
on each device, we timed ten pairs of runs, alternating which device ran first. We synchronized CUDA
before and after each GPU run.

| Device | Median | Range |
| --- | ---: | ---: |
| Core i5-13500 | 25.07 s | 23.25 to 29.99 s |
| GeForce RTX 4060 Ti | 2.89 s | 2.86 to 2.93 s |

For each channel we divided the largest absolute sample difference by the peak absolute CPU amplitude.
The maximum across all channels and runs was 0.00134%.

### Second-order integral in 0.2.0

The comparison used `fast` on three four-microphone arrays per plan (seeds 202, 707, 1001 and 1002), ξ = 18,
100-1699 Hz in 1 Hz steps and paths up to 4.5 m beyond the first arrival. Both kernels used the same paths.
After a warm-up, we alternated the kernels and timed three transfers each. Each entry below is a median over
the 12 arrays. The last column uses the ratio of the two times on each array.

| Device and precision | PyTorch | Optional kernel | Speed ratio |
|---|---:|---:|---:|
| Core i5-13500, four cores, float64 | 14.27 s | Numba, 6.53 s | 2.34 |
| RTX 4060 Ti, float32 | 2.66 s | Triton, 0.89 s | 2.22 |

For each microphone we divided the largest absolute difference in the complex transfer function by the largest
magnitude of the PyTorch result. The maximum over the arrays and repeats was below 2 × 10⁻¹⁵ on the CPU and
4 × 10⁻⁶ on the GPU. Timings exclude path search and compilation. See the [timing example](../examples/README.md#timing).

### Presets in 0.1.0

Per array of four microphones, absorbing walls, 100-1699 Hz in steps of 1 Hz, paths up to 4.5 m longer than the first
arrival (as in the comparison, whose 10 ms window they cover), path search with numba, on an idle RTX 4060 Ti
(`examples/benchmark.py --device cuda --seeds 202,707,1001,1002 --presets fast,quick,accurate --out benchmark_gpu.json`,
3 arrays per plan, `examples/results/benchmark_gpu.json`): path search median 0.16 s (max 0.64 s) and transfer functions
3.1 s (max 5.0 s) with "fast", 0.04 s (max 0.13 s) and 1.15 s (max 2.5 s) with "quick", 0.20 s (max 0.59 s) and 5.3 s
(max 12.8 s) with "accurate". The median transfer time of "quick" is 37 % of that of "fast" (24-70 % per array, median
41 %). The extra time of "fast" goes to the paths of third and fourth order: for the first microphone of plan 202, array
1, "quick" finds 430 paths of third order and none of fourth, "fast" 1633 and 7116, and the transfer functions of "fast"
take 1.7 times as long. `examples/benchmark.py` measures the same on any machine; on a laptop CPU (Intel Core i5-1335U,
numba) it gave, over six arrays of plans 202 and 707 (`examples/results/benchmark.json`), path search median 1.2 s (max
4.9 s) and transfer functions 90 s (max 192 s) with "fast", 1.8 s (max 10.2 s) and 251 s (max 594 s) with "accurate",
and in a separate run on the same arrays (`--presets quick --out benchmark_quick.json`) 0.08 s (max 0.19 s) and 12 s
(max 38 s) with "quick". Across these two runs the median transfer time of "quick" on the CPU is 14 % of that of
"fast" (9-20 % per array, median 16 %), against 37 % in the one run on the GPU. "quick" leaves out fourth order, far
corners closer than 3 m and close pairs that share no face; where the first sound bends at one or two corners this
changes the error little, deep in the shadow it leaves arrays wrong (choice of the presets, above). The cost of each
flag alone was not measured.

The cost grows steeply with the path length: on plan 707 of `Room.random` (ξ = 18, source and out-of-sight array from
`random_source` and `random_points` with seed 707) one microphone at 50 frequencies up to 2 kHz took 36 s with paths
up to 4.5 m beyond the first arrival (9.2 m), 108 s up to 10 m and 3320 s up to 16 m on the same CPU ("fast", path
search included).

## References

- T. McKenzie, S. J. Schlecht and V. Pulkki, "Acoustic analysis and dataset of transitions between coupled rooms,"
  Proc. IEEE ICASSP, 481-485 (2021). Data: doi:10.5281/zenodo.7848561 (version 1.4, CC BY 4.0).
- G. Götz, S. J. Schlecht and V. Pulkki, "Extended Room Transition Dataset (ERTD) of room impulse responses in
  coupled rooms," Zenodo (2024), doi:10.5281/zenodo.12169116 (version 1.0, CC BY 4.0).
- L. Treybig, G. Stolz and S. Werner, "Spatial room impulse response dataset: A robot's journey through coupled rooms
  of a reverberant university building – The Office," Zenodo (2026), doi:10.5281/zenodo.22702503 (CC BY-NC-SA 4.0).
- G. Stolz, G. Götz, L. Treybig, S. Werner and F. Klein, "Spatial room impulse response dataset: A robot's journey
  through coupled rooms of a reverberant university building," Zenodo (2024), doi:10.5281/zenodo.13987509
  (CC BY-NC-SA 4.0).
- R. R. Torres, U. P. Svensson and M. Kleiner, "Computation of edge diffraction for more accurate room acoustics
  auralization," J. Acoust. Soc. Am. 109(2), 600-610 (2001).
- A. Asheim and U. P. Svensson, "An integral equation formulation for the diffraction from convex plates and
  polyhedra," J. Acoust. Soc. Am. 133(6), 3681-3691 (2013).
- P. T. Calamia, "Advances in edge-diffraction modeling for virtual-acoustic simulations," PhD thesis, Princeton
  University (2009).
- F. Sgard, H. Nelisse and N. Atalla, "On the modeling of the diffuse field sound transmission loss of finite
  thickness apertures," J. Acoust. Soc. Am. 122(1), 302-313 (2007).
- F. P. Mechel, "The acoustic sealing of holes and slits in walls," J. Sound Vib. 111(2), 297-336 (1986).

The methods of the engine are referenced in [method](method.md#references).
