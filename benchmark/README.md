# FDTD floor-plan benchmark

Compare a room acoustics model with 3D finite-difference time-domain (FDTD) simulations.
Each floor plan has one source and nine four-microphone arrays. Walls and door jambs block
the direct path to most arrays. The data cover both rigid and absorbing surfaces.

[`evaluate.py`](evaluate.py) compares sound level, arrival direction and phase at the microphones.
For execution times, see [Timing](../examples/README.md#timing).

## Data

Download [`benchmark.zip` from Zenodo](https://doi.org/10.5281/zenodo.25121120) (190 MB, CC BY 4.0).
Extract it outside the repository. Set the environment variable `BENCH_DIR` to the extracted
`benchmark/` directory containing `manifest.csv`, `source.npz` and `plans/`.

## Evaluation

[Install diffractroom](../README.md#install) and run the commands from the repository's
`benchmark/` directory. The first command scores the `fast` preset. The second uses the
Image Source Method (ISM) with the reflection orders of the `accurate` preset.

```bash
python evaluate.py "$BENCH_DIR" --preset fast --splits test
python evaluate.py "$BENCH_DIR" --preset accurate --kinds spec --splits test
```

Each command scores both wall conditions on the full `test` split. To start with one plan,
add `--plans 1081 --walls rigid`. Plan seeds must belong to the selected [splits](#splits).
Without `--splits`, the script runs `val,test`.

To include a shortest path with five bends, add `--set shortest_fifth=true`.
Use `--kinds d5` to isolate its contribution. Arrays without such a path will be silent.
To omit floor and ceiling reflections, add `--set floor_ceiling_order=None`. The reference fields include both planes.

The summary separates arrays with a direct path to the array centre (LOS) from those
without one (NLOS). It excludes silent arrays from level statistics and reports their count.
Use `--out` with a JSON file path to save one row per array and wall condition, including
the phase error and signed level errors by band.

To vary the length of the response used for scoring, add `--windows-ms 2 3 5 7 10`
or pass `windows_ms=(2, 3, 5, 7, 10)` to `evaluate`. Each window starts 1.5 ms
before `t_first_s` and ends the specified number of milliseconds after it.
The evaluator computes each transfer once. Each output row gives the window
end in `after_ms`, the level errors
in `db`, the phase error in `ipd_deg` and the two directions in `az_fdtd_win` and
`az_model_win`. The summary groups arrays by the first path at the array centre.
`active_channels` counts microphones with a signal. If only some microphones
receive a signal, the level includes their contributions and the missing
channels contribute zero. A silent array has no level score. Only complete
arrays have a phase score and a predicted direction. All arrays count in
the denominator of the direction success rate.

### Paired comparisons

For closely spaced openings, compare the fast preset with
`--set third_order_pairs=relative`. Use `--set shortest_only=true` to isolate a single
route per microphone. Save both runs with the same windows, plans and wall conditions.

```bash
python evaluate.py "$BENCH_DIR" --splits val --windows-ms 3 10 --out fast.json
python evaluate.py "$BENCH_DIR" --splits val --windows-ms 3 10 --set third_order_pairs=relative --out relative.json
python compare.py fast.json relative.json
```

[`compare.py`](compare.py) reads the two files without rerunning the simulations.
It checks the reference fields, source and microphone positions, geometry and timing.
Duplicate or unmatched rows stop the comparison.

Each change is the mean over paired arrays, second run minus first. A positive change
in the fraction within 5 degrees means more correct directions. A negative change in
absolute level error (200 to 1500 Hz) or phase error means a smaller error. Level
requires a signal in both runs. Phase requires all four channels in both. Direction
counts every array, including silent and partial arrays.

The 95% percentile intervals use 2,000 bootstrap samples of whole plans within each
group. Arrays from the same plan stay together. A single plan gives no interval.
With few plans the intervals can be unstable.

### Python

```python
import os
from evaluate import evaluate, package_transfer, summary

rows = evaluate(os.environ["BENCH_DIR"], package_transfer("fast"), splits=("test",))
print(summary(rows))
```

To score another model, replace `package_transfer("fast")` with a function
`transfer(plan, walls, array, freqs, lmax)`. The evaluator passes the [plan data](#files)
and seed in a dictionary, the wall condition (`"rigid"` or `"xi18"`), an array index
from 0 to 8, frequencies in Hz and a path length limit in metres. The limit is the
shortest path length to the array plus 4.5 m.

Return finite complex transfer functions of shape `(4, len(freqs))` in the order of
`plan["microphones"][4 * array : 4 * array + 4]`. The reference is the free field at 1 m.
With time dependence $e^{j\omega t}$, a direct path of length $L$ gives $e^{-jkL}/L$,
where $k$ is the wavenumber.

### Metrics

The evaluator multiplies the transfer functions by the source spectrum `Q` before the
inverse Fourier transform. It applies the same 100-1700 Hz taper to the model and FDTD
signals. Both windows start 1.5 ms before `t_first_s`. The early window ends 3 ms after
that time and the longer window ends 10 ms after it.

| Metric | Interpretation |
| --- | --- |
| Level | The evaluator sums energy across the four microphones and reports model level minus FDTD level in dB. Compare `early_db` with `db[-1]` for 200-1500 Hz in the early and longer windows. The first five entries of `db` cover narrower bands in the longer window. |
| Direction | Steered response power with phase transform (SRP-PHAT) estimates azimuth at 200-1500 Hz. The summary counts early estimates within 5° of FDTD. |
| Phase | `ipd_deg` is the median absolute phase difference error across microphone pairs and frequencies at 200-1500 Hz in the longer window, weighted by the FDTD cross-spectrum magnitude. |
| Silence | `silent` is true if every model spectral magnitude in the longer window is at most $10^{-30}$. Level and phase errors are then undefined. Each window has its own silence check for azimuth. |

A delayed response can match the level in the longer window while contributing little energy
to the early one. Check `early_db` alongside the early direction. A silent early window gives
`null` for both `early_db` and `az_model_early` in the JSON output.

## Scenes

- **Plans.** 12 m × 12 m windows of the procedural generator (`diffractroom.floorplan.random_floorplan`): corridors,
  rooms behind 0.2 m walls, doors 0.8-1.2 m wide. Occupancy grid of 0.2 m cells, walls from floor to ceiling, rooms
  2.5 m high.
- **Source and arrays.** Source 1.4 m above the floor; nine square arrays of four microphones (side 66.7 mm), 0.2 m
  above the floor. Positions are snapped to the FDTD grid and stored as used. In `dev`, `val`, `test` and `final` the
  arrays out of sight were placed only where a path with at most two diffractions and at most one wall reflection per
  leg (plan length up to 14 m) reaches them. Arrays that only paths around three or more corners reach are therefore
  rare there: the shortest path to the array centre bends at three or more corners at 195 of the 1290 arrays out of
  sight of `dev`, `val` and `test` (at four or more at 27), and at 145 of the 770 of `final` (23).
- **Deep shadow.** The plans of `deep-dev` and `deep-test` come from the same generator, but their arrays are placed
  by the shortest free path around the walls (`Geometry.shortest_path`), whether or not the engine reaches them: per
  plan, out of sight and with a shortest path of at most 14 m, up to three arrays behind four or more corners, at
  least five behind three or more in all, the others behind one or two. Of their 530 arrays out of sight, 295 are
  behind three or more corners and 82 behind four or more. One array of `deep-dev` (seed 2016, array 6) is in sight
  of the source after the snapping.
- **Walls.** Rigid, or walls, floor and ceiling locally reacting with a real specific impedance ξ = 18
  (random-incidence absorption 0.32).
- **FDTD.** Grid 1.67 cm, 60 ms. On a finer grid (1.11 cm) the errors of the engine out of sight changed by a median
  of 0.17 dB (90th percentile 0.45 dB) on eight `val` plans, including a shift of the microphones of up to 1.4 cm
  along each plan axis between the cell centres of the two grids; with the source and the microphones on grid points both grids share
  (eight `test` plans) the FDTD level itself changed by a median of 0.06 dB. Comparisons use 200-1500 Hz.

The shortest path to the centre can differ from the one to the first microphone.
The number of corners varies across microphones at 51 of the 3,555 arrays.
The centre path has four bends at 124 arrays and five at eight. These 132 arrays
occupy 69 plans. When estimating uncertainty, resample entire plans so that
neighbouring arrays stay together.

## Splits

The table describes how the original presets were chosen. All splits have
since been used to study path coverage and the effect of the scoring window.

| split | plans | use |
|---|---|---|
| `dev` | 16 (seeds 101, 111, 202, 222, 303, 333, 404, 444, 505, 555, 606, 666, 707, 777, 808, 888) | the engine and its parameters were developed on them; the presets were chosen on them with `val` and `deep-dev` |
| `val` | 80 (seeds 1001-1080) | presets compared; they revealed an error in the absorbing-wedge factors, which was fixed |
| `test` | 120 (seeds 1081-1200) | checked the selected presets against criteria set in advance |
| `deep-dev` | 20 (seeds 2001-2020) | fourth-order diffraction and the presets were chosen on them |
| `deep-test` | 39 (seeds 2022-2060; seed 2021 is missing: none of 20 windows of its map allowed the placement) | like `test` |
| `final` | 120 (seeds 9001-9120) | generated after preset selection with the placement rule of `test`. The evaluation and comparison with `test` were specified before generation. |

395 plans, 3555 arrays, 2590 of them out of sight. Models tuned on this benchmark should be tuned on `dev`, `val` and
`deep-dev` and reported on `test`, `deep-test` and `final`.

## Files

| file | contents |
|---|---|
| `plans/plan_<seed>.npz` | `occupancy` [62, 62] uint8 (rows along y, 1 = solid, grid corner at the origin), `cell` (0.2 m), `height` (2.5 m), `source` [3], `microphones` [36, 3] (array a: rows 4a to 4a + 3), `centres` [9, 2], `fs` (Hz), `pressure_rigid` and `pressure_xi18` [n, 36] float32 (FDTD pressure from t = 0), `xi` (18) |
| `source.npz` | `f` (Hz) and `Q` (complex): spectrum of the FDTD source in free field at 1 m, on the rfft grid of 2^15 points at `fs`; `delay`: the source pulse peaks this long after t = 0 |
| `manifest.csv` | one row per array: `split`, `plan`, `array`, `los` (1 = the plan segment from the source to the array centre is free), the first arrival, from the geometry alone (the shortest free path around the walls, `Room.first_arrival`): `first_kind` (`spec` for the direct sound, `d1`, `d2`, ... for the number of corners it bends at, also in `first_corners`), `first_length_m` (3D, the shortest over the four microphones), `first_azimuth_deg` (the direction it comes from at the centre, counterclockwise from +x), `first_modelled` (1 = the benchmark path set includes it), `t_first_s` (`delay` + `first_length_m` / 343 m/s: where the windows start, 1.5 ms earlier), `centre_x`, `centre_y` |

All positions are in metres in the frame of the occupancy grid. The FDTD pressure includes
the source pulse. Its free-field spectrum at 1 m is `Q`.

## Fast preset in 0.4.0

We evaluated all 395 plans under both wall conditions. The splits are unchanged since 0.1.0.
Each row covers the arrays out of sight. Level errors are in dB at 200-1500 Hz over the 10 ms window.
The last column counts early directions within 5° of the FDTD result.

| Split | Walls | Arrays | Silent | Absolute error median / p90 / max | Signed mean | Absolute error > 3 dB | Within 5° |
|---|---|---:|---:|---:|---:|---:|---:|
| dev | rigid | 93 | 0 | 0.23 / 0.85 / 3.65 | +0.08 | 1 | 88 |
| dev | ξ = 18 | 93 | 0 | 0.28 / 1.72 / 3.64 | +0.39 | 2 | 89 |
| val | rigid | 484 | 0 | 0.25 / 1.44 / 10.50 | +0.08 | 12 | 450 |
| val | ξ = 18 | 484 | 0 | 0.29 / 1.45 / 6.26 | +0.31 | 16 | 455 |
| test | rigid | 713 | 0 | 0.24 / 1.18 / 10.57 | +0.18 | 23 | 673 |
| test | ξ = 18 | 713 | 0 | 0.32 / 1.52 / 8.53 | +0.36 | 26 | 675 |
| deep-dev | rigid | 179 | 0 | 0.56 / 4.58 / 15.68 | -0.24 | 28 | 156 |
| deep-dev | ξ = 18 | 179 | 0 | 0.82 / 3.85 / 11.71 | +0.34 | 28 | 157 |
| deep-test | rigid | 351 | 0 | 0.46 / 2.40 / 10.95 | +0.04 | 22 | 311 |
| deep-test | ξ = 18 | 351 | 0 | 0.64 / 2.51 / 10.88 | +0.57 | 28 | 315 |
| final | rigid | 770 | 0 | 0.27 / 1.58 / 8.50 | +0.29 | 35 | 713 |
| final | ξ = 18 | 770 | 0 | 0.35 / 1.96 / 7.15 | +0.51 | 36 | 716 |

Versions 0.4.0 and 0.2.0 produced sound in all 7,110 cases and gave the same early azimuths.
The two versions differed by less than 2 × 10⁻⁶ dB in level error and 10⁻⁴° in phase-difference error.

To run all splits in single precision, use CUDA with the [Triton kernel](../docs/guide.md#installation-options).

```bash
python evaluate.py "$BENCH_DIR" --device cuda --preset fast --set btm_kernel=triton \
    --splits dev,val,test,deep-dev,deep-test,final
```

## Reference results in 0.1.0 (test, final and deep-test)

Arrays without a line of sight to the source, levels in dB (absolute error median / p90 / max and signed mean over the
arrays that are not silent), directions of the early window within 5° of the FDTD. `test`: 120 plans, 713 arrays;
`final`: 120 plans, 770 arrays; `deep-test`: 39 plans, 351 arrays. The table uses version 0.1.0 (fourth
order, far corners from 1.5 m and the close pairs without a shared face included;
[docs/validation.md](../docs/validation.md)). They were computed on a GPU, where the package computes in float32 by
default; on a CPU it computes in float64, which on the 144 arrays of `dev`, each with both kinds of walls, changed the
broadband level of single arrays by up to 0.16 dB and the medians by up to 0.006 dB.

| model | walls | split | silent | level error | mean | direction within 5° |
|---|---|---|---|---|---|---|
| image sources alone (`--preset accurate --kinds spec`) | rigid | test | 270 | 95 of the other 443 are more than 20 dB too low | | 45 |
| diffractroom, `fast` | rigid | test | 0 | 0.24 / 1.25 / 10.58 | +0.18 | 671 |
| diffractroom, `accurate` | rigid | test | 0 | 0.23 / 1.24 / 10.45 | +0.17 | 668 |
| image sources alone | ξ = 18 | test | 270 | 95 of the other 443 are more than 20 dB too low | | 44 |
| diffractroom, `fast` | ξ = 18 | test | 0 | 0.32 / 1.58 / 9.11 | +0.38 | 675 |
| diffractroom, `accurate` | ξ = 18 | test | 0 | 0.33 / 1.62 / 8.34 | +0.40 | 674 |
| image sources alone | rigid | final | 351 | 106 of the other 419 are more than 20 dB too low | | 38 |
| diffractroom, `fast` | rigid | final | 0 | 0.28 / 1.64 / 8.52 | +0.29 | 714 |
| diffractroom, `accurate` | rigid | final | 0 | 0.27 / 1.50 / 8.27 | +0.27 | 715 |
| image sources alone | ξ = 18 | final | 351 | 106 of the other 419 are more than 20 dB too low | | 44 |
| diffractroom, `fast` | ξ = 18 | final | 0 | 0.36 / 1.90 / 7.16 | +0.51 | 714 |
| diffractroom, `accurate` | ξ = 18 | final | 0 | 0.36 / 1.86 / 7.18 | +0.53 | 714 |
| image sources alone | rigid | deep-test | 248 | 24 of the other 103 are more than 20 dB too low | | 8 |
| diffractroom, `fast` | rigid | deep-test | 0 | 0.45 / 2.42 / 10.96 | +0.04 | 310 |
| diffractroom, `accurate` | rigid | deep-test | 0 | 0.46 / 2.28 / 10.90 | −0.00 | 309 |
| image sources alone | ξ = 18 | deep-test | 248 | 25 of the other 103 are more than 20 dB too low | | 12 |
| diffractroom, `fast` | ξ = 18 | deep-test | 0 | 0.61 / 2.52 / 10.89 | +0.58 | 314 |
| diffractroom, `accurate` | ξ = 18 | deep-test | 0 | 0.62 / 2.52 / 10.82 | +0.58 | 315 |
