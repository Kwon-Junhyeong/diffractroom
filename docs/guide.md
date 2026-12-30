# User guide

The Python snippets continue the [quick start](../README.md#quick-start). To work with your own
room, see [floor plans](floor-plans.md).

| Task | Section |
| --- | --- |
| Load the example plan | [Floor plan image](#floor-plan-image) |
| Set different materials | [Surface impedances](#surface-impedances) |
| Plot a sound field | [Maps by diffraction order](#maps-by-diffraction-order) |
| Check when sound first reaches a microphone | [The doorway example](#the-doorway-example) |
| Identify channels that contain only a diffuse tail | [Arrival records](#arrival-records) |
| Select receiver positions and simulate a single route | [Shortest paths](#shortest-paths) |
| Inspect paths and pressure | [Analyse the response](#analyse-the-response) |
| Set microphone and source patterns | [Directivity](#directivity) |
| Calculate diffraction around a thin plate | [Freestanding screens](#freestanding-screens) |
| Simulate a recording | [Recordings and WAV files](#recordings-and-wav-files) |
| Interpolate between recorded positions | [Measured impulse responses](#measured-impulse-responses) |
| Render motion during playback | [Moving sources and microphones](#moving-sources-and-microphones) |
| Choose a preset or change the path search | [Model and limits](#model-and-limits) |
| Select a CPU or CUDA build | [Installation options](#installation-options) |

## The doorway example

The partition blocks the direct path to every microphone. The earliest path to the array
centre touches both vertical edges of one door jamb. The room uses the same normalized
impedance (`xi`) for all surfaces.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="fig/doorway_path_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="fig/doorway_path_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="fig/doorway_path_dark.png">
    <img alt="The first path runs from the source to the array centre. A close-up shows how it bends at both edges of the left door jamb." src="fig/doorway_path.png" width="850">
  </picture>
</p>

The path descends from the source at 1.4 m to the array at 0.2 m and passes the door jamb at
a height of about 0.9 m. The drawing cuts the walls just below the path. The calculation
uses their full height.

To draw the path, install `diffractroom[plot]` and pass `arrival` from the quick start to `plot_floorplan`.

```python
import matplotlib.pyplot as plt
from diffractroom.plot import plot_floorplan

ax = plot_floorplan(room, source=source, microphones=array, arrivals=[arrival])
plt.show()
```

The centre is a convenient reference for the drawing. The microphones have
different path lengths. To check all four channels before computing `h`, pass
the same duration and path limit to `first_arrivals` as to `rir`.

```python
checks = room.first_arrivals(source, array, duration=0.1, lmax=6)
for channel, a in enumerate(checks, 1):
    if a is None:
        print(channel, "No route")
    else:
        print(channel, round(1000 * a["delay"], 2), "ms", a["status"])
```

All four arrivals are `included`. Reducing `lmax` to 5.16 m keeps the centre
within reach but puts channels 1 and 3 `beyond_limit`. A 10 ms response puts
all four `outside_window`. The end of the window is excluded.

If the model misses the shortest route, `later` means another path fits the
length limit. Check `model_in_window` to see whether that path arrives in time.
With `no_model_path`, none fits the limit. These checks use geometry. A path
can have zero gain, and band limiting can produce samples before its arrival.

## Arrival records

A channel can contain sound even when the model misses the first path.
Set `return_arrivals=True` to check the paths and signal peaks as you compute the responses.
The result is `(h, arrivals)`, or `(h, paths, arrivals)` with `return_paths=True`.

In the [quick start](../README.md#quick-start), `arrivals[0]` describes the first row of `h`.
With `room.rirs`, `arrivals[i, j]` describes the response from source `i` at microphone `j`.
`room.iter_rirs` yields one `(h, arrivals)` pair per source.

| Field | Meaning |
| --- | --- |
| `delay` | Travel time in seconds along the shortest geometric path. |
| `model_delay` | Travel time in seconds along the earliest path selected for synthesis, before applying gains. |
| `status` | The [path and window check](#the-doorway-example). A disconnected microphone has status `unreachable`. |
| `model_in_window` | Whether a selected path arrives before the response ends. |
| `time_margin` | Seconds from the first geometric arrival to the earlier of the response end and the path length limit. |
| `corners`, `azimuth` | Number of bends and direction of the shortest geometric path at the microphone, in degrees counterclockwise from the positive x axis. |
| `early_peak`, `tail_peak` | Largest absolute sample in each part of the response before the two are added. |

Missing times and undefined azimuths are NaN. With no route, `corners` is −1.
If `early_peak` is zero and `tail_peak` is positive, only the tail contributes.
Check `status` before increasing the path limit. A directional microphone can
give zero gain to a path that arrived in time.

Move the [quick start](../README.md#quick-start) array towards the doorway.
The centre now has a clear line of sight to the source. Two microphones still
receive their first sound by diffraction.

```python
near = MicArray.square((6.78, 7.6, 0.2))
_, records = room.rir(
    source, near, fs=16000, duration=0.1,
    fmax=2000, lmax=6, return_arrivals=True,
)
print(room.line_of_sight(source, near.positions))
print(records["corners"])
```

The visibility flags are `[False True False True]` and the corner counts are
`[1 0 1 0]`. All four first paths are included. At the original position,
shortening `lmax` to 5.16 m excludes the first and third microphones' paths.
Those two rows have status `beyond_limit` and zero early peaks.

With the original array and settings, `1000 * arrivals["time_margin"].min()`
gives 2.34 ms. This is how much time the 6 m path limit leaves after the
last microphone receives its first arrival. To compare the next
10 ms at all four microphones, allow at least 3.43 m of travel at 343 m/s
beyond the longest first path (5.20 m). With `lmax=8.7` the smallest `time_margin`
is 10.21 ms. Keep the channels on the same time axis when comparing phase.

The margin is `min(duration, lmax / room.sound_speed) - delay`. It can be
negative. At zero, a path exactly at `lmax` is allowed but an arrival exactly
at `duration` falls outside the recording. The model can still omit paths
within both limits.

When `status` is `later`, the model missed the shortest path. For a route with
five bends, try `shortest_fifth=True` in `Room` and check the same channels again.

If you analyse only the start of the recording, compare each `model_delay` with
the end of **your analysis interval**. A path can arrive within the recording
but too late for that interval. Band limiting can still leave a nonzero signal
there. Even when the first path is present, other paths can change both the
[level and the direction estimated from the signals](validation.md#arrival-coverage-and-level-error).

## Floor plan image

Install `diffractroom[maps]` and save [plan.png](../examples/plan.png) in the working directory.
The image is 460 pixels wide and spans 9.2 m. The lower-left corner is (0, 0), x increases to the right and y increases
upward. Heights are measured from the floor. Black pixels mark walls.

This plan has more corners and a longer path limit than the doorway example. On a CPU the
calculation can take several minutes. To run the edge integrals with Numba, install
`diffractroom[all]` and add `device="cpu", btm_kernel="numba"` to the
`Room.from_image` call below. Numba compiles the kernels on first use.

```python
def plan_responses(filename):
    from diffractroom import Room

    room = Room.from_image(filename, width=9.2, xi=18)
    source = (1.7, 6.6, 1.4)
    mics = [(6.4, 4.7, 1.2), (3.5, 3.2, 1.2), (6.4, 1.7, 1.2)]
    return room.rir(source, mics, fs=16000, duration=0.05, fmax=2000, lmax=13.7)

responses = plan_responses("plan.png")
```

The result has shape `(3, 800)`. Each row spans 50 ms at 16 kHz. At 343 m/s the 13.7 m path limit
corresponds to about 40 ms of travel time. Rows follow the microphone numbers in the figure.
To use another plan, change the physical width and all four positions together.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="fig/plan_to_response_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="fig/plan_to_response_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="fig/plan_to_response_dark.png">
    <img alt="A floor plan becomes a room with three microphones. The three numbered impulse responses correspond to the microphone positions." src="fig/plan_to_response.png" width="850">
  </picture>
</p>

## Analyse the response

| Method | Result |
| --- | --- |
| `room.rir(source, array)` | Impulse responses, one row per microphone. |
| `room.rirs(sources, receivers)` | Impulse responses with shape `(sources, receivers, samples)`, in gpuRIR order. |
| `room.iter_rirs(sources, receivers)` | One array of shape `(receivers, samples)` per source, in input order. |
| `room.transfer(source, array, freqs)` | Complex pressure at each microphone and frequency in Hz. |
| `room.first_arrival(source, point)` | Length, delay, azimuth and model coverage. Use `return_path=True` for 3D coordinates. Returns `None` if unreachable. |
| `room.first_arrivals(source, array)` | One entry per microphone, including [response window and path limit checks](#the-doorway-example). |
| `room.line_of_sight(a, b)` | True for each direct path that is clear of walls. |
| `room.visibility_intervals(a, b, times=t)` | Times when the direct path is clear during straight moves between positions. |
| `room.route_clearance(positions)` | Distance to the nearest wall along each straight move. Include z coordinates to check the floor and ceiling too. |
| `room.transfer_grid(source, x, y, z, freqs)` | A horizontal sound field. Walls and the source are masked with NaN. |
| `room.iter_transfer_grid(source, x, y, z, freqs)` | One row of the field per y coordinate, in input order. |

Pressure is relative to the free field at 1 m. Azimuth points toward the arriving sound, measured
counterclockwise from +x. `lmax` limits path length in metres and `fmax` limits bandwidth in Hz.
Use `components=True` to separate image sources (`spec`) from the diffraction orders (`d1` through `d4` by default).
Sum the complex responses before taking the magnitude to preserve interference.

The default speed of sound is 343 m/s. For measurements, pass the speed used for the recording
as `sound_speed` when creating the room or use `--sound-speed` on the command line. This changes
arrival times and phase without moving the walls or microphones.

`xi` sets the default normalized impedance for all surfaces. The default is rigid. For absorbing surfaces,
`xi_from_absorption` converts a random-incidence absorption coefficient and `tail=True` adds a diffuse tail.
The tail uses the volume and surface area of the space connected to the source. Microphones in
disconnected rooms remain silent.

For a source close to a wall, `wall_reflection="spherical"` accounts for the distance
and frequency dependence of the reflected wave. It applies to vertical walls along
specular paths, single diffraction and pairs of edges evaluated by UTD. In
`hybrid` mode, pairs evaluated by the BTM integral keep their usual reflection
coefficients. The spherical model costs more than the default `"plane"` model. See [spherical reflections](method.md#spherical-reflections).

When a moving microphone crosses the shadow of a second edge, the level can
change abruptly. In `hybrid` mode, set `blend_shadow_boundaries=True` on `Room`
to [blend the two diffraction models](method.md#double-diffraction) near the
boundary. At thin wall ends the level change can grow if a second path
disappears at the same point. Blending can also increase the cost of a sweep.
The option is off by default.

At a door jamb, compare the complex pressures on both sides. Similar levels can
hide a phase change. Use `PreparedPaths.path_transfers` to check whether a
two-edge path disappears. Interpolating two nearby recordings spreads that
change over the intervening distance and can distort a smooth part of the route.

In coupled rooms the decay rate can change over time. Use
[`diffractroom.tail.decay_fit`](method.md#decay-time) to compare early and late slopes
in a measured or simulated impulse response. For C50 or C80, pass the time of the first arrival
to [`diffractroom.tail.clarity`](method.md#clarity).

### Directivity

Sources and microphones are omnidirectional by default. To compare two cardioid
microphones at the array centre, aim the first at the last bend in the path
shown above. Point the second in the opposite direction.

```python
from diffractroom import cardioid

pair = [array.centre_xyz, array.centre_xyz]
axis = arrival["points"][-2] - arrival["points"][-1]
patterns = [cardioid(axis), cardioid(-axis)]
stereo = room.rir(source, pair, fmax=2000, lmax=6, receiver_directivity=patterns)
```

The two channels share the edge integrals. Each path has its own arrival
direction, so the ratio between channels can change over time. Pass a single
pattern for the whole array, or a list in microphone order with `None` for
any omnidirectional channel. For a dipole use `alpha=0`. To aim the source
along the positive x axis, add `source_directivity=cardioid([1, 0, 0])`.

For a custom pattern, return one pressure gain per direction, or one row
per direction and one column per frequency. Frequencies below 1 Hz have
zero response and are omitted from the call. Both patterns work with
`transfer` and `path_transfers`, including [prepared paths](#reuse-the-paths).
[Directivity](method.md#directivity) applies to early paths only. The model
uses one direction per path and height image. Treat predictions near a
directional null with care. See the [comparison with measured directions](validation.md#microphone-orientation).

To rotate a first-order microphone after the calculation, save the pressure
and three dipole responses at the same point. For a cardioid facing the
unit vector `u`, combine them as follows.

```python
patterns = [None] + [cardioid(direction, alpha=0) for direction in np.eye(3)]
responses = room.rir(source, [array.centre_xyz] * 4, fmax=2000, lmax=6,
                     receiver_directivity=patterns, tail=False)
u = axis / np.linalg.norm(axis)
rotated = 0.5 * (responses[0] + u @ responses[1:])
```

Keep the diffuse tail separate. The model adds it independently of the microphone pattern.
When comparing placements, measure energy over the same interval relative to the
first arrival at each microphone. Later arrivals can change which position
gives the highest level. Repeat the comparison with a longer path limit (`lmax`) and
check how the [reflection limits](#model-and-limits) affect the result.

Check the orientation on site before placing a microphone. In the
[kitchen measurements](validation.md#microphone-orientation), two cardioids
at the same point faced left and right across the walking path. The model
often predicted a higher early level for the quieter of the two.

### Reuse the paths

In the [quick start](../README.md#quick-start), `room.rir(..., return_paths=True)`
returns the impulse response and a `PreparedPaths` object called `paths`.
Reuse `paths` to evaluate another frequency band or isolate a path without repeating the search.

```python
freqs = np.arange(100, 2001)
work = paths.estimate(freqs)
response, stats = paths.transfer(freqs, block_size=256, profile=True)
contributions = paths.path_transfers([250, 500, 1000, 2000])
```

`work["integration"]` gives the grid sizes for the edge integrals before the sweep.
Compare with `stats["integration"]` to see how splitting the sweep and reusing cached
responses affect the total grid size. Both counts include points that have zero
weight or lie beyond the path length limit.
All blocks in a sweep use the same grid. For separate sweeps, set `btm_grid_hz`
when creating the room. With `btm_grid_hz=2000`, a 250 Hz response uses the same
integration points and time bins whether requested alone or alongside 2000 Hz.
Higher frequencies still refine the grid. Check `work["grid_hz"]` for the frequency
that sets the grid and `work["max_frequency"]` for the highest requested frequency.

`stats["transforms"]` counts how often the solver converts binned edge responses
to the frequency domain. Long, evenly spaced bands can use a zoom FFT. Splitting
a sweep into small blocks can switch the calculation to direct summation.
`output_bytes` covers the result arrays. It excludes the integration grids,
transform workspace and cache.

Prepared paths share the search and edge integrals for microphones at identical
coordinates. The output keeps one row per channel in the original order.
For distinct positions at the same height, pass a single microphone pattern
and increase `channel_batch` to evaluate several positions together.
Different patterns at different positions require separate evaluations.

For a sweep in frequency blocks, `work["bin_cache_bytes"]` estimates the space
needed for binned edge responses and their keys in the largest microphone batch.
Use the same `channel_batch` and `dtype` for both calls. If the estimate exceeds
`cache_bytes`, the solver can split the microphone batch to reuse the responses.
Check `stats["channel_batches"]` for the actual batch count.

If a single microphone exceeds the cache budget, the solver can transform each
batch of edge integrals across the frequency blocks before discarding it.
The solver uses this method for eligible omnidirectional sweeps of up to 65,536 frequencies
without a persistent cache. Otherwise, the solver may repeat integrations.
`cache_bytes` limits retained data. The solver also needs space for the output
and the current batch.

To run a sweep in a new session, recreate the room, source and array from the
quick start. Call `paths = room.prepare(source, array, lmax=6)` to find the paths
without computing an impulse response.

For repeated sweeps, use `paths = room.prepare(source, array, lmax=6, reuse=True)`.
Changing source or microphone patterns reuses the same diffraction integrals. Different
frequency bands can share them if the integration grid stays the same.
`paths.transfer` retains up to 32 MiB of responses, surface factors and keys
across all channels by default. Set `cache_bytes` on each call to change this
limit. Changing it clears the cache. Use `paths.clear_cache()` to free the
entries and keep the paths. Saving the paths omits the cache.

### Separate reflections and diffractions

Use `paths.transfer(freqs, components=True)` to group the complex pressure by
diffraction order. The `spec` array contains direct sound and specular reflections.
The arrays `d1`, `d2` and higher orders include paths with that many diffractions,
with or without reflections.

For finer control, use `paths.transfer_by_order(freqs)`.
Each key gives the number of diffractions and
the reflection counts for walls, floor and ceiling. Each array has a row per
microphone and a column per frequency. A missing order has no key. If only some
microphones receive it, the other rows are zero.

Add the complex pressures before taking the magnitude to preserve interference.
The counts include explicit reflection points only. Reflection terms within a
wedge coefficient do not add to the wall count. Both methods omit the diffuse tail.

[PathView](../examples/path_view.py) saves geometry for plotting. Its NPZ file
can reproduce a plan or cutaway but cannot be used for a frequency sweep.
For memory limits and timing, see [frequency sweeps](../examples/README.md#timing).

### Separate the floor reflection

In the [doorway example](../README.md#quick-start), two paths to the first microphone
include both edges of the door jamb. One path also reflects off the floor.
Compare the pressure with and without that reflection at 250 Hz and 2 kHz.

```python
from diffractroom import PathOrder

orders = paths.transfer_by_order([250, 2000])
door = orders[PathOrder(2, 0, 0, 0)][0]
floor = orders[PathOrder(2, 0, 1, 0)][0]
change_db = 20 * np.log10(np.abs((door + floor) / door))
print(change_db.round(1))
```

For these two paths, the floor reflection raises the level by 4.3 dB at 250 Hz and lowers it by 3.0 dB
at 2 kHz. Its extra travel time changes the phase difference between the two arrivals.

## Freestanding screens

Use `diffractroom.screen_transfer(source, array, freqs, vertices)` for a single
thin screen in free space. The Kirchhoff approximation accounts for diffraction
at the top and bottom as well as the sides. It omits transmission, thickness,
material properties and room reflections.

Give the corners of a flat, strictly convex polygon in metres as `(x, y, z)` triples.
Follow the perimeter in either direction and list each corner once. The source
and every microphone must be on opposite sides of the screen plane. The direct
path can pass outside the polygon. For points close to the plane, keep the
coordinates in double precision or choose an origin near the screen.

The CPU calculation returns the total complex pressure `H`, including any
direct sound, with one row per microphone and one column per frequency in Hz.
For a `MicArray` named `array`, compute the distance in metres from the source
to each microphone with `distance = np.linalg.norm(array.positions - source, axis=1, keepdims=True)`.
Keeping the distances in one column applies the same distance to every
frequency in a microphone's row.

In free space at frequencies of at least 1 Hz, the insertion loss in dB is
`-20 * np.log10(np.abs(H) * distance)`. Positive values mean the screen
reduces the pressure level.

### Screen on a rigid floor

Use `rigid_floor=True` for a vertical rectangle resting on an infinite
reflecting plane at `z = 0`. The lower edge must lie on the floor. The
source and microphones must be on or above it. The following screen is
2 m wide and 1.5 m high. It separates a source and a microphone 1 m above
the floor, each 2 m from the screen.

```python
from diffractroom import screen_transfer

panel = [(0, -1, 0), (0, 1, 0), (0, 1, 1.5), (0, -1, 1.5)]
hz = np.array([250, 500, 1000, 2000])
pressure = screen_transfer((-2, 0, 1), (2, 0, 1), hz, panel, rigid_floor=True)
```

The reference for insertion loss must include the floor reflection. Here
the direct path is 4 m long and the reflected path is `sqrt(4**2 + 2**2)` m.
Add their complex pressures before taking the magnitude.

```python
from diffractroom import C_SOUND

distances = np.array([4, np.hypot(4, 2)])[:, None]
reference = (np.exp(-2j * np.pi * hz * distances / C_SOUND) / distances).sum(axis=0)
loss_db = 20 * np.log10(np.abs(reference / pressure[0]))
```

The [screen calculation](method.md#screens-on-a-rigid-floor) is independent of
`Room`. It has no side walls or ceiling. Near cancellation in the reference,
small changes in position can produce large changes in insertion loss.

## Recordings and WAV files

Set the shell variables `PLAN` and `SIGNAL` to the paths of a floor plan image and a mono WAV.
The commands use the dimensions of the [doorway example](../README.md#quick-start), where 62 columns span 12.4 m.
Adjust the width and positions for your room. For a ROS map, use the YAML file and omit `--width`.

```bash
python -m diffractroom "$PLAN" --width 12.4 --source 4.5 4.5 1.4 --mic 3 7.6 0.2 --lmax 6 --preview layout.png --arrivals
python -m diffractroom "$PLAN" --width 12.4 --source 4.5 4.5 1.4 --mic 3 7.6 0.2 --lmax 6 --xi 18 --signal "$SIGNAL" --fmax 2000 -o mic.wav
```

The first command draws the shortest path and checks whether it contributes to the response.
Add `--focus 1` for a one-metre margin around the path. In Python, use `plot_floorplan(..., focus=1)`.
The second command renders the recording at the centre of the array in the Python example.

| What you see | What to check |
| --- | --- |
| A position lies in a wall | Run with `--preview` and the positions alone. Check the scale, origin and wall colour. |
| No path connects the positions | Check that the doorway is open in the preview, especially after resizing a map. |
| The path exceeds a limit | The display rounds lengths and delays. Set `--lmax` in metres and `--duration` in seconds slightly above the printed values. |
| The shortest path is missing from the model | For three or four bends at nearby openings, try `--third-order-pairs relative` with the fast preset. For five bends, try `--shortest-fifth`. The model omits paths with six or more bends. |

Repeat `--mic X Y Z` in channel order. The output is a 32-bit float WAV without peak normalization.
Create the output directory first and choose unused filenames. The command refuses to overwrite files.
To save impulse responses, omit `--signal` and give one `-o` filename per `--source`, in source order.
Each file contains all microphones. The command writes each file before computing the next response.
If a channel is silent, match its number to the corresponding `--mic` (starting at 1)
and check that pair with `--arrivals`.

`--arrivals` prints the time margin in milliseconds. Add `--arrival-csv` with
a new CSV filename to save the [arrival records](#arrival-records)
alongside the impulse responses. The source and channel numbers follow the order of
`--source` and `--mic`, both starting at 1. Times are in seconds (`delay_s`,
`model_delay_s`, `time_margin_s`) and azimuths in degrees (`azimuth_deg`). The peaks precede conversion to
32-bit samples. This option is unavailable for a mix made with `--signal`.

To mix recordings into one file, give a single `-o` filename and repeat `--source` and `--signal`
in matching order. All input files must have the same sample rate.

The high-pass filter rises from 0 to 100 Hz by default. Use `--fmin 0` to disable it.
If you know the random-incidence absorption coefficient, use `--absorption` in place of `--xi`.
Use `--tail` to add diffuse reverberation and `--seed` to repeat the same realization.
Run `python -m diffractroom --help` for all options.

In Python, `room.render(source, array, signal, fs)` returns one row of samples per microphone.
For multiple sources, pass a list of positions and a list of mono signals. Recordings start together
and may differ in length. The output includes the decay after the longest recording ends.
`duration` sets the impulse response length in seconds. By default, `render` mixes each source
before computing the next response. With a source or microphone pattern or a custom `rirs`
method, it computes all responses before mixing.

To save responses separately, iterate over `room.iter_rirs(sources, array)`.
Write each array before requesting the next to keep memory use low. With the same integer
seed, the diffuse tails match the corresponding rows of `room.rirs`.
Use `rirs` or `iter_rirs` to reproduce the tails in `render`, even for a single
source. These methods draw a separate noise sequence for each source.
`rir` uses the supplied seed directly.

With `tail=True`, the diffuse sound fades in at each microphone after both
`t_join` and the first geometric arrival. The default `t_join` is the path
length limit divided by the speed of sound. If the shortest path exceeds
`lmax`, the early response omits it. Increase `lmax` and `duration` to include
that arrival.

A saved `Room` or `PreparedPaths` uses the installed version's coefficients when you recalculate
the response. To reproduce the original samples exactly, keep the impulse responses, microphone
positions in row order, sampling rate, time origin and software version together.

## Measured impulse responses

Use `grid = diffractroom.ResponseGrid(positions, responses)` to estimate an impulse response
between measured microphone positions for a fixed source. Each row of `positions`
holds one (x, y, z) position in metres. The corresponding row of `responses` holds
the samples recorded there. Use a common time origin and sampling rate.

To reuse measurements across sessions, keep the positions and responses in the
same row order, along with the sampling rate and time origin. You can also
reuse a `ResponseGrid` saved with 0.5.0. Its original row numbers are preserved.

To shorten responses for playback, pass all microphones and positions to
`n = diffractroom.tail.response_length(responses, tail_db=-40)` with time
on the last axis. This gives the shortest common length in samples that
retains at least 99.99% of each recording's energy. If every recording is
silent, the function returns zero.

Use `responses[..., :n]` with `duration=n / fs`. Playback needs at least
two samples, so keep or pad to two if `n` is smaller. Compare the result
with full-length playback. A cutoff can change a narrow frequency band or
remove a late echo. Use the full recordings to measure decay.

By default, supply every combination of x, y and z once, in any order. An axis can
have a single coordinate. Keep the original coordinate precision when loading
measurements. Both `positions` and the requested points can be a `MicArray`.

`grid.sample(points)` uses linear interpolation. On equally spaced axes you can
also select `method="cubic"`, `"quintic"` or `"lanczos"`. Lanczos uses up to four
recordings on each side of a point along each axis. It uses linear interpolation
in the outermost intervals and on axes with fewer than four positions. Compare
methods at withheld positions, especially near the boundary. Wider support can
increase errors when the spacing is large.

For missing recordings or irregular spacing, pass only the recorded positions and
their responses to `ResponseGrid(positions, responses, layout="scattered")`.
The positions can follow a tilted line, lie in a plane or fill a volume. The sampler
uses linear interpolation between neighbours on a line, in a triangle or in a
tetrahedron. It rejects points outside the convex hull of the measurements.

An unmeasured gap can lie inside that hull. Set `max_distance` in metres when
constructing the grid to reject estimates that use a microphone farther from the
requested point. Keep measurements on opposite sides of a wall in separate grids.

`grid.sample_aligned(points, source, fs, room=room)` aligns the first arrivals
before interpolation. Give the source position in metres and the sampling rate
in Hz. With a room, the sampler follows the shortest path around walls. Omit
`room` for unobstructed paths. When a room is supplied, both `sample` and
`sample_aligned` reject interpolation across a wall. The error identifies the
recording by its original row in `positions`. For a batch of queries, it also
identifies the row in `points`. Both indices start at zero.

If the recording starts before or after the source signal, set `time_offset` in
seconds. When the direct sound dominates, `grid.estimate_time_offset(source, fs)`
estimates this value from the strongest peaks. Limit the search to `window=(start, stop)`
in seconds to exclude later reflections. Pass `room=room` to skip microphones hidden
behind walls. Use `return_offsets=True` to inspect the individual offsets. Even if
they agree, a strong reflection can dominate every channel. Check the peak against
the direct sound before passing the median as `time_offset` to `sample_aligned`
or to `add_measured_source` with `align=True`. Use the same speed of sound in both calls.

Pass `return_indices=True` to either sampler to get `(responses, indices)`. Each
index gives the original recording row, starting at zero. A value of `-1` means
the sampler combined multiple recordings.

### Playback from recordings

To move microphones through a measured sound field, create `Auralizer(fs=fs, duration=duration)`.
Use the sampling rate of the recordings and set `duration` to their sample count divided
by `fs`. No floor plan is required.

Register each fixed source with `add_measured_source(name, position, signal, grid)`.
The mono input signal and the impulse responses in `grid` must share a sampling rate.
The input signal repeats by default. Pass `loop=False` to play it once.
Use `align=True` if the recordings have a common time reference.

For microphones with different responses at the same location, pass a list or tuple
of grids in microphone order. Each channel then uses only its own recordings.
Use one grid for the whole array when all microphones sample the same sound field.
Keep the channel order fixed when the array moves. Adjacent channels at the same
position can share the search for neighbours if their grids use the same layout
and recording order.

Set the microphone coordinates with `set_array`, then call `step(n)` for the next
`n` samples at each microphone. Consecutive blocks crossfade between the
responses at the two positions. The fade lasts one block,
even after a large jump. `max_distance` limits spatial interpolation at each
position. It does not limit movement between blocks.

**Moving first arrival.** If a direct sound changes delay by half a period
between blocks, the two signals can cancel during the fade. With `align=True`,
set `variable_delay=True` to move the first arrival continuously through the
block. The delay follows the line between the two endpoint delays. Use this
only when the direct arrival follows the source distance. A reflection inside
the window moves with the direct sound. Narrow `half_width` to separate them.

Leave 16 samples before and after the alignment window at every microphone
position. If you prepend zeros, add the length of the prefix in seconds to
`time_offset`. The prefix also delays playback by that amount. Include all
padding in `duration`. A position with too little space raises `ValueError`
before playback advances.
The extra filtering runs for each moving channel and can take longer than
the block duration. Time the busiest part of the route before live playback.

**Playback of a fixed signal.** For one shared grid per source,
`precompute=True` with `loop=False` and `align=False` moves convolution to
source registration. The microphone positions can still change. This saves
work per block when a few long recordings serve many positions.
With $M$ recordings of $L$ samples and $N$ input samples, the stored audio
uses $8M(N+L-1)$ bytes per source. `max_bytes` limits this storage to 256 MiB
per source by default. It excludes temporary buffers and interpolation weights.
`estimate(n)` reports the stored audio in `precomputed_bytes` and the current
indices and weights in `plan_bytes`. Measure setup time and block time separately.

For large grids, `ResponseGrid(positions, responses, use_numba=True)` compiles the
interpolation loops when you register the source. This requires Numba and float32
or float64 recordings. Store each response contiguously along the time axis.
Registration can take several seconds on the first call. Check the time for
`set_array` and `step` together at new positions before choosing a block size.

`response(name)["recording_indices"]` gives each microphone's row in its own grid
or `-1` for a blend. During a fade, `response(name, previous=True)` gives the outgoing
response. Geometric delays in `labels` exclude the recording offset.

The renderer samples the grid synchronously whenever the array moves. If a position
falls outside the measured region, correct the position and retry the block. No
source advances on a failed block. To mix recorded and simulated sources, supply a
`Room` to `Auralizer` and register the simulated sources with `add_source`. The
room provides geometry for the recordings. Synthetic reflections, source directivity
and the diffuse tail apply only to simulated sources. The cache keeps simulated
responses first and uses any remaining space for recordings.

For short blocks and long responses, the renderer splits each response into
parts for [convolution](method.md#moving-sources-and-microphones). It reuses
their spectra while the response, partition count and transform length stay
the same. The renderer discards the spectra if the combined transform length
exceeds twice the response length.

## Moving sources and microphones

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: no-preference) and (prefers-color-scheme: dark)" srcset="fig/walk_dark.webp">
    <source media="(prefers-reduced-motion: no-preference)" srcset="fig/walk.webp">
    <source media="(prefers-color-scheme: dark)" srcset="fig/walk_dark.png">
    <img alt="A person walks through three rooms while a microphone stays in the first. The image source level drops out several times after the first door. The diffractroom level continues through all three rooms." src="fig/walk.png" width="640">
  </picture>
</p>

The person walks through the rooms from the [opening scene](../README.md) while the microphone stays in the
first room. Blue lines show ISM paths. The orange line marks the earliest path in diffractroom.
The graph shows how the combined level from 250 Hz to 1.6 kHz varies with distance walked.
Both curves use direct sound at 1 m as the 0 dB reference. Beyond the first doorway, the
ISM curve has gaps where no direct or reflected path reaches the microphone.
Diffracted sound reaches the microphone throughout this walk. On other routes,
the level can jump or drop to silence when the shortest path changes corners.

`Auralizer` renders one block of microphone samples at a time. Set the array with
`set_array` and add a signal with `add_source`. The signal repeats unless you pass
`loop=False`. Update the positions with `move_source` or `set_array` before calling
`step(n)` for the next `n` samples per microphone.

For speakers facing different directions, pass a [directivity function](#directivity)
to each `add_source` with `source_directivity`. Omitting it or passing `None` uses the
default set on `Auralizer`. Use the same function object to share cached responses
at the same position. Keep its gains fixed while the cache is in use.

After setting the array and adding sources, call `estimate(n)` to check the cost
of a block of `n` samples. `block_seconds` gives the time available to process
one block during playback. `full_cache_bytes` gives the space for a full cache
of responses at this array size. Reduce `cache` when the array rarely revisits
a position. `spectrum_bytes` counts the response spectra retained for reuse,
even with `cache=0`.

Each active source keeps its current response. The cache can refer to the same
array, so adding the estimates can count it twice. Once a fade ends, the renderer
keeps the outgoing pose and path information for `response(name, previous=True)`.
The outgoing samples can be reused if they are still in the cache. Temporary buffers,
input history and grids use additional memory.

Before preloading a route, check [first arrivals](#the-doorway-example)
at each pose with the same `duration` and `lmax` as the renderer. Preloading
can succeed even when a microphone receives silence. If a path through two
nearby doorways gives `later` or `no_model_path`, try
[`third_order_pairs="relative"`](#model-and-limits) with the `fast` or
`accurate` preset and check again. The `quick` preset omits fourth-order paths.

| Motion | Prepare before playback with `interpolate=True` |
| --- | --- |
| Known array trajectory | `preload_route(positions)` |
| Known source trajectory | `preload_source_route(name, positions)` |
| Source and array moving together | `preload_source_route(name, positions, microphones=arrays)` |
| Microphones moving within a region | `preload_grid(name, x, y, z)` |
| Source moving within a region | `preload_source_grid(name, x, y, z)` |
| Region too large to preload | Set `background=True` and pass `window=(nx, ny, nz)` to either grid method. |

For joint motion, pair each source position with one array pose. Pass positions of shape
`(N, 3)` and arrays of shape `(N, M, 3)` for N times and M microphones. Call both
`move_source` and `set_array` before each `step`.

The renderer checks for walls between the old and new positions even for moves within
`tol`. A response change fades in over one block. Keep the source clear of the microphone
positions when preparing a grid.

With `background=True`, playback can use an earlier response while the next one is being calculated.
`response(name)` returns `None` until a response is available. Its `position_error` field gives
the largest source or microphone displacement from the requested positions in metres.
For a route past a doorway, `split_on_visibility=True` keeps the supplied positions
on either side of a change in direct sound or wall reflections. This costs extra responses.
Check the spacing elsewhere on the route as well.
For a large region, [a moving window](../examples/README.md#moving-window) limits how many grid
points are stored at once. The renderer prepares the next region as the source or array moves.
If playback falls behind, compare the time for one new response with the time it takes to
travel one grid interval. Wider spacing gives the renderer more time but can increase
[interpolation error](../examples/README.md#response-grids).

<img src="fig/moving_array.png" width="540" alt="An array moves past a doorway. In the acoustic shadow, estimated arrival directions point toward the door.">

In [moving_array.py](../examples/moving_array.py), the array moves past a doorway.
The orange lines show directions estimated from the microphone signals by steered response power
with phase transform (SRP-PHAT).
Dashed lines point to the source. Shading marks positions without a direct path.

## Surface impedances

Set `xi` for the walls. The floor and ceiling inherit it unless you specify `floor_xi` or
`ceiling_xi`. For example, `Room(grid, xi=18, floor_xi=6, ceiling_xi=np.inf)` uses a less
reflective floor at normal incidence and a rigid ceiling. An omitted `xi` gives rigid walls.
Each finite value is a positive specific acoustic impedance divided by the characteristic
impedance of air. A single value applies at all frequencies. Use `xi_from_absorption` to
convert a random-incidence absorption coefficient.

To change a wall, inspect `list(enumerate(room.walls))`. Each pair of endpoints
gives one segment in world coordinates, in metres. In a rectangular room,
`treated = room.with_wall_impedances({0: 6})` changes the first wall and keeps the
original room intact. Check `treated.wall_impedances` in the same order and
prepare paths on `treated`. Use `np.inf` for a rigid wall and `None` to restore
the default. Check indices again after changing the plan.

Wall overrides require plane reflection. Both faces of a diffracting edge must
have the same impedance. If they meet another edge, include all adjoining faces
in the same call. An edge that was rigid must stay rigid and a finite impedance
must stay finite. Separate edges can use different finite impedances.

The command line accepts `--floor-xi` and `--ceiling-xi` with either `--xi` or `--absorption`.
Use `inf` for a rigid plane. The [diffuse tail](method.md#diffuse-tail) needs at least one
absorbing surface. Its energy loss includes the floor and ceiling even if you omit their
early reflections.

By default the diffuse tail uses the cell containing each position. At a cell
boundary, a small movement can change the sampled energy abruptly. Set
`tail_sampling="bilinear"` on `Room` to distribute the source energy and sample
the envelope at neighbouring free cells. This adds work at each diffusion
step. It affects only the diffuse tail.

## Shortest paths

To find when sound reaches a robot at a given position, call
`room.first_arrival(source, point, check_model=False)`. It gives the geometric
delay and azimuth without searching for reflections. The azimuth
points from the receiver towards the last corner, or towards the source in line of
sight. Angles run counterclockwise from the world x axis. Subtract the robot's heading
in degrees to express the direction in its own frame.

On a detailed floor plan, many corners can lie within a few metres of a
doorway. The search can run out of memory even for one microphone. For
early arrivals, call `first_arrival` with `check_model=False` at each
microphone. For a window starting at the earliest arrival across the array,
use the shortest of these lengths as a starting point for `lmax`. A path
that arrives 3 ms later travels about 1.03 m farther at 343 m/s. Allow extra
distance for the pulse width and the filter response. Check the same limit
at every microphone with `first_arrivals` and increase it until the levels and
phase differences in the chosen window are stable. Longer echoes need a
separate check.

Set `shortest_only=True` when creating a room, or pass `--shortest-only` on the
command line, to calculate one shortest route per microphone. If two routes have
the same length, the search picks one. Floor and ceiling reflections still contribute unless you set
`floor_ceiling_order=None`. The search skips wall reflections and other routes around
obstacles. It can miss the dominant arrival when sound reaches the array from both
sides of a partition.

Call `room.first_arrivals(source, array)` with the same duration and length
limit as `room.rir`. A `None` entry means no route connects the source to
that microphone. If the status is `no_model_path`, a route exists but
the model has no path within the length limit. With the full search, a
longer route may still contribute when the shortest one is missing.

For a moving array, check each microphone on both sides of a doorway.
The signal can change abruptly when the shortest route switches corners.
The model can report six or more bends in the geometry but cannot
synthesise those paths.
Even if every microphone reports `included`, interference with other
arrivals can change the direction estimated from the channel phases.
Use the full search to assess that effect.

The choice of microphone location can change too. Consider the 12 m square room
in the [quick start](../README.md) with a single partition open at both ends.
Replace the interior wall assignment with `grid[30, 26:36] = 1`. Place the source
at (6.2, 4.5, 1.4) m and compare two square arrays centred at (6.3, 7.6, 0.2) m
and (6.7, 7.6, 0.2) m. The shortest path to every microphone goes around the
right end of the partition.

With `xi=18` and `lmax=6` m, the second location is 1.88 dB stronger using
only the shortest route. The default search puts the first location 3.07 dB
ahead. These differences use the mean squared magnitude of the transfer
function across all four microphones and frequencies from 250 to 1600 Hz
in 25 Hz steps.

Move the array across the middle of the same partition, from x = 6.19 m to
x = 6.21 m. The shortest path to the centre switches ends. Its azimuth
changes from −125° to −55°, yet two microphones on each side keep their
original routes. Check `arrivals["azimuth"]` for each microphone before
using the centre direction as a label for the recording.

To sample array centres by geometry, pass `min_corners`, `max_corners` or
`max_path_length` to `room.random_points`. For example, `min_corners=3` with
`max_path_length=14` selects positions whose shortest route in the floor plan
turns at least three times and measures at most 14 m. The filters exclude
disconnected regions. They do not depend on the room's diffraction model.
Check the number of positions returned and the coverage at the actual microphones.

## Model and limits

| Preset | Path search and integration |
| --- | --- |
| `fast` (default) | Up to four reflections on specular paths and fourth-order diffraction. Integrates close pairs within 3 m and pairs on a shared face over ±2 m per edge. |
| `accurate` | Up to six reflections on specular paths. Integrates all corner pairs over ±4 m per edge. |
| `quick` | Omits fourth order. Third order requires a pair on a shared face and a corner at least 3 m away. |

Pass `preset` and any overrides to `Room`. Inspect `diffractroom.PRESETS["fast"]`
for the default values and `diffractroom.PARAMETERS` for their meanings.
See `help(diffractroom.Room)` for all constructor arguments.
For diffracted paths, `diffraction_reflections` limits wall reflections per leg.
Third- and fourth-order paths also obey `third_order_reflections`. All presets
set these limits to three and one, respectively. If a path with two wall
reflections disappears behind a third corner, try `third_order_reflections=2`.
Check the responses on both sides of the corner. The higher limit also adds
paths elsewhere in the room.

To isolate the effect of the walls, use `floor_ceiling_order=None`. The model
keeps the source and microphone heights and omits reflections from the floor
and ceiling. Order `0` includes one reflection from each plane. This setting
does not change the optional diffuse tail.

With `match_reflection_order=True`, one- and two-edge paths share the same total
reflection limit as specular paths. Each reflected term at an edge counts as one
bounce. Paths through three or more edges keep their per-leg limits. This option
can reduce jumps where reflections disappear at a corner. Check both sides of
the boundary when several corners are close together.

Set the same length limit (`lmax`, in metres) in `first_arrival` and synthesis.
Both include paths at the limit.
The response duration must also exceed the arrival delay.
The search covers selected chains of three or four corners. If `first_arrival` reports
`modelled=False`, compare `model_delay` with the geometric `delay` to see how much later
the first model path arrives. Both delays are in seconds. A `model_delay` of `None` means
no model path fits within the length limit. For three nearby corners, `close_triples=True`
adds a third-order edge integral.

At two closely spaced openings, the gap between the jambs can fall below
`third_order_far` even when it is several times the wall thickness.
Set [`third_order_pairs="relative"`](method.md#relative-spacing) to include
additional three- and four-edge paths in this case. The command-line option
is `--third-order-pairs relative`. This can recover a missing arrival at the
cost of extra path searches and integrals. Compare the level and phase at
neighbouring microphones. The extra paths also contribute where the
shortest path was already present.

At a step in a wall, `reflected_triples=True` includes a reflection back to the
same edge before or after diffraction at the opposite end of the face. Both
intermediate paths must be shorter than `third_order_far`. This adds a third-order
integral for each qualifying path and can substantially increase runtime. The
effect depends on the step depth. This option is off by default.

If the shortest path bends at five corners, set `shortest_fifth=True` when creating
the room or pass `--shortest-fifth` with `--arrivals` or `--output`. This adds a `d5`
component for that path, including floor and ceiling reflections. The approximation
omits other five-bend paths and wall reflections along the five-bend path. For a
moving source or microphone, the response can jump when the bend count changes.

The [floor-plan benchmark](../benchmark/README.md) covers 200 to 1500 Hz on axis-aligned grids.
The model assumes flat floors and ceilings, full-height openings and frequency-independent surface impedances.
It omits finite-height furniture and duct resonances in narrow gaps. See [validation](validation.md)
for comparisons with simulations and measurements.

## Installation options

The package requires NumPy, SciPy and PyTorch. To select a CPU or CUDA build, install
[PyTorch](https://pytorch.org/get-started/locally/) before diffractroom.
For a CPU-only installation on Linux, run these commands in order.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install "diffractroom[maps,plot]"
```

Use `diffractroom[all]` to include Numba for compiled path search.
To install from source, run `python -m pip install ".[all]"` in the repository root.
On Intel Macs, use Python 3.10 to 3.12 with NumPy 1 and PyTorch 2.2.

`Room` uses CUDA when available. To select the CPU, pass `device="cpu"`.
The second- and third-order edge integrals use PyTorch by default. The optional
Numba and Triton kernels compile on first use.

For repeated CPU calculations, time a second call after compilation. Check both
the PyTorch and Numba thread counts. Using more threads can slow down small
batches, especially on CPUs with different types of cores.

| Device | Setting | Precision |
| --- | --- | --- |
| CPU with Numba | `btm_kernel="numba"` | float64 |
| CUDA with Triton | `btm_kernel="triton"` | float32 |

The PyTorch backend accepts `torch.float32` and `torch.float64`. If the selected kernel does not support
the requested precision, PyTorch evaluates the integral. The kernel choice leaves the path search unchanged.
On CPU and CUDA, the solver computes the propagation phase in double precision
for direct sound, specular reflections and single and double UTD diffraction.
It also uses double precision to shift the edge response back to its arrival time.
The integral itself uses the requested precision.
With `profile=True`, `stats["btm_blocks"]` and `stats["btm3_blocks"]` count the blocks
evaluated by each kernel for the second- and third-order integrals, respectively. A third-order
block covers a slice of the middle edge. The compiled kernels add each contribution to the
impulse response without storing the full three-dimensional grid of amplitudes.

## Maps by diffraction order

Use `room` and `source` from the [quick start](../README.md#quick-start) to compare levels
on both sides of the doorway. One call to `transfer_grid` supplies every panel.
Use numeric coordinates in metres. For `OrderMaps`, each axis must be strictly increasing
or decreasing. To select positions with a Boolean mask, index the coordinate array
before calling `transfer_grid`.

The first plot samples 40 positions at 0.6 m intervals. For the finer map, call
`doorway_maps(room, source, step=0.2)`. Changing the spacing of the microphones
leaves the walls and the diffraction grid unchanged.

```python
def doorway_maps(room, source, step=0.6):
    import matplotlib.pyplot as plt
    import numpy as np
    from diffractroom.plot import OrderMaps

    x = np.arange(2.9, 7.2, step)
    y = np.arange(5.5, 8.0, step)
    freqs = np.arange(250, 1601, 25)
    parts = room.transfer_grid(source, x, y, 0.2, freqs, lmax=6, components=True)
    maps = OrderMaps(x, y, parts)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    maps.plot(0, ax=axes[0])
    maps.plot(2, ax=axes[1])
    maps.plot(2, change=True, ax=axes[2])
    plt.show()
    return maps

maps = doorway_maps(room, source)
```

`maps.levels[n][j, i]` gives the level at `(x[i], y[j])` in dB relative to free field at 1 m.
Order 0 includes image sources alone. Order 2 also includes paths with one or two diffractions.
As in the [doorway maps](validation.md#doorway-maps), each level uses the mean squared magnitude
over the supplied frequencies after summing the complex pressures at each frequency.

`maps.change(2)` subtracts the order 1 level from the order 2 level. Blue indicates a decrease
and orange an increase. The colours saturate at ±4 dB. The arrays keep the full range and work
without Matplotlib. Walls, the source and points outside the room stay NaN. Silence has a level
of −∞ dB. A transition out of silence gives +∞ dB, a transition into silence gives −∞ dB and
two silent orders give zero change.

For a large map, `room.iter_transfer_grid` takes the same arguments as
`room.transfer_grid`. Each row has shape `(len(x), len(freqs))`.
With `components=True` each row is a dictionary keyed by path kind.
Write each row to disk or reduce it to levels before requesting the next one.
This keeps the full array of complex pressures out of memory.
