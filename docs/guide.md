# User guide

The Python snippets continue the [quick start](../README.md#quick-start). To work with your own
room, see [floor plans](floor-plans.md).

| Task | Section |
| --- | --- |
| Check when sound first reaches a microphone | [The doorway example](#the-doorway-example) |
| Inspect paths, pressure or source directivity | [Analyse the response](#analyse-the-response) |
| Simulate a recording | [Recordings and WAV files](#recordings-and-wav-files) |
| Interpolate between recorded positions | [Measured impulse responses](#measured-impulse-responses) |
| Render motion during playback | [Moving sources and microphones](#moving-sources-and-microphones) |
| Choose a preset or change the path search | [Model and limits](#model-and-limits) |
| Select a CPU or CUDA build | [Installation options](#installation-options) |

## The doorway example

The partition blocks the direct path to every microphone. The earliest path to the array
centre touches both vertical edges of one door jamb. The room uses the same normalized
impedance (`xi`) for all surfaces.

<img src="fig/doorway_path.png" width="850" alt="The 15 ms contour passes near the array centre. The orange path runs from the source along the end face of the partition to the array centre.">

Each curve joins points with the same first arrival time at microphone height (0.2 m).
The plan is rotated 90° clockwise. It includes paths beyond the 6 m limit used to
compute the impulse responses.

To inspect the path on the floor plan, pass `arrival` from the quick start to `plot_floorplan`.

```python
import matplotlib.pyplot as plt
from diffractroom.plot import plot_floorplan

ax = plot_floorplan(room, source=source, microphones=array, arrivals=[arrival])
plt.show()
```

## Analyse the response

| Method | Result |
| --- | --- |
| `room.rir(source, array)` | Impulse responses, one row per microphone. |
| `room.rirs(sources, receivers)` | Impulse responses with shape `(sources, receivers, samples)`, in gpuRIR order. |
| `room.transfer(source, array, freqs)` | Complex pressure at each microphone and frequency in Hz. |
| `room.first_arrival(source, point)` | Length, delay, azimuth and model coverage. Use `return_path=True` for 3D coordinates. Returns `None` if unreachable. |
| `room.line_of_sight(a, b)` | True for each direct path that is clear of walls. |
| `room.visibility_intervals(a, b, times=t)` | Times when the direct path is clear during straight moves between positions. |
| `room.route_clearance(positions)` | Distance to the nearest wall along each straight move. Include z coordinates to check the floor and ceiling too. |
| `room.transfer_grid(source, x, y, z, freqs)` | A horizontal sound field. Walls and the source are masked with NaN. |

Pressure is relative to the free field at 1 m. Azimuth points toward the arriving sound, measured
counterclockwise from +x. `lmax` limits path length in metres and `fmax` limits bandwidth in Hz.
Use `components=True` to separate image sources (`spec`) from the diffraction orders (`d1` through `d4` by default).
Sum the complex responses before taking the magnitude to preserve interference.

The default speed of sound is 343 m/s. For measurements, pass the speed used for the recording
as `sound_speed` when creating the room or use `--sound-speed` on the command line. This changes
arrival times and phase without moving the walls or microphones.

`xi` sets the real specific impedance of all surfaces. The default is rigid. For absorbing surfaces,
`xi_from_absorption` converts a random-incidence absorption coefficient and `tail=True` adds a diffuse tail.
The tail uses the volume and surface area of the space connected to the source. Microphones in
disconnected rooms remain silent.

For a source close to a wall, `wall_reflection="spherical"` accounts for the distance
and frequency dependence of the reflected wave. It applies to vertical walls along
specular paths and paths with one diffracting edge. It costs more than the default
`"plane"` model. See [spherical reflections](method.md#spherical-reflections) for the assumptions.

In coupled rooms the decay rate can change over time. Use
[`diffractroom.tail.decay_fit`](method.md#decay-time) to compare early and late slopes
in a measured or simulated impulse response. For C50 or C80, pass the time of the first arrival
to [`diffractroom.tail.clarity`](method.md#clarity).

### Source directivity

By default the source radiates equally in all directions. For a cardioid facing
along the positive x axis, use the x component of each outgoing unit vector.

```python
def cardioid(directions, freqs):
    return (1 + directions[:, 0]) / 2

h = room.rir(source, array, fmax=2000, lmax=6, source_directivity=cardioid)
```

The function returns pressure gains. For a frequency-dependent source, return one
row per direction and one column per frequency in Hz. The same function works with
`transfer` and `path_transfers`, including [prepared paths](#reuse-the-paths).
[Directivity](method.md#source-directivity) applies to early paths only.

### Reuse the paths

The [quick start](../README.md#quick-start) saves the paths returned by `room.rir`.
Use `paths` to evaluate another frequency band or isolate a path without repeating the search.

```python
freqs = np.arange(100, 2001)
work = paths.estimate(freqs)
response, stats = paths.transfer(freqs, block_size=256, profile=True)
contributions = paths.path_transfers([250, 500, 1000, 2000])
```

`work["integration"]` gives the grid sizes for the edge integrals before the sweep.
Compare with `stats["integration"]` to see how much work the frequency blocks repeated.
Raising the highest frequency refines the grids even if the frequency count stays fixed.

Call `room.prepare(source, array, lmax=6)` to prepare paths without computing an impulse response.
For a plan or cutaway, use [PathView](../examples/path_view.py). For memory limits and timing,
see [frequency sweeps](../examples/README.md#timing).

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
| The path exceeds a limit | Compare its length with `--lmax` in metres and its delay with `--duration` in seconds. |
| The shortest path is missing from the model | For five bends (`d5`), try `--shortest-fifth`. See [Model and limits](#model-and-limits) for the paths each preset includes. |

Repeat `--mic X Y Z` in channel order. The output is a 32-bit float WAV without peak normalization.
For a single source, omit `--signal` to save impulse responses. To mix recordings, repeat
`--source` and `--signal` in matching order. All files must have the same sample rate.

The high-pass filter rises from 0 to 100 Hz by default. Use `--fmin 0` to disable it.
If you know the random-incidence absorption coefficient, use `--absorption` in place of `--xi`.
Use `--tail` to add diffuse reverberation and `--seed` to repeat the same realization.
Run `python -m diffractroom --help` for all options.

In Python, `room.render(source, array, signal, fs)` returns one row of samples per microphone.
For multiple sources, pass a list of positions and a list of mono signals. Recordings start together
and may differ in length. The output includes the decay after the longest recording ends.
`duration` sets the impulse response length in seconds.

## Measured impulse responses

Use `grid = diffractroom.ResponseGrid(positions, responses)` to estimate an impulse response
between measured microphone positions for a fixed source. Each row of `positions`
holds one (x, y, z) position in metres. The corresponding row of `responses` holds
the samples recorded there. Use a common time origin and sampling rate.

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
`sample_aligned` reject interpolation across a wall between the requested point and
a contributing microphone.

Pass `return_indices=True` to either sampler to get `(responses, indices)`. Each
index gives the original recording row, starting at zero. A value of `-1` means
the sampler combined multiple recordings.

### Playback from recordings

To move microphones through a measured sound field, create `Auralizer(fs=fs, duration=duration)`.
Use the sampling rate of the recordings and set `duration` to their sample count divided
by `fs`. No floor plan is required.

Register each fixed source with `add_measured_source(name, position, signal, grid)`.
The mono input signal and the impulse responses in `grid` must share a sampling rate.
Use `align=True` if the recordings have a common time reference. For each block,
set the microphone coordinates with `set_array` and call `step`. Consecutive blocks
crossfade between the responses at the two positions. The fade lasts one block,
even after a large jump. `max_distance` limits spatial interpolation at each
position. It does not limit movement between blocks.

For large grids, `ResponseGrid(positions, responses, use_numba=True)` compiles the
interpolation loops when you register the source. This requires Numba and float32
or float64 recordings. Store each response contiguously along the time axis.
Registration can take several seconds on the first call. Check the time for
`set_array` and `step` together at new positions before choosing a block size.

`response(name)["recording_indices"]` identifies the recordings used by each
microphone. During a fade, `response(name, previous=True)` gives the outgoing
response. Geometric delays in `labels` exclude the recording offset.

The renderer samples the grid synchronously whenever the array moves. If a position
falls outside the measured region, correct the position and retry the block. No
source advances on a failed block. To mix recorded and simulated sources, supply a
`Room` to `Auralizer` and register the simulated sources with `add_source`. The
room provides geometry for the recordings. Synthetic reflections, source directivity
and the diffuse tail apply only to simulated sources. The cache keeps simulated
responses first and uses any remaining space for recordings.

## Moving sources and microphones

`Auralizer` renders one block of microphone samples at a time. Set the array with `set_array` and
add a signal with `add_source`. Before each `step`, call `move_source` or `set_array` with the new position.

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

## Model and limits

| Preset | Path search and integration |
| --- | --- |
| `fast` (default) | Up to four reflections on specular paths and fourth-order diffraction. Integrates close pairs within 3 m and pairs on a shared face over ±2 m per edge. |
| `accurate` | Up to six reflections on specular paths. Integrates all corner pairs over ±4 m per edge. |
| `quick` | Omits fourth order. Third order requires a pair on a shared face and a corner at least 3 m away. |

Pass `preset` and any overrides to `Room`. See `diffractroom.PARAMETERS` for the full list.
For diffracted paths, `diffraction_reflections` limits wall reflections per leg.
Third- and fourth-order paths also obey `third_order_reflections`. All presets
set these limits to three and one, respectively.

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
The model assumes flat floors and ceilings, full-height openings and one frequency-independent impedance.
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
The second-order edge integral uses PyTorch by default. Two optional kernels compile on first use.

| Device | Setting | Precision |
| --- | --- | --- |
| CPU with Numba | `btm_kernel="numba"` | float64 |
| CUDA with Triton | `btm_kernel="triton"` | float32 |

The PyTorch backend accepts `torch.float32` and `torch.float64`. If the selected kernel does not support
the requested precision, PyTorch evaluates the integral. The kernel choice leaves the path search unchanged.
