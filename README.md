<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/diffractroom_dark.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/diffractroom.png" width="438" alt="diffractroom">
  </picture>
</h1>

<p align="center">Compute room impulse responses in Python from a floor plan and 3D source and microphone positions.</p>

<p align="center">
  <a href="#install">Install</a> &emsp;
  <a href="#a-microphone-array-behind-a-wall">Quick start</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/examples/README.md">Examples</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/method.md">Acoustic model</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/validation.md">Validation</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/benchmark/README.md">Benchmark</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/doorway.gif">
    <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/doorway.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/wave_snapshot_dark.png">
    <img alt="Image Source Method (ISM) on the left and diffractroom on the right. The pulse reaches the right microphone." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/wave_snapshot.png">
  </picture>
</p>

Walls block the direct paths to both microphones. The Image Source Method (ISM) predicts
no arrival on the left during the interval shown. On the right, diffractroom models
diffraction at the doorway, and the pulse reaches the microphone.

## Install

The examples on this branch use the 0.5.0 source tree. With Python 3.10 or later,
run this command from the repository root to install diffractroom with image input and plotting.

```bash
python -m pip install ".[maps,plot]"
```

For the latest release, see [PyPI](https://pypi.org/project/diffractroom/).
For CPU and CUDA builds of PyTorch, see [installation options](#installation-options).

| Task | Start here |
| --- | --- |
| Simulate a microphone array | [A microphone array behind a wall](#a-microphone-array-behind-a-wall) |
| Import an image, robot map or mesh | [Floor plan inputs](#use-your-own-floor-plan) |
| Check a route through a doorway | [Routes and line of sight](#routes-and-line-of-sight) |
| Render a recording in a room | [WAV files and command line options](#recordings-and-wav-files) |
| Identify the first arrival and its path | [Analyse the response](#analyse-the-response) |
| Interpolate between measured positions | [Measured impulse responses](#measured-impulse-responses) |
| Move a source or microphone during playback | [Streaming and interpolation](#moving-sources-and-microphones) |

## A microphone array behind a wall

The room below has a 1 m doorway in a dividing wall. Each cell covers 0.2 m × 0.2 m.
The wall blocks the direct path from the source to all four microphones. We keep paths up to
6 m long (`lmax`) to isolate the early arrivals and limit the calculation to 2 kHz (`fmax`).
All surfaces have the same normalized impedance (`xi`).

```python
import numpy as np
from diffractroom import MicArray, Room

grid = np.ones((62, 62), dtype=np.uint8)
grid[1:-1, 1:-1] = 0
grid[30, 1:28] = grid[30, 33:-1] = 1

room = Room(grid, cell=0.2, height=2.5, xi=18)
source = (4.5, 4.5, 1.4)
array = MicArray.square((3.0, 7.6, 0.2))

h, paths = room.rir(source, array, fs=16000, duration=0.1, fmax=2000, lmax=6, return_paths=True)
arrival = room.first_arrival(source, array.centre_xyz, lmax=6, return_path=True)
print(h.shape, arrival["kind"], round(1000 * arrival["delay"], 2))
```

The result is `(4, 1600) d2 15.03`. Each row of `h` is a 100 ms impulse response at one microphone.
Sound first reaches the array centre after 15.03 ms. The shortest path bends twice (`d2`),
once at each edge of the same door jamb.

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/doorway_path.png" width="850" alt="The 15 ms contour passes near the array centre. The orange path runs from the source along the end face of the partition to the array centre.">

Each curve joins points with the same first arrival time at microphone height (0.2 m).
The plan is rotated 90° clockwise. It includes paths beyond the 6 m limit used to
compute the impulse responses.

## Use your own floor plan

Positions are `(x, y, z)` in metres. By default, x increases to the right and y upwards.
The floor is at z = 0. Place sources and microphones in free space between the floor and ceiling.

| Input | Function or constructor | Scale and orientation |
| --- | --- | --- |
| PNG or PGM | `Room.from_image(path, width=width)` | Full image width in metres. The lower left corner is the origin. Dark pixels are walls. |
| ROS map | `Room.from_ros_map(yaml_path)` | Reads the image, resolution, origin and yaw from YAML. Unknown cells default to solid. |
| Occupancy grid | `Room(grid, cell)` | Nonzero cells are walls. Rows follow y, columns follow x. |
| Wall segments | `Room.from_segments(segments, thickness=0.2)` | Each row gives `(x0, y0, x1, y1)` in metres. |
| Closed wall outlines | `Room.from_wall_outlines(outlines)` | One segment array per solid wall. Its outline includes both faces. |
| Triangle mesh | `slice_mesh(vertices, faces, z=z)` | Vertices in metres, z up. Faces use zero-based indices. |
| Generated room | `Room.random(seed)` | Rooms and corridors on a 0.2 m grid. |

### Images and robot maps

Use a wall mask without text, dimensions or furniture. Include wall thickness and margins in
`width`, or pass `cell` in metres per pixel if you know the resolution.
For light walls on a dark background, pass `invert=True`.
If the image uses building coordinates, set `origin=(x, y)` to the lower left corner in metres.
Set `yaw` to the angle of the image's bottom edge, measured counterclockwise from the building's
positive x axis in radians. Supply source and microphone positions in building coordinates.
The command line accepts `--origin X Y` and `--yaw RAD` for images. ROS maps supply both in YAML.

### Wall segments and meshes

For wall segments, `Room.from_segments(segments, yaw="auto")` aligns the grid with the
walls to reduce stair steps along straight surfaces. Check `room.yaw` for the chosen angle.
If you know the orientation, pass it in radians and use `origin` to anchor a grid vertex.
Keep the segment endpoints in building coordinates. Check narrow openings after conversion.

When the source and microphone share a height, cut the mesh there with
`slice_mesh(vertices, faces, z=z)`. For solid walls, cut each solid separately and
pass the closed sections to `Room.from_wall_outlines`. For walls drawn as single
surfaces, use `Room.from_segments` and specify the thickness. Both methods extend
walls from floor to ceiling. The cut height determines which objects and openings
appear in the plan. For example, a cut above a table omits it.

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/lab_section.png" width="850" alt="Six orange doors in the Porto laboratory model correspond to openings in the 1.4 m wall section. The 2.5 m section crosses the wall above all six doors.">

The laboratory floor is at `z = 0.1 m` in the building model. At `z = 1.4 m`, the
arrows mark six doorways. At `z = 2.5 m`, the cut crosses the wall above each door
(orange), closing all six passages in the plan. Both sections use only the walls.
Check doors and windows separately before treating a gap as open.

Model and sections adapted from [Nuno Abreu et al., *Indoor point cloud dataset for BIM related applications*](https://doi.org/10.5281/zenodo.7948116)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

To check whether the direct path clears a partition, call
`mesh_first_hit(vertices, faces, source, microphones)` on the original mesh. It returns
the distance from the source and the face index for each microphone, or `(inf, -1)`
for a clear path. This check works at different heights and leaves the room model unchanged.

### Plot the shortest path

Use `plot_floorplan(room)` to check the scale before placing microphones. To see how the shortest
path reaches the centre of the array, pass the arrival from the doorway example.

```python
import matplotlib.pyplot as plt
from diffractroom.plot import plot_floorplan

ax = plot_floorplan(room, source=source, microphones=array, arrivals=[arrival])
plt.show()
```

### Grid resolution

An enlarged floor plan can contain many pixels per wall. Pass `max_cell` in metres to
`Room.from_image` or `Room.from_ros_map` to combine pixels without moving walls.
Check `room.cell` for the resulting spacing. It stays at the input resolution if the wall
coordinates do not fit a coarser grid.

For images and ROS maps, `--max-cell` sets the same limit on the command line.
On a noisy map, `allow_shrink=True` or `--allow-shrink` lets walls expand. The fit keeps
connected floor regions open, but a doorway can narrow and a microphone can end up inside a wall. Compare
arrivals and pressure against the original map before using this option for audio.

Use `--grid-info` to inspect a plan before placing sources or microphones. It reports the
grid spacing, diffraction edge count, free floor area before and after fitting, and the
number of connected floor regions. A fixed spacing on a ROS map can close a doorway or
remove a small room. The loader warns about both changes even if the region count stays the same.

With `--source`, the report also shows the floor area reachable from each source before and
after resampling. Add `--mic` to compare the lengths and bend counts of the shortest paths.
A narrower doorway can force a detour even when the number of regions stays the same.
The report distinguishes a blocked route from a position covered by a wall.
Use `--arrivals` to check whether the model includes the first arrival.

For a ROS map, use `--cell` and `--keep-connected` to place all listed sources and
microphones in one connected region. The loader shifts the grid in whole input pixels and
keeps the world coordinates fixed. If no alignment works, use a finer grid. In Python, pass
the required (x, y) positions to `Room.from_ros_map` as `keep_connected`. Other passages can
still close. Use `--max-cell` to preserve connectivity across the map.
For images and ROS maps, compare `room.input_floor_area` and `room.floor_area` in square metres.

To limit detours, pass `--max-detour` in metres. This enables `--keep-connected` and
limits the increase in horizontal shortest path length for every pair of listed
positions, including microphone pairs. In Python, set `max_detour` alongside
`keep_connected`. Check the bend counts with `--grid-info` too. Two paths of similar
length can pass different corners.

### Routes and line of sight

For a moving source or array, pass all required positions together and reuse the same room
throughout playback. A path between two positions may go around a wall. Use
`room.route_clearance(positions)` to check straight moves between successive positions.
It returns the minimum clearance in metres for each segment, with a separate column for each
microphone in a moving array. Zero marks contact, a crossing or an invalid position.
For an array with a known radius, compare the centre's clearance with that radius.

To preserve a route on a ROS map, pass the ordered (x, y) positions to `keep_route`
or use `--keep-route X0 Y0 X1 Y1 ...`. For a moving source and a moving array,
pass a list of routes or repeat `--keep-route`. The loader fits both routes on the
same grid. Set `route_radius` or `--route-radius` in metres, once for all routes or
once per route in the same order. `--grid-info` reports the minimum distance from
each centre line to a wall before and after fitting.

With either constraint, supply one grid spacing or a list of acceptable spacings
as `cell`. On the command line, repeat `--cell`. The loader selects the largest
listed spacing that works. Each must be a whole multiple of the map resolution.
If no alignment works, the loader raises `ValueError`.

Clear routes for both devices can still leave a wall between them. Compare
`room.line_of_sight(source_positions, mic_positions)` on the original and fitted
maps. Two arrays with the same number of positions give one result per time step.
To find when the direct path opens or closes between those positions, use
`room.visibility_intervals(source_positions, mic_positions, times=seconds)`.
The result contains one start and end time per clear interval.

## Recordings and WAV files

Set the shell variables `PLAN` and `SIGNAL` to the paths of a floor plan image and a mono WAV.
The commands use the [doorway example](#a-microphone-array-behind-a-wall), where 62 columns span 12.4 m.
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

In coupled rooms the decay rate can change over time. Use
[`diffractroom.tail.decay_fit`](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/method.md#decay-time) to compare early and late slopes
in a measured or simulated impulse response. For C50 or C80, pass the time of the first arrival
to [`diffractroom.tail.clarity`](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/method.md#clarity).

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
[Directivity](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/method.md#source-directivity) applies to early paths only.

### Reuse the paths

The [doorway example](#a-microphone-array-behind-a-wall) saves the paths returned by `room.rir`.
Use `paths` to evaluate another frequency band or isolate a path without repeating the search.

```python
response, stats = paths.transfer(np.arange(100, 2001), block_size=256, profile=True)
contributions = paths.path_transfers([250, 500, 1000, 2000])
```

Call `room.prepare(source, array, lmax=6)` to prepare paths without computing an impulse response.
For a plan or cutaway, use [PathView](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/examples/path_view.py). For memory limits and timing,
see [frequency sweeps](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/examples/README.md#timing).

## Measured impulse responses

Use `grid = diffractroom.ResponseGrid(positions, responses)` to estimate an impulse response
between measured microphone positions for a fixed source. Each row of `positions`
holds one (x, y, z) position in metres. The corresponding row of `responses` holds
the samples recorded there. Use a common time origin and sampling rate.

Supply every combination of x, y and z once, in any order. A line or a plane is
enough if the other coordinates are fixed. Call `grid.sample(points)` for linear
interpolation or select `method="cubic"` or `method="quintic"`. The grid rejects
points outside the measured region. Keep measurements on opposite sides of a wall
in separate grids.

`grid.sample_aligned(points, source, fs, room=room)` aligns the first arrivals
before interpolation. Give the source position in metres and the sampling rate
in Hz. With a room, the sampler follows the shortest path around walls. Omit
`room` for unobstructed paths. Use separate grids for disconnected regions.
Check both methods against recordings left out of the grid.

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
For a large region, [a moving window](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/examples/README.md#moving-window) limits how many grid
points are stored at once. The renderer prepares the next region as the source or array moves.
If playback falls behind, compare the time for one new response with the time it takes to
travel one grid interval. Wider spacing gives the renderer more time but can increase
[interpolation error](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/examples/README.md#response-grids).

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/moving_array.png" width="540" alt="An array moves past a doorway. In the acoustic shadow, estimated arrival directions point toward the door.">

In [moving_array.py](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/examples/moving_array.py), the array moves past a doorway.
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

Set the same length limit (`lmax`, in metres) in `first_arrival` and synthesis.
Both include paths at the limit.
The response duration must also exceed the arrival delay.
The search covers selected chains of three or four corners. If `first_arrival` reports
`modelled=False`, compare `model_delay` with the geometric `delay` to see how much later
the first model path arrives. Both delays are in seconds. A `model_delay` of `None` means
no model path fits within the length limit. For three nearby corners, `close_triples=True`
adds a third-order edge integral.

If the shortest path bends at five corners, set `shortest_fifth=True` when creating
the room or pass `--shortest-fifth` with `--arrivals` or `--output`. This adds a `d5`
component for that path, including floor and ceiling reflections. The approximation
omits other five-bend paths and wall reflections along the five-bend path. For a
moving source or microphone, the response can jump when the bend count changes.

The [floor-plan benchmark](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/benchmark/README.md) covers 200 to 1500 Hz on axis-aligned grids.
The model assumes flat floors and ceilings, full-height openings and one frequency-independent impedance.
It omits finite-height furniture and duct resonances in narrow gaps. See [validation](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/validation.md)
for comparisons with simulations and measurements.

## Installation options

The package requires NumPy, SciPy and PyTorch. To select a CPU or CUDA build, install
[PyTorch](https://pytorch.org/get-started/locally/) before diffractroom.
For a CPU-only installation on Linux, run these commands from the repository root.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[maps,plot]"
```

In a source checkout, `python -m pip install ".[all]"` also installs Numba for compiled path search.
On Intel Macs, use Python 3.10 to 3.12 with NumPy 1 and PyTorch 2.2.

`Room` uses CUDA when available. To select the CPU, pass `device="cpu"`.
The second-order edge integral uses PyTorch by default. Two optional kernels compile on first use.

| Device | Setting | Precision |
| --- | --- | --- |
| CPU with Numba | `btm_kernel="numba"` | float64 |
| CUDA with Triton | `btm_kernel="triton"` | float32 |

The PyTorch backend accepts `torch.float32` and `torch.float64`. If the selected kernel does not support
the requested precision, PyTorch evaluates the integral. The kernel choice leaves the path search unchanged.

## Citation and license

Cite the version you used from the [software archive](https://doi.org/10.5281/zenodo.25261334)
or [CITATION.cff](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/CITATION.cff). The [FDTD benchmark data](https://doi.org/10.5281/zenodo.25121120)
have a separate DOI.

[MIT license](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/LICENSE)
