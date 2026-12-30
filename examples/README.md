# Examples

Run the scripts from this directory with diffractroom installed. Generated files go to `output/`.
The saved results in `results/` are from version 0.1.0.

## Rooms and signals

| Script | Description |
| --- | --- |
| [`corner.py`](corner.py) | Compare arrival times and peak responses at three positions across the shadow boundary of a corner. |
| [`door.py`](door.py) | Compare early specular and diffracted energy at three arrays across a 1 m doorway. |
| [`moving_array.py`](moving_array.py) | Compare geometric first-arrival directions with SRP-PHAT estimates as an array moves past a doorway. Pass `--interpolate` to preload the trajectory. See [recorded results](results/moving_array.json). |
| [`ablation.py`](ablation.py) | Compare early sound levels and silent array counts with different diffraction orders. See [recorded results](results/ablation.json). |
| [`ssl_data.py`](ssl_data.py) | Generate four-channel signals and labels for source direction, first arrival and visibility. |

## Swiss apartments

In the bottom-right apartment in the [gallery](../README.md), the shortest path
from the source to the microphone passes through two doorways. It bends twice
at each door jamb.

Install diffractroom with PNG support.

```bash
pip install "diffractroom[maps]>=0.10.0"
```

Download [11632.png](dwellings/11632.png) separately and start Python in the
folder containing the image. In a copy of the repository, use `examples/dwellings/`.
Each pixel represents 10 cm, so keep the original image size.

### A microphone behind two doorways

```python
import numpy as np
from diffractroom import Room

room = Room.from_image(
    "11632.png", cell=0.1, height=2.5, xi=18,
    max_reflections=1, diffraction_reflections=1,
    match_reflection_order=True, third_order_reflections=0,
    third_order_pairs="relative", floor_ceiling_order=None,
)
source = (6.55, 2.65, 1.45)
mic = (1.25, 3.05, 1.2)
first = room.first_arrival(source, mic, lmax=20, return_path=True)
print(first["kind"], round(first["delay"] * 1000, 2))

freq = np.arange(10, 751, 10)
parts = room.transfer(source, [mic], freq, lmax=20, components=True)
print([name for name, pressure in parts.items() if np.any(pressure)])
```

The first line prints `d4 24.87`. The second lists `d2`, `d3` and `d4`.
Paths with fewer bends also reach the microphone, but they travel farther.
Inspect `first["points"]` to see the four corners on the shortest path.

### Pressure in the gallery

To reconstruct the pulse at this microphone, sum the complex pressures before
converting them to the time domain. The spectrum peaks at 380 Hz.
The 10 Hz frequency spacing gives a 100 ms period. We place the pulse centre
8 ms into that period to leave room for the start of the pulse.

```python
weight = np.sin(np.pi * freq / 760) ** 4
spectrum = np.zeros(201, dtype=complex)
spectrum[1:76] = sum(parts.values())[0] * weight * np.exp(-2j * np.pi * freq * 0.008)
pressure = np.fft.irfft(spectrum) * 400 / (2 * weight.sum())
time = np.arange(400) / 4000 - 0.008
```

The gallery uses diffractroom 0.10.0 and the same settings in all six apartments.
Each frame shows the pressure 1.2 m above the floor on a 10 cm grid. The still
image shows all six apartments at 20 ms, which corresponds to `pressure[112]`.
The reference is the peak of the same pulse at 1 m in free space.
The colour scale keeps the sign and compresses the magnitude equally in all six rooms.
We allowed one wall reflection on paths with zero, one or two diffractions.
Paths with three or four diffractions have no reflections in this example.
The calculation omits floor and ceiling reflections and the diffuse tail.
Use [row batches](../docs/guide.md#maps-by-diffraction-order) to evaluate larger grids.

### Floor plans and source positions

The table follows the three-column gallery from left to right. In the two-column
gallery the first two apartments swap places. The gallery rotates apartment
64137 by 90 degrees counterclockwise. The coordinates refer to the PNGs as
downloaded, with the origin at the lower left. Black pixels are solid and
white pixels are open.

| Apartment | Source (x, y, z) in metres |
| --- | --- |
| [130152](dwellings/130152.png) | 4.25, 4.85, 1.45 |
| [53095](dwellings/53095.png) | 9.75, 7.65, 1.45 |
| [135432](dwellings/135432.png) | 2.85, 2.25, 1.45 |
| [37770](dwellings/37770.png) | 7.35, 2.95, 1.45 |
| [64137](dwellings/64137.png) | 3.25, 2.65, 1.45 |
| [11632](dwellings/11632.png) | 6.55, 2.65, 1.45 |

### Plan credits

We adapted the apartment masks and the layout in the [robot animation](../README.md#moving-microphones)
from [Swiss Dwellings v3.0.0](https://doi.org/10.5281/zenodo.7788422) by Matthias Standfest,
Michael Franzen, Yvonne Schröder, Luis Gonzalez Medina, Yarilo Villanueva Hernandez,
Jan Hendrik Buck, Yen-Ling Tan, Milena Niedzwiecka and Rachele Colmegna.
The layouts are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We aligned each plan to its main walls, opened interior doors and closed exterior doors
and windows. In the robot scene we joined adjoining floor areas across a gap in the
outlines where the building plan shows no wall.
The simulations omit furniture. The sound fields and robot trajectory are simulated.

## Source localization

In the [robot animation](../README.md#moving-microphones), the four microphones form a
6.67 cm square, 55 cm above the floor. The array moves and turns with the robot.
We calculated a separate set of four impulse responses at each of 130 positions.
The black arrow points to the source. The blue arrow comes from the simulated responses.
It shows the direction that best explains the phase differences across all six pairs
of microphones from 300 to 1500 Hz. The robot body does not scatter sound in this model.

At the start, the source is at 45° and the shortest path approaches from 152°,
measured counterclockwise from the positive x axis. The array estimates 157°.
Even after the robot passes the doorway, reflections can still shift the estimate.

Run [`moving_array.py`](moving_array.py) to try the same direction estimator,
steered response power with phase transform (SRP-PHAT), in a simpler two-room scene.
It uses a noise source and a wider frequency band.

In `ssl_data.npz`, `los`, `kind`, `modelled` and both azimuths describe the array centre.
`az_first` points along the shortest path towards its last bend or the visible source.
`az_direct` points straight at the source. Both angles come from the geometry.
A direction estimated from the signals can differ from either angle.
At a doorway, individual microphones can have different lines of sight.
For signal `x[i, j]`, check `mic_los[i, j]` and the [arrival record](../docs/guide.md#arrival-records)
`arrivals[i, j]`. Its peaks refer to the impulse response before convolution and added noise.
The peak ratio alone cannot tell you how reliable a direction estimate will be.
The microphone position in metres is `centre[i] + mic_offsets[j]`.

## Moving sources and arrays

`Auralizer` takes one signal per source and returns one row per microphone from `step`.
With `background=True`, playback uses the previous responses until the new ones are ready.
Call `preload()` at known poses before playback to fill the response cache.
`labels(applied=True)` uses the positions of the active responses. During a crossfade,
`response(name)` describes the incoming response and `response(name, previous=True)` the outgoing one.
Set `track_paths=True` to keep the corresponding paths in each cache entry.
A source is silent until its first responses arrive. A context manager waits for the current calculation on exit.
Use `close(wait=True)` for the same behaviour outside a context manager.

### Known route

Set `interpolate=True`. Use `preload_route(positions)` for a moving array or
`preload_source_route(name, positions)` for a moving source. The renderer caches responses at turns
and on either side of wall extensions. Between cached poses, each
microphone's two responses are aligned by first arrival before mixing. Set `tol` in metres to limit
the distance between poses used for interpolation. A finer spacing can help near a shadow boundary.
The cache must hold the selected poses for all sources. This option requires `tail=False`.
`response(name)["interpolated"]` marks a blend, which has no single set of paths.

For a moving source and a moving array, pass `microphones=arrays` to `preload_source_route`.
Pair each source position with the microphone coordinates at the same time. For M microphones,
each array pose has shape `(M, 3)`. Call `move_source` and `set_array` before each `step`.
Include poses at turns and when one device stops while the other keeps moving.
For a joint route or a route split on visibility, only neighbours on the most
recently prepared route for that source can be blended. Replacing the signal at
the same source position preserves the route.

Near a doorway, a direct or reflected path can appear between two cached positions.
Pass `split_on_visibility=True` to either route method to keep both samples at a change.
This checks direct sound and wall reflections at each supplied position. It can increase preparation
time and cache use. Compare the number of cached positions returned by the route method and the
error against `Room.rir` near the doorway before choosing a spacing. The search misses changes
confined to diffracted paths, floor images or ceiling images.

### Response grids

When the route is unknown, supply the coordinates of the region in which the source or array can move.
Set `interpolate=True` and leave `tail=False`. Keep the grid spacing at or below `tol` and the room cell size.
Set the array before calling `preload_source_grid`. Use a single coordinate for any fixed source axis.
A replacement grid reuses points with identical coordinates, storage precision and fixed positions.
For a microphone grid, pass one height for a plane or several heights for a volume.
Moving the fixed source or array suspends its grid until it returns to the original position.

Interpolation is linear by default. `method="cubic"` uses four samples per axis where spacing permits.
For smooth changes along a row, `method="quintic"` uses the nearest three samples on each side
of the query when all six are equally spaced. It falls back to the cubic rules near the ends
or while the outer samples are loading. Neither option adds grid points.

Compare interpolated responses with `Room.rir` between grid points at the highest frequency
of interest. Check both sides of a doorway where the direct path can appear or disappear.
Each grid is limited to 256 MiB by default. `storage_dtype=np.float32`
halves the storage. Outside the grid or across invalid samples, the usual update rules apply.

### Moving window

For a long corridor or a large map, give the grid method the full range of coordinates and set
`window` to the maximum number of points along each axis. For example, a source moving along x
at a fixed y and z needs only one row. With `background=True` and the array already set, call
`preload_source_grid(name, x, y, z, window=(7, 1, 1))` once. If x has more than seven points,
the first call computes seven positions around the source. During playback, keep calling
`move_source` and `step`. The renderer reuses overlapping positions as the window moves.

If you know the initial direction and speed, pass `lookahead=(dx, dy, dz)` to either grid
method. Each component is an expected displacement in metres. Multiply the initial velocity
by the time you expect to wait for new responses. The first window must contain both the
current and expected positions. Leave `lookahead` unset when the direction is uncertain.
Reserving more of the window ahead leaves less room to reverse.

For a moving array, use `preload_grid` and choose a window large enough to contain every microphone.
Count the extra samples near wall extensions when sizing the window. The initial call waits for
the first window. Later updates run in the background and can keep two windows in memory.
`max_bytes` limits each window separately.

For a source moving along one row, divide the grid spacing by the speed. This gives the
time available to compute each new response during steady motion. If `Room.rir` takes longer,
the source can outrun the window even with the correct initial direction. Preload the full row
when it fits in memory.

After each block, check `position_error` in `response(name)` once a response is available.
A growing distance means that playback is falling behind. If the distance stays at zero,
check the [interpolation error](../docs/method.md#moving-sources-and-microphones) separately.

### Manual grid updates

To control the update time yourself, omit `window` and pass `wait=False` to either grid method
with `background=True`. Call `result()` on the
returned future to get the storage size in bytes or raise a calculation error. Both grids occupy memory
during an update. A newer request for the same source cancels a pending update.

When extending a grid, include some of the old coordinates. The renderer copies overlapping samples
and computes new ones from the old boundary outwards. It keeps using the old grid where possible.
Beyond that boundary, playback can use the new grid as soon as all samples needed for interpolation
are ready. Until then the requested and applied positions can differ. Check `response(name)` to
see whether the grid update kept up with the motion.

Measure how long an update takes on your device. Multiply this time by the speed of the moving
source or array to estimate how far ahead to request the next grid. Allow extra time for playback
and changes in path count. A block can finish on time while still using an earlier position.

## Paths and fields

![Paths around a door jamb and the sound field at microphone height](../docs/fig/doorway-field.png)

The solid dot marks the source and the ring marks the microphone. The dark line follows the shortest path.
On the right, darker blue indicates higher sound pressure at 500 Hz.

The plots use Matplotlib 3.6 or later.

- [path_geometry.py](path_geometry.py) traces paths in plan view and plots their height profiles.
- [path_view.py](path_view.py) saves a path and draws a plan and a cutaway from the same file.
- [array_field.py](array_field.py) compares the sound field with and without diffraction across a microphone array.
- [path_transfers.py](path_transfers.py) isolates the contribution of one door jamb at each microphone.

## Isaac Sim and ROS 2

Isaac Sim builds a room from USD collision geometry and renders one block per physics step.
Use `z_range` to exclude low objects that would otherwise become full-height walls.
The ROS 2 example publishes microphone blocks as `Float32MultiArray` messages.

| Script | Description |
| --- | --- |
| [`isaac_door.py`](isaac_door.py) | Check the grid, microphone poses and audio blocks in Isaac Sim 6.0. Use `--experience isaac_headless.kit` to run without a renderer. See [recorded results](results/isaac_door.json). |
| [`isaac_ros2.py`](isaac_ros2.py) | Check ROS 2 audio samples and channel layout between two nodes. Requires ROS 2 Humble. |

Use the Python interpreter supplied with Isaac Sim. For its bundled ROS 2 Humble libraries,
add `isaacsim/exts/isaacsim.ros2.core/humble/lib` under `site-packages` to `LD_LIBRARY_PATH`
and the adjacent `rclpy` directory to `PYTHONPATH`. Set `ROS_DISTRO=humble`,
`RMW_IMPLEMENTATION=rmw_fastrtps_cpp` and `ROS_LOCALHOST_ONLY=1` for local communication.

## Timing

With `paths = room.prepare(source, array)`, use `response, stats = paths.transfer(freqs, profile=True)`
to measure a sweep. Set `block_size` to limit the number of frequencies per block.
The highest frequency sets the edge grid for the entire sweep. Blocks share up to 32 MiB of binned
edge responses, wall factors and geometry keys per channel batch. The cache is cleared between batches and calls.
If the binned responses exceed the budget, a batch can split into smaller groups. The timing report
gives the actual number of groups in `channel_batches`. Set `cache_bytes=0` to disable reuse and splitting.
For sweeps that fit in memory, omit `block_size` to evaluate all frequencies together.

On a GPU, try `channel_batch=4` to evaluate up to four consecutive microphones at the same height
together. Larger batches use more memory. The default is one. This option also applies to
`Room.transfer`, `Room.rir` and `Room.transfer_grid`. In `Room.transfer_grid`, each batch stays within one row.

`paths.estimate(freqs, channel_batch=n)` counts integration points before a sweep.
Use the same `channel_batch` in `transfer`. Compare the `integration` entries for
`btm2` and `btm3` with those in `stats`. Each row counts one integral for one
height image. `points` counts candidates before tapering and the length cutoff.
`max_block_points` gives the largest number processed together. Both depend on
grid refinement near a shadow or reflection boundary.

`output_bytes` covers the returned arrays. Working memory also depends on the
kernel, precision and batch size. `stats` includes timings, second-order kernel
counts, `cache_hits` and `peak_cache_bytes`.
Prepare new paths after changing the room, source, array or length limit.

| Script | Description |
| --- | --- |
| [`benchmark.py`](benchmark.py) | Time path search and transfer functions separately for four microphones per array. Use `--python` to disable compiled path search. |

To time the second-order integral as part of the full transfer calculation, run

```bash
python benchmark.py --device cpu --presets fast --btm-kernel numba --repeat 3 --out cpu.json
```

Use `--btm-kernel torch` for the default, or `--device cuda --btm-kernel triton` on CUDA.
With `--repeat` alone, the script builds the paths once per array, discards one warm-up
transfer and records the median and all timed samples in seconds.

Use `--sweep LOW HIGH COUNT` to time prepared paths on a uniform frequency grid in Hz.
Include at least one frequency of 1 Hz or more. Responses below 1 Hz are zero.
Use `--channel-batch` to process several microphones at the same height together.
The sweep records the time to find the path length limit in `first_arrival_s`.
The first call to `Room.prepare` can include compilation. The script records it
in `paths_warmup_s`, repeats the search in the same room and reports the median
in `paths_s` and individual times in `paths_samples_s`.

All transfers use the last set of paths. The first run at each block size is
recorded under `warmup`. Later runs can reuse compiled code. The order of the
block sizes rotates on each repeat.

```bash
python benchmark.py --presets fast --device cuda --btm-kernel triton --seeds 202,707,1001,1002 \
    --sweep 100 1000 4096 --blocks 1024 256 --channel-batch 4 --repeat 3
```

Each sample records transfer time, integration points, transform counts and cache use.
`peak_cuda_bytes` includes tensors already allocated at the start of the call.
`extra_cuda_bytes` gives the peak above that starting value. Both refer to PyTorch allocations.
`search` names the path search implementation. The older `numba` flag also refers
to path search. `numba_available` reports whether Numba is installed and usable.
`btm_kernel` is the requested integration kernel. Check `btm_blocks` and `btm3_blocks`
for the kernels that ran. The thread counts are the PyTorch and Numba settings
before and after the call.
The Numba count is null until its parallel runtime starts.
