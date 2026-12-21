# diffractroom

Multichannel room impulse responses and edge diffraction on 2D floor plans.

<picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="./docs/fig/doorway.gif">
  <source media="(prefers-reduced-motion: reduce)" srcset="./docs/fig/doorway.png">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.4.0/docs/fig/wave_snapshot_dark.png">
  <img alt="Image Source Method (ISM) on the left and diffractroom on the right. The pulse reaches the right microphone." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.4.0/docs/fig/wave_snapshot.png">
</picture>

In diffractroom, the pulse bends around the door frames and reaches the microphone on the right.

[PyPI](https://pypi.org/project/diffractroom/) |
[Examples](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/examples/README.md) |
[Method](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/docs/method.md) |
[Validation](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/docs/validation.md) |
[Benchmark](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/benchmark/README.md) |
[Software DOI](https://doi.org/10.5281/zenodo.25261334)

## Quick start

Install with Python 3.10 or later. For a CPU-only PyTorch build, see [installation options](#installation-options) first.

```bash
pip install diffractroom
```

A wall blocks the direct path from the source to the microphone array.
The first sound travels around the edge of the doorway.

```python
import numpy as np
from diffractroom import MicArray, Room

grid = np.ones((62, 62), dtype=np.uint8)
grid[1:-1, 1:-1] = 0
grid[30, 1:28] = grid[30, 33:-1] = 1

room = Room(grid, cell=0.2, height=2.5, xi=18)
source = (4.5, 4.5, 1.4)
array = MicArray.square((3.0, 7.6, 0.2))

h = room.rir(source, array, fs=16000, duration=0.1, fmax=2000, lmax=6)
```

Each row of `h` is the impulse response at one microphone.

## Floor plans

| Input | Constructor | Coordinates |
| --- | --- | --- |
| Occupancy grid | `Room(grid, cell=0.2)` | Nonzero cells are walls. Rows follow y and columns follow x. `origin` sets the lower left grid vertex. |
| ROS map | `Room.from_ros_map(yaml_path)` | YAML and PGM or PNG. Unknown cells default to solid. The origin must have zero yaw. |
| Wall segments | `Room.from_segments(segments, thickness=0.2)` | One `(x0, y0, x1, y1)` row per wall, in metres. |
| Random plan | `Room.random(seed)` | Rooms and corridors on a 0.2 m grid. |

Positions are `(x, y, z)` in metres, with z measured up from the floor.
Walls extend to the ceiling. Every convex grid corner adds a diffraction edge.
Diagonal walls and noisy scans can introduce many such edges.

## Responses

| Method | Result |
| --- | --- |
| `room.rir(source, array)` | Impulse responses of shape `(microphones, samples)`. |
| `room.rirs(sources, receivers)` | A batch of shape `(sources, receivers, samples)`, in the layout used by gpuRIR. |
| `room.transfer(source, array, freqs)` | Complex pressure of shape `(microphones, frequencies)` for frequencies in Hz. |
| `room.first_arrival(source, point)` | Path length, delay, arrival azimuth, corner count, path type and model coverage. Returns `None` if unreachable. |

The reference is the free field at 1 m. With time dependence exp(jωt), a direct path of length L contributes
exp(−jkL)/L. Azimuth is the direction the sound comes from, in degrees counterclockwise from +x.

- `lmax` limits path length in metres. `fmax` limits the simulated bandwidth in Hz.
  By default, `rir` uses the shorter of the model's path limit and the distance sound travels in `duration`.
  Its default upper frequency is half the sample rate.
- `components=True` separates image sources (`spec`) and diffraction orders (`d1` through `d4`).
  Sum complex responses before taking the magnitude to preserve interference.
- `xi` sets the real specific impedance of all surfaces. The default is rigid. Use `xi_from_absorption`
  to convert a random-incidence absorption coefficient. With absorbing surfaces, `tail=True` adds a diffuse tail
  to the impulse response. Its component key is `tail`.

### Frequency sweeps

For a fixed source and array, search once and reuse the paths.

```python
paths = room.prepare(source, array, lmax=6)
response, stats = paths.transfer(np.arange(100, 2001), block_size=256, profile=True)
contributions = paths.path_transfers([250, 500, 1000, 2000])
```

The highest frequency sets the edge grid for the entire sweep. Blocks share up to 32 MiB of binned
edge responses and geometry keys per microphone. The cache is cleared between microphones and calls.
Set `cache_bytes=0` to disable reuse. For sweeps that fit in memory, omit `block_size` to evaluate all
frequencies together.

`stats` includes timings, output size, second-order kernel counts, `cache_hits` and `peak_cache_bytes`.
Prepare new paths after changing the room, source, array or length limit.

### Path inspection

| Method | Result |
| --- | --- |
| `room.path_geometry(source, mic)` | Ordered 3D points and reflection or diffraction events for each plan path. |
| `room.array_paths(source, array)` | Matching wall and corner sequences across microphones, with a presence mask. |
| `room.path_transfers(source, array, freqs)` | Complex response per path, microphone and frequency, including floor and ceiling images. |
| `room.transfer_grid(source, x, y, z, freqs)` | A horizontal sound field of shape `(len(y), len(x), len(freqs))`. Walls and the source are masked with NaN. |

The three path methods sort by length, then by the sequence of wall and corner events.
For an array, the shortest length across microphones determines the order. `limit` caps the number of paths returned.

## Moving arrays

`Auralizer` renders microphone signals in blocks as sources or microphones move.
It reuses impulse responses within a distance tolerance and cross-fades between updates.
With `background=True`, playback uses the previous responses until the new ones are ready.
A source is silent until its first responses arrive. Use a context manager or call `close()` to stop the worker.

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.4.0/docs/fig/moving_array.png" width="540" alt="An array moves past a doorway. In the acoustic shadow, estimated arrival directions point toward the door.">

In [moving_array.py](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/examples/moving_array.py), the array moves past a doorway.
The orange lines show directions estimated from the microphone signals with SRP-PHAT.
Dashed lines point to the source. Shading marks positions without a direct path.

- [Isaac Sim](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/examples/isaac_door.py) builds a room from USD collision geometry and renders one block per physics step.
  Use `z_range` to exclude low objects that would otherwise become full-height walls.
- [ROS 2](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/examples/isaac_ros2.py) publishes microphone blocks as `Float32MultiArray` messages.
- [Source localization](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/examples/ssl_data.py) generates training signals with source direction,
  first-arrival direction and visibility labels.

## Model and limits

| Preset | Path search and integration |
| --- | --- |
| `fast` (default) | Up to four wall reflections and fourth-order diffraction. Integrates close pairs within 3 m and pairs on a shared face over ±2 m per edge. |
| `accurate` | Up to six wall reflections. Integrates all corner pairs over ±4 m per edge. |
| `quick` | Omits fourth order. Third order requires a pair on a shared face and a corner at least 3 m away. |

Pass `preset` and any overrides to `Room`. See `diffractroom.PARAMETERS` for the full list.
The search covers selected chains of three or four corners. If `first_arrival` reports `modelled=False`,
the shortest path is missing from the response. For three nearby corners, `close_triples=True` adds a
third-order edge integral.

The [floor-plan benchmark](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/benchmark/README.md) covers 200 to 1500 Hz on axis-aligned grids.
The model assumes flat floors and ceilings, full-height openings and one frequency-independent impedance.
It omits furniture and duct resonances in narrow gaps. See [validation](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/docs/validation.md)
for comparisons with simulations and measurements.

## Installation options

The package requires NumPy, SciPy and PyTorch. To select a CPU or CUDA build, install
[PyTorch](https://pytorch.org/get-started/locally/) before diffractroom.
For CPU-only installations on Linux, run these commands in order.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install diffractroom
```

Install `diffractroom[all]` to add Numba for compiled path search and Pillow for PNG maps.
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
or [CITATION.cff](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/CITATION.cff). The [FDTD benchmark data](https://doi.org/10.5281/zenodo.25121120)
have a separate DOI.

[MIT license](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.4.0/LICENSE)
