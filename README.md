<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/diffractroom_dark.png">
    <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/diffractroom.png" width="438" alt="diffractroom">
  </picture>
</h1>

<p align="center">Compute room impulse responses in Python from a floor plan and 3D source and microphone positions.</p>

<p align="center">
  <a href="#install">Install</a> &emsp;
  <a href="#quick-start">Quick start</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md">User guide</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/examples/README.md">Examples</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/method.md">Acoustic model</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/validation.md">Validation</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/doorway.gif">
    <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/doorway.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/wave_snapshot_dark.png">
    <img alt="Image Source Method (ISM) on the left and diffractroom on the right. The pulse reaches the right microphone." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/wave_snapshot.png">
  </picture>
</p>

Both microphones are behind walls. On the left, the Image Source Method (ISM) predicts
no arrival in the time shown. On the right, diffractroom accounts for diffraction at
the doorway, and the pulse reaches the microphone.

## Install

The examples on this branch use diffractroom 0.5.0. From the repository root, install
the package with image input and plotting support using Python 3.10 or later.

```bash
python -m pip install ".[maps,plot]"
```

The latest release is on [PyPI](https://pypi.org/project/diffractroom/).
`Room` uses CUDA when available. Pass `device="cpu"` to run on the CPU.
See [installation options](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#installation-options)
for PyTorch builds and optional kernels.

## Quick start

A wall separates a source from a square array of four microphones. Each cell is
0.2 m wide. A `1` marks a wall and a `0` marks free space. Five empty cells in the
partition form a 1 m doorway. Positions are `(x, y, z)` in metres.

To isolate early arrivals, keep paths up to 6 m long (`lmax`). The upper frequency
limit is 2 kHz (`fmax`). All surfaces share the same normalized impedance (`xi`).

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

The output is `(4, 1600) d2 15.03`. Each row of `h` contains one microphone's impulse
response, sampled at 16 kHz for 100 ms. The first sound reaches the **array centre**
after 15.03 ms. The path bends twice (`d2`), once at each edge of the same door jamb.

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/main/docs/fig/doorway_path.png" width="850" alt="First arrival times at microphone height and a close view of the shortest path along the end face of the partition.">

The curves connect points with the same first arrival time at microphone height.
The plan is rotated 90° clockwise and shows the entire room, including positions
beyond the 6 m limit. The orange line traces the shortest path to the array centre.

### Contributions by diffraction order

Use the saved `paths` to check which paths contribute at four frequencies in Hz.
Each row of the complex pressure response corresponds to a microphone. The `spec`
component includes direct sound and specular reflections. The components `d1` through
`d4` give the contributions from successive diffraction orders.

```python
freqs = [250, 500, 1000, 2000]
parts = paths.transfer(freqs, components=True)
for kind, pressure in parts.items():
    active = np.any(pressure, axis=1)
    if active.any():
        print(kind, active.sum())
```

The only line printed is `d2 4`. Within the 6 m limit, all four microphones receive
sound via double diffraction. No direct or reflected path reaches them without diffraction.
The [user guide](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#analyse-the-response)
shows how to inspect individual paths and their frequency responses.

## Use your own floor plan

Choose a room constructor to replace the grid in the example. Set the source and
microphone positions in the same coordinate system as the plan.

| Input | Constructor | Geometry |
| --- | --- | --- |
| PNG or PGM wall mask | `Room.from_image` | Full image width in metres or metres per pixel |
| Robot Operating System (ROS) map | `Room.from_ros_map` | Resolution and origin in the YAML file |
| Wall centre lines | `Room.from_segments` | Endpoints in metres and wall thickness |
| Solid walls in a 3D mesh | `slice_mesh` followed by `Room.from_wall_outlines` | Vertex coordinates in metres |

Walls extend from floor to ceiling. When slicing a mesh, check that the cut passes
through the doorways. The [Porto laboratory example](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/floor-plans.md#wall-segments-and-meshes)
shows how the same building produces different plans at two heights.

## Recordings and moving sources

Use `room.render(source, array, signal, fs)` to simulate a mono recording at every
microphone. The result includes the reverberation after the recording ends.
The [command line](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#recordings-and-wav-files)
can write the result directly to a multichannel WAV file.

For [moving sources or microphones](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#moving-sources-and-microphones),
`Auralizer` renders one block at a time. Preload a known route or interpolate between
responses on a grid.

If you have measured impulse responses for a fixed source,
[`ResponseGrid`](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#measured-impulse-responses)
can estimate the response between microphone positions.

## Citation and license

Cite the [software release](https://doi.org/10.5281/zenodo.25261334) you used or see
[CITATION.cff](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/CITATION.cff). The [benchmark](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/benchmark/README.md)
has a separate [data DOI](https://doi.org/10.5281/zenodo.25121120).

[MIT license](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/LICENSE)
