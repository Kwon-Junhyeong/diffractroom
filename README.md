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

Both microphones are behind walls. The Image Source Method (ISM) predicts no arrival on
the left in the time shown. On the right, sound diffracts through the doorway and reaches the microphone.

## Install

For the 0.5.0 examples, run this command from the repository root with Python 3.10 or later.

```bash
python -m pip install ".[maps,plot]"
```

See [PyPI](https://pypi.org/project/diffractroom/) for the latest release and the
[installation guide](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#installation-options)
for CPU and CUDA options.

## Quick start

A wall with a 1 m doorway separates the source from four microphones. Each grid cell is
0.2 m wide. The example keeps paths up to 6 m long (`lmax`) and frequencies up to 2 kHz (`fmax`).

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

The output is `(4, 1600) d2 15.03`. Each row of `h` is a 100 ms impulse response at one microphone.
The [shortest path](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#the-doorway-example) to the array centre bends twice (`d2`)
and takes 15.03 ms.

You can also [import a floor plan](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/floor-plans.md),
[render a WAV file](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#recordings-and-wav-files) or
[move the source or microphones](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/docs/guide.md#moving-sources-and-microphones).

## Citation and license

Cite the [software release](https://doi.org/10.5281/zenodo.25261334) you used or see
[CITATION.cff](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/CITATION.cff). The [benchmark](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/benchmark/README.md)
has a separate [data DOI](https://doi.org/10.5281/zenodo.25121120).

[MIT license](https://github.com/Kwon-Junhyeong/diffractroom/blob/main/LICENSE)
