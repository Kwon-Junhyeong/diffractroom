<h1 align="center">
  <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/diffractroom.png#gh-light-mode-only" width="438" alt="diffractroom">
  <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/diffractroom_dark.png#gh-dark-mode-only" width="438" alt="diffractroom">
</h1>

<p align="center">
  Compute room impulse responses from 2D floor plans in Python.<br>
  Model diffraction when a wall blocks the direct path to a microphone array.
</p>

<p align="center">
  <a href="#install">Install</a> &emsp;
  <a href="#quick-start">Quick start</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md">User guide</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/examples/README.md">Examples</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/method.md">Acoustic model</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/validation.md">Validation</a>
</p>

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-reduced-motion: no-preference) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms_mobile_dark.webp">
    <source media="(max-width: 640px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms_mobile.webp">
    <source media="(prefers-reduced-motion: no-preference) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms_dark.webp">
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms.webp">
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms_dark.png">
    <img alt="Image Source Method (ISM) and diffractroom in the same three rooms. In the ISM view, fragments of a wave reach the second room. With diffractroom the wave spreads through both doors into the third room." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/rooms.png" width="850">
  </picture>
</p>

Both simulations start with the same pulse in the left room. The Image Source Method (ISM)
follows direct sound and specular reflections. In diffractroom, sound also diffracts
around the door jambs and reaches more of the far room. Orange and blue show positive
and negative sound pressure.
[Compare diffraction orders in this room](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/validation.md#doorway-maps).

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/homes_mobile.webp">
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/homes.webp">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/homes_mobile.png">
    <img alt="Six apartments at the same scale. A pulse from each person spreads through open doors into adjoining rooms." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/homes.png" width="850">
  </picture>
</p>

Each person marks a sound source in one of six apartments from
[Swiss Dwellings](https://doi.org/10.5281/zenodo.7788422). All six sources emit
the same pulse simultaneously.
Save the [bottom-right floor plan](https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/examples/dwellings/11632.png)
as `11632.png` and [trace the shortest path through two doorways](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/examples/README.md#swiss-apartments).

## Install

The quick start requires Python 3.10+ and [diffractroom](https://pypi.org/project/diffractroom/) 0.10.0+.

```bash
pip install -U diffractroom
```

`Room` uses CUDA when available. Pass `device="cpu"` to use the CPU.
See [installation options](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md#installation-options)
for image input, plotting and faster integration kernels.

## Quick start

A wall blocks the direct path from the source to all four microphones. The shortest
path to the centre of the array bends around both edges of the left door jamb.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/doorway_path_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/doorway_path_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/doorway_path_dark.png">
    <img alt="The first path runs from the source to the array centre. A close-up shows how it bends at both edges of the left door jamb." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/doorway_path.png" width="850">
  </picture>
</p>

Each grid cell is 20 cm wide. In `grid[30]`, five open cells (`0`) form a one-metre
doorway in the wall (`1`). Positions and ceiling height are in metres.
`xi` sets the [surface impedance](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md#surface-impedances).

```python
import numpy as np
from diffractroom import (
    MicArray, Room,
)

grid = np.ones((62, 62), int)
grid[1:-1, 1:-1] = 0
grid[30, 1:28] = 1
grid[30, 33:-1] = 1

room = Room(
    grid, cell=0.2,
    height=2.5, xi=18,
)
source = (4.5, 4.5, 1.4)
array = MicArray.square(
    (3.0, 7.6, 0.2)
)

result = room.rir(
    source, array,
    fs=16000, duration=0.1,
    fmax=2000, lmax=6,
    return_paths=True,
    return_arrivals=True,
)
h, paths, arrivals = result
print(h.shape)
```

The output is `(4, 1600)`. Each row of `h` holds one microphone's impulse response,
sampled at 16 kHz for 100 ms. For each microphone, `arrivals["delay"]` gives the
travel time along the shortest path in seconds. The drawing uses the centre of
the array as a reference point. To trace that path, run the following.

```python
arrival = room.first_arrival(
    source, array.centre_xyz,
    lmax=6, return_path=True,
)
kind = arrival["kind"]
ms = 1000 * arrival["delay"]
print(kind, f"{ms:.2f} ms")
```

The result is `d2 15.03 ms`. Sound diffracts twice (`d2`), once at each edge of
the jamb, and reaches the array centre after 15.03 ms. The 6 m path limit
(`lmax=6`) leaves just 2.34 ms for later arrivals at the last microphone
to receive sound.
[Choose a path limit for your time window](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md#arrival-records)
and check [how later paths affect level and direction](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/validation.md#arrival-coverage-and-level-error).

At the first microphone, two paths bend around the same door jamb. One also reflects
off the floor. Use `paths` to [isolate the floor reflection](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md#separate-the-floor-reflection).
Adding it raises the level by 4.3 dB at 250 Hz and lowers it by 3.0 dB at 2 kHz.

## Use your own floor plan

Load a [wall mask](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md#floor-plan-image) with
`Room.from_image`, or cut a horizontal section through a
[building model](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/floor-plans.md#wall-segments-and-meshes).
The solver extends the walls in that section from the floor to the ceiling.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/porto_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/porto_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/porto_dark.png">
    <img alt="The Porto laboratory scan and building model, a horizontal cut through the doors, and contours of equal first arrival time." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/porto.png" width="850">
  </picture>
</p>

For the Porto laboratory, we used the scan to check the building model and cut the
model at 1.4 m. At 2.5 m the cut would pass above all six doors and close the openings
in the plan. We left the doors open, closed the windows and omitted furniture.
Each orange contour connects positions where sound from the person first arrives
at the same time. Adjacent contours are 5 ms apart.

## Moving microphones

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-reduced-motion: no-preference) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot_mobile_dark.webp">
    <source media="(max-width: 640px) and (prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot_mobile.webp">
    <source media="(prefers-reduced-motion: no-preference) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot_dark.webp">
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot.webp">
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot_dark.png">
    <img alt="A robot carries four microphones toward a doorway. At first the estimated bearing points toward the door on the left while the source is on the right." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/robot.png" width="820">
  </picture>
</p>

The source is on the right (black arrow), but the shortest path (orange)
initially runs through the doorway on the left. The robot estimates the
direction of arrival from four simulated microphone signals. At first,
the estimate (blue arrow) points toward the doorway. As the robot clears the
wall, direct sound reaches the array and the estimate shifts toward the source.

[Estimate direction from a moving array](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/examples/README.md#source-localization)
or use [`Auralizer`](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md#moving-sources-and-microphones)
to render a recording along a route. For a fixed setup, `room.render(source, array, signal, fs)`
turns a mono recording into one signal per microphone.

## Comparison with measurements

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/hallway_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/hallway_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/hallway_dark.png">
    <img alt="A microphone moves five metres from a meeting room into a hallway. Measured and simulated early sound levels fall as the wall blocks the loudspeaker." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.10.0/docs/fig/hallway.png" width="710">
  </picture>
</p>

A microphone moved from a meeting room into a hallway at Aalto University.
The loudspeaker stayed in the room. A wall blocked the direct path at 47
microphone positions, including the one shown at 4 m.

Both simulations included paths up to 4.5 m longer than the shortest route
to each position. Within that limit, ISM alone produced no response at 41 of
the 47 positions. With diffraction, diffractroom produced a response at all 47.
The median absolute error in early sound level across those positions was **1.32 dB**.

The graph compares levels in a 4.5 ms window around each onset. We fitted one
gain using only positions with a clear path to the loudspeaker. The recordings
are aligned to the first arrival, so they cannot verify absolute travel times.
See the [measurement setup and calibration](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/validation.md#meeting-room-to-hallway)
and [comparisons with wave simulations](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/validation.md).

## CPU and GPU

Use `btm_kernel="numba"` on the CPU or `btm_kernel="triton"` on CUDA to speed up
diffraction integrals. For repeated calculations, [reuse the paths](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/guide.md#reuse-the-paths)
when only the frequencies or microphone orientations change.
See [timings and waveform differences](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/validation.md#speed).

## Citation and license

Cite the [software release](https://doi.org/10.5281/zenodo.25261334) you used or see
[CITATION.cff](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/CITATION.cff).
The [benchmark](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/benchmark/README.md)
has a separate [data DOI](https://doi.org/10.5281/zenodo.25121120).

[Software license (MIT)](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/LICENSE)

The apartment layouts, laboratory model and microphone measurements are adapted from
[Swiss Dwellings](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/examples/README.md#swiss-apartments),
[Abreu et al.](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/floor-plans.md#wall-segments-and-meshes)
and [McKenzie et al.](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.10.0/docs/validation.md#meeting-room-to-hallway)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
