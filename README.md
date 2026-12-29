<h1 align="center">
  <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffractroom.png#gh-light-mode-only" width="438" alt="diffractroom">
  <img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffractroom_dark.png#gh-dark-mode-only" width="438" alt="diffractroom">
</h1>

<p align="center">Compute room impulse responses from floor plans in Python, including diffraction at doorways and corners.</p>

<p align="center">
  <a href="#install">Install</a> &emsp;
  <a href="#quick-start">Quick start</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md">User guide</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/examples/README.md">Examples</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/method.md">Acoustic model</a> &emsp;
  <a href="https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/validation.md">Validation</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: no-preference) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/rooms_dark.webp">
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/rooms.webp">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/rooms_dark.png">
    <img alt="Image Source Method (ISM) on the left and diffractroom on the right. A pulse leaves a person in the left room. On the left it breaks into fragments behind the first door. On the right it spreads through both doorways into the far room." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/rooms.png" width="850">
  </picture>
</p>

The same pulse starts in the left room in both simulations. The Image Source Method (ISM)
models direct sound and specular reflections. In diffractroom, sound also diffracts at
the edges of both doorways, so the wave spreads across the upper-right room.
Orange and blue show positive and negative sound pressure, respectively.

## Install

With Python 3.10 or later, install diffractroom from [PyPI](https://pypi.org/project/diffractroom/)
with support for floor plan images and plotting.

```bash
pip install "diffractroom[maps,plot]"
```

`Room` uses CUDA when available. Pass `device="cpu"` to run on the CPU.
See [installation options](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#installation-options)
for PyTorch builds and optional kernels.

## Quick start

A wall blocks the direct path from a source to four microphones arranged in a square.
The grid uses 0.2 m cells. A `1` marks a wall and a `0` marks free space. Five empty cells
form a 1 m doorway. Source and microphone positions are `(x, y, z)` in metres.

The output lasts 100 ms (`duration=0.1`), but the example keeps only paths up to 6 m long
(`lmax=6`). At 343 m/s, these paths arrive within 17.5 ms. The upper frequency limit
(`fmax`) is 2 kHz. All surfaces have the same
[normalized impedance](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#surface-impedances)
(`xi=18`), equivalent to a random-incidence absorption coefficient of about 0.32.

```python
import numpy as np
from diffractroom import MicArray, Room

grid = np.ones((62, 62), dtype=np.uint8)
grid[1:-1, 1:-1] = 0
grid[30, 1:28] = grid[30, 33:-1] = 1

room = Room(
    grid, cell=0.2, height=2.5, xi=18,
)
source = (4.5, 4.5, 1.4)
array = MicArray.square((3.0, 7.6, 0.2))

h, paths = room.rir(
    source, array, fs=16000, duration=0.1,
    fmax=2000, lmax=6, return_paths=True,
)
arrival = room.first_arrival(
    source, array.centre_xyz,
    lmax=6, return_path=True,
)
if arrival is None:
    print("No path through the room")
elif not arrival["modelled"]:
    print("First path outside the model")
else:
    ms = 1000 * arrival["delay"]
    kind = arrival["kind"]
    print(h.shape, kind, round(ms, 2))
```

The output is `(4, 1600) d2 15.03`. Each row of `h` contains one microphone's impulse
response, sampled at 16 kHz. The first sound reaches the **array centre**
after 15.03 ms. The path bends twice (`d2`), once at each edge of the same door jamb.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/doorway_path_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/doorway_path_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/doorway_path_dark.png">
    <img alt="The first path runs from the source to the array centre. A close-up shows how it bends at both edges of the left door jamb." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/doorway_path.png" width="850">
  </picture>
</p>

The shortest path here is 5.155 m. With `lmax=5`, the geometry still gives a delay of 15.03 ms,
but the four responses are silent. To check the length limit and response window
at each microphone, use `room.first_arrivals(source, array, duration=0.1, lmax=6)`.
A sealed partition gives `None` for each unreachable microphone.

To check which paths reach the four microphones, reuse `paths` at four frequencies in Hz.
`spec` includes direct sound and specular reflections. The components `d1` through `d4`
group paths by the number of diffraction events.

```python
freqs = [250, 500, 1000, 2000]
parts = paths.transfer(
    freqs, components=True,
)
for kind, pressure in parts.items():
    active = np.any(pressure, axis=1)
    if active.any():
        print(kind, active.sum())
```

The output is `d2 4`. Within the 6 m limit, all four microphones receive a second-order
diffracted signal. No other component contributes at these frequencies.
The [user guide](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#analyse-the-response)
shows how to inspect individual paths. You can also give each microphone a
[directional response](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#directivity)
and compare several orientations at the same position. Directivity applies to early paths
only. [Check the orientation on site](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/validation.md#microphone-orientation)
before choosing a microphone placement.

### Shortest paths

In [version 0.9.0](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/CHANGELOG.md),
add [`shortest_only=True`](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#shortest-paths)
to `Room(...)` above to follow one shortest route per microphone on the floor plan.
Keep the `room.rir(...)` call unchanged. To exclude floor and ceiling reflections
as well, set `floor_ceiling_order=None` in `Room(...)`.

Check `room.first_arrivals(source, array, duration=0.1, lmax=6)` for missing paths.
Use the default search to compare microphone locations by level. Even when every
channel reports `included`, sound from the other end of a wall can reverse the ranking.

## Use your own floor plan

Download [plan.png](https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/examples/plan.png)
or use your own wall mask. Black pixels mark walls. The example spans 9.2 m from left to right.
[Reproduce the three responses](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#floor-plan-image)
with the source and microphone coordinates in metres from the lower-left corner.

In this plan, walls block the direct path to all three microphones. The numbered traces
show how the arrival time and amplitude vary by position.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/plan_to_response_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/plan_to_response_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/plan_to_response_dark.png">
    <img alt="A floor plan becomes a room with three microphones. The three numbered impulse responses correspond to the microphone positions." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/plan_to_response.png" width="850">
  </picture>
</p>

In `room.rir(source, mics)`, each row of `mics` gives the `(x, y, z)` coordinates of one microphone.
The response for that microphone occupies the same row in the output.
You can set the [surface impedances](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#surface-impedances)
of individual walls, the floor and the ceiling.

- For a **PNG or PGM** wall mask, pass the image width or pixel size in metres to `Room.from_image`.
- For a **Robot Operating System (ROS) map**, `Room.from_ros_map` reads the resolution and origin from the YAML file.
- For **wall centre lines**, pass endpoints and wall thickness in metres to `Room.from_segments`.
- For a **3D mesh**, pass the outlines from `slice_mesh` to `Room.from_wall_outlines`.

Room walls extend from floor to ceiling. To study a single thin barrier in free
space or on a rigid floor, use
[`screen_transfer`](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#freestanding-screens)
separately. It excludes reflections from room walls and the ceiling.

### Porto laboratory

When slicing a building model, choose a height that cuts through the doorways. The
[Porto laboratory example](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/floor-plans.md#wall-segments-and-meshes)
shows how the same building produces different plans at two heights.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/porto_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/porto_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/porto_dark.png">
    <img alt="A furnished model of the Porto laboratory and a plan cut at 1.4 m, with curves of equal first arrival time that start at a person in the lower left room and bend through the doorways." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/porto.png" width="850">
  </picture>
</p>

The simulation uses a horizontal slice at 1.4 m, with open doors, closed windows and no furniture.
Each curve joins positions where sound from the person at the lower left first arrives at the same time.
Successive curves are 5 ms apart.
Building model adapted from Nuno Abreu et al.,
[*Indoor point cloud dataset for BIM related applications*](https://doi.org/10.5281/zenodo.7948116)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Contributions by diffraction order

The earliest path can pass more than one edge, even in a single doorway. In these four
rooms, `first_arrival` returns `d1` through `d4` according to the number of edges along
the orange path.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_paths_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_paths_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_paths_dark.png">
    <img alt="Four first arrivals around a corner, through one doorway, through two doorways and around staggered walls. The paths encounter one to four edges." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_paths.png" width="850">
  </picture>
</p>

The [maps](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/validation.md#doorway-maps)
show simulated levels in the opening scene from 250 Hz to 1.6 kHz, relative to direct sound at 1 m.
On a 5 cm grid in the upper-right room, 15% of positions exceed −60 dB with ISM, 85% with
first-order diffraction included and 100% with both first- and second-order diffraction.

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_orders_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_orders_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_orders_dark.png">
    <img alt="Three maps show the sound level with ISM and with first- and second-order diffraction. Two close-ups show where adding third- and fourth-order paths lowers the level in blue or raises it in orange." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/diffraction_orders.png" width="850">
  </picture>
</p>

The two close-ups show the change in the upper-right room relative to the previous order.
The new paths can reinforce other arrivals (orange) or partly cancel them (blue).
In the [maps published with 0.7.0](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/validation.md#doorway-maps),
the median absolute change is 1.4 dB for third order and 0.4 dB for fourth order.
Use [OrderMaps](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#maps-by-diffraction-order)
to plot the same quantities on your own floor plan. For a large map,
`room.iter_transfer_grid` gives you one row at a time.

### Measurements in an office and kitchen

We tested the `fast` preset in diffractroom 0.4.0 against recordings in two connected rooms.
We calibrated the level where the source was in sight and compared [early sound levels](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/validation.md#measurements)
where a wall blocked the direct path. The median absolute error was 0.76 dB
from the office to the kitchen and 3.38 dB from the kitchen to the office.
The recordings were aligned to the first arrival,
so this comparison cannot establish absolute travel times.

## Recordings and moving sources

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: no-preference) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/walk_dark.webp">
    <source media="(prefers-reduced-motion: no-preference)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/walk.webp">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/walk_dark.png">
    <img alt="A person walks through three rooms while a microphone stays in the first. The image source level drops out several times after the first door. The diffractroom level continues through all three rooms." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/walk.png" width="640">
  </picture>
</p>

The person walks through the rooms from the opening scene while the microphone stays in the
first room. Blue lines show ISM paths. The orange line marks the earliest path in diffractroom.
The graph shows how the combined level from 250 Hz to 1.6 kHz varies with distance walked.
Both curves use direct sound at 1 m as the 0 dB reference. Beyond the first doorway, the
ISM curve has gaps where no direct or reflected path reaches the microphone.
Diffracted sound reaches the microphone throughout this walk. On other routes,
the level can jump or drop to silence when the shortest path changes corners.

Use `room.render(source, array, signal, fs)` to simulate how each microphone records
a mono signal. The output includes the full response to the last sample.
Pass `tail=True` to add diffuse reverberation. This part is independent of microphone orientation.
The [command line](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#recordings-and-wav-files)
can write the result directly to a multichannel WAV file.

For moving sources or microphones,
[`Auralizer`](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#moving-sources-and-microphones)
renders one block at a time. Computing a new response can take longer than
playing a block. Preload a known route or interpolate between responses on a grid.

If you have measured impulse responses for a fixed source,
[`ResponseGrid`](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#measured-impulse-responses)
can estimate the response between microphone positions.

## CPU and GPU

Set `device="cpu"` or `device="cuda"` when you create the room. Both use PyTorch by default
for second- and third-order diffraction integrals. To speed up `room.rir`, try the
[optional kernels](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/guide.md#installation-options)
with `btm_kernel="numba"` on the CPU or `btm_kernel="triton"` on CUDA.

We timed how long diffractroom 0.7.0 took to load the [floor plan](#use-your-own-floor-plan)
and compute responses for four microphones in a square. Each bar shows the median of ten runs
after warm-up. See [timings and waveform differences](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/docs/validation.md#speed).

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/devices_mobile_dark.png">
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/devices_mobile.png">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/devices_dark.png">
    <img alt="The Numba and Triton waveforms overlap at the first microphone. In 0.7.0 the median times for four responses were 37.60 s with PyTorch and 4.19 s with Numba on CPU, and 2.78 s with PyTorch and 0.37 s with Triton on CUDA." src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.9.0/docs/fig/devices.png" width="740">
  </picture>
</p>

## Citation and license

Cite the [software release](https://doi.org/10.5281/zenodo.25261334) you used or see
[CITATION.cff](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/CITATION.cff).
The [benchmark](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/benchmark/README.md)
has a separate [data DOI](https://doi.org/10.5281/zenodo.25121120).

[MIT license](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.9.0/LICENSE)
