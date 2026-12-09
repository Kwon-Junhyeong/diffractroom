# diffractroom

Multichannel room impulse responses from 2D floor plans, with the edge diffraction that carries sound through doors
and around corners to microphones out of sight of the source.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.1.0/docs/fig/wave_snapshot_dark.png">
  <img alt="A sound pulse in a corridor and three rooms: with image sources alone no path reaches the side room; with diffractroom the pulse bends around the door jambs and reaches a four-microphone array in the side room" src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.1.0/docs/fig/wave_snapshot.png">
</picture>

A pulse 28 ms after it left the source, 1.2 m above the floor of a plan that is mirror-symmetric about the dashed
line. Left of the line, image sources alone: none of their paths reaches the side room, and the corridor gets only the
direct sound and its reflections through the door. Right of it, diffractroom adds the diffraction at the door jambs and
wall ends, and the pulse reaches the four-microphone array in the side room. Colour: the pressure times the length of
the shortest path around the walls to each point, which undoes the spreading of the first sound, on one compressed
scale for both halves (`examples/wave_snapshot.py`).

- **Against a 3D wave simulation.** On 275 random floor plans the early level (200-1500 Hz, rigid walls) at the 1820
  arrays out of sight of the source is within a median of 0.29 dB of a finite-difference time-domain (FDTD)
  simulation, and the direction of the first sound is within 5° at 1675 of them; image sources alone leave 882 of
  them silent. On 120 more plans, generated and evaluated once after the presets were fixed, the median is 0.28 dB
  ([validation](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/docs/validation.md#random-floor-plans)).
- **Against measurements.** With one gain fitted where the source is in view and the onset detected in each response,
  the early level out of sight is within a median of 0.63 dB of the measured one behind a door from a meeting room
  into a hallway (103 source-receiver pairs, McKenzie et al. 2021) and 1.22 dB behind a door from an office into a
  40 m hallway in a second building (667 pairs at a seven-microphone array, Treybig et al. 2026), where image sources
  alone are silent at 73 and 422 of the pairs. At a second door of the first data set the medians are 0.82 dB and
  2.6° on the kitchen side but 3.4 dB and 19° on the office side, where an object drawn in the plan is not modelled
  and the cause was not tested; with one array orientation fitted in view the median direction error behind the
  first door is 3.0°, and 518 of the 667 directions in the second building are within 5° (276 with the calibration
  of the array alone)
  ([validation](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/docs/validation.md#measured-responses)).

Image sources give the reflections, edge diffraction at the convex corners of the plan (edge sources of the uniform
theory of diffraction, UTD, and of Biot-Tolstoy-Medwin, BTM, up to fourth order) gives the sound that bends around
corners and through doors, and an optional diffuse tail completes the response. The plan comes from an occupancy
grid, a ROS map or a list of wall segments; walls are vertical, floor and ceiling flat, and all surfaces rigid or of
one absorbing impedance.

## Install

```bash
pip install diffractroom             # NumPy, SciPy, PyTorch
pip install "diffractroom[all]"      # also numba (compiled path search) and Pillow (PNG maps)
```

Python 3.10 or newer. PyTorch evaluates the diffraction integrals on the CPU or on a CUDA GPU, which is used when
present (`Room(..., device="cpu")` chooses). For a GPU, install the PyTorch build for your CUDA version first
([pytorch.org](https://pytorch.org/get-started/locally/)); on Linux pip otherwise installs the CUDA build (over 2 GB),
so for the CPU alone install PyTorch first with `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
On Intel Macs PyTorch stops at 2.2, which needs Python 3.12 or older and NumPy 1 (pip selects it). Without numba the
path search runs in Python and is slower.
The examples, the benchmark and the documentation are in the repository,
[github.com/Kwon-Junhyeong/diffractroom](https://github.com/Kwon-Junhyeong/diffractroom).

## Quick start

```python
import numpy as np
from diffractroom import Room, MicArray

occ = np.ones((62, 62), np.uint8)       # 12 m x 12 m, cells of 0.2 m, 1 = solid
occ[1:61, 1:61] = 0
occ[30, 1:28] = occ[30, 33:61] = 1      # a 0.2 m wall at y = 6 m with a 1 m door at x = 5.6-6.6 m

room = Room(occ, cell=0.2, height=2.5, xi=18.0)           # absorbing walls, floor and ceiling; preset "fast"
src = (4.5, 4.5, 1.4)                                     # (x, y, z) in metres
array = MicArray.square((3.0, 7.6, 0.2), side=0.0667)     # four microphones behind the left jamb, out of sight

# paths up to 8 m below 4 kHz; a wider band or longer paths cost much more on a CPU
h = room.rir(src, array, fs=16000, duration=0.1, fmax=4000.0, lmax=8.0)                # [4, 1600]
G = room.transfer(src, array, np.arange(200.0, 1500.0, 10.0), lmax=8.0)                # [4, 130], complex
```

`xi` is the real specific impedance Z/(ρc) of every surface, None (the default) for rigid ones; ξ = 18 absorbs 0.32 at
random incidence, and `xi_from_absorption` converts an absorption coefficient. The quick start takes well under a
minute on a CPU.

## Inputs

| input | call | notes |
|---|---|---|
| occupancy grid | `Room(occ, cell, origin=(x0, y0))` | rows along y, nonzero = solid; `origin` is the world position of the grid corner |
| ROS map | `Room.from_ros_map("map.yaml", cell=0.2)` | map_server YAML with a PGM or PNG image, coarsened to `cell`; unknown cells are solid; rotated origins are not supported |
| wall segments | `Room.from_segments(segments, thickness=0.2)` | rows (x0, y0, x1, y1) in metres, rasterized to the grid |
| procedural plan | `Room.random(seed)` | corridors, rooms and doors; the generator of the validation |

Every convex vertex of the grid is a diffracting edge, so an oblique wall becomes a staircase of corners. The engine
was validated on axis-aligned plans with 0.2 m cells; noisy scans should be cleaned and coarsened (0.1-0.2 m) first.

## Outputs

- Positions: (x, y, z) in metres in the frame of the plan, z from the floor (0) to the ceiling (`height`).
- `room.transfer(src, array, freqs)`: G [M, F], the pressure relative to the free field 1 m from the source, time
  convention e^{jωt}. A list of arrays gives a list of results, here and in `rir`.
- `room.rir(src, array, fs, duration)`: h [M, n], the inverse FFT of the same transfer functions, so that convolving a
  signal recorded 1 m from the source gives the microphone signals. `lmax` (default: the shorter of 16 m and c ×
  duration) bounds the paths, `fmax` (default fs/2) the band, and `tail=True` adds the diffuse tail after `lmax` (needs
  `xi`). Zero-phase tapers roll the band off over its top 10 % and below `fmin` (100 Hz).
- `room.rirs(sources, receivers, fs, duration)`: h [S, R, n] for receivers given as positions [R, 3], in the layout of
  `gpuRIR.simulateRIR`.
- `room.first_arrival(src, point)`: the first sound at a point from the geometry alone, or None if the point cannot be
  reached: `length` (m), `delay` (s), `azimuth` (degrees counterclockwise from +x, the direction it comes from),
  `corners`, `kind` and `modelled` (whether the engine computes that path).

## Presets

| preset | paths | transfer time |
|---|---|---|
| `"fast"` (default) | 4 wall reflections, floor/ceiling order 2; BTM over ±2 m of edge for corner pairs closer than 3 m or along a shared face, UTD for the others; third and fourth order through close pairs and far corners from 1.5 m | 1 |
| `"accurate"` | as `"fast"` with 6 wall reflections, floor/ceiling order 4 and BTM over ±4 m of edge for every pair | 1.7-2.8 |
| `"quick"` | as `"fast"` without fourth order, with far corners from 3 m and close pairs only along one face | 0.14-0.37 |

Transfer time: the median time per array relative to that of `"fast"`, on a GPU and on a CPU
([speed](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/docs/validation.md#speed)). `"fast"` and
`"accurate"` are about equally close to the FDTD on the random plans; `"accurate"` is closer behind corner pairs far
apart, such as the two bends of a corridor. `"quick"`, for large training sets, leaves out paths that matter deep in
the shadow. Every parameter can be overridden (`Room(occ, preset="accurate", max_reflections=5)`);
`diffractroom.PARAMETERS` lists them.

## Training data

```python
rng = np.random.default_rng(0)
for seed in range(3001, 4001):                                      # plans that are not in the benchmark
    room = Room.random(seed, xi=rng.uniform(10, 40))                # a new plan and wall impedance per scene
    src = room.random_source(rng)                                   # at least 0.6 m from walls, 1.4 m high
    for p in room.random_points(src, 9, rng, line_of_sight=False):  # out of sight, 0.4 m from walls, 2-9 m away
        label = room.first_arrival(src, p)                          # direction and delay of the first sound
        h = room.rir(src, MicArray.square(p), fs=16000, duration=0.25, fmax=4000.0,
                     lmax=label["length"] + 5.0, tail=True, seed=rng)   # tail noise from the same generator
```

On a CPU one response of this loop takes minutes; data sets of thousands of responses need a CUDA GPU.
`components=True` returns the parts by path kind from one computation: `"spec"` (image sources), `"d1"` to `"d4"`
(first- to fourth-order diffraction) and `"tail"`. Data sets that differ only in diffraction then share the scenes and
the arrays, so that a comparison between them measures the diffraction alone (`examples/ablation.py`).

## Moving arrays and Isaac Sim

`Auralizer` makes the signals of an array that moves, block by block, as a robot simulator steps:

```python
from diffractroom import Auralizer

speech = np.random.default_rng(0).standard_normal(16000)       # 1 s of a signal recorded 1 m from the source
aur = Auralizer(room, fs=16000, duration=0.05, fmax=2000.0, lmax=8.0, tol=0.1)
aur.add_source("speech", src, speech)
blocks = []
for step in range(50):                                          # 1 s in blocks of 20 ms
    aur.set_array(MicArray.square((2.0 + 0.02 * step, 7.6, 0.2)))   # the array drives 1 m behind the left jamb
    blocks.append(aur.step(320))                                # [4, 320]
    first = aur.labels()["speech"]                              # first sound: azimuth, delay, corners
```

When the array or a source has moved more than `tol` (m), the responses are recomputed (`Room.rir` with the arguments
given to `Auralizer`; ten response sets in all here) and the new ones replace the old by a cross-fade. A simulator
that steps in real time passes `background=True`: the responses are then computed in a worker thread, `step` does not
wait, the sound follows the motion with the delay of the computation, and a source is silent until its first
responses are ready; `aur.close()`, or a `with` block, stops the thread. In `examples/moving_array.py` (without
`background`) an array drives past a door while a source plays noise in the next room. Out of sight, the first sound
comes from the door, not along the straight line to the source, and a steered-response-power estimate (SRP-PHAT) from
the signals follows it within a median of 7° (shaded: out of sight of the source; orange: the estimate every 0.6 m of
the drive; dashed: the straight line to the source):

<img src="https://raw.githubusercontent.com/Kwon-Junhyeong/diffractroom/v0.1.0/docs/fig/moving_array.png" width="540" alt="Plan of two rooms joined by a door, a source in one and an array driving along the other: out of sight of the source the SRP-PHAT directions turn toward the door, away from the straight lines to the source">

`diffractroom.isaac` connects the engine to Isaac Sim (checked with 6.0.1): `room_from_stage` makes the `Room` from
the collision shapes of the stage, and `IsaacAudio` makes the signals of an array mounted on a prim at every physics
step:

```python
from diffractroom import MicArray
from diffractroom.isaac import IsaacAudio, room_from_stage, ros2_publisher

room = room_from_stage(free_point=(1.0, 1.0), height=2.5, xi=18.0)     # a point in the free space
audio = IsaacAudio(room, "/World/robot/base_link", MicArray.square((0.0, 0.0, 0.3)).positions,
                   fs=16000, fmax=4000.0, background=True)
audio.add_source("speech", "/World/speaker", speech)
audio.on_block(ros2_publisher(node))       # std_msgs/Float32MultiArray, or any function of (block, time)
```

Every occupied cell of the map is a wall from floor to ceiling, so keep the robot and other low objects out of the
heights that `room_from_stage` reads (`z_range`, by default from 0.1 m above the floor to 0.1 m below the ceiling) or
out of the collision prims. Poses are read from USD, which `omni.physx.fabric` may stop updating; `pose=` takes a
function instead.

## Limits

- Walls are vertical and reach from floor to ceiling, so every opening is full height, and floor and ceiling are flat;
  furniture is not modelled. One real, frequency-independent impedance for all surfaces.
- Diffraction around up to four corners, beyond two only in chains of close corner pairs (door jambs, wall ends) and
  far corners; behind three or more corners the errors grow.
- A gap one or two cells wide rings like a duct, which edge diffraction does not reproduce: arrays whose first sound
  passes such a gap were off by more than 3 dB seven times as often as the others with rigid walls and four times as
  often with ξ = 18. A face shorter than the wavelength reflects like a mirror in the model.
- Validated at 200-1500 Hz on random plans, up to 2.6 kHz on 24 of them and up to 4 kHz on a door. The diffuse tail is
  calibrated on the FDTD of three random plans, and in empty rectangular rooms the FDTD decays more slowly than the
  tail; calibrate it on recordings for a real room.

## Documentation

- [docs/method.md](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/docs/method.md): the models and
  equations, with references.
- [docs/validation.md](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/docs/validation.md): the
  comparisons with FDTD and with measurements, the choice of the presets, the larger errors and the speed.
- [benchmark/](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/benchmark/README.md): the FDTD floor-plan
  benchmark and its evaluation script.
- [examples/](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/examples/README.md): corner, door,
  ablation, training data, moving array, Isaac Sim and ROS 2, speed.

## Citation

Kwon, J. diffractroom: multichannel room impulse responses with edge diffraction on floor plans. Zenodo.
[doi:10.5281/zenodo.25023329](https://doi.org/10.5281/zenodo.25023329). The metadata are in
[CITATION.cff](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/CITATION.cff).

## License

MIT (see [LICENSE](https://github.com/Kwon-Junhyeong/diffractroom/blob/v0.1.0/LICENSE)).
