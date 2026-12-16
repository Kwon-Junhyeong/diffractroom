# Examples

Run the scripts from this folder. They write to `output/`. The figures and results in `results/` refer to version 0.1.0.

To time the second-order integral as part of the full transfer calculation, run

```bash
python benchmark.py --device cpu --presets fast --btm-kernel numba --repeat 3 --out cpu.json
```

Use `--btm-kernel torch` for the default, or `--device cuda --btm-kernel triton` on CUDA.
With `--repeat`, the script builds the paths once per array, discards one warm-up transfer and records the median
and all timed samples in seconds.

| script | what it shows |
|---|---|
| `corner.py` | One convex corner of a 12 m room: arrays in view, at the shadow boundary and deep in the shadow; for each, the arrival of the first sound and of the first image source and the peak of the impulse response with all paths and with image sources alone. In the shadow the first sound arrives 22 ms before the first image source. |
| `door.py` | Two absorbing rooms joined by a 1.0 m door in a 0.2 m wall: arrays in view through the door, behind a jamb and far to the side; for each, the early energy of the diffracted paths and of the image sources relative to all paths (impulse responses with the diffuse tail). |
| `ablation.py [n_plans]` | Path sets that differ only in diffraction (image sources, + single, + double by UTD, the engine) from one computation per array, with the window and the direction label of `Room.first_arrival`; per set, the level around the first arrival relative to the engine and the number of out-of-sight arrays where the set is silent. |
| `ssl_data.py [n] [--fs] [--fmax] [--device]` | Training examples for source localization in the layout of gpuRIR pipelines (`Room.rirs`): a dry signal convolved with the responses of a 4-microphone array, noise, and two labels: the direction of the first arrival and the straight line to the source. |
| `moving_array.py [device]` | `Auralizer`: an array on a robot driving past a door while a source plays noise in the next room, made in 20 ms blocks with the responses recomputed every 0.1 m; per 0.2 s the direction of the first sound (`labels()`) against an SRP-PHAT estimate from the signals, and the level. The 20 s of signal needed 95 response sets up to 4 kHz; the estimate was within 10° of the label in 70 of 100 windows, 56 of the 86 out of sight. |
| `isaac_door.py [--experience] [--device] [--distance]` | Isaac Sim (6.0, its Python): the door scene of `moving_array.py` as a USD stage of collision boxes; an array driven 2 m past the door on a rigid body moved by the physics engine, then on a prim moved by the script. Checks that the map from the occupancy-map generator (`room_from_stage`) equals the plan, that the microphones are where the prim was at the start of each physics step (rigid body: its PhysX pose at the end of the step before), and that the blocks of `IsaacAudio` equal those of `Auralizer` alone. All held in the default app (RTX renderer, `--device cuda`: within 2·10⁻⁸ over 64 000 samples per drive, about 2.1 GB of GPU memory beyond the app's) and without a renderer on the CPU (`--experience isaac_headless.kit`: no difference). `results/isaac_door.json` is the run in the default app. |
| `isaac_ros2.py` | `ros2_publisher` with the ROS 2 Humble libraries shipped with Isaac Sim (no Kit, no GPU): blocks sent by one node arrive at another unchanged. The environment variables are in the docstring. |
| `benchmark.py` | Time path search and transfer functions separately for four microphones per array. Use `--python` to disable compiled path search. |
