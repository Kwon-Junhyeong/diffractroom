# Changelog

All notable changes to this package are listed here, in the form of [Keep a Changelog](https://keepachangelog.com).
While the version is 0.x, a change of the second digit can change the results for the same input; a change of the
third digit does not.

## Unreleased

## 0.4.0 - unreleased

### Added

- `Room.prepare` stores paths for repeated frequency sweeps. Its `transfer` method can report timings,
  output size, peak cache size and kernel counts.
- `Room.path_geometry` returns path coordinates, reflection and diffraction points, lengths and delays.
- `Room.array_paths` matches paths across microphones and marks missing channels.
- `Room.path_transfers` returns a complex response per path, microphone and frequency.
- `Room.transfer_grid` samples transfer functions on a horizontal grid.
- `examples/benchmark.py` compares frequency block sizes on the same prepared paths.

### Changed

- `PreparedPaths.transfer` reuses second- and third-order edge integrals across frequency blocks.
  The default cache limit is 32 MiB per microphone. Set `cache_bytes=0` to disable reuse.

### Fixed

- Reject unsupported PyTorch dtypes before computing responses.

## 0.2.0 - 2026-12-16

### Added

- `Room` accepts `btm_kernel="numba"` on the CPU and `btm_kernel="triton"` on CUDA.

### Changed

- Edge integrals use a finer grid near shadow and reflection boundaries. Results can change for the same input.

### Fixed

- Restore missing reflections at concave corners and the outermost ceiling image.
- Apply face weights to rays along absorbing walls.
- Align the path and diffraction tests at shadow boundaries.
- Ignore zero-weight paths when sizing the second-order integration grid.

## 0.1.0 - 2026-12-10

### Added

- Path engine on an occupancy grid: image sources (walls and convex corners from the grid, floor and ceiling as
  z-images, image trees shared by the microphones of an array), Kouyoumjian-Pathak UTD for single diffraction, double
  diffraction by UTD or by the second-order Biot-Tolstoy-Medwin edge-source integral, and third- and fourth-order
  chains of close corner pairs and far corners. Optional compiled path search (numba); the edge-source integrals run
  on PyTorch (CPU or GPU), configurations with UTD only on NumPy.
- Absorbing surfaces: one real specific impedance for walls, floor and ceiling (`xi`, `xi_from_absorption`), with the
  Malyuzhinets correction of the UTD (tabulated, shipped with the package) and Tiberio-Pelosi-Manara factors for the
  edge-source terms.
- Diffuse tail: a diffusion-equation envelope on the occupancy grid and multichannel noise with the coherence of a
  diffuse field (`Room.rir(..., tail=True)`).
- Input: `Room` from an occupancy grid, a ROS map (`Room.from_ros_map`), wall segments (`Room.from_segments`) or the
  procedural floor-plan generator (`Room.random`, `random_floorplan`); `MicArray`; random sources and arrays
  (`Room.random_source`, `Room.random_points`).
- Output: transfer functions, optionally per path kind (`Room.transfer`), impulse responses (`Room.rir`, and
  `Room.rirs` in the layout of gpuRIR), and the first sound from the geometry alone, also around more corners than the
  engine computes (`Room.first_arrival`, `Geometry.shortest_path`).
- Presets "fast" (default), "quick" and "accurate" (`PRESETS`); every parameter can be overridden (`PARAMETERS`).
- `Auralizer`: the signals of a moving microphone array, block by block, with the responses recomputed when the array
  or a source moves, optionally in a worker thread; `labels()` gives the direction of the first arrival per source.
- `diffractroom.isaac`: the room from the collision shapes of an Isaac Sim stage (`room_from_stage`), an `Auralizer`
  driven by the physics steps (`IsaacAudio`) and blocks published on ROS 2 (`ros2_publisher`).
- `benchmark/`: the format of the FDTD floor-plan benchmark (395 plans, rigid and absorbing walls, six splits) and
  `evaluate.py`, which scores any model on it ([docs/validation.md](docs/validation.md)).
