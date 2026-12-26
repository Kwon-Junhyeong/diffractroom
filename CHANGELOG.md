# Changelog

All notable changes to this package are listed here, in the form of [Keep a Changelog](https://keepachangelog.com).
While the version is 0.x, a change of the second digit can change the results for the same input; a change of the
third digit does not.

## Unreleased

### Added

- Estimate diffraction grid sizes and output bytes before a sweep with `PreparedPaths.estimate`.
- Render moving microphones from recorded impulse responses with `Auralizer.add_measured_source`.
- Use Lanczos interpolation on regular measurement grids with `method="lanczos"`.
- Identify the recordings used at each microphone with `return_indices=True`.
- Compile interpolation and arrival alignment with `ResponseGrid(use_numba=True)`.
- Include third-order diffraction with a reflection back to the same edge using `reflected_triples=True`.
- Interpolate irregular microphone measurements with `ResponseGrid(layout="scattered")`.
  Set `max_distance` to limit how far the sampler can reach across gaps.
- Preserve thin partitions with `Room.from_wall_outlines(outlines, conservative=True)`.
- Model spherical reflections from vertical walls with `Room(wall_reflection="spherical")`.
- Apply `max_reflections` across one- and two-edge paths with `match_reflection_order=True`.

### Changed

- Reduce the cost of arrival alignment for individual positions and batches.
- Skip unused recordings when microphones move along different axes.
- Reject interpolation across walls when a room is supplied to `ResponseGrid` sampling methods.

### Fixed

- Keep prepared responses available after a rejected source or microphone position.
- Preserve microphone coordinate precision when sampling at recorded positions.
- Use consistent distance limits for path lists and synthesis.
- Count a reflection at a wall end once, even at grazing incidence.
- Match the diffraction limit to the path weight when a microphone is close to an edge.
- Reject masked samples in lists and tuples of recordings.
- Remove each early reflection at its recorded time before shifting it for interpolation.
- Keep fractional delays continuous when the nearest sample changes.

## 0.5.0 - 2026-12-27

### Added

- Read rotated ROS maps and set the grid orientation with `yaw` for images, occupancy grids and wall segments.
- Align a grid to wall segments with `Room.from_segments(segments, yaw="auto")`.
- Cut triangle meshes with `slice_mesh` and fill closed sections with `Room.from_wall_outlines`.
- Locate the first surface along a 3D segment with `mesh_first_hit`.
- Estimate the decay rate over a time interval with `diffractroom.tail.decay_fit`.
- Measure C50 and C80 from a specified arrival time with `diffractroom.tail.clarity`.
- Save a path with its room geometry and draw plans or cutaways with `diffractroom.plot.PathView`.
- Reuse the path search from `Room.rir` for geometry and frequency sweeps.
- Preview floor plans, inspect arrivals and render multichannel WAV files from the command line.
- Combine mono recordings with `Room.render` and set surface impedance from a random-incidence absorption coefficient.
- Fit a coarser grid with `max_cell` and compare floor area, connectivity and path lengths with `--grid-info`.
- Read ROS maps with flow-style YAML and warn when a fixed grid splits or removes floor regions.
- Align a fixed ROS grid to keep selected positions connected with `keep_connected` or `--keep-connected`.
- Limit the increase in horizontal path length on a coarser ROS grid with `max_detour` or `--max-detour`.
- Check the clearance of each source or microphone trajectory with `Room.route_clearance`.
- Preserve moving sources and arrays on a common ROS grid with `keep_route` and `route_radius`.
- Select the largest listed grid spacing that preserves routes or connections.
- Check direct paths at sampled positions with `Room.line_of_sight` and between them with `Room.visibility_intervals`.
- Set direction- and frequency-dependent pressure gains for early paths with `source_directivity`.
- Set the speed of sound per room with `sound_speed` or `--sound-speed`.
- Include a shortest path with five bends using `shortest_fifth` or `--shortest-fifth`.
- Report the 200–1500 Hz level error alongside the early azimuth in benchmark results.
- Batch microphones at the same height with `channel_batch` for transfer functions and impulse responses.
- Read the 3D array centre from `MicArray.centre_xyz`.
- Compare geometric and model delays in `Room.first_arrival` and set the model path limit with `lmax`.
- Preload trajectories or response grids for moving sources and arrays. Pair simultaneous moves with `preload_source_route`.
- Inspect paths and position errors per block.
- Interpolate measured impulse responses on lines, planes and 3D grids with `ResponseGrid`.
- Pass a room to `ResponseGrid.sample_aligned` to align arrivals along the shortest paths around walls.
- Limit grid storage with a moving window and use `lookahead` to set its initial coverage.
- Select `method="quintic"` for six-point interpolation on response grids.

### Changed

- Limit wall rasterization to nearby cells and trace sight lines in grid order with Numba.
- Skip diffraction corners and corner pairs beyond the path length limit.
- Reuse refined BTM grids across height images and evaluate uniform grids directly in the Numba and Triton kernels.
- Split the first edge among CPU threads when a batch has few second-order diffraction paths.
- Vectorize the second-edge integral in the Numba CPU kernel.
- Prioritize the latest playback request and reuse matching responses when the window moves.
- Batch microphone clearance checks and compile grid interpolation when Numba is enabled.
- Use overlap-save for block rendering and reuse the input spectrum during crossfades.
- Sum early responses before the inverse FFT when `Room.rir` returns the combined response.

### Fixed

- Keep grazing diffraction angles consistent when rotating a floor plan.
- Include paths at the length limit in both arrival reports and audio.
- Omit internal edges where the mesh touches the cutting plane.
- Recompute responses across walls and skip grid interpolation through a source or a point contact.
- Report unreadable WAV headers and unavailable CUDA devices at the command line.
- Exclude disconnected spaces from the diffuse tail and keep microphones in those spaces silent.
- Return NaN for T20 when the recording is silent or the reference time falls past the end.
- Keep the original microphone positions on cache hits and skip late responses that increase position error.
- Preserve prepared routes when replacing a signal and respect visibility changes when reusing cached responses.
- Pad short impulse responses to prevent late arrivals from wrapping into the first samples.
- Apply the 3D path limit to first-arrival coverage and the response bandwidth to the diffuse field.
- Preserve source alignment after a failed block and release completed background jobs.
- Wait for the running calculation when leaving an `Auralizer` context.
- Count directions exactly 5° apart in the benchmark's 5° interval.
- Distinguish wall, room boundary and height errors when placing sources and microphones.

## 0.4.0 - 2026-12-21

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
