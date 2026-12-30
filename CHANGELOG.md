# Changelog

All notable changes to this package are listed here, in the form of [Keep a Changelog](https://keepachangelog.com).
While the version is 0.x, a change of the second digit can change the results for the same input; a change of the
third digit does not.

## 0.10.0 - 2026-12-30

### Added

- Pass `return_arrivals=True` to `Room.rir`, `Room.rirs` or `Room.iter_rirs` to get first arrival times,
  path coverage and separate peaks for the early response and diffuse tail at each microphone.
- Check how much time remains after the first arrival with `time_margin` in the channel records or `Room.first_arrivals`.
- Save the same data alongside impulse response WAV files with `--arrival-csv`.
- Group complex pressures by diffraction and reflection order with `PreparedPaths.transfer_by_order`.
- Save visibility and arrival records for each microphone in the source localization example.
- Trace paths through two doorways in the Swiss Dwellings example. Six floor plans are included in the source distribution.

### Changed

- Limit reflection searches between diffraction edges to the remaining path length and reuse links between corners.
- Compute successive pairs of diffraction edges in blocks to reduce peak memory for fourth-order paths.
- Reuse edge integrals across frequency blocks and speed up CPU frequency transforms.
- Group triangles by location for batched `mesh_first_hit` queries.

### Fixed

- Include paths that reflect at consecutive wall ends.
- Compute incidence angles from image sources when a reflection lies near a corner.
- Reduce phase errors in single-precision calculations of long paths and delayed edge responses.

## 0.9.0 - 2026-12-29

### Added

- Set `shortest_only=True` to simulate one shortest route per microphone. The command-line option is `--shortest-only`.
- Include more third- and fourth-order paths at nearby corners with `third_order_pairs="relative"` or `--third-order-pairs relative`.
- Select array centres with `min_corners`, `max_corners` and `max_path_length` in `Room.random_points`.
- Compare several time windows in one benchmark run with `--windows-ms`. The summary lists silent and partial arrays separately.
- Compare two saved window sweeps with `benchmark/compare.py`. It pairs arrays and estimates uncertainty by resampling floor plans.

### Changed

- Skip the search for longer paths when `Room.first_arrival` confirms that the model includes the shortest route.
- Reuse the transfer function across benchmark windows and reduce the cost of estimating arrival directions.

### Fixed

- Report missing plan seeds when a benchmark selection would silently omit them.

## 0.8.0 - 2026-12-29

### Added

- Check the first arrival, path limit and response window at each microphone with `Room.first_arrivals`.
- Set `receiver_directivity` for an array or for each microphone. Use `cardioid` for first-order source and microphone patterns.
- Include the reflection from a rigid floor under a vertical rectangular screen with `screen_transfer(..., rigid_floor=True)`.
- Read a sound field one row at a time with `Room.iter_transfer_grid`.

### Changed

- Reuse distances and angular factors in the Numba kernel for two-edge diffraction.
- Batch microphones at different positions when they share a directional pattern.
- Average impedance factors over both propagation directions in three-edge integrals.

### Fixed

- Show a single logo in the PyPI description.
- Keep the earliest contribution in the first time bin when a path length rounds down.
- Centre the three-edge integration grid so that reversed paths sample the same heights.
- Keep coincident microphones at the same position when rotating a floor plan.

## 0.7.0 - 2026-12-28

### Added

- Set `floor_xi` and `ceiling_xi` separately for reflected and diffracted paths and the diffuse tail.
- Assign wall impedances by segment with `Room.with_wall_impedances`.
- Interpolate diffuse energy between free cells with `tail_sampling="bilinear"`.
- Retain diffraction integrals across sweeps with `Room.prepare(reuse=True)`.
- Compare levels by diffraction order with `diffractroom.plot.OrderMaps`.
- Load the example floor plan from `examples/plan.png` to reproduce the three microphone responses.

### Changed

- Share receiver paths across sources in `Room.rirs` and `Room.iter_rirs`.
- Skip out-of-range samples in third-order CPU integrals with Numba.
- Reduce temporary GPU storage for double diffraction with Triton.
- Reject masked, complex, Boolean and text coordinates before computing a field map.
- Batch fractional delays across moving microphones during playback of measured responses.
- The README illustrates diffraction at doorways, moving sources and CPU and GPU timings.

## 0.6.0 - 2026-12-28

### Added

- Compute impulse responses one source at a time with `Room.iter_rirs`.
  Both `Room.rirs` and `Room.iter_rirs` accept a `MicArray` or microphone coordinates.
- Repeat `--output` to save one impulse response file per source. The command reports silent channels.
- Calculate diffraction around a finite polygonal screen with `screen_transfer`.
- Omit floor and ceiling reflections with `floor_ceiling_order=None`.
- Estimate diffraction grid sizes, bin storage and output bytes with `PreparedPaths.estimate`.
- Check playback block duration and buffer sizes with `Auralizer.estimate`.
- Find a common cutoff for recorded responses with `diffractroom.tail.response_length`.
- Use a common BTM grid for separate frequency sweeps with `btm_grid_hz`.
- Blend UTD and BTM near shadow boundaries with `blend_shadow_boundaries=True`.
  At a door jamb, the pressure can still change abruptly when a third edge blocks a two-edge path.
- Estimate a common recording offset with `ResponseGrid.estimate_time_offset`.
- Set a separate directivity function for each speaker with `Auralizer.add_source`.
- Render moving microphones from recorded impulse responses with `Auralizer.add_measured_source`.
  Use one shared grid or a separate grid for each microphone.
- Reduce cancellation between arrivals of opposite phase during microphone motion with
  `align=True` and `variable_delay=True` in `add_measured_source`. Isolate the direct arrival
  and check that the extra filtering fits within the block duration.
- Precompute playback on a shared recording grid with `precompute=True`, `loop=False` and `align=False`.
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

- Average the two plane-wave reflection factors away from a reflection boundary
  in single diffraction and UTD pairs. Keep the original samples if you need an exact
  match to 0.5.0, since recomputing a saved room uses the new coefficients.
- Reduce memory use in `Room.render` by mixing one source at a time by default.
- Mix sources in the frequency domain and reuse active response spectra during playback.
- Split long impulse responses into partitions for short playback blocks.
- Reuse a work buffer when interpolating long recordings across microphones.
- Evaluate UTD transition series only where needed on the CPU.
- Use a zoom FFT for long, evenly spaced diffraction sweeps.
- Split microphone batches when binned edge responses exceed the cache budget.
- Reuse wall factors and group cached edge responses across frequency blocks.
- Compute prepared responses once per distinct microphone position.
- Share interpolation weights across wedge faces and load the BTM correction on demand.
- Merge and integrate double diffraction grids one row at a time on the CPU.
- Reduce the cost of arrival alignment for individual positions and batches.
- Accumulate third-order diffraction directly into time bins with Numba and Triton.
- Evaluate double diffraction with a total reflection limit in one pass.
- Skip unused recordings when microphones move along different axes.
- Reject interpolation across walls when a room is supplied to `ResponseGrid` sampling methods.
  Report the blocked microphone and recording indices.

### Fixed

- Delay the diffuse tail at each microphone until sound can reach it.
- Avoid overflow in `Room.render` when convolving large finite input samples.
- Reject masked signals and masked or complex source coordinates in multi-source calculations.
- Correct grazing reflections at the two ends of a short absorbing face.
- Integrate close to the path length limit when the regular grid misses a two-edge path.
- Respect `use_numba=False` in first-arrival and corner visibility searches.
- Use reciprocal impedance factors in the second-order BTM integral.
- Make two-edge UTD coefficients independent of propagation direction.
- Limit the angular range of the reflection correction on long walls.
- Match specular and single-edge reflection factors at a wall end.
- Apply the same wall-end tolerance in both directions of a reflected path.
- Warn when the selected frequency band leaves the early impulse response silent.
- Keep double diffraction finite near an absorbing face when limiting wall reflections.
- Support reversed arrays and frequency columns from packed records.
- Reject masked frequencies and directivity gains, and require real frequencies.
- Pass only requested frequencies of at least 1 Hz to source directivity functions.
- Load rooms, prepared paths and response grids saved with 0.5.0.
- Resolve overlapping diffraction peaks near a wall end.
- Count coincident reflections along a rigid wall end in the second-order BTM integral.
- Keep low-frequency diffraction contributions on short integration grids.
- Keep prepared responses available after a rejected source or microphone position.
- Preserve microphone coordinate precision when sampling at recorded positions.
- Use consistent distance limits for path lists and synthesis.
- Keep grazing rays on the correct face when a floor plan is mirrored.
- Use the adjacent path segments to test clearance at the second diffracting edge.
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
