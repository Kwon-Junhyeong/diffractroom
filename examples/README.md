# Examples

Run the scripts from this directory with diffractroom installed. Generated files go to `output/`.
The saved results in `results/` are from version 0.1.0.

## Rooms and signals

| Script | Description |
| --- | --- |
| [`corner.py`](corner.py) | Compare arrival times and peak responses at three positions across the shadow boundary of a corner. |
| [`door.py`](door.py) | Compare early specular and diffracted energy at three arrays across a 1 m doorway. |
| [`moving_array.py`](moving_array.py) | Compare geometric first-arrival directions with SRP-PHAT estimates as an array moves past a doorway. See [recorded results](results/moving_array.json). |
| [`ablation.py`](ablation.py) | Compare early sound levels and silent array counts with different diffraction orders. |
| [`ssl_data.py`](ssl_data.py) | Generate four-channel signals and labels for source direction, first arrival and visibility. |

## Paths and fields

![Paths around a door jamb and the sound field at microphone height](../docs/fig/doorway-field.png)

The solid dot marks the source and the ring marks the microphone. The dark line follows the shortest path.
On the right, darker blue indicates higher sound pressure at 500 Hz.

The plots use Matplotlib 3.6 or later.

- [path_geometry.py](path_geometry.py) traces paths in plan view and plots their height profiles.
- [array_field.py](array_field.py) compares the sound field with and without diffraction across a microphone array.
- [path_transfers.py](path_transfers.py) isolates the contribution of one door jamb at each microphone.

## Isaac Sim and ROS 2

| Script | Description |
| --- | --- |
| [`isaac_door.py`](isaac_door.py) | Check the grid, microphone poses and audio blocks in Isaac Sim 6.0. Use `--experience isaac_headless.kit` to run without a renderer. See [recorded results](results/isaac_door.json). |
| [`isaac_ros2.py`](isaac_ros2.py) | Check ROS 2 audio samples and channel layout between two nodes. Requires ROS 2 Humble. |

Use the Python interpreter supplied with Isaac Sim. For its bundled ROS 2 Humble libraries,
add `isaacsim/exts/isaacsim.ros2.core/humble/lib` under `site-packages` to `LD_LIBRARY_PATH`
and the adjacent `rclpy` directory to `PYTHONPATH`. Set `ROS_DISTRO=humble`,
`RMW_IMPLEMENTATION=rmw_fastrtps_cpp` and `ROS_LOCALHOST_ONLY=1` for local communication.

## Timing

| Script | Description |
| --- | --- |
| [`benchmark.py`](benchmark.py) | Time path search and transfer functions separately for four microphones per array. Use `--python` to disable compiled path search. |

To time the second-order integral as part of the full transfer calculation, run

```bash
python benchmark.py --device cpu --presets fast --btm-kernel numba --repeat 3 --out cpu.json
```

Use `--btm-kernel torch` for the default, or `--device cuda --btm-kernel triton` on CUDA.
With `--repeat`, the script builds the paths once per array, discards one warm-up transfer and records the median
and all timed samples in seconds.

Use `--sweep LOW HIGH COUNT` to time prepared paths on a uniform frequency grid in Hz.
The script warms up at the two highest frequencies and times the full sweep first.
With `--blocks`, it rotates the order of the block sizes and the full sweep on each repeat.

```bash
python benchmark.py --presets fast --device cuda --btm-kernel triton --seeds 202,707,1001,1002 \
    --sweep 100 1000 4096 --blocks 1024 256 --repeat 3
```

Each sample includes transfer time, integral counts, cache use and peak CUDA allocation in bytes.
The JSON file also records the source, microphone positions and path length limit for each array.
