# Floor plans

Use an image, a robot map or wall geometry to build a room. For 3D models, the
[laboratory example](#wall-segments-and-meshes) shows how the cut height affects doorways.

Positions are `(x, y, z)` in metres. By default, x increases to the right and y upwards.
The floor is at z = 0. Place sources and microphones in free space between the floor and ceiling.

| Input | Function or constructor | Scale and orientation |
| --- | --- | --- |
| PNG or PGM | `Room.from_image(path, width=width)` | Full image width in metres. The lower left corner is the origin. Dark pixels are walls. |
| ROS map | `Room.from_ros_map(yaml_path)` | Reads the image, resolution, origin and yaw from YAML. Unknown cells default to solid. |
| Occupancy grid | `Room(grid, cell)` | Nonzero cells are walls. Rows follow y, columns follow x. |
| Wall segments | `Room.from_segments(segments, thickness=0.2)` | Each row gives `(x0, y0, x1, y1)` in metres. |
| Closed wall outlines | `Room.from_wall_outlines(outlines)` | One segment array per solid wall. Its outline includes both faces. |
| Triangle mesh | `slice_mesh(vertices, faces, z=z)` | Vertices in metres, z up. Faces use zero-based indices. |
| Generated room | `Room.random(seed)` | Rooms and corridors on a 0.2 m grid. |

## Images and robot maps

Use a wall mask without text, dimensions or furniture. Include wall thickness and margins in
`width`, or pass `cell` in metres per pixel if you know the resolution.
For light walls on a dark background, pass `invert=True`.
If the image uses building coordinates, set `origin=(x, y)` to the lower left corner in metres.
Set `yaw` to the angle of the image's bottom edge, measured counterclockwise from the building's
positive x axis in radians. Supply source and microphone positions in building coordinates.
The command line accepts `--origin X Y` and `--yaw RAD` for images. ROS maps supply both in YAML.

If you build the mask from room outlines, check shared boundaries against the walls
and doors in the original drawing. Even a gap narrower than a pixel can cross a line of
pixel centres and create a solid partition. Preserve real walls and join the outlines
only where the drawing shows one continuous space. The [Swiss apartments](../examples/README.md#swiss-apartments)
include six masks and the coordinates used for each source.

## Wall segments and meshes

For wall segments, `Room.from_segments(segments, yaw="auto")` aligns the grid with the
walls to reduce stair steps along straight surfaces. Check `room.yaw` for the chosen angle.
If you know the orientation, pass it in radians and use `origin` to anchor a grid vertex.
Keep the segment endpoints in building coordinates. Check narrow openings after conversion.

When the source and microphone share a height, cut the mesh there with
`slice_mesh(vertices, faces, z=z)`. For solid walls, cut each solid separately and
pass the closed sections to `Room.from_wall_outlines`. For walls drawn as single
surfaces, use `Room.from_segments` and specify the thickness. Both methods extend
walls from floor to ceiling. The cut height determines which objects and openings
appear in the plan. A cut above a table omits it.

`Room.from_wall_outlines` tests the centre of each cell by default. A thin
partition between two rows of centres can disappear. Set `conservative=True`
to mark every cell that overlaps the solid interior. Contact along a cell edge
or at a corner alone leaves the cell open. Use separate outlines for overlapping
solids and group the outer and inner loops of a hollow section in one array.

This option can narrow a doorway or close a small gap. Check the passage with
`room.route_clearance` and reduce `cell` if it no longer fits the equipment.

<img src="fig/lab_section.png" width="850" alt="Six orange doors in the Porto laboratory model correspond to openings in the 1.4 m wall section. The 2.5 m section crosses the wall above all six doors.">

The laboratory floor is at `z = 0.1 m` in the building model. At `z = 1.4 m`, the
arrows mark six doorways. At `z = 2.5 m`, the cut crosses the wall above each door
(orange), closing all six passages in the plan. Both sections use only the walls.
Check doors and windows separately before treating a gap as open.

At 5 cm resolution the default centre test keeps the five 1.50 m openings at
their original width and represents the 1.72 m opening as 1.70 m. With
`conservative=True` the same openings measure 1.45 m and 1.65 m. These widths
refer to clear paths perpendicular to the walls, without door leaves or frames.

The scan, model and wall sections in this guide and the [README](../README.md#use-your-own-floor-plan)
are adapted from [Nuno Abreu et al., *Indoor point cloud dataset for BIM related applications*](https://doi.org/10.5281/zenodo.7948116)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

To check whether the direct path clears a partition, call
`mesh_first_hit(vertices, faces, source, microphones)` on the original mesh. It returns
the distance from the source and the face index for each microphone, or `(inf, -1)`
for a clear path. This check works at different heights and leaves the room model unchanged.
Pass all microphone positions in one call. For large batches, the function builds a
tree of bounding boxes once and tests only the triangles a segment might touch.

## Grid resolution

An enlarged floor plan can contain many pixels per wall. Pass `max_cell` in metres to
`Room.from_image` or `Room.from_ros_map` to combine pixels without moving walls.
Check `room.cell` for the resulting spacing. It stays at the input resolution if the wall
coordinates do not fit a coarser grid.

For images and ROS maps, `--max-cell` sets the same limit on the command line.
On a noisy map, `allow_shrink=True` or `--allow-shrink` lets walls expand. The fit keeps
connected floor regions open, but a doorway can narrow and a microphone can end up inside a wall. Compare
arrivals and pressure against the original map before using this option for audio.

Use `--grid-info` to inspect a plan before placing sources or microphones. It reports the
grid spacing, diffraction edge count, free floor area before and after fitting, and the
number of connected floor regions. A fixed spacing on a ROS map can close a doorway or
remove a small room. The loader warns about both changes even if the region count stays the same.

With `--source`, the report also shows the floor area reachable from each source before and
after resampling. Add `--mic` to compare the lengths and bend counts of the shortest paths.
A narrower doorway can force a detour even when the number of regions stays the same.
The report distinguishes a blocked route from a position covered by a wall.
Use `--arrivals` to check whether the model includes the first arrival.

For a ROS map, use `--cell` and `--keep-connected` to place all listed sources and
microphones in one connected region. The loader shifts the grid in whole input pixels and
keeps the world coordinates fixed. If no alignment works, use a finer grid. In Python, pass
the required (x, y) positions to `Room.from_ros_map` as `keep_connected`. Other passages can
still close. Use `--max-cell` to preserve connectivity across the map.
For images and ROS maps, compare `room.input_floor_area` and `room.floor_area` in square metres.

To limit detours, pass `--max-detour` in metres. This enables `--keep-connected` and
limits the increase in horizontal shortest path length for every pair of listed
positions, including microphone pairs. In Python, set `max_detour` alongside
`keep_connected`. Check the bend counts with `--grid-info` too. Two paths of similar
length can pass different corners.

## Routes and line of sight

For a moving source or array, pass all required positions together and reuse the same room
throughout playback. A path between two positions may go around a wall. Use
`room.route_clearance(positions)` to check straight moves between successive positions.
It returns the minimum clearance in metres for each segment, with a separate column for each
microphone in a moving array. Zero marks contact, a crossing or an invalid position.
For an array with a known radius, compare the centre's clearance with that radius.

Use the original occupancy map for sound propagation. A navigation map that widens
obstacles to fit the robot can narrow a doorway or close it entirely. Compare
`room.route_clearance(positions)` with the robot radius on the original map.

To preserve a route on a ROS map, pass the ordered (x, y) positions to `keep_route`
or use `--keep-route X0 Y0 X1 Y1 ...`. For a moving source and a moving array,
pass a list of routes or repeat `--keep-route`. The loader fits both routes on the
same grid. Set `route_radius` or `--route-radius` in metres, once for all routes or
once per route in the same order. `--grid-info` reports the minimum distance from
each centre line to a wall before and after fitting.

With either constraint, supply one grid spacing or a list of acceptable spacings
as `cell`. On the command line, repeat `--cell`. The loader selects the largest
listed spacing that works. Each must be a whole multiple of the map resolution.
If no alignment works, the loader raises `ValueError`.

Clear routes for both devices can still leave a wall between them. Compare
`room.line_of_sight(source_positions, mic_positions)` on the original and fitted
maps. Two arrays with the same number of positions give one result per time step.
To find when the direct path opens or closes between those positions, use
`room.visibility_intervals(source_positions, mic_positions, times=seconds)`.
The result contains one start and end time per clear interval.

See the [doorway example](guide.md#the-doorway-example) to plot a path or [render a recording](guide.md#recordings-and-wav-files) with your plan.
