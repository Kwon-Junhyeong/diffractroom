"""Inspect sound paths and render microphone signals from a floor plan."""
import argparse
import csv
import struct
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.io import wavfile

from . import C_SOUND, PRESETS, Room, xi_from_absorption


def _read_mono(path, rate):
    with path.open("rb") as stream:
        header = stream.read(8)
    if len(header) == 8 and header[:4] in (b"RIFF", b"RIFX"):
        order = "little" if header[:4] == b"RIFF" else "big"
        size = int.from_bytes(header[4:], order)
        if size != 0xffffffff and size + 8 > path.stat().st_size:
            raise ValueError(f"truncated WAV file {path}")
    try:
        fs, signal = wavfile.read(path)
    except (ValueError, EOFError, struct.error) as exc:
        raise ValueError(f"cannot read WAV file {path}: {exc}") from exc
    if signal.ndim != 1 or not signal.size:
        raise ValueError(f"{path} must be a nonempty mono WAV")
    if rate is not None and rate != fs:
        raise ValueError(f"{path} has a sample rate of {fs} Hz, expected {rate} Hz")
    if signal.dtype.kind == "u":
        signal = (signal.astype(float) - 128) / 128
    elif signal.dtype.kind == "i":
        signal = signal.astype(float) / -int(np.iinfo(signal.dtype).min)
    return fs, signal


def _room(args, *, original=False):
    xi = args.xi if args.absorption is None else xi_from_absorption(args.absorption)
    options = dict(height=args.height, xi=xi, preset=args.preset, device=args.device, sound_speed=args.sound_speed)
    options.update(floor_xi=args.floor_xi, ceiling_xi=args.ceiling_xi)
    if not original:
        options.update(max_cell=args.max_cell, allow_shrink=args.allow_shrink)
        if args.keep_route:
            options.update(keep_route=args.keep_route, route_radius=args.route_radius)
        if args.keep_connected:
            positions = np.asarray(args.source + args.mic)
            if not np.all((positions[:, 2] > 0) & (positions[:, 2] < args.height)):
                raise ValueError("--keep-connected requires positions between the floor and ceiling")
            options["keep_connected"] = positions[:, :2]
            options["max_detour"] = args.max_detour
    if original or not (args.output or args.arrivals):
        options.update(backend="numpy", double_diffraction="utd", use_numba=False)
    else:
        options.update(shortest_only=args.shortest_only, shortest_fifth=args.shortest_fifth)
        if args.third_order_pairs is not None:
            options["third_order_pairs"] = args.third_order_pairs
    if args.plan.suffix.lower() in (".yaml", ".yml"):
        if args.yaw is not None:
            raise ValueError("a ROS map already defines its yaw in the YAML file")
        if args.width is not None or args.origin is not None:
            raise ValueError("a ROS map already defines its scale and origin in the YAML file")
        if args.invert or args.threshold is not None:
            raise ValueError("set negate and occupancy thresholds in the ROS map")
        return Room.from_ros_map(args.plan, cell=None if original else args.cell, **options)
    if args.cell is None and args.width is None:
        raise ValueError("specify the image width in metres with --width or metres per pixel with --cell")
    if args.origin is not None:
        options["origin"] = args.origin
    if args.yaw is not None:
        options["yaw"] = args.yaw
    threshold = .5 if args.threshold is None else args.threshold
    return Room.from_image(args.plan, args.cell, width=args.width, threshold=threshold, invert=args.invert, **options)


def _grid_path(room, source, mic):
    blocked = [name for name, p in (("source", source), ("mic", mic)) if not room.is_free(p)]
    if blocked:
        return " and ".join(blocked) + " outside free space", None
    arrival = room.first_arrival(source, mic, check_model=False)
    if arrival is None:
        return "no path", None
    n = arrival["corners"]
    kind = "direct" if not n else f"{n} bend" + ("s" if n > 1 else "")
    return f"{kind} {arrival['length']:.3f} m", arrival


def _source_areas(room, sources):
    labels, count = ndimage.label(room.geometry.occ == 0)
    if not sources:
        return count, []
    areas = np.bincount(labels.ravel()) * room.cell ** 2
    result = []
    for p in sources:
        if not room.is_free(p):
            result.append("outside free space")
            continue
        x, y = np.floor(room.to_grid(p)[:2] / room.cell).astype(int)
        result.append(f"{areas[labels[y, x]]:.8g} m^2")
    return count, result


def _grid_info(room, args):
    sources = args.source or []
    count, after = _source_areas(room, sources)
    print(f"Connected floor regions {count}")
    if not sources and not args.keep_route:
        return
    ros = args.plan.suffix.lower() in (".yaml", ".yml")
    fitted = args.max_cell is not None or (ros and args.cell is not None)
    original = _room(args, original=True) if fitted else room
    for i, path in enumerate(args.keep_route or [], 1):
        gap = original.route_clearance(path).min()
        fitted_gap = room.route_clearance(path).min()
        radius = args.route_radius[i - 1]
        print(f"Route {i} minimum clearance  input {gap:.6g} m  fitted {fitted_gap:.6g} m  radius {radius:g} m")
    if not sources:
        return
    before = _source_areas(original, sources)[1] if fitted else after
    for i, source in enumerate(sources, 1):
        suffix = f"  fitted {after[i - 1]}" if fitted else ""
        print(f"Source {i} connected floor area  input {before[i - 1]}{suffix}")
        for j, mic in enumerate(args.mic or [], 1):
            pair = f"Source {i} -> mic {j}"
            try:
                first, a = _grid_path(original, source, mic)
                if not fitted:
                    print(f"{pair}  input {first}")
                    continue
                last, b = _grid_path(room, source, mic)
            except ValueError as exc:
                raise ValueError(f"{pair}: {exc}") from exc
            change = ""
            if a is not None and b is not None and abs(b["length"] - a["length"]) > 1e-9:
                length = b["length"] - a["length"]
                delay = 1000 * (b["delay"] - a["delay"])
                change = f"  change {length:+.3f} m ({delay:+.3f} ms)"
            print(f"{pair}  input {first}  fitted {last}{change}")


def _check_positions(room, args):
    for name, points in (("Source", args.source), ("Mic", args.mic)):
        for i, point in enumerate(points, 1):
            try:
                room._check(point, f"{name} {i}")
            except ValueError as exc:
                if np.isfinite(point).all() and 0 < point[2] < room.height:
                    raise ValueError(f"{exc}. Inspect the positions with --preview alone.") from exc
                raise


def _arrivals(room, args):
    if not np.isfinite(args.duration) or args.duration <= 0:
        raise ValueError("--duration must be finite and positive")
    limit = room._rir_limit(args.duration, args.lmax)
    paths = []
    for i, source in enumerate(args.source, 1):
        for j, mic in enumerate(args.mic, 1):
            pair = f"Source {i} -> mic {j}"
            try:
                a = room._arrival_in_window(source, mic, args.duration, limit, bool(args.preview))
            except ValueError as exc:
                raise ValueError(f"{pair}: {exc}") from exc
            if a is None:
                print(f"{pair}  no path through the floor plan")
                continue
            if args.preview:
                paths.append(a)
            kind = a["kind"] if a["corners"] else "direct"
            if a["status"] == "outside_window":
                status = "outside the response window (increase --duration)"
            elif a["status"] == "included":
                status = "included"
            elif a["status"] == "beyond_limit":
                status = "beyond the path limit (increase --lmax)"
            elif a["status"] == "no_model_path":
                status = "no model path within the length limit"
            else:
                delay = a["model_delay"] - a["delay"]
                status = f"first model path arrives {1000 * delay:.3f} ms later"
                if not a["model_in_window"]:
                    status += " (outside the response window)"
            print(f"{pair}  {kind}  {a['length']:.3f} m  {1000 * a['delay']:.3f} ms  {status}"
                  f"  margin {1000 * a['time_margin']:.3f} ms")
    return paths


def _run(args):
    destinations = set()
    for path in (*args.output, args.preview, args.arrival_csv):
        if path is None:
            continue
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{path} already exists")
        if not path.parent.is_dir():
            raise FileNotFoundError(f"output directory {path.parent} does not exist")
        resolved = path.resolve()
        if resolved in destinations:
            raise ValueError(f"duplicate output path {path}")
        destinations.add(resolved)
    room = _room(args)
    if args.grid_info or args.max_cell is not None:
        print(f"Grid spacing {room.cell:g} m  {len(room.geometry.corners)} diffraction edges")
        if room.yaw:
            print(f"Grid yaw {room.yaw:g} rad")
        before, after = room.input_floor_area, room.floor_area
        loss = max(0., (before - after) / before) if before else 0.
        print(f"Free floor area {before:.8g} m^2 input, {after:.8g} m^2 fitted ({loss:.2%} lost)")
    if args.grid_info:
        _grid_info(room, args)
    if args.arrivals or args.output:
        _check_positions(room, args)
    paths = _arrivals(room, args) if args.arrivals else []
    if args.preview:
        try:
            from matplotlib.figure import Figure
        except ImportError as exc:
            raise ImportError("--preview requires Matplotlib. Install diffractroom[plot].") from exc
        from .plot import plot_floorplan
        fig = Figure(layout="constrained")
        plot_floorplan(room, ax=fig.subplots(), source=args.source, microphones=args.mic,
                       arrivals=paths, focus=args.focus)
        with args.preview.open("xb") as stream:
            fig.savefig(stream, format="png", bbox_inches="tight")
        print(f"Plan saved to {args.preview}")
    if not args.output:
        return
    options = dict(duration=args.duration, fmin=args.fmin, fmax=args.fmax, lmax=args.lmax, tail=args.tail,
                   seed=args.seed, channel_batch=args.channel_batch)
    if args.signal:
        fs, signals = args.fs, []
        for path in args.signal:
            fs, signal = _read_mono(path, fs)
            signals.append(signal)
        y = room.render(args.source, args.mic, signals, fs, **options)
        _write_wav(args.output[0], fs, y)
    else:
        fs = args.fs if args.fs is not None else 16000
        if args.arrival_csv:
            options["return_arrivals"] = True
        responses = room.iter_rirs(args.source, args.mic, fs=fs, **options)
        with ExitStack() as files:
            for i, path in enumerate(args.output, 1):
                if not args.arrival_csv:
                    _write_wav(path, fs, next(responses))
                    continue
                y, records = next(responses)
                _write_wav(path, fs, y)
                if i == 1:
                    stream = files.enter_context(args.arrival_csv.open("x", encoding="utf-8", newline=""))
                    writer = csv.writer(stream)
                    writer.writerow(("source", "channel", "status", "delay_s", "model_delay_s", "model_in_window",
                                     "time_margin_s", "azimuth_deg", "corners", "early_peak", "tail_peak"))
                for j, record in enumerate(records, 1):
                    writer.writerow((i, j, *record.tolist()))


def _write_wav(path, fs, y):
    with np.errstate(over="raise"):
        audio = y.T.astype(np.float32)
    if not np.isfinite(audio).all():
        raise FloatingPointError("output contains nonfinite samples")
    with path.open("xb") as stream:
        wavfile.write(stream, fs, audio)
    channels = "mono" if audio.shape[1] == 1 else f"{audio.shape[1]} channels"
    print(f"{path}  {channels}  {fs} Hz  {len(audio)} samples per channel")
    silent = np.flatnonzero(~audio.any(axis=0)) + 1
    if silent.size:
        if silent.size == audio.shape[1]:
            message = "All channels are silent."
        elif silent.size == 1:
            message = f"Channel {silent[0]} is silent."
        else:
            message = f"Channels {', '.join(map(str, silent))} are silent."
        print(f"{message} Use --arrivals to check the paths and response duration.")
    peak = max(float(audio.max()), -float(audio.min()))
    if peak > 1:
        print(f"Peak amplitude {peak:.4g} exceeds full scale. Lower playback gain to avoid clipping.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m diffractroom",
                                     description="Preview a floor plan, inspect first arrivals or render WAV files.")
    parser.add_argument("plan", type=Path, help="PNG or PGM floor plan, or a ROS map YAML file")
    plan = parser.add_argument_group("floor plan")
    scale = plan.add_mutually_exclusive_group()
    scale.add_argument("--width", type=float, metavar="M", help="full width of the image in metres")
    scale.add_argument("--cell", type=float, action="append", metavar="M",
                       help="metres per pixel or output size for ROS. Repeat to try coarser sizes first "
                            "with --keep-route or --keep-connected")
    plan.add_argument("--origin", type=float, nargs=2, metavar=("X", "Y"), help="lower left image corner in metres")
    plan.add_argument("--yaw", type=float, metavar="RAD", help="image rotation counterclockwise from +x in radians")
    plan.add_argument("--max-cell", type=float, metavar="M", help="maximum grid spacing in metres, aligned to walls")
    plan.add_argument("--allow-shrink", action="store_true", help="allow narrower passages when fitting the grid")
    plan.add_argument("--keep-connected", action="store_true",
                      help="align a fixed ROS grid to keep all sources and microphones in one floor region")
    plan.add_argument("--keep-route", type=float, action="append", nargs="+", metavar="XY",
                      help="keep a route clear on a fixed ROS grid, in metres (X0 Y0 X1 Y1 ...). Repeat per route")
    plan.add_argument("--route-radius", type=float, action="append", metavar="M",
                      help="horizontal radius in metres, once for all routes or once per route (default 0)")
    plan.add_argument("--max-detour", type=float, metavar="M",
                      help="limit the increase in horizontal path length between every pair of positions in metres "
                           "(implies --keep-connected)")
    plan.add_argument("--invert", action="store_true", help="read light pixels as walls")
    plan.add_argument("--threshold", type=float, help="brightness threshold for walls (default 0.5)")
    plan.add_argument("--height", type=float, default=2.5, help="ceiling height in metres (default 2.5)")
    plan.add_argument("--sound-speed", type=float, default=C_SOUND, help="speed of sound in m/s (default 343)")
    inputs = parser.add_argument_group("sources and microphones")
    xyz = dict(type=float, nargs=3, metavar=("X", "Y", "Z"))
    inputs.add_argument("--source", action="append", **xyz, help="source position in metres, repeat in WAV order")
    inputs.add_argument("--mic", action="append", **xyz, help="microphone position in metres, repeat in channel order")
    inputs.add_argument("--signal", action="append", type=Path, help="one mono WAV per source, all at the same rate")
    model = parser.add_argument_group("acoustic model")
    material = model.add_mutually_exclusive_group()
    material.add_argument("--xi", type=float, help="real specific impedance of all surfaces (default rigid)")
    material.add_argument("--absorption", type=float, help="random-incidence absorption coefficient of all surfaces")
    model.add_argument("--floor-xi", type=float, help="floor impedance override (inf for rigid)")
    model.add_argument("--ceiling-xi", type=float, help="ceiling impedance override (inf for rigid)")
    model.add_argument("--preset", choices=tuple(PRESETS), default="fast", help="path search settings (default fast)")
    model.add_argument("--shortest-only", action="store_true",
                       help="use one shortest route in the floor plan per microphone, without wall reflections")
    model.add_argument("--third-order-pairs", choices=("face", "close", "relative"),
                       help="pairing rule for paths with three or four edges")
    model.add_argument("--shortest-fifth", action="store_true",
                       help="include the shortest path if it bends at five corners")
    model.add_argument("--lmax", type=float, help="maximum path length in metres")
    model.add_argument("--tail", action="store_true", help="add a diffuse tail (requires at least one absorbing surface)")
    model.add_argument("--seed", type=int, help="random seed for the diffuse tail")
    audio = parser.add_argument_group("rendering")
    audio.add_argument("--fs", type=int, help="sample rate in Hz (default 16000 or the source WAV rate)")
    audio.add_argument("--duration", type=float, default=.1, help="impulse response length in seconds (default 0.1)")
    audio.add_argument("--fmin", type=float, default=100., help="high-pass corner in Hz (default 100, 0 disables)")
    audio.add_argument("--fmax", type=float, help="upper frequency in Hz (default half the sample rate)")
    audio.add_argument("--device", help="PyTorch device, e.g. cpu or cuda")
    audio.add_argument("--channel-batch", type=int, default=1, help="batch size for microphones at the same height")
    outputs = parser.add_argument_group("outputs")
    outputs.add_argument("--grid-info", action="store_true",
                         help="report floor area, route clearance and paths from each source to each microphone")
    outputs.add_argument("--arrivals", action="store_true", help="report first arrivals and draw them on the preview")
    outputs.add_argument("--arrival-csv", type=Path, metavar="FILE",
                         help="save arrival times and signal peaks for each impulse response channel")
    outputs.add_argument("--preview", type=Path, help="save a plan with positions as PNG (requires Matplotlib)")
    outputs.add_argument("--focus", type=float, metavar="M", help="frame positions and paths with a margin in metres")
    outputs.add_argument("-o", "--output", type=Path, action="append", default=[],
                         help="write a new 32-bit float WAV in an existing directory, one channel per microphone. "
                              "Repeat in source order "
                              "for impulse responses or give one output for the mix with --signal")
    args = parser.parse_args(argv)
    if args.arrival_csv:
        if not args.output or args.signal:
            parser.error("--arrival-csv requires impulse response output with --output and without --signal")
        if args.arrival_csv.suffix.lower() != ".csv":
            parser.error("--arrival-csv must be a .csv file")
    if not (args.output or args.preview or args.arrivals or args.grid_info):
        parser.error("specify --output, --preview, --arrivals or --grid-info")
    if args.allow_shrink and args.max_cell is None:
        parser.error("--allow-shrink requires --max-cell")
    if not (args.output or args.arrivals):
        for name in ("shortest_fifth", "shortest_only", "third_order_pairs"):
            if getattr(args, name):
                parser.error("--%s requires --output or --arrivals" % name.replace("_", "-"))
    if args.max_detour is not None:
        args.keep_connected = True
    if args.cell is not None:
        if len(args.cell) == 1:
            args.cell = args.cell[0]
        elif not (args.keep_connected or args.keep_route):
            parser.error("multiple --cell values require --keep-route or --keep-connected")
    if args.keep_connected or args.keep_route:
        option = "--keep-connected" if args.keep_connected else "--keep-route"
        if args.max_detour is not None:
            option = "--max-detour"
        if args.plan.suffix.lower() not in (".yaml", ".yml") or args.cell is None or args.max_cell is not None:
            parser.error(f"{option} requires a ROS map and --cell without --max-cell")
        if args.keep_connected and not (args.source and args.mic):
            parser.error(f"{option} requires --source and --mic")
    if args.keep_route:
        if any(len(path) < 4 or len(path) % 2 or not np.isfinite(path).all() for path in args.keep_route):
            parser.error("--keep-route requires at least two finite X Y pairs per route")
        args.keep_route = [np.reshape(path, (-1, 2)) for path in args.keep_route]
        args.route_radius = args.route_radius or [0.]
        if len(args.route_radius) == 1:
            args.route_radius *= len(args.keep_route)
        if len(args.route_radius) != len(args.keep_route):
            parser.error("give --route-radius once for all routes or once per route")
    elif args.route_radius:
        parser.error("--route-radius requires --keep-route")
    if args.focus is not None and not args.preview:
        parser.error("--focus requires --preview")
    if (args.output or args.arrivals) and not (args.source and args.mic):
        parser.error("specify --source and at least one --mic for audio or first arrivals")
    if any(path.suffix.lower() != ".wav" for path in args.output):
        parser.error("--output must be a .wav file")
    if args.preview and args.preview.suffix.lower() != ".png":
        parser.error("--preview must be a .png file")
    if args.signal and not args.output:
        parser.error("--signal requires --output")
    if args.signal and len(args.signal) != len(args.source):
        parser.error("provide one --signal per --source, in the same order")
    if args.signal and len(args.output) != 1:
        parser.error("provide exactly one --output for the mix with --signal")
    if args.output and not args.signal and len(args.output) != len(args.source):
        parser.error("provide one --output per --source, in the same order")
    if args.tail and args.xi is None and args.absorption is None:
        if all(v is None or v == np.inf for v in (args.floor_xi, args.ceiling_xi)):
            parser.error("--tail requires --xi or --absorption, or an absorbing floor or ceiling")
    if args.seed is not None and not args.tail:
        parser.error("--seed requires --tail")
    try:
        _run(args)
    except (ValueError, ImportError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
