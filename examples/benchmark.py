"""Time path search and transfer calculations separately for four microphones per array."""
import argparse
import json
import os
import platform
import time

import numpy as np

from diffractroom import MicArray, Model, Room, numba_available
from scenes import outdir

FREQS = np.arange(100.0, 1700.0, 1.0)
L_EXTRA = 4.5          # Excess path length (m)


def sync(device):
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--btm-kernel", choices=("torch", "numba", "triton"), default="torch")
    ap.add_argument("--repeat", type=int, help="warm up each array, then time N transfers on the same paths")
    ap.add_argument("--seeds", default="202,707")
    ap.add_argument("--arrays", type=int, default=3)
    ap.add_argument("--presets", default="fast,accurate")
    ap.add_argument("--python", action="store_true", help="pure Python path search")
    ap.add_argument("--out", default="benchmark.json", help="file name in examples/output")
    args = ap.parse_args()
    if args.repeat is not None and args.repeat < 1:
        ap.error("--repeat must be positive")
    use_numba = False if args.python else None
    res = {"freqs": [float(FREQS[0]), float(FREQS[-1]), len(FREQS)], "machine": platform.processor(),
           "numba": numba_available() and not args.python, "btm_kernel": args.btm_kernel, "runs": []}
    for preset in args.presets.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            options = dict(xi=18.0, preset=preset, device=args.device, use_numba=use_numba, btm_kernel=args.btm_kernel)
            room = Room.random(seed, **options)
            rng = np.random.default_rng(seed)
            src = room.random_source(rng)
            centres = room.random_points(src, args.arrays, rng)
            dev = room.model.device
            if preset == args.presets.split(",")[0] and seed == int(args.seeds.split(",")[0]):
                # Exclude compilation and table initialization from timings.
                room.transfer(src, MicArray.square(centres[0]), FREQS[:8], lmax=5.0)
                room = Room.random(seed, **options)
            for i, c in enumerate(centres):
                arr = MicArray.square(c)
                sync(dev)
                t0 = time.perf_counter()
                paths = [room.paths(src, m, near=arr.centre) for m in arr.positions]
                t1 = time.perf_counter()
                lmax = min(Model.first_length(room.to_grid(src), room.to_grid(m), p)
                           for m, p in zip(arr.positions, paths)) + L_EXTRA
                s = room.to_grid(src)
                receivers = [room.to_grid(m) for m in arr.positions]
                times = []
                for _ in range(1 if args.repeat is None else args.repeat + 1):
                    sync(dev)
                    start = time.perf_counter()
                    for m, p in zip(receivers, paths):
                        room.model.transfer(FREQS, s, m, p, lmax=lmax)
                    sync(dev)
                    times.append(time.perf_counter() - start)
                if args.repeat is not None:
                    times = times[1:]
                elapsed = float(np.median(times))
                n = {k: len(v) for k, v in paths[0].items()}
                row = dict(preset=preset, seed=seed, array=i, los=room.line_of_sight(src, c), device=str(dev),
                           paths_s=t1 - t0, transfer_s=elapsed, n_paths=n)
                if args.repeat is not None:
                    row["samples_s"] = times
                res["runs"].append(row)
                print("%-8s seed %d array %d %s  paths %6.2f s  transfer %6.2f s  %s" % (
                    preset, seed, i, "LOS " if row["los"] else "NLOS", row["paths_s"], row["transfer_s"], n),
                    flush=True)
    print("\nper array of 4 microphones, median (max):")
    for preset in args.presets.split(","):
        rows = [r for r in res["runs"] if r["preset"] == preset]
        tp, tt = [r["paths_s"] for r in rows], [r["transfer_s"] for r in rows]
        print("  %-8s path search %.2f s (%.2f), transfer %.2f s (%.2f)" % (
            preset, np.median(tp), max(tp), np.median(tt), max(tt)))
    path = os.path.join(outdir(), args.out)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
