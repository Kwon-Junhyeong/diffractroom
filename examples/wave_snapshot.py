"""The pressure of a pulse on a floor plan, with image sources alone and with all paths: the figure at the top of the
main README.

A corridor along the bottom and three rooms above it, each with a 0.8 m door, mirror-symmetric about x = 7 m; the
source in the middle room on the axis, 1.4 m high. On a grid of points 1.2 m above the floor (`--step`, default
0.05 m) the transfer functions of all paths and of the image sources alone, from one computation (components=True):
walls of xi = 10, preset "fast" with the floor reflection but without the ceiling (floor_ceiling_order=0), paths up to
11 m, 25-2000 Hz. docs/fig/make_data.py turns them into the pressure of a pulse at one instant.

The 5 cm grid has about 40 000 points and takes hours even on a GPU. `--part k/n` computes every n-th point from the
k-th, for n processes at once, and make_data.py joins the parts; `--step 0.1` takes a quarter of the time.

usage: python examples/wave_snapshot.py [device] [--step 0.05] [--part k/n]
       -> examples/output/wave_snapshot.npz (wave_snapshot_k.npz for part k)
"""
import os
import sys
import time

import numpy as np

from diffractroom import MicArray, Room
from scenes import outdir

CELL, HEIGHT, XI, Z, LMAX = 0.2, 2.5, 10.0, 1.2, 11.0
SRC = (7.0, 4.6, 1.4)
FREQS = np.arange(25.0, 2001.0, 25.0)


def plan():
    """14.0 m x 8.0 m in cells of 0.2 m: the corridor at y = 0.2-1.8 m, its wall at y = 1.8-2.0 m, three rooms of
    4.4 m x 5.8 m above it (walls at x = 4.6-4.8 and 9.2-9.4 m) with doors at x = 2.8-3.6, 6.6-7.4 and 10.4-11.2 m."""
    occ = np.zeros((40, 70), np.uint8)
    occ[[0, -1], :] = 1
    occ[:, [0, -1]] = 1
    occ[9, :] = 1
    occ[9:, [23, 46]] = 1
    for i in (14, 33, 52):
        occ[9, i:i + 4] = 0
    return occ


def main():
    args = sys.argv[1:]
    opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
    device = pos[0] if pos else None
    step = opt("--step", 0.05)
    part, parts = (int(v) for v in opt("--part", "0/1").split("/"))
    occ = plan()
    room = Room(occ, cell=CELL, height=HEIGHT, xi=XI, device=device, floor_ceiling_order=0)
    xs = np.arange(step / 2, occ.shape[1] * CELL, step)
    ys = np.arange(step / 2, occ.shape[0] * CELL, step)
    pts = [(x, y) for y in ys for x in xs if room.is_free((x, y, Z))][part::parts]
    G_all = np.zeros((len(pts), len(FREQS)), np.complex64)
    G_spec = np.zeros_like(G_all)
    print("%d points%s, device %s" % (len(pts), "" if parts == 1 else " (part %d of %d)" % (part, parts),
                                     room.model.device), flush=True)
    t0 = time.time()
    for k in range(0, len(pts), 64):
        arrays = [MicArray([(x, y, Z)]) for x, y in pts[k:k + 64]]
        for i, r in enumerate(room.transfer(SRC, arrays, FREQS, lmax=LMAX, components=True)):
            G_all[k + i] = sum(r.values())[0]
            G_spec[k + i] = r["spec"][0]
        print("%d of %d points, %.0f s" % (k + len(arrays), len(pts), time.time() - t0), flush=True)
    first = np.array([room.first_arrival(SRC, (x, y, Z), check_model=False)["length"] for x, y in pts])
    name = "wave_snapshot.npz" if parts == 1 else "wave_snapshot_%d.npz" % part
    path = os.path.join(outdir(), name)
    np.savez_compressed(path, occ=occ, cell=CELL, source=np.array(SRC), z=Z, step=step, xs=xs, ys=ys,
                        pts=np.array(pts), freqs=FREQS, all=G_all, spec=G_spec, first=first,
                        seconds=time.time() - t0)
    print("saved %s: %d points in %.0f s" % (path, len(pts), time.time() - t0))


if __name__ == "__main__":
    main()
