"""Generate microphone signals with source directions, first-arrival directions and visibility labels."""
import os
import sys

import numpy as np
from scipy.signal import fftconvolve

from diffractroom import MicArray, Room
from scenes import outdir

args = sys.argv[1:]
opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
N_EX = int(args[0]) if args and not args[0].startswith("--") else 4
FS, FMAX, DEVICE = opt("--fs", 16000), opt("--fmax", 4000.0), opt("--device", "")
DURATION, SIGNAL_S, SNR_DB, RADIUS, EXTRA = 0.3, 0.5, 20.0, 0.05, 4.5


def main():
    rng = np.random.default_rng(0)
    xs, rows = [], []
    seed = 700
    while len(rows) < N_EX:
        seed += 1
        room = Room.random(seed, xi=18.0, preset="fast", device=DEVICE or None)
        src = room.random_source(rng)
        for c in room.random_points(src, 2, rng):
            centre = tuple(c)
            fa = room.first_arrival(src, centre, check_model=False)
            if fa is None:
                continue
            lmax = fa["length"] + EXTRA
            fa = room.first_arrival(src, centre, lmax=lmax)
            mics = MicArray.circle(centre, RADIUS, 4)
            h = room.rirs(src, mics.positions, fs=FS, duration=DURATION, fmax=FMAX, tail=True, seed=rng,
                          lmax=lmax)[0]                                      # [M, n]
            dry = rng.standard_normal(int(SIGNAL_S * FS))
            x = np.stack([fftconvolve(dry, hm)[:len(dry)] for hm in h])
            x += rng.standard_normal(x.shape) * np.sqrt(np.mean(x ** 2) / 10 ** (SNR_DB / 10))
            direct = float(np.degrees(np.arctan2(src[1] - c[1], src[0] - c[0])))
            rows.append(dict(seed=seed, los=room.line_of_sight(src, c), kind=fa["kind"], az_first=fa["azimuth"],
                             az_direct=direct, modelled=fa["modelled"]))
            xs.append(x.astype(np.float32))
            print("plan %d: %s, first path %s, first arrival from %.0f deg, straight line %.0f deg" % (
                seed, "in sight" if rows[-1]["los"] else "out of sight", fa["kind"], fa["azimuth"], direct),
                flush=True)
            if len(rows) == N_EX:
                break
    d = np.abs((np.array([r["az_first"] for r in rows]) - [r["az_direct"] for r in rows] + 180) % 360 - 180)
    print("%d examples; first arrival and straight line more than 20 deg apart in %d" % (len(rows), np.sum(d > 20)))
    path = os.path.join(outdir(), "ssl_data.npz")
    np.savez_compressed(path, x=np.stack(xs), fs=FS, mic_offsets=MicArray.circle((0, 0, 0), RADIUS, 4).positions,
                        **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    print("saved", path)


if __name__ == "__main__":
    main()
