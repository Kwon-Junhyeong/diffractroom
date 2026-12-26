"""Compare first-arrival directions with SRP-PHAT estimates as an array moves past a doorway."""
import argparse
import json
import os
import time

import numpy as np

from diffractroom import C_SOUND, Auralizer, MicArray, Room
from scenes import MIC_Z, SRC_Z, door_grid, outdir

FS, BLOCK, WIN, SPEED = 16000, 320, 3200, 0.5          # Hz, samples, samples, m/s
SRC = (3.0, 9.0, SRC_Z)
X0, X1, Y = 1.0, 11.0, 4.0
F_LO, F_HI = 300.0, 2500.0                             # SRP-PHAT band (Hz)


def srp_phat(x, mics, grid, sound_speed=C_SOUND):
    """Azimuth (deg) of the largest steered response power of x [M, N] over the azimuth grid (deg)."""
    X = np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)
    f = np.fft.rfftfreq(x.shape[1], 1 / FS)
    band = (f >= F_LO) & (f <= F_HI)
    X, f = X[:, band], f[band]
    u = np.stack([np.cos(np.radians(grid)), np.sin(np.radians(grid))], 1)          # [A, 2]
    p = 0.0
    for i in range(len(mics)):
        for j in range(i + 1, len(mics)):
            c = X[i] * np.conj(X[j])
            c = c / (np.abs(c) + 1e-12)
            tau = (u @ (mics[i, :2] - mics[j, :2])) / sound_speed
            p = p + np.real(np.exp(-2j * np.pi * f[None, :] * tau[:, None]) @ c)
    return grid[int(np.argmax(p))]


def main(device=None, interpolate=False):
    room = Room(door_grid(), cell=0.2, height=2.5, xi=18.0, preset="fast", device=device)
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(FS * 2)
    n_blocks = int(round((X1 - X0) / SPEED * FS / BLOCK))
    xs = X0 + SPEED * np.arange(n_blocks) * BLOCK / FS
    route = [MicArray.square((x, Y, MIC_Z)) for x in xs]
    aur = Auralizer(room, fs=FS, duration=0.1, tol=.025 if interpolate else .1, fmax=4000.,
                    interpolate=interpolate, cache=n_blocks if interpolate else 128)
    aur.add_source("noise", SRC, sig)
    grid = np.arange(0.0, 360.0, 1.0)
    t0 = time.time()
    if interpolate:
        aur.preload_route(route)
    rows, buf = [], []
    for b, (x, pose) in enumerate(zip(xs, route, strict=True)):
        mics = pose.positions
        aur.set_array(mics)
        buf.append(aur.step(BLOCK))
        if len(buf) * BLOCK == WIN:
            y = np.concatenate(buf, 1)
            buf = []
            lab = aur.labels()["noise"]
            r = dict(t=b * BLOCK / FS, x=x, label=float(lab["azimuth"]),
                     srp=float(srp_phat(y, mics, grid, room.sound_speed)),
                     level=float(10 * np.log10(np.mean(y ** 2) + 1e-30)),
                     los=bool(room.line_of_sight(SRC, (x, Y, MIC_Z))))
            rows.append(r)
            print("t %4.1f s, x %5.2f m, %-12s first sound from %3.0f deg, SRP-PHAT %3.0f deg, level %5.1f dB "
                  "(%d response sets, %.0f s)" % (r["t"], x, "in sight:" if r["los"] else "out of sight:", r["label"],
                                                  r["srp"], r["level"], aur.computed, time.time() - t0), flush=True)
    el = time.time() - t0
    az_lab, az_est = np.array([r["label"] for r in rows]), np.array([r["srp"] for r in rows])
    los = np.array([r["los"] for r in rows])
    err = np.abs((az_est - az_lab + 180) % 360 - 180)
    print("%.2f s of signal in %.2f s; %d response sets; direction of the first sound within 10 deg in %d of %d "
          "windows (%d of %d out of sight)" % (n_blocks * BLOCK / FS, el, aur.computed, np.sum(err <= 10), len(err),
                                              np.sum((err <= 10) & ~los), np.sum(~los)))
    path = os.path.join(outdir(), "moving_array_interpolated.json" if interpolate else "moving_array.json")
    json.dump(dict(seconds=el, response_sets=aur.computed, rows=rows), open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", nargs="?")
    parser.add_argument("--interpolate", action="store_true", help="preload and interpolate the array trajectory")
    main(**vars(parser.parse_args()))
