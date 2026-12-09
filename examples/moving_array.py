"""A microphone array on a robot driving past a door, with a source in the next room (Auralizer).

The room of door_grid (12 m x 12 m, a wall at y = 6 m with a 1 m door): the source plays noise at (3, 9) m, the
array (four microphones, 0.2 m high) moves along y = 4 m from x = 1 m to 11 m at 0.5 m/s and sees the source through
the door only for x between 7.65 and 9.0 m. The signals are made block by block (20 ms) by Auralizer, which recomputes
the impulse responses whenever the array has moved 0.1 m. Every 0.2 s the script compares the direction of the first
sound (Auralizer.labels, from the geometry) with an SRP-PHAT estimate from the simulated signals and records both with
the level at the array.

usage: python examples/moving_array.py [device]   -> examples/output/moving_array.json
"""
import json
import os
import sys
import time

import numpy as np

from diffractroom import Auralizer, MicArray, Room
from scenes import MIC_Z, SRC_Z, door_grid, outdir

FS, BLOCK, WIN, SPEED = 16000, 320, 3200, 0.5          # sample rate, block (20 ms), analysis window (0.2 s), m/s
SRC = (3.0, 9.0, SRC_Z)
X0, X1, Y = 1.0, 11.0, 4.0
F_LO, F_HI = 300.0, 2500.0                             # SRP-PHAT band (below spatial aliasing of the array)


def srp_phat(x, mics, grid):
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
            tau = (u @ (mics[i, :2] - mics[j, :2])) / 343.0                           # [A]
            p = p + np.real(np.exp(-2j * np.pi * f[None, :] * tau[:, None]) @ c)
    return grid[int(np.argmax(p))]


def main(device=None):
    room = Room(door_grid(), cell=0.2, height=2.5, xi=18.0, preset="fast", device=device)
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(FS * 2)                                                 # looped
    aur = Auralizer(room, fs=FS, duration=0.1, tol=0.1, fmax=4000.0)
    n_blocks = int(round((X1 - X0) / SPEED * FS / BLOCK))
    grid = np.arange(0.0, 360.0, 1.0)
    t0 = time.time()
    rows, buf = [], []
    for b in range(n_blocks):
        x = X0 + SPEED * b * BLOCK / FS
        mics = MicArray.square((x, Y, MIC_Z)).positions
        aur.set_array(mics)
        if b == 0:
            aur.add_source("noise", SRC, sig)
        buf.append(aur.step(BLOCK))
        if len(buf) * BLOCK == WIN:
            y = np.concatenate(buf, 1)
            buf = []
            lab = aur.labels()["noise"]
            r = dict(t=b * BLOCK / FS, x=x, label=float(lab["azimuth"]), srp=float(srp_phat(y, mics, grid)),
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
    print("%.0f s of signal in %.0f s; %d response sets; direction of the first sound within 10 deg in %d of %d "
          "windows (%d of %d out of sight)" % (n_blocks * BLOCK / FS, el, aur.computed, np.sum(err <= 10), len(err),
                                              np.sum((err <= 10) & ~los), np.sum(~los)))
    path = os.path.join(outdir(), "moving_array.json")
    json.dump(dict(seconds=el, response_sets=aur.computed, rows=rows), open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
