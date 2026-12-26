"""Compare arrival times and peak responses across the shadow boundary of a corner."""
import math
import time

import numpy as np

from diffractroom import MicArray, Model, Room
from scenes import MIC_Z, SRC_Z, corner_grid

FS, DURATION, FMAX = 16000, 0.05, 4000.0


def first_arrivals(room, src, mic):
    """(first arrival of any path, first arrival of an image source) in ms."""
    p = room.paths(src, mic)
    dz = mic[2] - src[2]
    spec = min((math.hypot(lg.length, dz) for lg in p["spec"]), default=math.inf)
    return Model.first_length(src, mic, p) / room.sound_speed * 1e3, spec / room.sound_speed * 1e3


def main():
    room = Room(corner_grid(), cell=0.2, height=2.5, preset="fast")
    src = np.array([8.3, 4.7, SRC_Z])
    names = ["in view", "shadow boundary", "deep shadow"]
    arrays = [MicArray.square((4.8, y, MIC_Z)) for y in (3.2, 6.4, 9.2)]
    t0 = time.time()
    irs = room.rir(src, arrays, fs=FS, duration=DURATION, fmax=FMAX, components=True)
    print("impulse responses of %d arrays in %.1f s (%s)" % (len(arrays), time.time() - t0, room.model.device))

    peak0 = np.max(np.abs(sum(irs[0].values())[0]))
    for name, ir, arr in zip(names, irs, arrays):
        full = sum(ir.values())[0]
        t_all, t_ism = first_arrivals(room, src, arr.positions[0])
        peak_all = 20 * np.log10(max(np.max(np.abs(full)), 1e-12) / peak0)
        peak_ism = np.max(np.abs(ir["spec"][0]))
        print("%-16s first sound %.1f ms, first image source %.1f ms; peak %+.0f dB, image sources alone %s" % (
            name, t_all, t_ism, peak_all, "%+.0f dB" % (20 * np.log10(peak_ism / peak0)) if peak_ism > 0 else "none"))


if __name__ == "__main__":
    main()
