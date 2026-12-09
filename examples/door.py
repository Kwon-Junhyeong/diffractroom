"""A door in a 0.2 m wall: sound reaches the next room through the door and around its jambs.

Two rooms (12 m x 6 m each, 2.5 m high) share a 0.2 m wall with a 1.0 m door. Walls, floor and ceiling absorb
(xi = 18, random-incidence absorption 0.32). The source is in the lower room; three arrays stand in the upper room:
in view through the door, behind the left jamb (reached only by diffraction at the two corners of the jamb) and far
to the right. For the first microphone of each array it prints the early energy of the diffracted paths and of the
image sources relative to all paths (the impulse responses include the diffuse tail).

usage: python examples/door.py
"""
import time

import numpy as np

from diffractroom import MicArray, Room, random_incidence_absorption
from scenes import MIC_Z, SRC_Z, door_grid

FS, DURATION, FMAX, XI = 16000, 0.25, 2000.0, 18.0


def main():
    room = Room(door_grid(), cell=0.2, height=2.5, xi=XI, preset="fast")
    print("walls %d, corners %d, absorption %.2f, device %s" % (len(room.walls), len(room.corners),
                                                               random_incidence_absorption(XI), room.model.device))
    src = np.array([4.5, 4.5, SRC_Z])
    t0 = time.time()
    for name, x in (("through the door", 7.0), ("behind the jamb", 3.0), ("far side", 10.4)):
        arr = MicArray.square((x, 7.6, MIC_Z))
        ir = room.rir(src, arr, fs=FS, duration=DURATION, fmax=FMAX, tail=True, components=True)
        e_all = np.sum(sum(v for k, v in ir.items() if k != "tail")[0] ** 2)
        e_d = np.sum(sum(v for k, v in ir.items() if k.startswith("d"))[0] ** 2)
        e_s = np.sum(ir["spec"][0] ** 2)
        spec = "%.1f dB" % (10 * np.log10(e_s / e_all)) if e_s > 0 else "none"
        print("%-17s line of sight %-5s; early energy relative to all paths: diffracted paths %.1f dB, image sources %s"
              " (%.0f s)" % (name, room.line_of_sight(src, arr.centre), 10 * np.log10(e_d / e_all), spec,
                             time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
