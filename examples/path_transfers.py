"""Measure the effect of the first diffraction at the left jamb on a four-microphone array."""

import numpy as np

from diffractroom import MicArray, Room, numba_available
from scenes import door_grid


def main():
    room = Room(door_grid(), device="cpu", btm_kernel="numba" if numba_available() else "torch")
    source = (4.5, 4.5, 1.4)
    array = MicArray.square((6.775, 7.6, .2))
    freqs = [250., 500., 750., 1000.]
    prepared = room.prepare(source, array, lmax=8.)
    paths = prepared.path_transfers(freqs)
    total = sum(p["transfer"] for p in paths)
    reference = prepared.transfer(freqs)
    np.testing.assert_allclose(total, reference, atol=1e-13, rtol=1e-12)

    jamb, = (p for p in paths if p["kind"] == "d1" and len(p["events"]) == 1
             and np.allclose(p["points"][0, 1, :2], (5.6, 6.)))
    rest = total - jamb["transfer"]
    change = 20 * np.log10(np.abs(total) / np.abs(rest))
    print("Level change when adding the jamb path (dB)")
    print("    Hz" + "".join(f"{'M' + str(i):>9}" for i in range(len(array))))
    for f, row in zip(freqs, change.T, strict=True):
        print(f"{f:6.0f}" + "".join(f"{v:+9.2f}" for v in row))


if __name__ == "__main__":
    main()
