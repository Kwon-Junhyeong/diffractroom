"""Compare early sound levels and silent array counts across diffraction orders."""
import json
import os
import sys

import numpy as np

from diffractroom import MicArray, Room
from scenes import outdir

FS, DURATION, FMIN, FMAX, XI = 8000, 0.08, 200.0, 1500.0, 18.0
W_BEFORE, W_AFTER, EXTRA = 1.5e-3, 10e-3, 4.5          # Window (s) and excess length (m)
SETS = ("image sources", "+ single diffraction", "+ double diffraction, UTD", "engine")
SILENT = -100.0                     # dB relative to the full response


def path_sets(parts, parts_utd):
    """Impulse responses of the four path sets of one array."""
    spec, d1 = parts["spec"], parts["d1"]
    engine = spec + d1 + parts["d2"] + parts["d3"] + parts["d4"]
    return dict(zip(SETS, (spec, spec + d1, spec + d1 + parts_utd["d2"], engine)))


def main():
    n_plans = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rows = []
    for seed in range(707, 707 + n_plans):
        room = Room.random(seed, xi=XI, preset="fast")
        room_utd = Room.random(seed, xi=XI, preset="fast", double_diffraction="utd")
        rng = np.random.default_rng(seed)
        src = room.random_source(rng)
        for c in room.random_points(src, 3, rng, line_of_sight=False):
            centre = tuple(c)
            fa = room.first_arrival(src, centre)
            if fa is None:
                continue
            arr = MicArray.square(centre)
            kw = dict(fs=FS, duration=DURATION, fmin=FMIN, fmax=FMAX, lmax=fa["length"] + EXTRA, components=True)
            h = path_sets(room.rir(src, arr, **kw), room_utd.rir(src, arr, **kw))
            i0, i1 = (int(round((fa["delay"] + dt) * FS)) for dt in (-W_BEFORE, W_AFTER))
            level = {k: float(10 * np.log10(np.sum(v[:, i0:i1] ** 2) + 1e-30)) for k, v in h.items()}
            rel = {k: level[k] - level["engine"] for k in SETS}
            rows.append(dict(seed=seed, source=src.tolist(), centre=list(centre), first_arrival=fa, relative_db=rel))
            print("plan %d, array (%.1f, %.1f): first arrival %s, %.2f m, from %.0f deg; " % (
                seed, c[0], c[1], fa["kind"], fa["length"], fa["azimuth"])
                + ", ".join("%s %+.1f dB" % (k, rel[k]) for k in SETS[:-1]), flush=True)
    print("\n%d arrays out of sight; level of the window relative to the engine:" % len(rows))
    for k in SETS[:-1]:
        r = np.array([q["relative_db"][k] for q in rows])
        silent = r < SILENT
        e = np.abs(r[~silent])
        print("  %-26s silent at %d; at the others |difference| median %.1f dB, max %.1f dB" % (
            k, silent.sum(), np.median(e) if len(e) else np.nan, e.max() if len(e) else np.nan))
    path = os.path.join(outdir(), "ablation.json")
    json.dump(rows, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
