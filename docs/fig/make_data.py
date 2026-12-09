"""Data of the figures in docs/fig from the results of the examples (examples/results, and the field of
wave_snapshot.py in examples/output) and, given its path, from the comparison with the measured responses of the
meeting room and the hallway (measured_coupled_rooms/cmp_accurate_xi0_w0.1.json in paper.zip of the data set of the
paper, doi:10.5281/zenodo.25019241: "accurate", rigid walls 0.1 m thick)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "examples", "output")
RESULTS = os.path.join(HERE, "..", "..", "examples", "results")


def wrap(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def measured_path(path):
    """measured_path.dat: along the line (x, m), for the loudspeaker in the meeting room (room) and the one in the
    hallway (hall), the measured early level, those of the engine and of image sources alone after their gains (silent:
    -300), the measured direction after the engine's orientation, the engine's direction and 1 where the position is
    out of sight. One gain and one orientation per model, fitted at the positions in view with sound over all four
    loudspeakers; levels relative to the largest measured early level of the two loudspeakers."""
    r = json.load(open(path))
    rows = [q for d in r["sources"].values() for q in d["rows"]]
    nlos = np.array([q["first_extra_m"] > 0.005 for q in rows])
    fit = {}
    for name, pre in (("eng", "model_"), ("ism", "model_ism_")):
        me = np.array([q[pre + "early_db"] for q in rows])
        ma = np.array([q[pre + "early_az"] for q in rows])
        se = np.array([q["meas_early_db"] for q in rows])
        sa = np.array([q["meas_early_az"] for q in rows])
        los = ~nlos & (me > -200)
        fit[name] = (np.median(me[los] - se[los]), np.median(wrap(sa[los] - ma[los])))
    groups = {"room": "roomToHallway_srcRoom_noLOS", "hall": "roomToHallway_srcHallway_noLOS"}
    ref = max(max(q["meas_early_db"] for q in r["sources"][s]["rows"]) for s in groups.values())
    cols, head = [], []
    for g, s in groups.items():
        q = sorted(r["sources"][s]["rows"], key=lambda q: q["x"])
        ism = np.array([v["model_ism_early_db"] for v in q])
        cols += [np.array([v["x"] for v in q]),
                 np.array([v["meas_early_db"] for v in q]) - ref,
                 np.array([v["model_early_db"] for v in q]) - fit["eng"][0] - ref,
                 np.where(ism > -200, ism - fit["ism"][0] - ref, -300.0),
                 wrap(np.array([v["meas_early_az"] for v in q]) - fit["eng"][1]),
                 wrap(np.array([v["model_early_az"] for v in q])),
                 np.array([v["first_extra_m"] > 0.005 for v in q]).astype(float)]
        head += [c + "_" + g for c in ("x", "meas", "eng", "ism", "measaz", "engaz", "out")]
    with open(os.path.join(HERE, "measured_path.dat"), "w") as f:
        f.write(" ".join(head) + "\n")
        for i in range(len(cols[0])):
            f.write(" ".join("%.3f" % c[i] for c in cols) + "\n")


def moving_array():
    rows = json.load(open(os.path.join(RESULTS, "moving_array.json")))["rows"]
    with open(os.path.join(HERE, "moving_array.dat"), "w") as f:
        f.write("x label srp level\n")
        for r in rows:
            f.write("%.2f %.2f %.1f %.2f\n" % (r["x"], r["label"], r["srp"], r["level"]))


def wave_snapshot(t_ms=28.0, fc=700.0, gamma=0.4, px_per_m=150):
    """wave_snapshot_field.png and wave_snapshot_field_dark.png: the pressure of a pulse (spectrum f^2 exp(-(f/fc)^2),
    tapered to zero over the top 30 % of the band) t_ms after it left the source, image sources alone left of the
    source and all paths right of it, times the length of the first path (the spreading of the first sound removed)
    and compressed as sign(p) |p / p0|^gamma, with p0 the 99.5th percentile of |p| of all paths; the plan from 0 to its
    width and height at px_per_m. wave_snapshot_plan.tex: the size of the plan, the walls as rectangles (macro
    \\snapwalls) and the source."""
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image
    from scipy import ndimage
    parts = sorted(f for f in os.listdir(OUT) if f.startswith("wave_snapshot_") and f.endswith(".npz"))
    files = ["wave_snapshot.npz"] if os.path.exists(os.path.join(OUT, "wave_snapshot.npz")) else parts
    if not files:
        raise SystemExit("no field: run examples/wave_snapshot.py first")
    ds = [np.load(os.path.join(OUT, f)) for f in files]
    d = ds[0]
    pts, first = np.concatenate([q["pts"] for q in ds]), np.concatenate([q["first"] for q in ds])
    G = {k: np.concatenate([q[k] for q in ds]) for k in ("all", "spec")}
    occ, cell, src, step, xs, ys = d["occ"], float(d["cell"]), d["source"], float(d["step"]), d["xs"], d["ys"]
    f = d["freqs"]
    taper = np.clip((f[-1] - f) / (0.3 * f[-1]), 0, 1)                # to zero at the top of the band:
    S = f ** 2 * np.exp(-(f / fc) ** 2) * np.sin(np.pi / 2 * taper) ** 2  # no ringing from the cut
    S = S / S.sum()
    ix = np.rint((pts[:, 0] - xs[0]) / step).astype(int)
    iy = np.rint((pts[:, 1] - ys[0]) / step).astype(int)
    if len(set(zip(ix.tolist(), iy.tolist()))) != len(pts):
        raise SystemExit("repeated points: remove stale parts from examples/output")
    W, H = occ.shape[1] * cell, occ.shape[0] * cell
    gx = (np.arange(int(round(W * px_per_m))) + 0.5) / px_per_m
    gy = (np.arange(int(round(H * px_per_m))) + 0.5) / px_per_m
    field = {}
    for k in ("all", "spec"):
        p = np.real((G[k] * S[None]) @ np.exp(2j * np.pi * f * t_ms * 1e-3)) * first
        img = np.full((len(ys), len(xs)), np.nan)
        img[iy, ix] = p
        near = ndimage.distance_transform_edt(np.isnan(img), return_distances=False, return_indices=True)
        img = img[tuple(near)]                                  # walls take the nearest free value, drawn over later
        cy, cx = np.meshgrid((gy - ys[0]) / step, (gx - xs[0]) / step, indexing="ij")
        field[k] = ndimage.map_coordinates(img, [cy, cx], order=3, mode="nearest", prefilter=False)   # no ringing
    p0 = np.percentile(np.abs(field["all"]), 99.5)
    p = np.where(gx[None, :] < src[0], field["spec"], field["all"])
    v = np.clip(np.sign(p) * (np.abs(p) / p0) ** gamma, -1, 1)
    maps = {"": ["#13294b", "#3f6ea8", "#ffffff", "#e8833a", "#8a3b0c"],
            "_dark": ["#a9cbf5", "#3f6ea8", "#0d1117", "#e8833a", "#ffcf9e"]}
    for tag, colors in maps.items():
        rgb = LinearSegmentedColormap.from_list("p", colors)((v + 1) / 2)[::-1, :, :3]
        Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(os.path.join(HERE, "wave_snapshot_field%s.png" % tag))
    with open(os.path.join(HERE, "wave_snapshot_plan.tex"), "w") as out:
        out.write("\\def\\snapW{%.2f}\\def\\snapH{%.2f}\\def\\snapsrcx{%.2f}\\def\\snapsrcy{%.2f}\n"
                  % (W, H, src[0], src[1]))
        out.write("\\newcommand{\\snapwalls}{\\fill\n")              # one path: no seams between the rectangles
        for j in range(occ.shape[0]):
            i = 0
            while i < occ.shape[1]:
                if occ[j, i]:
                    k = i
                    while k < occ.shape[1] and occ[j, k]:
                        k += 1
                    out.write("  (%.1f,%.1f) rectangle (%.1f,%.1f)\n" % (i * cell, j * cell, k * cell, (j + 1) * cell))
                    i = k
                else:
                    i += 1
        out.write("  ;}\n")
    print("wave snapshot: %d points from %d files, t = %.1f ms, p0 = %.3g" % (len(pts), len(files), t_ms, p0))


if __name__ == "__main__":
    moving_array()
    wave_snapshot()
    if len(sys.argv) > 1:
        measured_path(sys.argv[1])
