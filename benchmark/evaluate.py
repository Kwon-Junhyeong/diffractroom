"""Evaluate a room acoustics model on the FDTD floor-plan benchmark.

The benchmark holds 3D FDTD simulations of random floor plans (12 m x 12 m windows of `floorplan.random_floorplan`,
0.2 m cells, 2.5 m high, rigid and xi = 18): per plan one source 1.4 m high and nine square arrays of four
microphones 0.2 m high, most of them out of sight of the source (see benchmark/README.md for the files).

A model is compared through its transfer functions G(f) from the source to the microphones, referenced to the free
field at 1 m (a direct path of length L gives exp(-jkL) / L, time convention exp(jwt)), on the frequencies it is
given. Its signal is the inverse FFT of Q G, Q being the spectrum of the FDTD source (source.npz), band-limited to
100-1700 Hz with tapered edges; the FDTD signals are filtered with the same taper, so that both are band-limited
alike before the windows. Model and FDTD signals are windowed from 1.5 ms before the first arrival (manifest column
t_first_s) to 3 ms ("early") and 10 ms after it. Per array:
- level: model - FDTD (dB) of the 10 ms window, 200-1500 Hz, summed over the four microphones (and in five bands);
- direction: SRP-PHAT azimuth (200-1500 Hz) of model and FDTD in the early window;
- phase: magnitude-weighted median error of the inter-microphone phase differences (10 ms window);
- silent: the model signal is zero in the 10 ms window, that is, the model has no path up to lmax (the band-limited
  signal of any path reaches into the window, even of one that arrives after it).
The FDTD source has to be included this way: the FDTD signals themselves are not impulse responses.

usage:
  python evaluate.py bench_dir [--preset fast] [--set name=value ...] [--kinds spec,d1] [--splits val,test]
                     [--walls rigid,xi18] [--plans 1001,1002] [--device cuda] [--out result.json]
      evaluates this package (--set: a parameter of the preset, e.g. fourth_order=true; --kinds: only these path
      kinds, e.g. "spec" for image sources alone, default all);
  from evaluate import evaluate; evaluate(bench_dir, transfer)
      evaluates any model: transfer(plan, walls, array, freqs, lmax) -> G [4, F] complex, where plan is the dict of
      the plan file (plus "seed"), walls "rigid" or "xi18", array 0-8, lmax the path length (3D, m) the reference
      evaluation keeps (first arrival + 4.5 m; a model may ignore it).
"""
import argparse
import csv
import json
import math
import os

import numpy as np

C = 343.0
F_LO, F_HI, L_EXTRA = 100.0, 1700.0, 4.5
W_BEFORE, W_EARLY, W_AFTER = 1.5e-3, 3e-3, 10e-3
BANDS = [(200, 350), (350, 600), (600, 900), (900, 1200), (1200, 1500), (200, 1500)]
NFFT = 1 << 15


def window(n, i0, i1):
    """Rectangular window [i0, i1) with raised-cosine ramps over 10 % of its length at both ends."""
    w = np.zeros(n)
    i0, i1 = max(i0, 0), min(i1, n)
    r = max(int(0.1 * (i1 - i0)), 1)
    w[i0:i1] = 1
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    w[i0:i0 + r] *= ramp
    w[i1 - r:i1] *= ramp[::-1]
    return w


def srp_az(X, f, mic_xy, centre, band=(200, 1500)):
    """SRP-PHAT azimuth (degrees, 1 degree grid) of the spectra X [4, F] of a planar array."""
    sel = (f >= band[0]) & (f <= band[1])
    th = np.radians(np.arange(360))
    rel = mic_xy - centre
    tau = -(rel[:, 0, None] * np.cos(th) + rel[:, 1, None] * np.sin(th)) / C
    out = np.zeros(360)
    for i in range(4):
        for j in range(i + 1, 4):
            cross = X[i, sel] * np.conj(X[j, sel])
            cross = cross / np.maximum(np.abs(cross), 1e-30)
            out += np.real(cross[:, None] * np.exp(2j * np.pi * f[sel, None] * (tau[i] - tau[j])[None])).sum(0)
    return float(np.degrees(th[int(np.argmax(out))]))


def ipd_err(Xa, Xb, f, band=(200, 1500)):
    """Magnitude-weighted median error (degrees) of the inter-microphone phase differences of Xb against Xa."""
    sel = (f >= band[0]) & (f <= band[1])
    errs, wts = [], []
    for i in range(4):
        for j in range(i + 1, 4):
            ca, cb = Xa[i, sel] * np.conj(Xa[j, sel]), Xb[i, sel] * np.conj(Xb[j, sel])
            errs.append(np.degrees(np.abs(np.angle(ca * np.conj(cb)))))
            wts.append(np.abs(ca))
    e, w = np.concatenate(errs), np.concatenate(wts)
    o = np.argsort(e)
    return float(e[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.5)])


def band_db(X, f, band):
    sel = (f >= band[0]) & (f <= band[1])
    return 10 * np.log10(np.sum(np.abs(X[:, sel]) ** 2) + 1e-30)


def wrap(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def load_manifest(bench_dir):
    with open(os.path.join(bench_dir, "manifest.csv")) as fh:
        return [dict(r, plan=int(r["plan"]), array=int(r["array"]), los=r["los"] == "1",
                     first_length_m=float(r["first_length_m"]), t_first_s=float(r["t_first_s"]))
                for r in csv.DictReader(fh)]


def load_plan(bench_dir, seed):
    z = np.load(os.path.join(bench_dir, "plans", "plan_%d.npz" % seed))
    return dict({k: z[k] for k in z.files}, seed=seed)


def evaluate(bench_dir, transfer, splits=("val", "test"), walls=("rigid", "xi18"), plans=None, log=print):
    """Score a model on the benchmark, array by array.

    Parameters
    ----------
    bench_dir : str
        Folder of the benchmark files (manifest.csv, source.npz, plans/).
    transfer : callable
        transfer(plan, walls, array, freqs, lmax) -> complex G of shape (4, F): the transfer functions of the model
        from the source to the four microphones of the array, relative to the free field 1 m from the source (module
        docstring). plan is the dict of the plan file plus "seed", walls "rigid" or "xi18", array 0-8, freqs in Hz,
        lmax the path length (3D, m) the reference evaluation keeps.
    splits : sequence of str, optional
        Splits to evaluate (dev, val, test, deep-dev, deep-test, final).
    walls : sequence of str, optional
        Wall conditions, "rigid" and "xi18".
    plans : collection of int, optional
        Only these plan seeds.
    log : callable, optional
        Called with one line of text per plan and wall condition.

    Returns
    -------
    list of dict
        One row per array and wall condition: "split", "plan", "walls", "array", "los", "first_kind",
        "az_fdtd_early", "az_model_early", "az_fdtd_win", "az_model_win" (SRP-PHAT azimuths, degrees; the model's
        None when it is silent in that window), "silent" (silent in the 10 ms window), "db" (level model - FDTD in
        the bands of BANDS, the last 200-1500 Hz; None when silent) and "ipd_deg" (error of the inter-microphone
        phase differences, degrees; None when silent).
    """
    missing = [n for n in ("manifest.csv", "source.npz", "plans") if not os.path.exists(os.path.join(bench_dir, n))]
    if missing:
        raise FileNotFoundError("%s has no %s: bench_dir is the folder of the benchmark data that holds manifest.csv, "
                                "source.npz and plans/, from benchmark.zip of doi:10.5281/zenodo.25019241 "
                                "(benchmark/README.md)" % (bench_dir, ", ".join(missing)))
    bad = sorted(set(walls) - {"rigid", "xi18"})
    if bad:
        raise ValueError("unknown wall condition(s) %s: use rigid and xi18" % ", ".join(bad))
    have = {r["split"] for r in load_manifest(bench_dir)}
    bad = sorted(set(splits) - have)
    if bad:
        raise ValueError("unknown split(s) %s: the manifest has %s" % (", ".join(bad), ", ".join(sorted(have))))
    src = np.load(os.path.join(bench_dir, "source.npz"))
    f, Q = src["f"], src["Q"]
    band = np.where((f >= F_LO) & (f <= F_HI))[0]
    fb = f[band]
    ftap = 0.5 - 0.5 * np.cos(np.pi * np.clip((fb - F_LO) / 80.0, 0, 1) * np.clip((F_HI - fb) / 150.0, 0, 1))
    taper = np.zeros(len(f))
    taper[band] = ftap
    man = [r for r in load_manifest(bench_dir) if r["split"] in splits and (plans is None or r["plan"] in plans)]
    rows = []
    for seed in sorted({r["plan"] for r in man}):
        plan = load_plan(bench_dir, seed)
        dt = 1.0 / float(plan["fs"])
        for w in walls:
            trace = plan["pressure_" + w].astype(float)
            n = trace.shape[0]
            # the same band taper as the model, applied before the windows
            trace = np.fft.irfft(np.fft.rfft(trace, NFFT, axis=0) * taper[:, None], NFFT, axis=0)[:n]
            for r in (r for r in man if r["plan"] == seed):
                a = r["array"]
                mics, centre = plan["microphones"][4 * a:4 * a + 4], plan["centres"][a]
                G = np.asarray(transfer(plan, w, a, fb, r["first_length_m"] + L_EXTRA))
                g = np.zeros((4, len(f)), complex)
                g[:, band] = G * ftap
                ym = np.fft.irfft(Q[None] * g, NFFT)[:, :n]
                row = dict(split=r["split"], plan=seed, walls=w, array=a, los=r["los"], first_kind=r["first_kind"])
                for name, after in (("early", W_EARLY), ("win", W_AFTER)):
                    win = window(n, int((r["t_first_s"] - W_BEFORE) / dt), int((r["t_first_s"] + after) / dt))
                    Xf = np.stack([np.fft.rfft(trace[:, 4 * a + i] * win, NFFT) for i in range(4)])
                    Xm = np.stack([np.fft.rfft(ym[i] * win, NFFT) for i in range(4)])
                    silent = not np.any(np.abs(Xm) > 1e-30)
                    row["az_fdtd_" + name] = srp_az(Xf, f, mics[:, :2], centre)
                    row["az_model_" + name] = None if silent else srp_az(Xm, f, mics[:, :2], centre)
                    if name == "win":
                        row["silent"] = silent
                        row["db"] = None if silent else [band_db(Xm, f, b) - band_db(Xf, f, b) for b in BANDS]
                        row["ipd_deg"] = None if silent else ipd_err(Xf, Xm, f)
                rows.append(row)
            got = [q for q in rows if q["plan"] == seed and q["walls"] == w]
            log("plan %d %s: " % (seed, w) + " ".join(
                "%s %s" % ("L" if q["los"] else "N", "silent" if q["silent"] else "%+.2f" % q["db"][-1])
                for q in got))
    return rows


def summary(rows):
    """Summary of the rows of `evaluate` per split and wall condition.

    Parameters
    ----------
    rows : list of dict
        Rows returned by `evaluate`.

    Returns
    -------
    str
        One line per split, wall condition and sight (NLOS, LOS): number of arrays and of silent ones and, unless
        all are silent, absolute level error at 200-1500 Hz (median, 90th percentile, maximum), signed mean, arrays
        off by more than 3 and 6 dB, and early directions within 5 degrees.
    """
    out = []
    for sp in sorted({r["split"] for r in rows}):
        for w in sorted({r["walls"] for r in rows}):
            for part, want in (("NLOS", False), ("LOS", True)):
                sel = [r for r in rows if r["split"] == sp and r["walls"] == w and r["los"] == want]
                if not sel:
                    continue
                d = np.array([r["db"][-1] for r in sel if not r["silent"]])
                if not len(d):
                    out.append("%-4s %-5s %-4s %3d arrays: silent %d" % (sp, w, part, len(sel), len(sel)))
                    continue
                e = np.abs(d)
                da = np.array([abs(wrap(r["az_model_early"] - r["az_fdtd_early"])) for r in sel
                               if r["az_model_early"] is not None])
                out.append("%-4s %-5s %-4s %3d arrays: silent %d; level |err| median %.2f p90 %.2f max %.2f dB, mean "
                           "%+.2f dB, > 3 dB %d, > 6 dB %d; early direction within 5 deg %d" % (
                               sp, w, part, len(sel), len(sel) - len(d), np.median(e), np.percentile(e, 90), e.max(),
                               d.mean(), np.sum(e > 3), np.sum(e > 6), np.sum(da <= 5)))
    return "\n".join(out)


def package_transfer(preset="fast", kinds=None, device=None, **params):
    """transfer function of this package for evaluate(): the sum of all path kinds, or only of the kinds given (if
    they hold no double, third- or fourth-order diffraction, the BTM terms are not computed); params override
    parameters of the preset (e.g. fourth_order=True)."""
    from diffractroom import MicArray, Room
    cache = {}
    extra = dict(params)
    if kinds is not None and not {"d2", "d3", "d4"} & set(kinds):
        extra.setdefault("double_diffraction", "utd")

    def transfer(plan, walls, array, freqs, lmax):
        key = (plan["seed"], walls)
        if key not in cache:
            cache.clear()
            cache[key] = Room(plan["occupancy"], cell=float(plan["cell"]), height=float(plan["height"]),
                              xi=None if walls == "rigid" else float(plan["xi"]), preset=preset, device=device,
                              **extra)
        mics = MicArray(plan["microphones"][4 * array:4 * array + 4])
        parts = cache[key].transfer(plan["source"], mics, freqs, lmax=lmax, components=True)
        return sum(parts.values()) if kinds is None else sum(parts[k] for k in kinds)
    return transfer


def _value(text):
    """Parameter value from the command line: true / false, a number or a string."""
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main():
    ap = argparse.ArgumentParser(description="Evaluate this package on the FDTD floor-plan benchmark (see the module "
                                             "docstring for the measures and for evaluating another model).")
    ap.add_argument("bench_dir", help="folder of the benchmark data: manifest.csv, source.npz and plans/")
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="a parameter of the preset, e.g. fourth_order=true (repeatable)")
    ap.add_argument("--kinds", help="only these path kinds, e.g. spec for image sources alone (default all)")
    ap.add_argument("--splits", default="val,test", help="splits to evaluate (default val,test)")
    ap.add_argument("--walls", default="rigid,xi18", help="wall conditions (default rigid,xi18)")
    ap.add_argument("--plans", help="only these plan seeds, e.g. 1001,1002")
    ap.add_argument("--device", help="torch device, e.g. cuda")
    ap.add_argument("--out", help="write the rows to this JSON file")
    a = ap.parse_args()
    if any("=" not in s for s in a.set):
        ap.error("--set takes NAME=VALUE")
    params = {k: _value(v) for k, v in (s.split("=", 1) for s in a.set)}
    kinds = None if a.kinds is None else tuple(a.kinds.split(","))
    rows = evaluate(a.bench_dir, package_transfer(a.preset, kinds, a.device, **params),
                    splits=tuple(a.splits.split(",")), walls=tuple(a.walls.split(",")),
                    plans=None if a.plans is None else [int(p) for p in a.plans.split(",")])
    print(summary(rows))
    if a.out:
        json.dump(dict(preset=a.preset, kinds=kinds or "all", params=params, bands=BANDS, rows=rows),
                  open(a.out, "w"), indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
