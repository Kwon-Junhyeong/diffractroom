"""Compare model responses with the FDTD floor-plan benchmark.

The metrics cover level, SRP-PHAT azimuth, intermicrophone phase and silent arrays.
For other models, pass a transfer function to evaluate. See benchmark/README.md for the metric definitions.
"""
import argparse
import csv
import hashlib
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
    freq = f[sel]
    left, right = np.triu_indices(4, 1)
    delays = tau[left] - tau[right]
    selected = X[:, sel]
    cross = selected[left] * selected[right].conj()
    cross = cross / np.maximum(np.abs(cross), 1e-30)
    if len(freq) > 32:
        centre_hz = (freq.min() + freq.max()) / 2
        half = (freq.max() - freq.min()) / 2
        phase = 2j * np.pi * delays
        if half > 0 and np.max(np.abs(phase)) * half <= 3:
            # Expand about the band centre. The remainder is at most 3**31 / 31!.
            x = (freq - centre_hz) / half
            powers = np.vander(x, 31, increasing=True)
            moments = np.einsum("pf,fn->pn", cross, powers)
            value = moments[:, -1, None]
            for n in range(30, 0, -1):
                value = moments[:, n - 1, None] + value * (phase * half / n)
            scores = np.real(value * np.exp(phase * centre_hz)).sum(0)
            second, first = np.partition(scores, -2)[-2:]
            # Resolve near ties with the direct sum below.
            if first - second > 1e-10 * cross.size:
                return int(np.argmax(scores))
    out = np.zeros(360)
    for pair, delay in zip(cross, delays):
        out += np.real(pair[:, None] * np.exp(2j * np.pi * freq[:, None] * delay)).sum(0)
    return int(np.argmax(out))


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
    with np.load(os.path.join(bench_dir, "plans", "plan_%d.npz" % seed)) as z:
        return dict({k: z[k] for k in z.files}, seed=seed)


def _reference_id(*values):
    digest = hashlib.sha256()
    for value in values:
        a = np.asarray(value, dtype="<c16" if np.iscomplexobj(value) else "<f8")
        digest.update(f"{a.dtype.str}{a.shape}".encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def evaluate(bench_dir, transfer, splits=("val", "test"), walls=("rigid", "xi18"), plans=None, log=print,
             *, windows_ms=None):
    """Score a model on the benchmark, array by array.

    Parameters
    ----------
    bench_dir : str
        Folder of the benchmark files (manifest.csv, source.npz, plans/).
    transfer : callable
        transfer(plan, walls, array, freqs, lmax) returns complex responses of shape (4, F) relative
        to the free field at 1 m, with time dependence exp(j omega t). The plan dict includes the seed.
        walls is "rigid" or "xi18", array is 0 to 8, freqs is in Hz and lmax is the 3D path limit in metres.
    splits : sequence of str, optional
        Splits to evaluate (dev, val, test, deep-dev, deep-test, final).
    walls : sequence of str, optional
        Wall conditions, "rigid" and "xi18".
    plans : collection of int, optional
        Only these plan seeds. Each must occur in the selected splits.
    log : callable, optional
        Called with one line of text per plan and wall condition.
    windows_ms : sequence of float, optional
        Window ends in milliseconds after first arrival, up to 10 ms.
        All windows start 1.5 ms before arrival and use the same transfer.

    Returns
    -------
    list of dict
        One row per array and wall condition: "split", "plan", "walls", "array", "los", "first_kind",
        "az_fdtd_early", "az_model_early", "az_fdtd_win", "az_model_win" (SRP-PHAT azimuths, degrees; the model's
        None when it is silent in that window), "early_db" (model minus FDTD level at 200-1500 Hz in the
        early window, None when silent), "silent" (silent in the 10 ms window), "db" (level errors in the
        bands of BANDS, the last 200-1500 Hz; None when silent) and "ipd_deg" (error of the inter-microphone
        phase differences, degrees; None when silent). With windows_ms, each row
        describes one window. Its after_ms field gives the end time. The three
        early fields are omitted and all metrics use the specified window.
        active_channels counts non-silent channels. Direction and phase
        are only scored for complete arrays in this mode.

    Raises
    ------
    ValueError
        If a requested plan is missing, a split or wall condition is unknown,
        the transfer has the wrong shape, or the model or reference contains nonfinite values.
    """
    times = (("early", W_EARLY * 1000), ("win", W_AFTER * 1000))
    if windows_ms is not None:
        values = np.asarray(windows_ms)
        if (values.ndim != 1 or not len(values) or values.dtype.kind not in "fiu"
                or not np.all((values > 0) & (values <= W_AFTER * 1000)) or len(np.unique(values)) != len(values)):
            raise ValueError("windows_ms must contain distinct times in (0, 10] ms")
        times = [("win", float(ms)) for ms in values]
    missing = [n for n in ("manifest.csv", "source.npz", "plans") if not os.path.exists(os.path.join(bench_dir, n))]
    if missing:
        raise FileNotFoundError("%s has no %s: bench_dir is the folder of the benchmark data that holds manifest.csv, "
                                "source.npz and plans/, from benchmark.zip of doi:10.5281/zenodo.25121120 "
                                "(benchmark/README.md)" % (bench_dir, ", ".join(missing)))
    bad = sorted(set(walls) - {"rigid", "xi18"})
    if bad:
        raise ValueError("unknown wall condition(s) %s: use rigid and xi18" % ", ".join(bad))
    manifest = load_manifest(bench_dir)
    have = {r["split"] for r in manifest}
    bad = sorted(set(splits) - have)
    if bad:
        raise ValueError("unknown split(s) %s: the manifest has %s" % (", ".join(bad), ", ".join(sorted(have))))
    man = [r for r in manifest if r["split"] in splits]
    if plans is not None:
        plans = set(plans)
        absent = plans.difference(r["plan"] for r in man)
        if absent:
            raise ValueError(f"plans missing from the selected splits {tuple(splits)}: {sorted(absent)}")
        man = [r for r in man if r["plan"] in plans]
    if not man or not len(walls):
        raise ValueError("select at least one plan and one wall condition")
    if len(set(walls)) != len(walls):
        raise ValueError("select each wall condition only once")
    if len({(r["plan"], r["array"]) for r in man}) != len(man):
        raise ValueError("duplicate plan and array in the selected manifest rows")
    with np.load(os.path.join(bench_dir, "source.npz")) as src:
        f, Q = src["f"], src["Q"]
    if not (np.isfinite(f).all() and np.isfinite(Q).all()):
        raise ValueError("source.npz contains nonfinite frequencies or amplitudes")
    band = np.where((f >= F_LO) & (f <= F_HI))[0]
    fb = f[band]
    ftap = 0.5 - 0.5 * np.cos(np.pi * np.clip((fb - F_LO) / 80.0, 0, 1) * np.clip((F_HI - fb) / 150.0, 0, 1))
    taper = np.zeros(len(f))
    taper[band] = ftap
    rows = []
    for seed in sorted({r["plan"] for r in man}):
        plan = load_plan(bench_dir, seed)
        dt = 1.0 / float(plan["fs"])
        for w in walls:
            trace = plan["pressure_" + w].astype(float)
            if not np.isfinite(trace).all():
                raise ValueError(f"plan {seed} {w} contains nonfinite reference pressure")
            n = trace.shape[0]
            if windows_ms is not None:
                reference = _reference_id(f, Q, dt, plan["source"], plan["microphones"], plan["centres"],
                                          plan["occupancy"], plan["cell"], plan["height"], plan["xi"], trace)
            trace = np.fft.irfft(np.fft.rfft(trace, NFFT, axis=0) * taper[:, None], NFFT, axis=0)[:n]
            start = len(rows)
            for r in (r for r in man if r["plan"] == seed):
                a = r["array"]
                mics, centre = plan["microphones"][4 * a:4 * a + 4], plan["centres"][a]
                G = np.asarray(transfer(plan, w, a, fb, r["first_length_m"] + L_EXTRA))
                context = f"plan {seed} {w} array {a}"
                if G.shape != (4, len(fb)):
                    raise ValueError(f"{context} expected transfer shape (4, {len(fb)}), got {G.shape}")
                if not np.issubdtype(G.dtype, np.number) or not np.isfinite(G).all():
                    raise ValueError(f"{context} requires finite numeric transfer values")
                g = np.zeros((4, len(f)), complex)
                g[:, band] = G * ftap
                ym = np.fft.irfft(Q[None] * g, NFFT)[:, :n]
                if not np.isfinite(ym).all():
                    raise ValueError(f"{context} produced nonfinite pressure")
                base = dict(split=r["split"], plan=seed, walls=w, array=a, los=r["los"], first_kind=r["first_kind"])
                row = base
                for name, ms in times:
                    after = ms / 1000
                    if windows_ms is not None:
                        row = dict(base, after_ms=ms, reference=reference, t_first_s=r["t_first_s"],
                                   first_length_m=r["first_length_m"])
                    win = window(n, int((r["t_first_s"] - W_BEFORE) / dt), int((r["t_first_s"] + after) / dt))
                    Xf = np.stack([np.fft.rfft(trace[:, 4 * a + i] * win, NFFT) for i in range(4)])
                    Xm = np.stack([np.fft.rfft(ym[i] * win, NFFT) for i in range(4)])
                    active = int(np.count_nonzero(np.any(np.abs(Xm) > 1e-30, axis=1)))
                    silent = active == 0
                    if windows_ms is not None:
                        row["active_channels"] = active
                    spatial = active == 4 if windows_ms is not None else not silent
                    row["az_fdtd_" + name] = srp_az(Xf, f, mics[:, :2], centre)
                    row["az_model_" + name] = srp_az(Xm, f, mics[:, :2], centre) if spatial else None
                    if name == "early":
                        row["early_db"] = None if silent else band_db(Xm, f, BANDS[-1]) - band_db(Xf, f, BANDS[-1])
                    else:
                        row["silent"] = silent
                        row["db"] = None if silent else [band_db(Xm, f, b) - band_db(Xf, f, b) for b in BANDS]
                        row["ipd_deg"] = ipd_err(Xf, Xm, f) if spatial else None
                        rows.append(row)
            got = rows[start:]
            if windows_ms is not None:
                log(f"plan {seed} {w}: {len(got) // len(times)} arrays, {len(times)} windows")
            else:
                log("plan %d %s: " % (seed, w) + " ".join(
                    "%s %s" % ("L" if q["los"] else "N", "silent" if q["silent"] else "%+.2f" % q["db"][-1])
                    for q in got))
    return rows


def _window_summary(rows):
    groups = {}
    for r in rows:
        key = (r["split"], r["walls"], r["first_kind"], r["after_ms"])
        groups.setdefault(key, []).append(r)
    lines = []
    for (split, wall, kind, end), group in sorted(groups.items()):
        audible = [r for r in group if not r["silent"]]
        complete = [r for r in audible if r["active_channels"] == 4]
        prefix = (f"{split} {wall} {kind} +{end:g} ms: {len(group)} arrays, "
                  f"{len(group) - len(audible)} silent, {len(audible) - len(complete)} partial")
        if audible:
            db = np.abs([r["db"][-1] for r in audible])
            prefix += f", absolute level error median {np.median(db):.2f} dB, p90 {np.percentile(db, 90):.2f} dB"
        if complete:
            phase = np.median([r["ipd_deg"] for r in complete])
            prefix += f", median phase error {phase:.2f} deg"
        hits = sum(abs(wrap(r["az_model_win"] - r["az_fdtd_win"])) <= 5 for r in complete)
        prefix += f", direction within 5 deg {hits}/{len(group)}"
        lines.append(prefix)
    return "\n".join(lines)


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
        Custom windows are grouped by the first path at the array centre
        and the window end. Silent arrays count as missed directions.
    """
    if rows and "after_ms" in rows[0]:
        return _window_summary(rows)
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
                # Stored angles can carry roundoff from the conversion to degrees.
                within = np.count_nonzero(np.round(da, 12) <= 5)
                out.append("%-4s %-5s %-4s %3d arrays: silent %d; level |err| median %.2f p90 %.2f max %.2f dB, mean "
                           "%+.2f dB, > 3 dB %d, > 6 dB %d; early direction within 5 deg %d" % (
                               sp, w, part, len(sel), len(sel) - len(d), np.median(e), np.percentile(e, 90), e.max(),
                               d.mean(), np.sum(e > 3), np.sum(e > 6), within))
    return "\n".join(out)


def package_transfer(preset="fast", kinds=None, device=None, **params):
    """Build a transfer function for evaluate. Sum the selected path kinds or all by default.

    Selecting d5 enables shortest_fifth. Other parameters override the preset.
    """
    from diffractroom import MicArray, Room
    cache = {}
    extra = dict(params)
    if kinds is not None:
        if "d5" in kinds:
            if not extra.setdefault("shortest_fifth", True):
                raise ValueError("d5 requires shortest_fifth=True")
        elif not {"d2", "d3", "d4"} & set(kinds) and not extra.get("shortest_fifth"):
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
    """Parse a preset override."""
    if text.lower() in ("none", "null"):
        return None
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
    ap.add_argument("--windows-ms", type=float, nargs="+", metavar="MS",
                    help="window ends after first arrival in ms, up to 10")
    ap.add_argument("--out", help="write the rows to this JSON file")
    a = ap.parse_args()
    if any("=" not in s for s in a.set):
        ap.error("--set takes NAME=VALUE")
    params = {k: _value(v) for k, v in (s.split("=", 1) for s in a.set)}
    kinds = None if a.kinds is None else tuple(a.kinds.split(","))
    rows = evaluate(a.bench_dir, package_transfer(a.preset, kinds, a.device, **params),
                    splits=tuple(a.splits.split(",")), walls=tuple(a.walls.split(",")),
                    plans=None if a.plans is None else [int(p) for p in a.plans.split(",")], windows_ms=a.windows_ms)
    print(summary(rows))
    if a.out:
        json.dump(dict(preset=a.preset, kinds=kinds or "all", params=params, bands=BANDS, rows=rows),
                  open(a.out, "w"), indent=1)
        print("saved", a.out)


if __name__ == "__main__":
    main()
