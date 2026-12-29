"""Compare two saved benchmark runs with matching time windows."""
import argparse
import json
import math
from collections import defaultdict

import numpy as np


def _finite(x):
    return isinstance(x, (int, float, np.number)) and not isinstance(x, (bool, complex)) and math.isfinite(x)


def _index(run):
    rows = {}
    for r in run["rows"]:
        if not all(k in r for k in ("after_ms", "reference", "active_channels")):
            raise ValueError("save both runs with --windows-ms and the same version of evaluate.py")
        key = (r["split"], r["plan"], r["walls"], r["array"], r["after_ms"])
        if key in rows:
            raise ValueError(f"duplicate benchmark row {key}")
        n = r["active_channels"]
        db, phase, angle = r["db"], r["ipd_deg"], r["az_model_win"]
        if not (type(n) is int and 0 <= n <= 4 and r["silent"] is (n == 0)
                and _finite(r["after_ms"]) and 0 < r["after_ms"] <= 10
                and _finite(r["az_fdtd_win"]) and 0 <= r["az_fdtd_win"] < 360
                and r["reference"] and _finite(r["first_length_m"]) and _finite(r["t_first_s"])):
            raise ValueError(f"invalid window or channel data at {key}")
        if n == 0 and db is not None or n > 0 and not (
                isinstance(db, list) and len(db) == len(run["bands"]) and all(map(_finite, db))):
            raise ValueError(f"invalid level data at {key}")
        if n < 4 and (phase is not None or angle is not None) or n == 4 and not (
                _finite(angle) and 0 <= angle < 360 and _finite(phase) and 0 <= phase <= 180):
            raise ValueError(f"invalid spatial data at {key}")
        rows[key] = r
    if not rows:
        raise ValueError("no benchmark rows to compare")
    return rows


def _hit(row):
    if row["active_channels"] < 4:
        return 0
    error = (row["az_model_win"] - row["az_fdtd_win"] + 180) % 360 - 180
    return int(abs(error) <= 5)


def _estimate(pairs, metric):
    changes = defaultdict(list)
    for a, b in pairs:
        changes[a["plan"]].append(metric(b) - metric(a))
    if not changes:
        return "no pairs"
    total, count = np.array([(sum(v), len(v)) for v in changes.values()]).T
    n = int(count.sum())
    result = f"{total.sum() / n:+.2f} ({n} array{'s' if n > 1 else ''}, {len(total)} plan{'s' if len(total) > 1 else ''})"
    if len(total) >= 2:
        draw = np.random.default_rng(0).integers(len(total), size=(2000, len(total)))
        delta = total[draw].sum(axis=1) / count[draw].sum(axis=1)
        lo, hi = np.percentile(delta, [2.5, 97.5])
        result += f" [{lo:+.2f}, {hi:+.2f}]"
    return result


def compare(baseline, candidate):
    """Return paired mean changes and 95% plan bootstrap intervals, candidate minus baseline."""
    bands = baseline["bands"]
    if not bands or bands != candidate["bands"] or list(bands[-1]) != [200, 1500]:
        raise ValueError("expected matching bands ending in 200 to 1500 Hz")
    left, right = _index(baseline), _index(candidate)
    if left.keys() != right.keys():
        raise ValueError(f"unmatched benchmark row {next(iter(left.keys() ^ right.keys()))}")
    groups = defaultdict(list)
    for key in sorted(left):
        a, b = left[key], right[key]
        if any(a[k] != b[k] for k in ("reference", "first_length_m", "t_first_s", "first_kind", "los", "az_fdtd_win")):
            raise ValueError(f"different reference data at {key}")
        groups[a["split"], a["walls"], a["first_kind"], a["after_ms"]].append((a, b))
    lines = ["Candidate minus baseline, mean change [95% interval by plan]"]
    for (split, wall, kind, ms), pairs in sorted(groups.items()):
        audible = [(a, b) for a, b in pairs if not (a["silent"] or b["silent"])]
        full = [(a, b) for a, b in audible if a["active_channels"] == b["active_channels"] == 4]
        lines.append(f"{split} {wall} {kind} +{ms:g} ms")
        for label, rows in zip(("baseline", "candidate"), zip(*pairs)):
            silent = sum(r["silent"] for r in rows)
            partial = sum(0 < r["active_channels"] < 4 for r in rows)
            lines.append(f"  {label}: {silent} silent, {partial} partial, {sum(map(_hit, rows))}/{len(rows)} within 5 deg")
        lines.append("  Direction within 5 deg (percentage points): " + _estimate(pairs, lambda r: 100 * _hit(r)))
        lines.append("  Absolute level error (dB): " + _estimate(audible, lambda r: abs(r["db"][-1])))
        lines.append("  Phase error (deg): " + _estimate(full, lambda r: r["ipd_deg"]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="JSON output of evaluate.py --windows-ms")
    parser.add_argument("candidate", help="JSON output for the same arrays and windows")
    args = parser.parse_args()
    try:
        with open(args.baseline, encoding="utf-8") as left, open(args.candidate, encoding="utf-8") as right:
            print(compare(json.load(left), json.load(right)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
