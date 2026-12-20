"""Check the benchmark metrics against a free-field reference."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark", "evaluate.py")
if not os.path.exists(PATH):
    pytest.skip("benchmark/evaluate.py is not in this copy", allow_module_level=True)
spec = importlib.util.spec_from_file_location("evaluate", PATH)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

FS, N = 8000, 1600
SRC = np.array([1.5, 1.6, 1.4])


def free_field(mics, f):
    L = np.linalg.norm(mics - SRC, axis=1)
    return np.exp(-2j * np.pi * f[None] * L[:, None] / ev.C) / L[:, None]


def fake_bench(tmp_path):
    f = np.fft.rfftfreq(ev.NFFT, 1.0 / FS)
    Q = np.exp(-(f / 1000.0) ** 2)
    centres = np.array([[4.0, 4.5], [2.5, 4.8]])
    d = 0.0667 / 2
    mics = np.array([[cx + sx * d, cy + sy * d, 0.2] for cx, cy in centres
                     for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    trace = np.fft.irfft(Q[None] * free_field(mics, f), ev.NFFT)[:, :N].T
    occ = np.ones((32, 32), np.uint8)                                 # 6 m x 6 m inside
    occ[1:31, 1:31] = 0
    os.makedirs(tmp_path / "plans")
    np.savez(tmp_path / "plans" / "plan_7.npz", fs=FS, pressure_rigid=trace, microphones=mics, centres=centres,
             source=SRC, occupancy=occ, cell=0.2, height=2.5, xi=18.0)
    np.savez(tmp_path / "source.npz", f=f, Q=Q)
    with open(tmp_path / "manifest.csv", "w") as fh:
        fh.write("split,plan,array,los,first_length_m,t_first_s,first_kind\n")
        for a, c in enumerate(centres):
            L = float(np.linalg.norm(np.r_[c, 0.2] - SRC))
            fh.write("val,7,%d,1,%.4f,%.6f,direct\n" % (a, L, L / ev.C))
    return str(tmp_path)


def test_free_field_model_scores_no_error(tmp_path):
    bench = fake_bench(tmp_path)
    rows = ev.evaluate(bench, lambda plan, walls, a, f, lmax: free_field(plan["microphones"][4 * a:4 * a + 4], f),
                       splits=("val",), walls=("rigid",), log=lambda line: None)
    assert len(rows) == 2
    for r in rows:
        assert not r["silent"] and np.max(np.abs(r["db"])) < 0.01 and r["ipd_deg"] < 0.1
        assert r["az_model_early"] == r["az_fdtd_early"]
    assert "2 arrays: silent 0; level |err| median 0.00" in ev.summary(rows)


def test_silent_model_and_input_checks(tmp_path):
    bench = fake_bench(tmp_path)
    rows = ev.evaluate(bench, lambda plan, walls, a, f, lmax: np.zeros((4, len(f)), complex), splits=("val",),
                       walls=("rigid",), log=lambda line: None)
    assert all(r["silent"] and r["db"] is None and r["az_model_early"] is None for r in rows)
    assert "2 arrays: silent 2" in ev.summary(rows)
    with pytest.raises(FileNotFoundError):
        ev.evaluate(os.path.join(bench, "plans"), None)
    for kw in (dict(walls=("xi_18",)), dict(splits=("tset",))):
        with pytest.raises(ValueError):
            ev.evaluate(bench, None, **kw)


def test_command_line_on_the_package(tmp_path, monkeypatch, capsys):
    bench = fake_bench(tmp_path)
    out = str(tmp_path / "rows.json")
    monkeypatch.setattr(sys, "argv", ["evaluate.py", bench, "--kinds", "spec", "--splits", "val", "--walls", "rigid",
                                      "--out", out])
    ev.main()
    with open(out) as fh:
        rows = json.load(fh)["rows"]
    assert len(rows) == 2 and not any(r["silent"] for r in rows)
    assert "2 arrays: silent 0" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--help"])
    with pytest.raises(SystemExit) as stop:
        ev.main()
    assert stop.value.code == 0


def test_frequency_sweep(tmp_path, monkeypatch):
    from pathlib import Path

    pytest.importorskip("torch")
    folder = Path(__file__).resolve().parents[1] / "examples"
    if not (folder / "benchmark.py").exists():
        pytest.skip("examples are unavailable")
    monkeypatch.syspath_prepend(str(folder))
    from examples import benchmark

    monkeypatch.setattr(benchmark, "outdir", lambda: str(tmp_path))
    args = ["benchmark.py", "--device", "cpu", "--arrays", "1", "--seeds", "202", "--presets", "fast",
            "--sweep", "100", "200", "5", "--blocks", "3", "2", "--repeat", "2"]
    monkeypatch.setattr(sys, "argv", args)
    benchmark.main()
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert report["freqs"] == [100., 200., 5]
    row, = report["runs"]
    assert np.shape(row["microphones"]) == (4, 3)
    assert [r["block_size"] for r in row["blocks"]] == [None, 3, 2]
    for block in row["blocks"]:
        times = [sample["seconds"] for sample in block["samples"]]
        assert len(times) == 2 and 0 < block["transfer_s"] == np.median(times)
        assert all(s["peak_cuda_bytes"] is None for s in block["samples"])
    for options in (["--blocks", "2"], ["--sweep", "200", "100", "5"], ["--sweep", "100", "200", "5", "--blocks", "5"]):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", *options])
        with pytest.raises(SystemExit, match="2"):
            benchmark.main()
