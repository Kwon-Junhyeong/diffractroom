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
spec = importlib.util.spec_from_file_location("compare", os.path.join(os.path.dirname(PATH), "compare.py"))
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)

FS, N = 8000, 1600
SRC = np.array([1.5, 1.6, 1.4])


def free_field(mics, f):
    L = np.linalg.norm(mics - SRC, axis=1)
    return np.exp(-2j * np.pi * f[None] * L[:, None] / ev.C) / L[:, None]


def test_floor_ceiling_override():
    assert ev._value("None") is None
    assert ev._value("null") is None
    assert type(ev._value("0")) is int
    assert ev._value("false") is False


def test_srp_five_degree_boundary():
    xy = .03 * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
    f = np.array([300., 500., 900., 1200.])
    angles = []
    for deg in range(360):
        theta = np.radians(deg)
        delay = -(xy @ [np.cos(theta), np.sin(theta)]) / ev.C
        pressure = np.exp(-2j * np.pi * delay[:, None] * f)
        angles.append(ev.srp_az(pressure, f, xy, np.zeros(2)))
    np.testing.assert_array_equal(angles, np.arange(360))
    assert np.all(np.abs(ev.wrap(np.roll(angles, -5) - angles)) <= 5)


@pytest.mark.parametrize("size", [.04, .4])
def test_srp_matches_direct_sum(size):
    rng = np.random.default_rng(123)
    xy = np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]]) * size
    f = rng.uniform(200., 1500., 183)
    theta = np.deg2rad(np.arange(360))
    tau = -xy @ np.array([np.cos(theta), np.sin(theta)]) / ev.C
    for _ in range(8):
        X = np.exp(1j * rng.uniform(-np.pi, np.pi, (4, len(f))))
        field = (X[:, :, None] * np.exp(2j * np.pi * f[:, None] * tau[:, None, :])).sum(0)
        assert ev.srp_az(X, f, xy, np.zeros(2)) == np.argmax(np.linalg.norm(field, axis=0))
    assert ev.srp_az(np.zeros_like(X), f, xy, np.zeros(2)) == 0


def test_paired_windows(tmp_path, monkeypatch, capsys):
    bench = fake_bench(tmp_path)
    opts = dict(splits=("val",), walls=("rigid",), windows_ms=(3, 10))
    full = ev.evaluate(bench, lambda p, w, a, f, lm: free_field(p["microphones"][4 * a:4 * a + 4], f), **opts)
    other = [dict(r, az_model_win=r["az_fdtd_win"], db=[0.] * 6) for r in full]
    base = [dict(r) for r in other]
    other[0].update(active_channels=1, ipd_deg=None, az_model_win=None, db=[-2.] * 6)
    other[2].update(active_channels=0, ipd_deg=None, az_model_win=None, db=None, silent=True)
    names = []
    for name, rows in (("a", base), ("b", other[::-1])):
        path = tmp_path / name
        path.write_text(json.dumps(dict(rows=rows, bands=ev.BANDS)), encoding="utf-8")
        names.append(str(path))
    monkeypatch.setattr(sys, "argv", ["compare.py", *names])
    paired.main()
    report = capsys.readouterr().out
    assert "candidate: 1 silent, 1 partial, 0/2 within 5 deg" in report
    assert "percentage points): -100.00" in report
    assert "level error (dB): +2.00 (1 array, 1 plan)" in report
    assert "Phase error (deg): no pairs" in report
    assert "2 arrays, 1 plan) [" not in report


def test_paired_plans_and_reference(tmp_path):
    bench = fake_bench(tmp_path)
    opts = dict(splits=("val",), walls=("rigid",), windows_ms=(3,))
    def transfer(plan, w, a, f, lm):
        return free_field(plan["microphones"][4 * a:4 * a + 4], f)

    a, b = ev.evaluate(bench, transfer, **opts)
    rows = [dict(a, az_fdtd_win=0, az_model_win=355), dict(b, plan=8, az_fdtd_win=0, az_model_win=354)]
    base = dict(bands=ev.BANDS, rows=rows)
    new = dict(base, rows=[dict(r, az_model_win=0) for r in rows])
    report = paired.compare(base, new)
    assert "percentage points): +50.00 (2 arrays, 2 plans) [+0.00, +100.00]" in report
    assert paired.compare(base, dict(new, rows=new["rows"][::-1])) == report
    for change in (dict(after_ms=5), dict(los=False), dict(reference="other"), dict(az_fdtd_win=1),
                   dict(first_kind="d1"), dict(first_length_m=1.), dict(az_model_win=None),
                   dict(active_channels=3), dict(db=[np.nan] * 6), dict(ipd_deg=-1)):
        with pytest.raises(ValueError):
            paired.compare(base, dict(base, rows=[dict(rows[0], **change), rows[1]]))
    for bad in (rows[:1], rows + [rows[0]], []):
        with pytest.raises(ValueError):
            paired.compare(base, dict(base, rows=bad))
    plan = ev.load_plan(bench, 7)
    plan["source"][0] += 0.01
    np.savez(tmp_path / "plans" / "plan_7.npz", **plan)
    assert ev.evaluate(bench, transfer, **opts)[0]["reference"] != a["reference"]


def test_summary_at_five_degrees():
    row = dict(split="test", walls="rigid", los=False, silent=False, db=[0.], az_model_early=205.)
    rows = [dict(row, az_fdtd_early=angle) for angle in (210.00000000000003, 210.001)]
    assert ev.summary(rows).endswith("within 5 deg 1")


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
        assert r["az_model_early"] == r["az_fdtd_early"] and abs(r["early_db"]) < 0.01
    assert "2 arrays: silent 0; level |err| median 0.00" in ev.summary(rows)


def test_requested_plans_and_walls(tmp_path):
    bench = fake_bench(tmp_path)

    def unused(*args):
        pytest.fail("invalid selection reached the model")

    with pytest.raises(ValueError, match="selected splits.*8"):
        ev.evaluate(bench, unused, splits=("val",), plans=(7, 8))
    with pytest.raises(ValueError, match="at least one plan"):
        ev.evaluate(bench, unused, splits=("val",), plans=())
    with pytest.raises(ValueError, match="wall condition only once"):
        ev.evaluate(bench, unused, splits=("val",), walls=("rigid", "rigid"))
    manifest = tmp_path / "manifest.csv"
    data = manifest.read_text()
    manifest.write_text(data + data.splitlines(True)[1].replace("val,", "test,"))
    with pytest.raises(ValueError, match="duplicate plan and array"):
        ev.evaluate(bench, unused)


def test_window_sweep_partial_array(tmp_path):
    bench = fake_bench(tmp_path)

    def transfer(plan, walls, a, f, lmax):
        h = free_field(plan["microphones"][4 * a:4 * a + 4], f)
        h[a + 1:] = 0
        return h

    rows = ev.evaluate(bench, transfer, splits=("val",), walls=("rigid",), windows_ms=(3,))
    assert [r["active_channels"] for r in rows] == [1, 2]
    assert all(not r["silent"] and r["db"] is not None for r in rows)
    assert all(r["az_model_win"] is None and r["ipd_deg"] is None for r in rows)
    assert "0 silent, 2 partial, absolute level" in ev.summary(rows)
    assert "direction within 5 deg 0/2" in ev.summary(rows)


def test_window_sweep_reuses_transfers(tmp_path):
    bench = fake_bench(tmp_path)
    calls = []

    def transfer(plan, walls, a, f, lmax):
        calls.append(a)
        return free_field(plan["microphones"][4 * a:4 * a + 4], f) * (a == 0)

    options = dict(splits=("val",), walls=("rigid",))
    rows = ev.evaluate(bench, transfer, **options, windows_ms=(3, 5, 10))
    assert calls == [0, 1]
    assert [r["after_ms"] for r in rows] == [3, 5, 10] * 2
    assert all(r["silent"] and r["ipd_deg"] is None for r in rows[3:])
    base = ev.evaluate(bench, transfer, **options)[0]
    assert rows[0]["db"][-1] == base["early_db"]
    assert rows[0]["az_model_win"] == base["az_model_early"]
    assert rows[2]["db"] == base["db"] and rows[2]["ipd_deg"] == base["ipd_deg"]
    assert "direct +3 ms: 2 arrays, 1 silent" in ev.summary(rows)
    assert "within 5 deg 1/2" in ev.summary(rows)
    for invalid in ([], [3, 3], [11], [np.nan], [0], [True], "3", [[5]]):
        with pytest.raises(ValueError, match="windows_ms"):
            ev.evaluate(bench, transfer, **options, windows_ms=invalid)


def test_delayed_arrival_reduces_early_level(tmp_path):
    def delayed(plan, walls, a, f, lmax):
        response = free_field(plan["microphones"][4 * a:4 * a + 4], f)
        return response * np.exp(-2j * np.pi * f * 0.005)

    rows = ev.evaluate(fake_bench(tmp_path), delayed, splits=("val",), walls=("rigid",))
    for row in rows:
        assert row["early_db"] < -20
        assert abs(row["db"][-1]) < 1


def test_level_scales_with_pressure_in_both_windows(tmp_path):
    def attenuated(plan, walls, a, f, lmax):
        return 0.5 * free_field(plan["microphones"][4 * a:4 * a + 4], f)

    rows = ev.evaluate(fake_bench(tmp_path), attenuated, splits=("val",), walls=("rigid",))
    for row in rows:
        np.testing.assert_allclose([row["early_db"], row["db"][-1]], 20 * np.log10(0.5), atol=0.01)


def test_fifth_order_component(tmp_path):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="shortest_fifth"):
        ev.package_transfer(kinds=("d5",), shortest_fifth=False)
    transfer = ev.package_transfer(kinds=("d5",), device="cpu")
    rows = ev.evaluate(fake_bench(tmp_path), transfer, splits=("val",), walls=("rigid",), log=lambda line: None)
    assert len(rows) == 2 and all(r["silent"] for r in rows)


def test_silent_model_and_input_checks(tmp_path):
    bench = fake_bench(tmp_path)
    rows = ev.evaluate(bench, lambda plan, walls, a, f, lmax: np.zeros((4, len(f)), complex), splits=("val",),
                       walls=("rigid",), log=lambda line: None)
    assert all(r["silent"] and r["db"] is None and r["az_model_early"] is None for r in rows)
    assert all(r["early_db"] is None for r in rows)
    assert "2 arrays: silent 2" in ev.summary(rows)
    with pytest.raises(FileNotFoundError):
        ev.evaluate(os.path.join(bench, "plans"), None)
    for kw in (dict(walls=("xi_18",)), dict(splits=("tset",))):
        with pytest.raises(ValueError):
            ev.evaluate(bench, None, **kw)


@pytest.mark.parametrize("shape,value", [
    ((), 0.), ((1,), 0.), ((4,), np.nan), ((4,), np.inf), ((4,), "invalid"),
])
def test_invalid_transfer_is_not_silence(tmp_path, shape, value):
    def transfer(plan, walls, array, freqs, lmax):
        return np.full((*shape, len(freqs)), value)

    with pytest.raises(ValueError, match="plan 7 rigid array 0"):
        ev.evaluate(fake_bench(tmp_path), transfer, splits=("val",), walls=("rigid",))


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
            "--sweep", "100", "200", "5", "--blocks", "3", "2", "--repeat", "2", "--channel-batch", "4"]
    monkeypatch.setattr(sys, "argv", args)
    benchmark.main()
    report = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert report["freqs"] == [100., 200., 5]
    assert report["numba_available"] == benchmark.numba_available()
    assert report["search"] == ("numba" if report["numba"] else "python")
    row, = report["runs"]
    assert np.shape(row["microphones"]) == (4, 3)
    assert row["channel_batch"] == 4
    assert row["first_arrival_s"] > 0 and row["paths_warmup_s"] > 0
    assert len(row["paths_samples_s"]) == 2
    assert 0 < row["paths_s"] == np.median(row["paths_samples_s"])
    assert [r["block_size"] for r in row["blocks"]] == [None, 3, 2]
    for block in row["blocks"]:
        times = [sample["seconds"] for sample in block["samples"]]
        assert len(times) == 2 and 0 < block["transfer_s"] == np.median(times)
        assert block["warmup"]["seconds"] > 0
        for sample in [block["warmup"], *block["samples"]]:
            assert sample["channel_batches"] >= 1
            assert sample["peak_cuda_bytes"] is None and sample["extra_cuda_bytes"] is None
            assert sample["threads_before"]["torch"] > 0 and sample["threads_after"]["torch"] > 0
            for key in ("transforms", "btm_blocks", "btm3_blocks", "integration"):
                assert sample[key] == block["warmup"][key]
    for options in (["--sweep", ".1", ".9", "5"], ["--blocks", "2"], ["--channel-batch", "1"],
                    ["--sweep", "200", "100", "5"],
                    ["--sweep", "100", "200", "5", "--blocks", "5"],
                    ["--sweep", "100", "200", "5", "--channel-batch", "0"]):
        monkeypatch.setattr(sys, "argv", ["benchmark.py", *options])
        with pytest.raises(SystemExit, match="2"):
            benchmark.main()
