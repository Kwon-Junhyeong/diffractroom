"""File input, microphone channels and geometric first arrivals."""
import csv

import numpy as np
import pytest
from scipy.io import wavfile

from diffractroom import Room, xi_from_absorption
from diffractroom.__main__ import main


@pytest.mark.parametrize("options", [[], ["--absorption", ".25", "--tail", "--seed", "71", "--lmax", "3",
                                          "--channel-batch", "2", "--fmin", "0"]])
def test_wav_channels_and_decay(tmp_path, options):
    plan = tmp_path / "room.pgm"
    plan.write_bytes(b"P5\n12 10\n255\n" + bytes([255]) * 120)
    args = [str(plan), "--cell", "0.5", "--source", "1", "2", "1", "--device", "cpu",
            "--mic", "3", "2", "1", "--mic", "2", "2", "1", "--duration", "0.02", "--fmax", "2000", *options]
    impulse = tmp_path / "response.wav"
    main([*args, "--fs", "8000", "-o", str(impulse)])
    fs, h = wavfile.read(impulse)
    assert fs == 8000 and h.shape == (160, 2) and h.dtype == np.float32
    assert np.argmax(abs(h[:, 0])) > np.argmax(abs(h[:, 1]))
    if options:
        reference = Room.from_image(plan, .5, xi=xi_from_absorption(.25), device="cpu")
        poses = [(3, 2, 1), (2, 2, 1)]
        opts = dict(fs=fs, duration=.02, fmax=2000, fmin=0, lmax=3)
        direct = reference.rirs([(1, 2, 1)], poses, **opts)[0]
        assert np.max(abs(h - direct.T)) > 1e-6

    source, output = tmp_path / "signal.wav", tmp_path / "microphones.wav"
    wavfile.write(source, fs, np.array([0, 16384, 0], dtype=np.int16))
    main([*args, "--signal", str(source), "-o", str(output)])
    rate, y = wavfile.read(output)
    assert rate == fs and y.shape == (162, 2)
    np.testing.assert_allclose(y, np.pad(.5 * h, ((1, 1), (0, 0))), atol=1e-7)
    with pytest.raises(SystemExit):
        main([*args, "-o", str(output)])
    np.testing.assert_array_equal(wavfile.read(output)[1], y)


def test_seeded_responses_in_source_order(tmp_path):
    plan = tmp_path / "room.pgm"
    plan.write_bytes(b"P5\n12 10\n255\n" + bytes([255]) * 120)
    outputs = [tmp_path / "left.wav", tmp_path / "right.WAV"]
    main([str(plan), "--cell", ".5", "--device", "cpu", "--fs", "8000", "--duration", ".02",
          "--source", "1", "2", "1", "--source", "4", "2", "1",
          "--mic", "3", "2", "1", "--mic", "2", "2", "1", "--channel-batch", "2",
          "--absorption", ".25", "--tail", "--seed", "71", "--lmax", "3", "--fmax", "2000",
          "-o", str(outputs[0]), "--output", str(outputs[1])])
    room = Room.from_image(plan, .5, xi=xi_from_absorption(.25), device="cpu")
    expected = room.rirs([(1, 2, 1), (4, 2, 1)], [(3, 2, 1), (2, 2, 1)], fs=8000, duration=.02,
                         channel_batch=2, tail=True, seed=71, lmax=3, fmax=2000)
    for path, response in zip(outputs, expected):
        fs, audio = wavfile.read(path)
        assert fs == 8000 and audio.dtype == np.float32
        np.testing.assert_array_equal(audio, response.T.astype(np.float32))


def test_write_each_response_before_computing_next(tmp_path, monkeypatch, capsys):
    plan = tmp_path / "room.pgm"
    plan.write_bytes(b"P5\n12 10\n255\n" + bytes([255]) * 120)
    first, second = tmp_path / "a.wav", tmp_path / "b.wav"

    def responses(self, sources, receivers, **options):
        yield np.array([[0.], [-1.5], [1e-60]])
        np.testing.assert_array_equal(wavfile.read(first)[1], [[0, -1.5, 0]])
        yield np.zeros((3, 1))

    monkeypatch.setattr(Room, "iter_rirs", responses)
    main([str(plan), "--cell", ".5", "--device", "cpu",
          "--source", "1", "2", "1", "--source", "4", "2", "1",
          "--mic", "3", "2", "1", "--mic", "2", "2", "1", "--mic", "5", "2", "1",
          "-o", str(first), "-o", str(second)])
    a, b = capsys.readouterr().out.split(str(second))
    assert "Channels 1, 3 are silent" in a and a.count("--arrivals") == 1
    assert "Peak amplitude 1.5 exceeds full scale" in a
    assert "All channels are silent" in b and b.count("--arrivals") == 1
    assert "Peak amplitude" not in b


@pytest.mark.parametrize("extra, error", [
    ([], "one --output per --source"),
    (["-o", "b.wav", "-o", "c.wav"], "one --output per --source"),
    (["-o", "b.png"], "--output must be a .wav file"),
    (["-o", "sub/../a.wav"], "duplicate output path"),
    (["-o", "existing.wav"], "already exists"),
    (["-o", "missing/b.wav"], "output directory"),
    (["-o", "b.wav", "--signal", "x.wav", "--signal", "y.wav"], "exactly one --output"),
])
def test_check_all_outputs_before_loading_plan(tmp_path, monkeypatch, capsys, extra, error):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    existing = tmp_path / "existing.wav"
    existing.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        main(["missing.pgm", "--cell", ".5", "--source", "1", "2", "1", "--source", "4", "2", "1",
              "--mic", "3", "2", "1", "--preview", "plan.png", "-o", "a.wav", *extra])
    assert error in capsys.readouterr().err
    assert existing.read_bytes() == b"keep"
    assert not (tmp_path / "a.wav").exists() and not (tmp_path / "plan.png").exists()


def test_grid_info_rotated_image_and_ros_map(tmp_path, capsys):
    image = tmp_path / "floor.pgm"
    image.write_bytes(b"P5\n12 8\n255\n" + bytes([255]) * 96)
    geom = ["--grid-info", "--source", "1", "-1", "1", "--mic", "1", "2", "1"]
    main([str(image), "--origin", "2", "-2", "--yaw", str(np.pi / 2), "--cell", ".5", *geom])
    report = capsys.readouterr().out
    assert "Grid yaw 1.5708 rad" in report and "direct 3.000 m" in report
    plan = tmp_path / "floor.yaml"
    plan.write_text(f"image: floor.pgm\nresolution: 0.5\norigin: [2, -2, {np.pi / 2}]\n")
    main([str(plan), *geom])
    assert capsys.readouterr().out == report
    with pytest.raises(SystemExit):
        main([str(plan), "--yaw", "0", *geom])
    assert "already defines its yaw" in capsys.readouterr().err


def test_grid_info_reports_closed_doorway(tmp_path, capsys):
    free = np.ones((12, 16), np.uint8)
    free[:, 7:9] = 0
    free[5:7, 7:9] = 1
    (tmp_path / "plan.pgm").write_bytes(b"P5\n16 12\n255\n" + (255 * free).tobytes())
    plan = tmp_path / "map.yaml"
    plan.write_text("image: plan.pgm\nresolution: 0.25\norigin: [-2, 1.5, 0]\n")
    with pytest.warns(UserWarning, match="split 1 floor region"):
        main([str(plan), "--grid-info", "--cell", ".5"])
    report = capsys.readouterr().out
    assert "10.75 m^2 input, 9 m^2 fitted (16.28% lost)" in report
    assert "Connected floor regions 2" in report
    main([str(plan), "--grid-info", "--max-cell", ".5"])
    report = capsys.readouterr().out
    assert "Grid spacing 0.25 m" in report and "0.00% lost" in report
    assert "Connected floor regions 1" in report
    with pytest.warns(UserWarning, match="split 1 floor region"):
        main([str(plan), "--grid-info", "--cell", ".5", "--source", "-1", "3", "1", "--source", ".35", "3", "1"])
    report = capsys.readouterr().out
    assert "Source 1 connected floor area  input 10.75 m^2  fitted 4.5 m^2" in report
    assert "Source 2 connected floor area  input 10.75 m^2  fitted outside free space" in report
    points = ["--source", "-1", "3", "1", "--mic", "1", "3", "1", "--mic", ".35", "3", "1"]
    with pytest.warns(UserWarning, match="split 1 floor region"):
        main([str(plan), "--grid-info", "--cell", ".5", *points])
    report = capsys.readouterr().out
    assert "Source 1 -> mic 1  input direct 2.000 m  fitted no path" in report
    assert "Source 1 -> mic 2  input direct 1.350 m  fitted mic outside free space" in report
    main([str(plan), "--grid-info", "--cell", ".5", "--keep-connected", *points])
    report = capsys.readouterr().out
    assert "Grid spacing 0.5 m" in report and "Connected floor regions 1" in report
    assert "input direct 2.000 m  fitted direct 2.000 m" in report
    assert "input direct 1.350 m  fitted direct 1.350 m" in report
    main([str(plan), "--grid-info", "--max-cell", ".5", *points])
    report = capsys.readouterr().out
    assert "input direct 2.000 m  fitted direct 2.000 m" in report
    assert "change" not in report


def test_grid_info_reports_clearance_per_route(tmp_path, capsys):
    image = np.full((12, 16), 255, np.uint8)
    image[:, 6:8] = 0
    (tmp_path / "plan.pgm").write_bytes(b"P5\n16 12\n255\n" + image.tobytes())
    plan = tmp_path / "map.yaml"
    plan.write_text("image: plan.pgm\nresolution: 0.25\norigin: [-2, 0, 0]\n")
    args = [str(plan), "--grid-info", "--cell", ".5", "--keep-route", "-1.5", "1", "-1", "2",
            "--keep-route", ".25", ".5", ".5", "1", ".5", "2"]
    main([*args, "--route-radius", ".3", "--route-radius", ".1"])
    report = capsys.readouterr().out
    assert "Route 1 minimum clearance  input 0.5 m  fitted 0.5 m  radius 0.3 m" in report
    assert "Route 2 minimum clearance  input 0.25 m  fitted 0.25 m  radius 0.1 m" in report
    main([*args, "--route-radius", ".2"])
    assert capsys.readouterr().out.count("radius 0.2 m") == 2
    with pytest.raises(SystemExit):
        main([*args, "--route-radius", ".25"])
    assert "intersects a wall" in capsys.readouterr().err


def test_grid_info_chooses_largest_common_cell(tmp_path, capsys):
    image = np.full((12, 16), 255, np.uint8)
    image[-5, 7] = 0
    (tmp_path / "plan.pgm").write_bytes(b"P5\n16 12\n255\n" + image.tobytes())
    plan = tmp_path / "map.yaml"
    plan.write_text("image: plan.pgm\nresolution: 0.25\norigin: [-2, 1.5, 0]\n")
    args = [str(plan), "--grid-info", "--cell", ".25", "--cell", ".5"]
    path = ["--keep-route", "-1", "2.375", "1", "2.375", "--route-radius", ".1"]
    main([*args, *path])
    assert "Grid spacing 0.5 m" in capsys.readouterr().out
    main([*args, *path, "--keep-route", "1", "2.875", "-1", "2.875"])
    assert "Grid spacing 0.25 m" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(args)
    assert "multiple --cell" in capsys.readouterr().err


@pytest.mark.parametrize("options", [
    ["--keep-route", "1", "2", "3"],
    ["--keep-route", "1", "2", "3", "nan"],
    ["--route-radius", ".1"],
    ["--keep-route", "1", "2", "3", "4", "--route-radius", ".1", "--route-radius", ".2"],
])
def test_invalid_route_options(options, capsys):
    with pytest.raises(SystemExit):
        main(["map.yaml", "--cell", ".5", "--grid-info", *options])
    message = capsys.readouterr().err.split("error: ")[-1]
    assert "--keep-route" in message or "--route-radius" in message


@pytest.mark.parametrize("speed", [343., 346.98])
def test_grid_info_detour_with_one_connected_region(tmp_path, capsys, speed):
    free = np.ones((12, 16), np.uint8)
    free[2:, 6:8] = 0
    free[5:7, 6:8] = 1
    (tmp_path / "plan.pgm").write_bytes(b"P5\n16 12\n255\n" + (255 * free).tobytes())
    plan = tmp_path / "map.yaml"
    plan.write_text("image: plan.pgm\nresolution: 0.25\norigin: [0, 0, 0]\n")
    main([str(plan), "--grid-info", "--cell", ".5", "--source", "1", "1.5", "1",
          "--mic", "2.5", "1.5", "2", "--sound-speed", str(speed)])
    report = capsys.readouterr().out
    assert "Connected floor regions 1" in report
    length = np.hypot(.5 + 2 * np.hypot(1., .5), 1.)
    delta = length - np.hypot(1.5, 1.)
    assert f"input direct 1.803 m  fitted 2 bends {length:.3f} m" in report
    assert f"change {delta:+.3f} m ({1000 * delta / speed:+.3f} ms)" in report
    main([str(plan), "--grid-info", "--cell", ".5", "--source", "1", "1.5", "1",
          "--mic", "2.5", "1.5", "2", "--max-detour", "0"])
    assert "input direct 1.803 m  fitted direct 1.803 m" in capsys.readouterr().out


@pytest.mark.parametrize("scale", [["--width", "4"], ["--cell", ".25"]])
def test_grid_info_image_preserves_scale_and_origin(tmp_path, capsys, scale):
    plan = tmp_path / "floor.pgm"
    plan.write_bytes(b"P5\n16 12\n255\n" + bytes([255]) * 192)
    main([str(plan), "--grid-info", *scale, "--origin", "-3", "-6", "--max-cell", ".5",
          "--source", "-2", "-5", "1", "--mic", "0", "-5", "1"])
    assert "input direct 2.000 m  fitted direct 2.000 m" in capsys.readouterr().out


def test_preview_without_audio_or_display(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt

    monkeypatch.setattr(plt, "figure", lambda *a, **kw: pytest.fail("Preview opened a GUI figure"))
    plan, preview = tmp_path / "plan.pgm", tmp_path / "plan.png"
    plan.write_bytes(b"P2\n3 2\n1\n1 0 1\n1 1 1\n")
    main([str(plan), "--width", "3", "--preview", str(preview), "--mic", "1.5", "1.5", "1"])
    assert plt.imread(preview).size > 0


def test_position_errors(tmp_path, capsys):
    plan, preview, audio = tmp_path / "plan.pgm", tmp_path / "plan.png", tmp_path / "mic.wav"
    plan.write_bytes(b"P2\n3 2\n1\n1 0 1\n1 1 1\n")
    args = [str(plan), "--width", "3", "--origin", "-3", "4", "--device", "cpu",
            "--source", "-2.5", "4.5", "1", "--mic", "-.5", "4.5", "1"]
    with pytest.raises(SystemExit):
        main([*args, "--mic", "-1.5", "5.5", "1", "--arrivals", "--preview", str(preview)])
    error = capsys.readouterr().err
    assert "Mic 2 at (-1.5, 5.5, 1) m lies inside a wall" in error
    assert "--preview alone" in error and not preview.exists()
    with pytest.raises(SystemExit):
        main([*args, "--source", ".2", "4.5", "1", "--arrivals"])
    error = capsys.readouterr().err
    assert "Source 2" in error and "x from -3 to 0 m, y from 4 to 6 m" in error
    with pytest.raises(SystemExit):
        main([*args, "--mic", "-1", "5", "3", "--height", "3", "-o", str(audio)])
    error = capsys.readouterr().err
    assert "Mic 2" in error and "strictly between 0 and 3 m" in error
    assert "--preview alone" not in error and not audio.exists()


def test_mix_recordings_in_source_order(tmp_path, capsys):
    plan = tmp_path / "room.pgm"
    plan.write_bytes(b"P5\n12 10\n255\n" + bytes([255]) * 120)
    a, b, output = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "mix.wav"
    wavfile.write(a, 8000, np.array([192], np.uint8))
    wavfile.write(b, 8000, np.array([0, 0, -.25], np.float32))
    args = [str(plan), "--width", "6", "--mic", "2", "2", "1", "--device", "cpu",
            "--duration", ".02", "--fmax", "2000"]
    sources = ["--source", "1", "2", "1", "--source", "4", "2", "1"]
    main([*args, *sources, "--signal", str(a), "--signal", str(b), "-o", str(output)])
    fs, mixed = wavfile.read(output)
    assert fs == 8000 and mixed.shape == (162,)
    room = Room(np.zeros((10, 12), np.uint8), cell=.5, device="cpu")
    h = room.rirs([(1, 2, 1), (4, 2, 1)], [(2, 2, 1)], fs=fs, duration=.02, fmax=2000)
    expected = np.pad(.5 * h[0, 0], (0, 2)) - np.pad(.25 * h[1, 0], (2, 0))
    np.testing.assert_allclose(mixed, expected, atol=1e-7)

    other = tmp_path / "other.wav"
    wavfile.write(b, 16000, np.array([1.], np.float32))
    with pytest.raises(SystemExit):
        main([*args, *sources, "--signal", str(a), "--signal", str(b), "-o", str(other)])
    assert "16000 Hz, expected 8000 Hz" in capsys.readouterr().err and not other.exists()


def test_audio_at_path_limit(tmp_path, capsys):
    plan, output = tmp_path / "room.pgm", tmp_path / "response.wav"
    plan.write_bytes(b"P5\n32 30\n255\n" + bytes([255]) * 960)
    main([str(plan), "--cell", ".2", "--source", ".2", "1", "1.1", "--mic", "3.7", "1", "2.3",
          "--lmax", "3.7", "--fs", "8000", "--duration", ".02", "--fmax", "1500", "--arrivals",
          "--device", "cpu", "-o", str(output)])
    assert "included" in capsys.readouterr().out
    rate, y = wavfile.read(output)
    assert y.any() and np.argmax(abs(y)) == round(3.7 * rate / 343)


def test_audio_input_errors(tmp_path, capsys, monkeypatch):
    plan, signal, output = tmp_path / "room.pgm", tmp_path / "bad.wav", tmp_path / "out.wav"
    plan.write_bytes(b"P5\n7 2\n255\n" + bytes([255]) * 14)
    args = [str(plan), "--cell", "1", "--source", "1", "1", "1", "--mic", "2", "1", "1", "-o", str(output)]
    signal.write_bytes(b"RIFF\x20")
    with pytest.raises(SystemExit):
        main([*args, "--signal", str(signal)])
    assert "bad.wav" in capsys.readouterr().err and not output.exists()
    wavfile.write(signal, 8000, np.arange(16, dtype=np.int16))
    signal.write_bytes(signal.read_bytes()[:-2])
    with pytest.raises(SystemExit):
        main([*args, "--signal", str(signal)])
    assert "truncated WAV" in capsys.readouterr().err and not output.exists()
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        main([*args, "--device", "cuda"])
    assert "CUDA is unavailable" in capsys.readouterr().err and not output.exists()


def test_first_arrival_limits(tmp_path, capsys):
    plan = tmp_path / "room.pgm"
    plan.write_bytes(b"P2\n7 1\n1\n1 1 1 1 1 0 1\n")
    args = [str(plan), "--cell", "1", "--source", ".5", ".5", "1", "--arrivals", "--device", "cpu"]
    main([*args, "--mic", "1.5", ".5", "1", "--mic", "2.5", ".5", "1", "--mic", "4.5", ".5", "1",
          "--mic", "6.5", ".5", "1", "--duration", ".01", "--lmax", "1.5"])
    rows = capsys.readouterr().out.splitlines()
    assert "direct  1.000 m" in rows[0] and "included" in rows[0]
    assert "margin 1.458 ms" in rows[0] and "margin -1.458 ms" in rows[1]
    assert "increase --lmax" in rows[1]
    assert "increase --duration" in rows[2]
    assert "no path" in rows[3]


def test_include_shortest_fifth(tmp_path, capsys):
    pytest.importorskip("torch")
    pixels = np.full((25, 36), 255, dtype=np.uint8)
    pixels[:16, [8, 26]] = 0
    pixels[8:, 17] = 0
    plan = tmp_path / "partitions.pgm"
    plan.write_bytes(b"P5\n36 25\n255\n" + pixels[::-1].tobytes())
    args = [str(plan), "--cell", ".2", "--source", ".9", "1.3", "1.5", "--mic", "6.5", "3.7", ".3",
            "--lmax", "8.5", "--device", "cpu", "--arrivals"]
    main(args)
    assert "no model path" in capsys.readouterr().out
    main([*args, "--shortest-fifth"])
    assert "included" in capsys.readouterr().out


def test_short_gap_arrivals_and_audio(tmp_path, capsys):
    pytest.importorskip("torch")
    pixels = np.full((25, 25), 255, dtype=np.uint8)
    pixels[[9, 15]] = 0
    pixels[9, 13:18] = pixels[15, 4:9] = 255
    plan = tmp_path / "openings.pgm"
    plan.write_bytes(b"P5\n25 25\n255\n" + pixels[::-1].tobytes())
    args = [str(plan), "--cell", ".2", "--source", "1.05", ".75", "1.35", "--mic", "3.15", "4.15", ".45",
            "--device", "cpu", "--arrivals", "--shortest-only"]
    main(args)
    assert "no model path" in capsys.readouterr().out
    path = tmp_path / "response.wav"
    main([*args, "--third-order-pairs", "relative", "--output", str(path), "--fs", "4000", "--fmax", "1000"])
    assert "included" in capsys.readouterr().out
    from scipy.io import wavfile
    fs, h = wavfile.read(path)
    assert fs == 4000 and np.isfinite(h).all() and h.any()


def test_first_arrival_with_later_model_path(tmp_path, capsys):
    pytest.importorskip("torch")
    pixels = np.full((29, 48), 255, dtype=np.uint8)
    pixels[:, [19, 28]] = 0
    pixels[4:9, 19] = 255
    pixels[19:24, 28] = 255
    plan = tmp_path / "doors.pgm"
    plan.write_bytes(b"P5\n48 29\n255\n" + pixels[::-1].tobytes())
    args = [str(plan), "--cell", ".2", "--origin", ".2", ".2", "--device", "cpu", "--preset", "quick",
            "--source", "2", "5", "1.4", "--mic", "8", "1", ".2", "--arrivals"]
    main(args)
    assert "first model path arrives 4.631 ms later" in capsys.readouterr().out
    main([*args, "--lmax", "11"])
    assert "no model path within the length limit" in capsys.readouterr().out
    main([*args, "--lmax", "16", "--duration", ".031"])
    assert "ms later (outside the response window)" in capsys.readouterr().out


def test_arrival_csv_matches_impulse_channels(tmp_path, capsys):
    plan = tmp_path / "room.pgm"
    plan.write_bytes(b"P5\n12 10\n255\n" + bytes([255]) * 120)
    report = tmp_path / "channels.csv"
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    args = [str(plan), "--cell", ".5", "--device", "cpu", "--source", "1", "2", "1", "--source", "4", "2", "1",
            "--mic", "2", "2", "1", "--mic", "3", "2", "1", "--duration", ".02", "--fs", "8000", "--lmax", "1.5",
            "--arrival-csv", str(report)]
    audio = ["-o", str(paths[0]), "-o", str(paths[1])]
    for invalid in ([], ["-o", str(paths[0]), "--signal", "input.wav"], [*audio, "--arrival-csv", str(plan)]):
        with pytest.raises(SystemExit):
            main([*args, *invalid])
        assert "--arrival-csv" in capsys.readouterr().err
    assert not report.exists() and not any(p.exists() for p in paths)
    main([*args, *audio])
    with report.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["source"], row["channel"]) for row in rows] == [("1", "1"), ("1", "2"), ("2", "1"), ("2", "2")]
    assert [row["status"] for row in rows] == ["included", "beyond_limit", "beyond_limit", "included"]
    for i, row in enumerate(rows):
        peak = np.max(np.abs(wavfile.read(paths[i // 2])[1][:, i % 2]))
        assert float(row["time_margin_s"]) == pytest.approx((.5 if i in (0, 3) else -.5) / 343.)
        assert np.float32(row["early_peak"]) == peak and float(row["tail_peak"]) == 0.
        assert (row["model_in_window"] == "True") == bool(peak)
        assert np.isnan(float(row["model_delay_s"])) == (peak == 0.)
    with pytest.raises(SystemExit):
        main([*args, "-o", str(tmp_path / "c.wav"), "-o", str(tmp_path / "d.wav")])
    assert "channels.csv already exists" in capsys.readouterr().err
    assert not (tmp_path / "c.wav").exists()


def test_floor_with_rigid_walls(tmp_path):
    plan = tmp_path / "plan.pgm"
    plan.write_bytes(b"P5\n12 10\n255\n" + bytes([255]) * 120)
    output = tmp_path / "floor.wav"
    main([str(plan), "--cell", "0.5", "--source", "1", "2", "1", "--mic", "3", "2", "1",
          "--floor-xi", "3", "--ceiling-xi", "inf", "--device", "cpu", "--tail", "--seed", "3",
          "--fs", "8000", "--duration", ".04", "--lmax", "4", "-o", str(output)])
    fs, samples = wavfile.read(output)
    room = Room.from_image(plan, .5, floor_xi=3, device="cpu")
    expected = room.rirs([(1, 2, 1)], [(3, 2, 1)], fs=fs, duration=.04, tail=True, seed=3, lmax=4)[0]
    np.testing.assert_allclose(samples.ravel(), expected[0], atol=1e-7)
