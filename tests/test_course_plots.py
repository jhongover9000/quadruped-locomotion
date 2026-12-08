"""Diagnostic plots of course recordings (scripts/course.py --plots / --replot) on a synthetic
recording: CPU only, no simulator."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from quadruped_rl.evaluation.plots import (course_plot_meta, course_segments, end_window,
                                           plot_recording, plot_rollout)

ROOT = Path(__file__).resolve().parents[1]
T, N, DT, X0 = 300, 2, 0.02, -10.0
SECTIONS = [{"label": "start", "x0": 0.0, "x1": 1.0, "mode": "forward"},
            {"label": "rough", "x0": 1.0, "x1": 3.0, "mode": "forward"},
            {"label": "stairs up", "x0": 3.0, "x1": 5.0, "mode": "forward"},
            {"label": "finish", "x0": 5.0, "x1": 8.0, "mode": "forward"}]


def course_recording() -> tuple[dict, dict]:
    """Robots spawn at course x = 0.5 and walk at 1 m/s. Robot 1 falls at step 150 (x = 3.5,
    in "stairs up"), is reset to the start and walks again: its later crossings don't count."""
    x = 0.5 + np.arange(T) * DT
    qpos = np.zeros((T, N, 19), np.float32)
    qpos[:, :, 3] = 1.0
    qpos[:, 0, 0] = X0 + x
    qpos[:, 1, 0] = X0 + np.where(np.arange(T) <= 150, x, 0.5 + (np.arange(T) - 151) * DT)
    fell = np.zeros((T, N), bool)
    fell[150, 1] = True
    contact = np.zeros((T, N, 4), bool)
    contact[(np.arange(T) // 10) % 2 == 0] = [True, False, False, True]   # a trot
    contact[(np.arange(T) // 10) % 2 == 1] = [False, True, True, False]
    rollout = {
        "qpos": qpos, "command": np.tile(np.float32([0.8, 0, 0]), (T, N, 1)),
        "base_lin_vel_b": np.tile(np.float32([0.8, 0, 0]), (T, N, 1)),
        "base_ang_vel_b": np.zeros((T, N, 3), np.float32),
        "joint_pos": np.zeros((T, N, 12), np.float32),
        "actions": np.zeros((T, N, 12), np.float32),
        "torques": np.sin(np.arange(T) * 0.1)[:, None, None].repeat(N, 1).repeat(12, 2) * 10,
        "foot_contact": contact, "fell": fell, "timeout": np.zeros((T, N), bool),
        "segment": np.full((T, N), -1, np.int64), "dt": np.float32(DT),
    }
    meta = {"run_name": "synthetic", "checkpoint_name": "model_1.pt", "scenario": "course gauntlet",
            "segments": [], "dt": DT, "joint_names": [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL")
                                                     for j in ("hip", "thigh", "calf")],
            "foot_names": ["FR", "FL", "RR", "RL"], "course_x0": X0, "course_sections": SECTIONS}
    return rollout, meta


def test_course_segments_follow_the_robot_up_to_its_first_fall():
    rollout, meta = course_recording()
    segs = course_segments(rollout, meta, 0)
    assert [s["label"] for s in segs] == ["start", "rough", "stairs up", "finish"]
    # entered when the base first reaches the section's start: x = 0.5 + t
    assert [s["start_s"] for s in segs] == pytest.approx([0.0, 0.5, 2.5, 4.5], abs=DT)
    assert segs[-1]["end_s"] == pytest.approx(T * DT)
    assert all(a["end_s"] == b["start_s"] for a, b in zip(segs, segs[1:]))
    # robot 1 fell in "stairs up"; walking from the start again after the reset does not count
    assert [s["label"] for s in course_segments(rollout, meta, 1)] == ["start", "rough", "stairs up"]
    # no section data (beacon): no segments
    assert course_segments(rollout, {**meta, "course_sections": None}, 0) == []


def test_course_plot_meta_fills_segments_and_limits_only_where_missing():
    rollout, meta = course_recording()
    m = course_plot_meta(rollout, meta, 0, [23.7] * 12)
    assert m["torque_limits"] == [23.7] * 12 and len(m["segments"]) == 4
    assert meta["segments"] == [] and "torque_limits" not in meta          # input untouched
    own = {**meta, "segments": [{"label": "stand", "start_s": 0.0, "end_s": 1.0}],
           "torque_limits": [30.0] * 12}
    m = course_plot_meta(rollout, own, 0, [23.7] * 12)                     # record.py meta
    assert m["segments"] == own["segments"] and m["torque_limits"] == [30.0] * 12


def test_end_window_spans_the_approach_to_the_last_section():
    rollout, meta = course_recording()
    # robot 0 entered "finish" at 4.5 s: 5 s before (clipped to 0) to 15 s after (clipped to 6 s)
    assert end_window(rollout, meta, 0) == pytest.approx((0.0, T * DT))
    long = {k: (np.concatenate([v] * 10) if np.ndim(v) else v) for k, v in rollout.items()}
    # reset to the start and walking the same stretch again is no progress: first pass only
    assert end_window(long, meta, 0) == pytest.approx((0.0, 19.5), abs=DT)
    # robot 1 entered "stairs up" at 2.5 s, then fell; the window ends with the recording
    assert end_window(rollout, meta, 1) == pytest.approx((0.0, T * DT), abs=DT)
    assert end_window(long, {**meta, "course_sections": None}, 0) == pytest.approx(
        (10 * T * DT - 20.0, 10 * T * DT))                      # no sections: the last 20 s


def test_end_window_follows_a_robot_that_shuffles_on():
    """Enters "finish" at 4.5 s, shuffles on (0.3 m/s) until 30 s, then stands until 60 s."""
    t = np.arange(3000) * DT
    x = np.where(t < 4.5, 0.5 + t, 5.0 + 0.3 * np.minimum(t - 4.5, 25.5))
    rollout = {"qpos": np.zeros((3000, 1, 19), np.float32), "fell": np.zeros((3000, 1), bool)}
    rollout["qpos"][:, 0, 0] = X0 + x
    meta = {"dt": DT, "course_x0": X0, "course_sections": SECTIONS}
    a, b = end_window(rollout, meta, 0)
    assert 35.0 <= b <= 36.0          # last movement (stops at 30 s, 1 s windows) + 5 s, not 19.5
    assert a == pytest.approx(0.0)                       # entry - 5 s, clipped
    # a stop much later: the window is capped at 40 s by starting later
    x2 = np.where(t < 4.5, 0.5 + t, 5.0 + 0.1 * np.minimum(t - 4.5, 50.5))
    rollout["qpos"][:, 0, 0] = X0 + x2
    a, b = end_window(rollout, meta, 0)
    assert b == pytest.approx(60.0, abs=0.1) and b - a == pytest.approx(40.0, abs=0.1)
    # twitching forward 4 cm now and then after stopping is not movement
    x3 = x.copy()
    x3[(t > 40) & (t % 10 < 0.5)] += 0.04
    rollout["qpos"][:, 0, 0] = X0 + x3
    assert 35.0 <= end_window(rollout, meta, 0)[1] <= 36.0


def test_plot_rollout_window_crops_to_the_span(tmp_path):
    rollout, meta = course_recording()
    m = course_plot_meta(rollout, meta, 1, [23.7] * 12)
    plot_rollout(rollout, m, 1, tmp_path / "w.png", window=(2.0, 4.0))
    plot_rollout(rollout, m, 1, tmp_path / "clip.png", window=(-3.0, 99.0))   # clipped
    for name in ("w.png", "clip.png"):
        assert (tmp_path / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _save(rec: Path, rollout: dict, meta: dict) -> None:
    rec.mkdir(parents=True)
    np.savez_compressed(rec / "rollout.npz", **rollout)
    (rec / "meta.json").write_text(json.dumps(meta))


def test_plot_recording_writes_one_png_per_robot(tmp_path):
    rollout, meta = course_recording()
    rec = tmp_path / "seed1000"
    _save(rec, rollout, {**meta, "torque_limits": [23.7] * 12})            # no model needed
    paths = plot_recording(rec, [0, 1])
    assert paths == [rec / "plots_robot0.png", rec / "plots_robot0_end.png",
                     rec / "plots_robot1.png", rec / "plots_robot1_end.png"]
    for p in paths:
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and p.stat().st_size > 20_000
    with pytest.raises(ValueError):
        plot_recording(rec, [N])


def test_course_script_replot(tmp_path):
    spec = importlib.util.spec_from_file_location("course_script", ROOT / "scripts" / "course.py")
    course = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(course)
    rollout, meta = course_recording()
    meta["torque_limits"] = [23.7] * 12
    a = tmp_path / "recordings" / "run_a" / "seed1000"
    b = tmp_path / "recordings" / "run_b" / "stairs" / "seed1000"           # a ladder
    _save(a, rollout, meta)
    _save(b, rollout, meta)
    (a / "video_robot1.mp4").write_bytes(b"")                              # robots filmed: 1
    assert course.main(["--replot", str(tmp_path)]) == 0
    assert sorted(p.name for p in a.glob("plots_*.png")) == ["plots_robot1.png", "plots_robot1_end.png"]
    assert sorted(p.name for p in b.glob("plots_*.png")) == ["plots_robot0.png",
                                                             "plots_robot0_end.png"]   # default
    calls = []
    real = course.plot_recordings
    course.plot_recordings = lambda jobs, window=None: calls.append(window) or real(jobs, window)
    assert course.main(["--replot", str(b), "--robots", "0", "1", "--plot-window", "1", "3"]) == 0
    assert calls == [[1.0, 3.0]]
    assert sorted(p.name for p in b.glob("plots_*.png")) == [
        "plots_robot0.png", "plots_robot0_end.png", "plots_robot1.png", "plots_robot1_end.png"]
    with pytest.raises(SystemExit):
        course.main(["--replot", str(b), "--plot-window", "3", "1"])
