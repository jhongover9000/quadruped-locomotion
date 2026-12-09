"""scripts/course.py crash tolerance: units, parts, child processes, resume (no simulation).

run_course is replaced by tests/_course_fake.py, which returns synthetic results (or crashes,
hangs, fails, as its plan says); isolated units run that file as their child process.
"""

import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from quadruped_rl.envs import courses as C
from quadruped_rl.evaluation import courses as E

TESTS = Path(__file__).resolve().parent
FAKE = TESTS / "_course_fake.py"
RANGES = {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fake = _load("course_fake", FAKE)


def synthetic_results(course: dict, n: int = 2, seed: int = 1000):
    """gauntlet_results of robots walking their lanes at 1 m/s for at most 10 s."""
    ctrl = E.GauntletController(course, n, RANGES, dt=0.02, time_limit_s=10.0)
    T = 520
    qpos = np.zeros((T, n, 19), np.float32)
    qpos[..., 3] = 1.0
    qpos[:, :, 1] = np.array(ctrl.lane_y)[None]
    z = np.zeros(n, bool)
    for t in range(T):
        qpos[t, :, 0] = ctrl.x0 + 1.0 + t * 0.02
        if ctrl.update(t, qpos[t, :, :3].astype(float), np.zeros(n), z, z):
            break
    T = t + 1
    rollout = {"qpos": qpos[:T], "dt": np.float32(0.02),
               "torques": np.ones((T, n, 12), np.float32),
               "joint_vel": np.ones((T, n, 12), np.float32),
               "base_lin_vel_b": np.tile(np.array([1.0, 0, 0], np.float32), (T, n, 1)),
               "foot_vel_w": np.zeros((T, n, 4, 3), np.float32),
               "foot_contact": np.ones((T, n, 4), bool)}
    rows, robots = E.gauntlet_results(rollout, ctrl, 10.0, ["FR", "FL", "RR", "RL"])
    return [{"seed": seed, **r} for r in rows], [{"seed": seed, **r} for r in robots]


@pytest.fixture(scope="module")
def results_json():
    out = {"gauntlet": synthetic_results(C.load_course("gauntlet"))}
    ladders = C.load_course("ladders")
    for name in ("friction", "curb"):
        out[name] = synthetic_results(C.ladder_course(ladders, name))
    return out


@pytest.fixture
def env(tmp_path, monkeypatch, results_json):
    """(course.py module, fake dir, runs dir); isolated children run tests/_course_fake.py."""
    cs = _load("course_script_under_test", TESTS.parent / "scripts" / "course.py")
    fake_dir = tmp_path / "fake"
    fake_dir.mkdir()
    (fake_dir / "results.json").write_text(json.dumps(results_json, default=cs._plain))
    monkeypatch.setenv("COURSE_FAKE_DIR", str(fake_dir))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(cs, "SCRIPT", FAKE)
    monkeypatch.setattr(cs, "run_course", fake.fake_run_course)   # in-process (--no-isolate)
    monkeypatch.setattr(cs, "TERM_GRACE_S", 1.0)
    monkeypatch.setattr(cs, "POLL_S", 0.05)
    runs = tmp_path / "runs"
    for name in ("runA", "runB", "runC"):
        (runs / name / "checkpoints").mkdir(parents=True)
        (runs / name / "config.yaml").write_text(yaml.safe_dump(
            {"algo": {"name": "ppo"}, "task": {"name": "fake_velocity", "kind": "velocity"}}))
        for k in (1, 2):
            (runs / name / "checkpoints" / f"model_{k}.pt").write_bytes(b"")
    return cs, fake_dir, runs


def plan(fake_dir: Path, **actions) -> None:
    (fake_dir / "plan.json").write_text(json.dumps(actions))


def calls(fake_dir: Path) -> list[str]:
    path = fake_dir / "calls.txt"
    return path.read_text().splitlines() if path.exists() else []


def gauntlet_args(runs: Path, names, out: Path, *extra) -> list[str]:
    return [*(str(runs / n) for n in names), "--course", "gauntlet", "--num-envs", "2",
            "--seeds", "1000", "--out", str(out), "--no-plots", *extra]   # units, not recordings


def csv_runs(path: Path) -> set[str]:
    with open(path) as f:
        return {r["run"] for r in csv.DictReader(f)}


def test_unit_crashing_twice_is_reported_and_others_kept(env, tmp_path, capsys):
    cs, fake_dir, runs = env
    plan(fake_dir, runB=["crash", "crash"])
    out = tmp_path / "out"
    assert cs.main(gauntlet_args(runs, ["runA", "runB", "runC"], out)) == 1
    assert calls(fake_dir).count("runB") == 2 and calls(fake_dir).count("runC") == 1
    assert csv_runs(out / "results.csv") == {"runA", "runC"}
    summary = (out / "summary.txt").read_text()
    assert "Not evaluated" in summary and "01_runB: crashed (SIGABRT); crashed (SIGABRT)" in summary
    assert "runA" in summary and "runC" in summary and "Comparison" in summary
    meta = json.loads((out / "meta.json").read_text())
    assert [r["run"] for r in meta["runs"]] == ["runA", "runC"]
    assert sorted(p.name for p in (out / "parts").iterdir()) == ["00_runA.json", "02_runC.json"]
    text = capsys.readouterr().out
    assert "fake unit runA: ok" in text                  # the child's output is passed through
    assert "1 of 3 units not evaluated: 01_runB" in text


def test_crash_on_first_try_only_succeeds_on_retry(env, tmp_path, capsys):
    cs, fake_dir, runs = env
    plan(fake_dir, runB=["crash", "ok"])
    out = tmp_path / "out"
    assert cs.main(gauntlet_args(runs, ["runA", "runB"], out)) == 0
    assert calls(fake_dir) == ["runA", "runB", "runB"]
    assert csv_runs(out / "results.csv") == {"runA", "runB"}
    assert "Not evaluated" not in (out / "summary.txt").read_text()
    text = capsys.readouterr().out
    assert "unit 01_runB failed: crashed (SIGABRT); trying once more" in text


def test_nonzero_exit_retried_then_failed(env, tmp_path):
    cs, fake_dir, runs = env
    plan(fake_dir, runA=["fail", "fail"])
    out = tmp_path / "out"
    assert cs.main(gauntlet_args(runs, ["runA", "runB"], out)) == 1
    assert "00_runA: exit 2; exit 2" in (out / "summary.txt").read_text()
    assert csv_runs(out / "results.csv") == {"runB"}


def test_rerun_reuses_parts_and_fingerprint_invalidates(env, tmp_path, capsys):
    cs, fake_dir, runs = env
    out = tmp_path / "out"
    args = gauntlet_args(runs, ["runA", "runB"], out, "--checkpoint", "model_1.pt")
    assert cs.main(args) == 0
    assert calls(fake_dir) == ["runA", "runB"]
    first = (out / "results.csv").read_text()

    (out / "parts" / "01_runB.json").unlink()            # as if runB's child had died
    capsys.readouterr()
    assert cs.main(args) == 0
    assert calls(fake_dir)[2:] == ["runB"]
    assert "reusing 00_runA" in capsys.readouterr().out
    assert (out / "results.csv").read_text() == first

    # another checkpoint for runB: its part no longer matches, runA's does
    args2 = gauntlet_args(runs, ["runA", "runB"], out, "--checkpoint", "model_1.pt", "model_2.pt")
    assert cs.main(args2) == 0
    assert calls(fake_dir)[3:] == ["runB"]
    part = json.loads((out / "parts" / "01_runB.json").read_text())
    assert part["fingerprint"]["checkpoint"].endswith("model_2.pt")

    # other seeds change every fingerprint; --fresh ignores the parts
    n = len(calls(fake_dir))
    assert cs.main(args2 + ["--seeds", "1001"]) == 0
    assert calls(fake_dir)[n:] == ["runA", "runB"]
    n = len(calls(fake_dir))
    assert cs.main(args2 + ["--seeds", "1001"]) == 0     # all reused
    assert len(calls(fake_dir)) == n
    assert cs.main(args2 + ["--seeds", "1001", "--fresh"]) == 0
    assert calls(fake_dir)[n:] == ["runA", "runB"]


def test_no_isolate_runs_in_process_and_writes_parts(env, tmp_path, monkeypatch):
    cs, _, runs = env
    monkeypatch.setattr(cs, "run_child", lambda *a: pytest.fail("no child without isolation"))
    out = tmp_path / "out"
    assert cs.main(gauntlet_args(runs, ["runA", "runB"], out, "--no-isolate")) == 0
    assert (out / "parts" / "00_runA.json").exists() and (out / "parts" / "01_runB.json").exists()
    assert csv_runs(out / "results.csv") == {"runA", "runB"}
    # one unit: in this process by default
    out1 = tmp_path / "out1"
    assert cs.main(gauntlet_args(runs, ["runC"], out1)) == 0
    assert (out1 / "parts" / "00_runC.json").exists()


def test_stalled_child_is_killed_and_retried(env, tmp_path, capsys):
    cs, fake_dir, runs = env
    plan(fake_dir, runA=["hang", "ok"])                  # the hang ignores SIGTERM: SIGKILL
    out = tmp_path / "out"
    start = time.monotonic()
    assert cs.main(gauntlet_args(runs, ["runA", "runB"], out, "--unit-stall", "4")) == 0
    assert time.monotonic() - start < 60
    assert calls(fake_dir) == ["runA", "runA", "runB"]
    text = capsys.readouterr().out
    assert "unit 00_runA: no output for 4 s" in text
    assert "unit 00_runA failed: stalled (no output for 4 s); trying once more" in text
    assert csv_runs(out / "results.csv") == {"runA", "runB"}


def test_ladders_units_are_per_track(env, tmp_path):
    cs, fake_dir, _ = env
    plan(fake_dir, zero_actions_go1__curb=["crash", "crash"])
    out = tmp_path / "out"
    code = cs.main(["--course", "ladders", "--tracks", "friction", "curb", "--num-envs", "2",
                    "--seeds", "1000", "--out", str(out), "--no-plots"])   # 2 units: isolated by default
    assert code == 1
    assert calls(fake_dir) == ["zero_actions_go1__friction", "zero_actions_go1__curb",
                               "zero_actions_go1__curb"]
    assert [p.name for p in (out / "parts").iterdir()] == ["00_zero_actions_go1__friction.json"]
    with open(out / "ladder_scores.csv") as f:
        assert {r["ladder"] for r in csv.DictReader(f)} == {"friction"}
    summary = (out / "summary.txt").read_text()
    assert "00_zero_actions_go1__curb: crashed (SIGABRT)" in summary
    assert "Capability profile" in summary and (out / "profile.png").exists()
