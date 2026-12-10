"""scripts/floor_compare.py (docs/specs/floor_compare.md, 12-09): policy arguments, the
summary parser and tables, skip / resume / retry with a fake tour runner; and sim2sim's
--floor-friction (the foot-floor pair friction in a compiled CPU model) and posture columns.
CPU only, no tour is run.
"""

import csv
import importlib.util
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "sim2sim_tour_summary.txt"   # O4v8 o4_1500_20ms_rigid + posture
V8 = "astra_stance3_v8"


def _load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod              # dataclasses look their module up there
    sys.path.insert(0, str((ROOT / path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


@pytest.fixture(scope="module")
def fc():
    return _load_script("scripts/floor_compare.py")


def _run_dir(root: Path, name: str, iters=(100, 200)) -> Path:
    run = root / name
    (run / "checkpoints").mkdir(parents=True)
    for n in iters:
        (run / "checkpoints" / f"model_{n}.pt").write_bytes(b"")
    return run


def _release(root: Path, name: str) -> Path:
    rel = root / name
    rel.mkdir(parents=True)
    (rel / "policy_spec.json").write_text("{}")
    return rel


# ---- policy arguments ---------------------------------------------------------------------

def test_policy_spec_parsing(fc, tmp_path):
    run = _run_dir(tmp_path, "astra_A")
    rel = _release(tmp_path, "ppo_rough_astra_v9")

    p = fc.parse_policy(str(run))                                   # latest checkpoint
    assert (p.label, p.checkpoint, p.release) == ("astra_A@200", "model_200.pt", None)
    assert p.sim2sim_args() == [str(run), "--checkpoint", "model_200.pt"]
    p = fc.parse_policy(f"{run}@model_100.pt")
    assert (p.label, p.checkpoint) == ("astra_A@100", "model_100.pt")
    p = fc.parse_policy(str(rel))
    assert p.label == "ppo_rough_astra_v9" and p.sim2sim_args() == ["--release", str(rel)]

    both = fc.parse_policies([f"{run}@model_100.pt", f"{run}@model_200.pt", str(rel)])
    assert [q.label for q in both] == ["astra_A@100", "astra_A@200", "ppo_rough_astra_v9"]
    with pytest.raises(ValueError, match="duplicate label"):
        fc.parse_policies([str(run), f"{run}@model_200.pt"])        # both astra_A@200
    with pytest.raises(ValueError, match="not found"):
        fc.parse_policy(f"{run}@model_300.pt")
    with pytest.raises(ValueError, match="numbered"):
        fc.parse_policy(f"{run}@best.pt")
    with pytest.raises(ValueError, match="not a run directory"):
        fc.parse_policy(str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="no checkpoints"):
        fc.parse_policy(str(_run_dir(tmp_path, "empty", iters=())))
    with pytest.raises(SystemExit):
        fc.main([str(run), f"{run}@model_200.pt", "--out", str(tmp_path / "o")])


# ---- summary parser and tables ------------------------------------------------------------

def test_parse_summary_fixture(fc):
    s = fc.parse_summary(FIXTURE)
    assert s["falls"] == 0 and s["knee_rating"] == 13.0
    assert (s["floor_friction"], s["floor_friction_nominal"]) == ("1", "1")
    assert s["policy"] == "outputs/ppo/rough_velocity/astra_O4_trot"
    segs = s["segments"]
    assert [g["label"] for g in segs][:3] == ["stand", "forward 0.05 m/s", "forward 0.15 m/s"]
    assert len(segs) == 10 and segs[-1]["label"] == "stop"
    f25 = segs[3]
    assert (f25["cmd_vx"], f25["act_vx"], f25["knee_rms"], f25["knee_over"]) == (0.25, 0.05, 27.98, True)
    assert (f25["swing_cm"], f25["pitch_min_deg"], f25["calf_rear_rad"]) == (5.4, -12.3, -1.71)
    assert segs[0]["knee_over"] is False and math.isnan(segs[0]["swing_cm"])
    assert (f25["yaw_drift_deg"], f25["lateral_drift_m"], f25["max_roll_deg"]) == (3.5, 0.052, 1.9)
    assert (f25["max_pitch_deg"], f25["knee_high_ms"]) == (12.6, 95.0)
    assert segs[0]["foot_lift_mm"] == 1.2 and math.isnan(f25["foot_lift_mm"])

    m = fc.tour_metrics(s)
    assert m["vx @0.15"] == 0.01 and m["vx @0.25"] == 0.05
    assert (m["vy @+0.1"], m["vy @-0.1"], m["wz @+0.3"], m["wz @-0.3"]) == (0.07, -0.08, 0.28, -0.29)
    assert m["knee_rms"] == 27.98 and m["knee_over"] and m["knee_peak"] == 30.0
    assert m["swing_cm"] == pytest.approx(4.95)                   # median of 4.5, 5.4 (0.05: nan)
    assert m["pitch_min_deg"] == -12.3
    assert m["calf_rear_rad"] == pytest.approx((-1.27 - 1.52 - 1.71) / 3)
    assert len(m["speed_errors"]) == 7 and m["speed_errors"][0] == pytest.approx(0.05)


def test_parse_summary_without_posture_columns(fc, tmp_path):
    """A summary from before the posture and team columns parses, with nan there."""
    lines = FIXTURE.read_text().splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("segment "))
    lines[start] = lines[start][:lines[start].index("   pitch")]
    i = start + 1
    while lines[i].strip():
        lines[i] = lines[i].rsplit(maxsplit=10)[0]
        i += 1
    old = tmp_path / "summary.txt"
    old.write_text("\n".join(lines) + "\n")
    s = fc.parse_summary(old)
    assert len(s["segments"]) == 10 and s["segments"][3]["act_vx"] == 0.05
    assert math.isnan(s["segments"][3]["pitch_min_deg"])
    assert math.isnan(s["segments"][3]["knee_high_ms"])


def test_parse_summary_takes_full_precision_from_summary_json(fc, tmp_path):
    import json
    shutil.copy(FIXTURE, tmp_path / "summary.txt")
    segs = [{"label": g["label"]} for g in fc.parse_summary(FIXTURE)["segments"]]
    segs[2].update(actual_mean=[0.1494, -0.04, 0.07], knee_high_ms=102.5, falls=0)
    (tmp_path / "summary.json").write_text(json.dumps({"segments": segs}))
    s = fc.parse_summary(tmp_path / "summary.txt")["segments"]
    assert s[2]["act_vx"] == 0.1494 and s[2]["knee_high_ms"] == 102.5
    assert s[3]["act_vx"] == 0.05                                   # not in the json: the table's


def test_sim2sim_summary_columns_round_trip(fc, tmp_path):
    """sim2sim's format_summary (new columns at the end, friction line) parses back."""
    sim2sim = _load_script("scripts/sim2sim.py")
    nan = float("nan")
    seg = {"label": "forward 0.25 m/s", "command": [0.25, 0.0, 0.0], "actual_mean": [0.2, 0.01, -0.02],
           "rmse_xy": 0.1, "rmse_wz": 0.05, "falls": 1, "trips": [], "knee_rms": 14.0,
           "knee_peak": 20.0, "knee_continuous_rating": 13.0, "clamped_limit": 0,
           "clamped_rate": 0, "flight_pct": 1.0, "below3_pct": 90.0, "diag_pct": 85.0,
           "min_duty": 0.4, "swing_cm": 6.2, "pitch_mean_deg": -4.3, "pitch_min_deg": -11.0,
           "calf_rear_rad": -1.6, "calf_front_rad": -1.3, "yaw_drift_deg": 2.5,
           "lateral_drift_m": 0.034, "max_roll_deg": 1.25, "max_pitch_deg": 11.5,
           "foot_lift_mm": nan, "knee_high_ms": 35.0}
    stand = {**seg, "label": "stand", "command": [0.0, 0.0, 0.0], "falls": 0, "knee_rms": 6.0,
             "swing_cm": nan}
    meta = {"label": "x", "onnx": "p.onnx", "robot": "r", "mujoco": "3", "tour": "slow",
            "control_hz": 50, "physics_dt": 0.005, "actuator": "dc_motor", "check_obs": "skipped",
            "falls": 1, "trips": 0, "overruns": 0, "knee_rating": 13.0, "floor_friction": 1.5,
            "floor_friction_nominal": 1.0, "floor_friction_set": True}
    text = sim2sim.format_summary(meta, [stand, seg])
    header = next(x for x in text.splitlines() if x.startswith("segment "))
    assert header.rstrip().endswith("swing cm   pitch  pitch min  rear calf  front calf  yaw drift"
                                    "  lat drift  max roll  max pitch  foot lift  knee>27 ms")
    assert "Foot-floor friction: 1.5 (--floor-friction;" in text
    (tmp_path / "summary.txt").write_text(text)
    s = fc.parse_summary(tmp_path / "summary.txt")
    assert (s["floor_friction"], s["floor_friction_nominal"]) == ("1.5", "1")
    assert s["falls"] == 1
    g = s["segments"][1]
    assert (g["act_vx"], g["falls"], g["knee_rms"], g["knee_over"]) == (0.2, 1, 14.0, True)
    assert (g["pitch_mean_deg"], g["pitch_min_deg"], g["calf_rear_rad"], g["calf_front_rad"]) == \
        (-4.3, -11.0, -1.6, -1.3)
    assert (g["yaw_drift_deg"], g["lateral_drift_m"], g["max_roll_deg"], g["max_pitch_deg"],
            g["knee_high_ms"]) == (2.5, 0.034, 1.25, 11.5, 35.0)
    assert math.isnan(g["foot_lift_mm"])
    meta.update(floor_friction=1.0, floor_friction_set=False)
    assert "Foot-floor friction: 1 (nominal model;" in sim2sim.format_summary(meta, [stand])


def test_drift_metrics_from_a_synthetic_segment():
    """sim2sim's per-segment team metrics: yaw drift, lateral drift (in the start heading's
    frame, pieces summed across a reset), max roll / pitch, foot lift, longest knee stretch."""
    sim2sim = _load_script("scripts/sim2sim.py")
    yaw = np.pi / 2                                       # walking along world +y
    seg = {"command": [0.2, 0.0, 0.0], "dt": 0.02, "physics_dt": 0.005,
           "roll": [0.5, -1.5, 1.0], "foot_lift": [0.001, 0.003],
           "pieces": [[np.array([0.0, 0.0]), yaw, np.array([0.03, 1.0])],          # 0.03 m right
                      [np.array([5.0, 5.0]), 0.0, np.array([5.5, 5.02])]],          # 0.02 m left
           "knee_high": [True, True, False, True, True, True, False]}
    actual = np.array([[0.2, 0.0, 0.1]] * 50)             # 0.1 rad/s for 1 s
    pitch = np.array([-3.0, 2.0])
    d = sim2sim._drift_stats(seg, actual, pitch)
    assert d["yaw_drift_deg"] == pytest.approx(np.degrees(0.1))
    assert d["lateral_drift_m"] == pytest.approx(0.01)    # -0.03 + 0.02, across +x of each piece
    assert (d["max_roll_deg"], d["max_pitch_deg"]) == (1.5, 3.0)
    assert math.isnan(d["foot_lift_mm"])                  # a moving segment
    assert d["knee_high_ms"] == pytest.approx(15.0)       # 3 physics steps of 5 ms
    turn = dict(seg, command=[0.0, 0.0, 0.4])
    d = sim2sim._drift_stats(turn, actual, pitch)
    assert math.isnan(d["yaw_drift_deg"])
    assert d["lateral_drift_m"] == pytest.approx(np.hypot(0.5 + 1.0, -0.03 + 0.02))
    hold = dict(seg, command=[0.0, 0.0, 0.0])
    assert sim2sim._drift_stats(hold, actual, pitch)["foot_lift_mm"] == pytest.approx(3.0)
    assert sim2sim.trunk_roll_deg([np.cos(0.05), np.sin(0.05), 0.0, 0.0]) == pytest.approx(
        np.degrees(0.1))
    assert sim2sim.yaw_rad([np.cos(0.3), 0.0, 0.0, np.sin(0.3)]) == pytest.approx(0.6)
    assert [t[-1] for t in sim2sim.TOURS["team"]][0] == "hold"
    assert all(t[0] == 8.0 for t in sim2sim.TOURS["team"])


def test_trunk_pitch_sign():
    sim2sim = _load_script("scripts/sim2sim.py")
    a = np.radians(10.0)
    nose_down = [np.cos(a / 2), 0.0, np.sin(a / 2), 0.0]    # +10 deg about +y: x axis tips down
    assert sim2sim.trunk_pitch_deg(nose_down) == pytest.approx(-10.0)
    assert sim2sim.trunk_pitch_deg([1.0, 0.0, 0.0, 0.0]) == 0.0


# ---- tours: skip, resume, retry -----------------------------------------------------------

class FakeRunner:
    """Writes the fixture as the tour's summary.txt, except for tours whose name contains a
    key of ``fail`` (that many failed attempts first; -1 = always)."""

    def __init__(self, fail=None):
        self.fail = dict(fail or {})
        self.calls = []

    def __call__(self, cmd, log_path, timeout_s):
        out = Path(cmd[cmd.index("--out") + 1])
        self.calls.append(out.name)
        assert timeout_s == 180 and log_path == out / "sim2sim.log"
        for key, n in self.fail.items():
            if key in out.name and n != 0:
                self.fail[key] = n - 1 if n > 0 else n
                return None                                 # a hang, killed
        shutil.copy(FIXTURE, out / "summary.txt")
        return 0


def test_tours_skip_resume_and_retry(fc, tmp_path, capsys):
    run = _run_dir(tmp_path, "astra_A")
    rel = _release(tmp_path, "rel_v9")
    out = tmp_path / "cmp"
    argv = [f"{run}@model_100.pt", str(run), str(rel), "--friction", "1.0", "1.5",
            "--delay-ms", "20", "--out", str(out)]

    fake = FakeRunner({"astra_A@100_mu1.5": 1, "rel_v9_mu1_": -1})
    assert fc.main(argv, runner=fake) == 0
    assert fake.calls == ["astra_A@100_mu1_20ms", "astra_A@100_mu1.5_20ms", "astra_A@100_mu1.5_20ms",
                          "astra_A@200_mu1_20ms", "astra_A@200_mu1.5_20ms",
                          "rel_v9_mu1_20ms", "rel_v9_mu1_20ms", "rel_v9_mu1_20ms",
                          "rel_v9_mu1.5_20ms"]          # 1 + RETRIES (2) tries
    printed = capsys.readouterr().out
    assert "FAILED tours (1): rel_v9_mu1_20ms" in printed and str(out / "summary.md") in printed
    md = (out / "summary.md").read_text()
    assert "## Friction 1, delay 20 ms" in md and "## Friction 1.5, delay 20 ms" in md
    assert "## Overall" in md and "FAILED" in md and "rel_v9_mu1_20ms" in md
    assert "| astra_A@200 | **0** |" in md                             # best falls in bold
    with open(out / "results.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5 * 10 + 1
    failed = [r for r in rows if r["status"] == "FAILED"]
    assert [(r["policy"], r["friction"]) for r in failed] == [("rel_v9", "1")]
    assert rows[3]["segment"] == "forward 0.25 m/s" and rows[3]["calf_rear_rad"] == "-1.71"

    resume = FakeRunner()                                             # only the FAILED tour reruns
    assert fc.main(argv, runner=resume) == 0
    assert resume.calls == ["rel_v9_mu1_20ms"]
    assert "FAILED" not in (out / "summary.md").read_text().split("## Overall")[1]

    fresh = FakeRunner()
    assert fc.main(argv + ["--fresh"], runner=fresh) == 0
    assert len(fresh.calls) == 6


def test_tour_command(fc, tmp_path):
    rel = _release(tmp_path, "rel_v9")
    p = fc.parse_policy(str(rel))
    cmd = fc.tour_command(p, 1.5, 40, tmp_path / "t", fc.DEFAULT_ROBOT, "slow", None)
    assert cmd[1] == str(fc.SIM2SIM) and cmd[2:4] == ["--release", str(rel)]
    for flag, val in (("--tour", "slow"), ("--robot-config", "configs/robots/astra_stance3_v8.yaml"),
                      ("--action-delay-ms", "40"), ("--floor-friction", "1.5"),
                      ("--out", str(tmp_path / "t"))):
        assert cmd[cmd.index(flag) + 1] == val
    assert "--no-check-obs" in cmd and "--foot-timeconst" not in cmd
    cmd = fc.tour_command(p, 1.0, 20, tmp_path / "t", fc.DEFAULT_ROBOT, "slow", [0.05, 0.08, 0.04, 0.07])
    assert cmd[cmd.index("--foot-timeconst") + 1:][:4] == ["0.05", "0.08", "0.04", "0.07"]
    assert fc.tour_name("astra_A@100", 1.0, 20.0) == "astra_A@100_mu1_20ms"


# ---- sim2sim --floor-friction on a compiled model -----------------------------------------

def test_floor_friction_gives_the_pair_friction():
    pytest.importorskip("mjlab")
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend
    from quadruped_rl.robots.config import load_robot
    from quadruped_rl.utils.config import load_group

    sim2sim = _load_script("scripts/sim2sim.py")
    robot, task = load_robot(V8), load_group("tasks", "flat_velocity")
    backend = MujocoCpuBackend(robot, task, convention="sim")
    m, d = backend.model, backend.data
    floor = np.flatnonzero(sim2sim._non_robot_geoms(backend))
    floor_mu = m.geom_friction[floor, 0].copy()
    assert sim2sim.foot_floor_friction(backend) == 1.0               # nominal: the feet's 1
    assert np.all(m.geom_priority[backend.foot_geom_ids] > m.geom_priority[floor].max())

    for mu in (0.6, 1.5):
        sim2sim.set_floor_friction(backend, mu)
        assert sim2sim.foot_floor_friction(backend) == mu
        backend.reset()
        for _ in range(20):                                           # settle onto the feet
            backend.send_targets(robot.default_joint_pos, backend.kp_model, backend.kd_model)
        feet = set(backend.foot_geom_ids)
        pair = [float(d.contact[i].friction[0]) for i in range(d.ncon)
                if {d.contact[i].geom1, d.contact[i].geom2} & feet
                and ({d.contact[i].geom1, d.contact[i].geom2} & set(floor.tolist()))]
        assert len(pair) >= 3 and pair == pytest.approx([mu] * len(pair))
    np.testing.assert_array_equal(m.geom_friction[floor, 0], floor_mu)   # floor untouched
    with pytest.raises(ValueError, match="positive"):
        sim2sim.set_floor_friction(backend, 0.0)
    with pytest.raises(SystemExit):                                   # tour only
        sim2sim.main(["--release", "policies/released/x", "--course", "gauntlet",
                      "--floor-friction", "1.0"])


# ---- --accept team ------------------------------------------------------------------------

def _team_summary(sim2sim, over: dict | None = None, falls: int = 0) -> str:
    """A team-tour summary.txt written by sim2sim's format_summary from hand-made segments
    that pass every criterion; ``over`` = {segment label: {key: value}} changes them."""
    nan = float("nan")
    segs = []
    for dur, vx, vy, wz, label in sim2sim.TOURS["team"]:
        moving = any((vx, vy, wz))
        s = {"label": label, "duration_s": dur, "command": [vx, vy, wz],
             "actual_mean": [0.95 * vx, 0.9 * vy, 0.9 * wz], "rmse_xy": 0.05, "rmse_wz": 0.05,
             "falls": 0, "trips": [], "knee_rms": 10.0 if moving else 6.0, "knee_peak": 20.0,
             "knee_continuous_rating": 13.0, "clamped_limit": 0, "clamped_rate": 0,
             "flight_pct": 0.0, "below3_pct": 50.0, "diag_pct": 90.0, "min_duty": 0.5,
             "swing_cm": 5.0 if moving else nan, "pitch_mean_deg": -1.0, "pitch_min_deg": -2.0,
             "calf_rear_rad": -1.3, "calf_front_rad": -1.25,
             "yaw_drift_deg": 1.0 if wz == 0 else nan, "lateral_drift_m": 0.02,
             "max_roll_deg": 0.5, "max_pitch_deg": 2.5 if moving else 1.0,
             "foot_lift_mm": nan if moving else 2.0, "knee_high_ms": 20.0 if moving else 0.0}
        s.update((over or {}).get(label, {}))
        segs.append(s)
    segs[0]["falls"] = falls
    meta = {"label": "x", "onnx": "p.onnx", "robot": "r", "mujoco": "3", "tour": "team",
            "control_hz": 50, "physics_dt": 0.005, "actuator": "dc_motor", "check_obs": "skipped",
            "falls": falls, "trips": 0, "overruns": 0, "knee_rating": 13.0, "floor_friction": 1.0,
            "floor_friction_nominal": 1.0, "floor_friction_set": True}
    return sim2sim.format_summary(meta, segs)


def _accept(fc, tmp_path, text: str) -> dict[str, tuple[bool, str]]:
    (tmp_path / "summary.txt").write_text(text)
    return {name: (ok, val) for name, ok, val in fc.team_acceptance(fc.parse_summary(tmp_path / "summary.txt"))}


def test_team_acceptance_logic(fc, tmp_path):
    sim2sim = _load_script("scripts/sim2sim.py")
    rows = _accept(fc, tmp_path, _team_summary(sim2sim))
    assert len(rows) == 14 and all(ok for ok, _ in rows.values()), rows
    assert rows["vx 0.2: actual >= 0.15 m/s"] == (True, "+0.190")
    assert rows["wz -0.4: actual along the command >= 0.3 rad/s"] == (True, "-0.360")

    bad = _accept(fc, tmp_path, _team_summary(sim2sim, {
        "hold": {"max_pitch_deg": 2.5, "foot_lift_mm": 12.0},
        "forward 0.2 m/s": {"actual_mean": [0.14, 0.0, 0.0]},
        "forward 0.3 m/s": {"yaw_drift_deg": -11.0, "knee_high_ms": 120.0},
        "turn right 0.4 rad/s": {"actual_mean": [0.0, 0.0, 0.35], "lateral_drift_m": 0.15},
        "sideways left 0.1 m/s": {"max_pitch_deg": 4.5, "knee_rms": 13.5}}, falls=1))
    failed = {name: val for name, (ok, val) in bad.items() if not ok}
    assert failed == {
        "hold: max \\|pitch\\| < 2 deg": "2.50", "hold: foot lift < 10 mm": "12.0",
        "vx 0.2: actual >= 0.15 m/s": "+0.140",
        "yaw drift < 10 deg (each wz = 0 moving segment, worst)": "11.00",
        "wz -0.4: actual along the command >= 0.3 rad/s": "+0.350",       # turning the wrong way
        "wz -0.4: lateral drift < 0.1 m": "0.150",
        "walking: max \\|pitch\\| < 4 deg (worst segment)": "4.50",
        "walking: knee RMS < 13 N m (worst segment)": "13.50",
        "walking: knee > 27 N m at most 100 ms per segment (worst)": "120",
        "0 falls": "1"}
    # a slow-tour summary has no hold / 0.2 / 0.4 segments: those criteria fail, not crash
    slow = fc.team_acceptance(fc.parse_summary(FIXTURE))
    assert not dict((n, ok) for n, ok, _ in slow)["vx 0.2: actual >= 0.15 m/s"]


def test_accept_team_defaults_and_overall(fc, tmp_path, capsys):
    sim2sim = _load_script("scripts/sim2sim.py")
    good = _team_summary(sim2sim)
    slow_at_40 = _team_summary(sim2sim, {"forward 0.3 m/s": {"actual_mean": [0.2, 0.0, 0.0]}})
    calls = []

    def runner(cmd, log_path, timeout_s):
        out = Path(cmd[cmd.index("--out") + 1])
        calls.append((out.name, cmd[cmd.index("--tour") + 1], cmd[cmd.index("--floor-friction") + 1],
                      cmd[cmd.index("--action-delay-ms") + 1], "--foot-timeconst" in cmd))
        (out / "summary.txt").write_text(slow_at_40 if "B" in out.name and "40ms" in out.name else good)
        return 0

    a, b = _run_dir(tmp_path, "A"), _run_dir(tmp_path, "B")
    out = tmp_path / "acc"
    assert fc.main([str(a), str(b), "--accept", "team", "--out", str(out)], runner=runner) == 0
    assert calls == [("A@200_mu1_20ms", "team", "1", "20", False), ("A@200_mu1_40ms", "team", "1", "40", False),
                     ("B@200_mu1_20ms", "team", "1", "20", False), ("B@200_mu1_40ms", "team", "1", "40", False)]
    md = (out / "summary.md").read_text()
    assert "## Acceptance: team" in md
    assert "| A@200 | PASS | PASS | **PASS** |" in md
    assert "| B@200 | PASS | FAIL (1 criteria) | FAIL |" in md
    assert "| vx 0.3: actual >= 0.22 m/s | PASS +0.280 | **FAIL** +0.200 |" in md
    printed = capsys.readouterr().out
    assert "Acceptance (team) A@200: PASS" in printed and "Acceptance (team) B@200: FAIL" in printed
    with pytest.raises(SystemExit):
        fc.main([str(a), "--accept", "team", "--tour", "slow", "--out", str(out)], runner=runner)
