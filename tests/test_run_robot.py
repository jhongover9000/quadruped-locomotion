"""scripts/run_robot.py, power-on check -> stand up -> policy -> sit down: on the fake bus
(the robot path: commands, caps, watchdog gaps, the power-on refusal) and in sim (the
physics: the stand-up works with the bring-up cap and fails below the lift torque)."""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from quadruped_rl.deploy import moteus_io  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "policies" / "released" / "ppo_rough_astra_v1"     # run_robot.py's default
ONNX = RELEASE / "policy.onnx"
needs_release = pytest.mark.skipif(not ONNX.exists() or ONNX.stat().st_size < 10_000,
                                   reason="released policy not here (git lfs pull)")
SHORT = ["--stand-s", "0.4", "--hold-s", "0.1", "--still-s", "0.2", "--sit-s", "0.4"]


@pytest.fixture
def run_robot():
    spec = importlib.util.spec_from_file_location("run_robot", ROOT / "scripts" / "run_robot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture_fake(monkeypatch, pose=None, before_cycle=None):
    """MoteusIO.fake, recording each bus cycle's time; ``pose``: another power-on pose;
    ``before_cycle(bus)``: called before each cycle (to change what the bus reports)."""
    made = []
    original = moteus_io.MoteusIO.fake.__func__

    def fake(cls, config, joint_names, torque_limit, q_urdf=None):
        io = original(cls, config, joint_names, torque_limit,
                      q_urdf=pose if pose is not None else q_urdf)
        bus, inner = io.transport, io.transport.cycle
        bus.times = []

        async def timed(commands, **kwargs):
            if before_cycle is not None:
                before_cycle(bus)
            bus.times.append(time.monotonic())
            return await inner(commands, **kwargs)

        bus.cycle = timed
        made.append(io)
        return io

    monkeypatch.setattr(moteus_io.MoteusIO, "fake", classmethod(fake))
    return made


@needs_release
def test_fake_bus_runs_every_phase_capped_without_watchdog_gaps(run_robot, monkeypatch, tmp_path):
    made = _capture_fake(monkeypatch)
    rc = run_robot.main(["--fake", "--release", str(RELEASE), *SHORT, "--walk", "0.3", "0", "0",
                         "--walk-s", "0.2", "--out", str(tmp_path)])
    assert rc == 0
    io = made[0]
    bus = io.transport
    kinds = [{c[0] for c in cycle} for cycle in bus.sent]
    first_position = next(i for i, k in enumerate(kinds) if "position" in k)
    assert any(k == {"stop"} for k in kinds[:first_position])        # stopped before moving
    assert kinds[-1] == {"stop"}                                      # and at the end
    commands = [kw for cycle in bus.sent for kind, _, kw in cycle if kind == "position"]
    assert all(kw["maximum_torque"] == pytest.approx(20.0) for kw in commands)
    # From the first position command to the last, no gap reaches the controllers' watchdog
    # (the policy is loaded before the stand-up, not between it and the policy).
    times = np.array([t for t, k in zip(bus.times, kinds) if "position" in k])
    assert np.diff(times).max() < io.config.command_timeout_s

    log = np.load(tmp_path / "log.npz")
    phases = list(log["phases"])
    seen = [phases[int(p)] for p in log["phase"]]
    assert {"start", "stand", "hold", "policy", "sit"} <= set(seen) and "damp" not in seen
    assert not log["tripped"].any()
    assert np.allclose(log["q_target"][-1], log["q"][0])              # sat down where it began
    summary = (tmp_path / "summary.txt").read_text(encoding="utf-8")
    assert "power-on check: seated pose OK" in summary and "motors stopped" in summary


def test_blend_in_sends_the_damping_request_as_it_is_after_a_trip(run_robot):
    """Fading in, the target is part way from the held pose; once the safety layer has
    tripped, its request goes out unchanged (with damping_kp > 0 a faded target would pull
    the legs back towards the stand pose)."""
    class Bus:
        convention = "motor"

        def __init__(self):
            self.sent = []

        def send_targets(self, q, kp, kd):
            self.sent.append(np.array(q))

    class Safety:
        tripped = False

    bus, safety = Bus(), Safety()
    blend = run_robot.BlendIn(bus, np.zeros(12), ticks=25, safety=safety)
    q = np.full(12, 0.3)
    blend.send_targets(q, 50.0, 2.0)
    assert 0.0 < bus.sent[-1][0] < 0.01                              # fading in
    safety.tripped = True
    blend.send_targets(q, 16.6, 2.0)
    np.testing.assert_allclose(bus.sent[-1], q)
    np.testing.assert_allclose(blend.last, q)


@needs_release
def test_fake_bus_trip_during_the_fade_damps_where_the_legs_are(run_robot, monkeypatch, tmp_path):
    """The robot tips over 5 ticks into the policy, inside the 0.5 s fade-in: from then on
    every command is damping moteus delivers (kp_scale = kd_scale) at the measured pose, for
    --damp-s, then the motors stop; no sit-down."""
    def tip_over(bus):
        positions = sum(1 for cycle in bus.sent if cycle and cycle[0][0] == "position")
        if positions == 20 + 5 + 5:                      # stand 0.4 s + hold 0.1 s + 5 ticks
            bus.attitude = (1.0, 0.0, 0.0, 0.0)           # the pi3hat's attitude upside down

    made = _capture_fake(monkeypatch, before_cycle=tip_over)
    rc = run_robot.main(["--fake", "--release", str(RELEASE), *SHORT, "--damp-s", "0.2",
                         "--out", str(tmp_path)])
    assert rc == 1
    io = made[0]
    commands = [cycle for cycle in io.transport.sent if cycle and cycle[0][0] == "position"]
    kp_scale = np.array([[c[2]["kp_scale"] for c in cycle] for cycle in commands])
    kd_scale = np.array([[c[2]["kd_scale"] for c in cycle] for cycle in commands])
    rev = np.array([[c[2]["position"] for c in cycle] for cycle in commands])
    damping = np.flatnonzero(np.all(np.isclose(kp_scale, kd_scale), axis=1))
    assert damping[0] == 30 and np.array_equal(damping, np.arange(30, len(commands)))
    assert np.all(kd_scale[30:] > 0.0) and len(commands) == 31 + 10   # the trip, then --damp-s 0.2
    # the fake joints sit where the last policy command put them: damping holds exactly that
    assert np.abs(rev[29] - rev[24]).max() > 1e-4                     # not the held pose
    np.testing.assert_allclose(rev[30:], np.broadcast_to(rev[29], rev[30:].shape), atol=1e-12)
    assert [c[0] for c in io.transport.sent[-1]] == ["stop"] * 12
    log = np.load(tmp_path / "log.npz")
    seen = {list(log["phases"])[int(p)] for p in log["phase"]}
    assert "damp" in seen and "sit" not in seen
    assert "SAFETY TRIP: tilt" in (tmp_path / "summary.txt").read_text(encoding="utf-8")


@needs_release
def test_fake_bus_does_not_move_unless_powered_on_seated(run_robot, monkeypatch, tmp_path):
    standing = [0.2, 0.92, 2.04] * 4                                  # URDF, not the seated pose
    made = _capture_fake(monkeypatch, pose=standing)
    with pytest.raises(SystemExit, match="seated"):
        run_robot.main(["--fake", "--release", str(RELEASE), *SHORT, "--out", str(tmp_path)])
    kinds = [{c[0] for c in cycle} for cycle in made[0].transport.sent]
    assert all("position" not in k for k in kinds) and kinds[-1] == {"stop"}
    assert "power-on check FAILED" in (tmp_path / "summary.txt").read_text(encoding="utf-8")


@needs_release
def test_sim_stands_up_runs_the_policy_and_sits_down(run_robot, tmp_path):
    pytest.importorskip("mjlab")
    rc = run_robot.main(["--sim", "--release", str(RELEASE), "--still-s", "1", "--sit-s", "2",
                         "--out", str(tmp_path)])
    assert rc == 0
    log = np.load(tmp_path / "log.npz")
    phases = list(log["phases"])
    ph = np.array([phases[int(p)] for p in log["phase"]])
    assert (ph == "policy").sum() == 50 and not log["tripped"].any()
    hold_end = np.flatnonzero(ph == "hold")[-1]
    assert np.abs(log["q"][hold_end] - log["q_target"][hold_end]).max() < 0.35
    # The hand-over fades the policy in: no step in the targets (13 deg in one tick without).
    steps = np.abs(np.diff(log["q_target"][hold_end:hold_end + 26], axis=0))
    assert steps.max() < np.radians(3.0)
    assert np.nanmax(log["torque"]) <= 20.0 + 1e-6                     # the bring-up cap held
    assert "touching the ground at the end: False" in (tmp_path / "summary.txt").read_text(encoding="utf-8")


@needs_release
def test_sim_stand_up_fails_safely_below_the_lift_torque(run_robot, tmp_path):
    pytest.importorskip("mjlab")
    rc = run_robot.main(["--sim", "--release", str(RELEASE), "--torque-cap", "12", "--sit-s", "1",
                         "--out", str(tmp_path)])
    assert rc == 0
    summary = (tmp_path / "summary.txt").read_text(encoding="utf-8")
    assert "stand FAILED" in summary
    log = np.load(tmp_path / "log.npz")
    seen = {list(log["phases"])[int(p)] for p in log["phase"]}
    assert "policy" not in seen and "sit" in seen
