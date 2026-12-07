"""The moteus / pi3hat driver against a fake bus: units, joint map, gains, faults, IMU frame,
and the whole onboard loop (PolicyRunner + SafetyLayer) on top of it. No hardware needed."""

import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from quadruped_rl.deploy.moteus_io import (GainCeilingError, MoteusIO, load_hardware_config,
                                           rotation_rpy_deg)
from quadruped_rl.deploy.obs_builder import projected_gravity_from_quat
from quadruped_rl.deploy.policy_runner import HardwareInterface
from quadruped_rl.deploy.safety import SafetyConfig, SafetyLayer
from quadruped_rl.robots import load_robot

ROOT = Path(__file__).resolve().parents[1]
ROBOT = "astra_stance2"
TWO_PI = 2 * np.pi


@pytest.fixture
def robot():
    return load_robot(ROBOT)


@pytest.fixture
def cfg():
    return load_hardware_config("astra_pi3hat")


def _stand_urdf(robot):
    hw = robot.hardware
    return np.asarray(hw["offset"]) + np.asarray(hw["sign"]) * np.asarray(robot.default_joint_pos)


def _spec(robot):
    """A policy_spec for the robot, by hand (as tests/test_deploy.py builds one)."""
    terms, start = [], 0
    for name, dim in (("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_command", 3),
                      ("joint_pos_rel", 12), ("joint_vel", 12), ("last_action", 12)):
        terms.append({"name": name, "dim": dim, "start": start, "end": start + dim, "scale": 1.0})
        start += dim
    act = robot.actuator
    return {
        "observation": {"dim": start, "terms": terms},
        "joints": {"names": robot.joint_names, "default_joint_pos": robot.default_joint_pos,
                   "position_limits": None},
        "action": {"dim": 12, "scale_per_joint": [0.25] * 12},
        "actuator": {"kp": act.kp, "kd": act.kd, "velocity_limit": act.velocity_limit},
        "timing": {"control_dt": 0.02},
        "hardware": {"sign": robot.hardware["sign"], "offset": robot.hardware["offset"]},
    }


def _rev(io, q_urdf):
    """The controllers' output position for URDF angles: q = sign * 2 pi * rev + offset."""
    return io.sign * (np.asarray(q_urdf) - io.offset) / TWO_PI


def test_astra_config_covers_every_joint(robot, cfg):
    assert sorted(s.joint for s in cfg.servos) == sorted(robot.joint_names)
    assert cfg.kp_ceiling == pytest.approx(318.0) and cfg.kd_ceiling == pytest.approx(38.2)
    np.testing.assert_allclose(cfg.imu_world_gravity, [0, 0, 1])      # the pi3hat's world: z down
    # the robot's wiring: ids <leg><joint>, moteus legs 1 FR, 2 FL, 3 RL, 4 RR, one per bus
    by = {s.joint: s for s in cfg.servos}
    for leg_no, leg in ((1, "FR"), (2, "FL"), (3, "RL"), (4, "RR")):
        for j_no, j in ((1, "hip"), (2, "thigh"), (3, "calf")):
            s = by[f"{leg}_{j}_joint"]
            assert (s.id, s.bus) == (10 * leg_no + j_no, leg_no)
            assert s.sign in (1, -1)
    assert cfg.power_on_urdf_rad == {"hip": 0.0, "thigh": None, "calf": 0.0}


def test_calibration_signs_and_offsets(robot, cfg):
    """A joint with sign -1 turns the other way in revolutions, readings undo it exactly,
    and velocities follow the sign."""
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit)
    assert set(io.sign) == {1.0, -1.0}                  # the real calibration has both
    q = np.linspace(-0.4, 2.6, 12)
    io.send_targets(q, robot.actuator.kp, robot.actuator.kd)
    sent = np.array([c[2]["position"] for c in io.transport.sent[-1]])
    np.testing.assert_allclose(sent, _rev(io, q), atol=1e-12)
    np.testing.assert_allclose(io.read_state().q, q, atol=1e-12)
    fr_calf = robot.joint_names.index("FR_calf_joint")  # sign -1, offset 0.12875
    assert io.sign[fr_calf] == -1.0
    assert sent[fr_calf] == pytest.approx(-(q[fr_calf] - 0.12875) / TWO_PI)
    for s in io.servos:
        io.transport.velocity[s.id] = 0.5                # rev/s at every output
    np.testing.assert_allclose(io.read_state().dq, io.sign * 0.5 * TWO_PI, atol=1e-12)


def test_targets_become_revolutions_with_scaled_gains(robot, cfg):
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit)
    q = np.linspace(-1.0, 2.5, 12)
    io.send_targets(q, robot.actuator.kp, robot.actuator.kd)
    commands = io.transport.sent[-1]
    assert [c[0] for c in commands] == ["position"] * 12
    rev = _rev(io, q)
    for i, (_, cid, kw) in enumerate(commands):
        assert cid == io.servos[i].id
        assert kw["position"] == pytest.approx(rev[i])
        assert kw["velocity"] == 0.0 and kw["feedforward_torque"] == 0.0
        assert kw["kp_scale"] == pytest.approx(robot.actuator.kp[i] / 318.0)
        assert kw["kd_scale"] == pytest.approx(robot.actuator.kd[i] / 38.2)
        assert kw["kd_scale"] < kw["kp_scale"]          # moteus clamps kd_scale to kp_scale
        assert kw["maximum_torque"] == pytest.approx(20.0)      # the config's bring-up cap
        assert kw["watchdog_timeout"] == pytest.approx(0.1)


def test_readings_come_back_in_radians_in_joint_order(robot, cfg):
    q = _stand_urdf(robot)
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit, q_urdf=q)
    s = io.read_state()
    np.testing.assert_allclose(s.q, q, atol=1e-12)
    np.testing.assert_allclose(s.dq, 0.0)
    # the fake pi3hat reports level as the real one does (roll 180 deg, z-down world); with
    # the config's world_gravity that is level in the trunk frame (the old sign read it upside down)
    np.testing.assert_allclose(s.gravity, [0, 0, -1], atol=1e-12)
    assert np.isfinite(s.t) and io.faults == []
    # the policy's joint order rules, not the config's
    order = list(reversed(robot.joint_names))
    io2 = MoteusIO.fake(cfg, order, robot.actuator.torque_limit, q_urdf=q[::-1])
    np.testing.assert_allclose(io2.read_state().q, q[::-1], atol=1e-12)


def test_gains_above_the_ceiling_are_refused(robot, cfg, tmp_path):
    text = (ROOT / "configs" / "hardware" / "astra_pi3hat.yaml").read_text(encoding="utf-8")
    per_rev = tmp_path / "per_rev.yaml"
    per_rev.write_text(text.replace("units: per_rad", "units: per_rev"), encoding="utf-8")
    cfg_rev = load_hardware_config(per_rev)
    assert cfg_rev.kp_ceiling == pytest.approx(318.0 / TWO_PI)
    io = MoteusIO.fake(cfg_rev, robot.joint_names, robot.actuator.torque_limit)
    with pytest.raises(GainCeilingError, match="calf"):
        io.send_targets(_stand_urdf(robot), robot.actuator.kp, robot.actuator.kd)
    assert io.transport.sent == []                              # nothing was sent


def test_faults_timeouts_and_silence_read_nan(robot, cfg):
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit, q_urdf=_stand_urdf(robot))
    bus = io.transport
    cid = {s.joint: s.id for s in io.servos}
    bus.fault[cid["FR_calf_joint"]] = 39            # outside limit
    bus.silent.add(cid["FL_thigh_joint"])           # no reply
    bus.mode[cid["RR_thigh_joint"]] = 11            # timeout
    s = io.read_state()
    bad = {robot.joint_names.index(j) for j in ("FR_calf_joint", "FL_thigh_joint", "RR_thigh_joint")}
    assert set(np.flatnonzero(np.isnan(s.q))) == bad
    text = "; ".join(io.faults)
    assert "FR_calf_joint: fault 39 (outside limit)" in text
    assert "FL_thigh_joint: no reply" in text and "RR_thigh_joint: in timeout" in text
    io.stop()                                                   # stop clears the fault
    assert [c[0] for c in bus.sent[-1]] == ["stop"] * 12


def test_imu_mounted_upside_down_in_a_z_down_world(robot, cfg):
    """A pi3hat reporting x forward, y right, z down, relative to a z-down world."""
    cfg.imu_rotation = rotation_rpy_deg(180, 0, 0)
    cfg.imu_world_gravity = np.array([0.0, 0.0, 1.0])
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit)
    rng = np.random.default_rng(0)
    flip = np.diag([1.0, -1.0, -1.0])            # z-up world <-> z-down world, and trunk <-> IMU
    for _ in range(5):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R_world_trunk = np.zeros(9)
        mujoco.mju_quat2Mat(R_world_trunk, q)
        R_world_trunk = R_world_trunk.reshape(3, 3)
        R_zdown_imu = flip @ R_world_trunk @ flip  # the IMU's attitude in its own world frame
        quat_imu = np.zeros(4)
        mujoco.mju_mat2Quat(quat_imu, R_zdown_imu.flatten())
        w_trunk = rng.normal(size=3)
        io.transport.attitude = tuple(quat_imu)
        io.transport.rate_dps = tuple(np.degrees(flip @ w_trunk))
        s = io.read_state()
        np.testing.assert_allclose(s.gravity, projected_gravity_from_quat(q), atol=1e-9)
        np.testing.assert_allclose(s.gyro, w_trunk, atol=1e-9)


def test_power_on_pose_check(robot, cfg):
    """Seated rest pose: hip and calf at 0 (thigh free). A joint 36 deg off (one motor turn
    through the 10:1 gearbox) means the robot was not powered on in that pose."""
    names = robot.joint_names
    seated = np.array([0.0 if ("hip" in n or "calf" in n) else 1.3 for n in names])
    io = MoteusIO.fake(cfg, names, robot.actuator.torque_limit, q_urdf=seated)
    q = io.read_state().q
    np.testing.assert_allclose(q, seated, atol=1e-12)
    assert io.power_on_problems(q) == []
    off = seated.copy()
    off[names.index("RL_calf_joint")] += np.radians(36.0)
    problems = io.power_on_problems(off)
    assert len(problems) == 1 and problems[0].startswith("RL_calf_joint reads +36.0 deg")
    assert io.power_on_problems(np.full(12, np.nan))            # no reply is flagged too
    assert io.power_on_problems(_stand_urdf(robot))             # standing is not the rest pose


def test_the_onboard_loop_runs_on_the_driver(robot, cfg, tmp_path):
    """PolicyRunner + SafetyLayer on MoteusIO: a zero policy holds the standing pose; a
    controller fault turns every command into damping that moteus delivers (it clamps
    kd_scale to kp_scale, so kp_scale = kd_scale, as run_robot.py sets damping_kp) at the
    measured pose, and the joint that reads nothing gets no spring."""
    pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    from torch import nn

    from quadruped_rl.algorithms.ppo.networks import EmpiricalNormalization
    from quadruped_rl.deploy import export
    from quadruped_rl.deploy.policy_runner import PolicyRunner

    lin = nn.Linear(45, 12)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.zero_()
    onnx_path = export.export_onnx(export.DeployActor(EmpiricalNormalization(45, eps=0.0),
                                                      nn.Sequential(lin)), tmp_path / "zero.onnx")
    spec = _spec(robot)
    stand = _stand_urdf(robot)
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit, q_urdf=stand)
    assert isinstance(io, HardwareInterface) and io.convention == "motor"
    damping_kp = np.asarray(robot.actuator.kd) * cfg.kp_ceiling / cfg.kd_ceiling
    runner = PolicyRunner(onnx_path, spec, io, SafetyLayer(spec, SafetyConfig(damping_kp=damping_kp)))
    rec = runner.step()
    assert not rec.safety.tripped
    np.testing.assert_allclose(rec.obs[9:21], 0.0, atol=1e-6)            # q - default = 0
    sent = io.transport.sent[-1]
    np.testing.assert_allclose([c[2]["position"] for c in sent], _rev(io, stand), atol=1e-9)
    io.transport.fault[io.servos[0].id] = 33                             # a driver fault
    rec = runner.step()
    assert rec.safety.tripped and "non-finite" in rec.safety.reason
    faulted, *others = io.transport.sent[-1]
    assert faulted[1] == io.servos[0].id and faulted[2]["kp_scale"] == 0.0
    for c in others:
        assert c[2]["kd_scale"] > 0.0 and c[2]["kp_scale"] == pytest.approx(c[2]["kd_scale"])
    np.testing.assert_allclose([c[2]["position"] for c in others], _rev(io, stand)[1:], atol=1e-9)


def test_robot_check_runs_on_a_fake_bus():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "robot_check.py"), "--fake",
                          "--seconds", "0.3", "--hz", "10"], capture_output=True, text=True,
                         env=env, cwd=ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "FR_hip_joint" in out.stdout and "faults: none" in out.stdout
    assert "gain scales" in out.stdout and "Motors stopped." in out.stdout
    assert "kp 0.157, 0.157, 0.252" in out.stdout                 # the robot side's scales
