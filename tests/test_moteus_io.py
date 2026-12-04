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
from quadruped_rl.deploy.safety import SafetyLayer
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


def test_astra_config_covers_every_joint(robot, cfg):
    assert sorted(s.joint for s in cfg.servos) == sorted(robot.joint_names)
    assert len({s.id for s in cfg.servos}) == 12
    assert cfg.kp_ceiling == pytest.approx(318.0) and cfg.kd_ceiling == pytest.approx(7.16)


def test_targets_become_revolutions_with_scaled_gains(robot, cfg):
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit)
    q = np.linspace(-1.0, 2.5, 12)
    io.send_targets(q, robot.actuator.kp, robot.actuator.kd)
    commands = io.transport.sent[-1]
    assert [c[0] for c in commands] == ["position"] * 12
    for i, (_, cid, kw) in enumerate(commands):
        assert cid == io.servos[i].id
        assert kw["position"] == pytest.approx(q[i] / TWO_PI)
        assert kw["velocity"] == 0.0 and kw["feedforward_torque"] == 0.0
        assert kw["kp_scale"] == pytest.approx(robot.actuator.kp[i] / 318.0)
        assert kw["kd_scale"] == pytest.approx(robot.actuator.kd[i] / 7.16)
        assert kw["maximum_torque"] == pytest.approx(12.0)      # the config's bring-up cap
        assert kw["watchdog_timeout"] == pytest.approx(0.1)


def test_readings_come_back_in_radians_in_joint_order(robot, cfg):
    q = _stand_urdf(robot)
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit, q_urdf=q)
    s = io.read_state()
    np.testing.assert_allclose(s.q, q, atol=1e-12)
    np.testing.assert_allclose(s.dq, 0.0)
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
    bus.fault[3] = 39                   # FR calf: outside limit
    bus.silent.add(5)                   # FL thigh: no reply
    bus.mode[8] = 11                    # RR thigh: timeout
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


def test_homing_sends_set_output_nearest(robot, cfg):
    io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit)
    with pytest.raises(ValueError, match="home_pose_urdf_rad"):
        io.set_output_nearest()                                 # null in the config
    q = np.linspace(0.1, 1.2, 12)
    io.set_output_nearest(q)
    commands = io.transport.sent[-1]
    assert [c[0] for c in commands] == ["nearest"] * 12
    assert [c[2]["position"] for c in commands] == pytest.approx(list(q / TWO_PI))
    np.testing.assert_allclose(io.read_state().q, q, atol=1e-12)


def test_the_onboard_loop_runs_on_the_driver(robot, cfg, tmp_path):
    """PolicyRunner + SafetyLayer on MoteusIO: a zero policy holds the standing pose; a
    controller fault turns every command into damping."""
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
    runner = PolicyRunner(onnx_path, spec, io, SafetyLayer(spec))
    rec = runner.step()
    assert not rec.safety.tripped
    np.testing.assert_allclose(rec.obs[9:21], 0.0, atol=1e-6)            # q - default = 0
    sent = io.transport.sent[-1]
    np.testing.assert_allclose([c[2]["position"] for c in sent], stand / TWO_PI, atol=1e-9)
    io.transport.fault[3] = 33                                           # a driver fault
    rec = runner.step()
    assert rec.safety.tripped and "non-finite" in rec.safety.reason
    sent = io.transport.sent[-1]
    assert all(c[2]["kp_scale"] == 0.0 and c[2]["kd_scale"] > 0.0 for c in sent)


def test_robot_check_runs_on_a_fake_bus():
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "robot_check.py"), "--fake",
                          "--seconds", "0.3", "--hz", "10"], capture_output=True, text=True,
                         env=env, cwd=ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "FR_hip_joint" in out.stdout and "faults: none" in out.stdout
    assert "gain scales" in out.stdout and "Motors stopped." in out.stdout
