"""Policy export and the hardware-agnostic deployment code (src/quadruped_rl/deploy/,
envs/backends/mujoco_cpu.py, scripts/export_policy.py).

Runs on the CPU. The tests that use the reference run skip when its outputs are not on this
machine. The observation self-check against the training environment builds an mjlab
environment: ``pytest -m sim``.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

from quadruped_rl.deploy import export
from quadruped_rl.deploy.obs_builder import (
    ObservationBuilder,
    projected_gravity_from_quat,
)
from quadruped_rl.deploy.policy_runner import PolicyRunner, State
from quadruped_rl.deploy.safety import SafetyConfig, SafetyLayer

ROOT = Path(__file__).resolve().parents[1]
REF_RUN = ROOT / "outputs" / "ppo" / "rough_velocity" / "astra_K_heading_s0"
REF_CKPT = "model_1500.pt"
needs_ref = pytest.mark.skipif(not (REF_RUN / "checkpoints" / REF_CKPT).exists(),
                               reason="reference run outputs not on this machine")

NAMES = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
DEFAULT = [0.2, 0.65, -1.1, -0.2, 0.65, -1.1, 0.2, 0.65, -1.1, -0.2, 0.65, -1.1]
SIGN = [1, -1, 1, -1, -1, 1, 1, -1, 1, -1, -1, 1]
OFFSET = [0.0, np.pi / 2, np.pi] * 4
TERMS = ["base_ang_vel", "projected_gravity", "velocity_command", "joint_pos_rel", "joint_vel",
         "last_action"]


def make_spec(limits=None, scale=0.25, velocity_limit=20.0) -> dict:
    """A hand-built policy_spec with the reference layout (no run needed)."""
    terms, start = [], 0
    for name in TERMS:
        dim = 3 if name in TERMS[:3] else 12
        terms.append({"name": name, "dim": dim, "start": start, "end": start + dim, "scale": 1.0})
        start += dim
    return {
        "observation": {"dim": start, "terms": terms},
        "joints": {"names": NAMES, "default_joint_pos": DEFAULT,
                   "position_limits": limits or [[-0.45, 0.45], [0.0, 1.57], [-2.75, -0.17]] * 4},
        "action": {"dim": 12, "scale_per_joint": [scale] * 12},
        "actuator": {"kp": [50, 50, 80] * 4, "kd": [2, 2, 3.2] * 4,
                     "velocity_limit": [velocity_limit] * 12},
        "timing": {"control_dt": 0.02},
        "hardware": {"sign": SIGN, "offset": OFFSET},
    }


# ---- export -----------------------------------------------------------------------

@needs_ref
def test_onnx_export_matches_pytorch(tmp_path):
    import onnxruntime as ort

    actor = export.load_actor(REF_RUN, REF_CKPT)
    path = export.export_onnx(actor, tmp_path / "policy.onnx")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["obs"]
    assert [o.name for o in sess.get_outputs()] == ["action"]
    assert sess.get_inputs()[0].shape[1] == 45 and sess.get_outputs()[0].shape[1] == 12
    for batch in (1, 7):                                   # dynamic batch
        out = sess.run(["action"], {"obs": np.zeros((batch, 45), np.float32)})[0]
        assert out.shape == (batch, 12)
    ckpt = REF_RUN / "checkpoints" / REF_CKPT
    result = export.verify(path, ckpt, obs=np.zeros((3, 45), np.float32))
    assert result["max_abs_diff_random"] < 1e-5 and result["max_abs_diff_real"] < 1e-5
    assert result["n_random"] == 2000

    # a graph that differs from the checkpoint fails loudly
    with torch.no_grad():
        actor.actor[0].bias += 0.01
    bad = export.export_onnx(actor, tmp_path / "bad.onnx")
    with pytest.raises(export.ExportError, match="disagree"):
        export.verify(bad, ckpt)


@needs_ref
def test_policy_spec_slices_cover_n_obs():
    spec = export.policy_spec(REF_RUN, REF_CKPT)
    json.dumps(spec)                                       # plain JSON
    terms = spec["observation"]["terms"]
    assert [t["name"] for t in terms] == TERMS
    assert terms[0]["start"] == 0
    for a, b in zip(terms, terms[1:]):
        assert a["end"] == b["start"]
    assert all(t["end"] - t["start"] == t["dim"] for t in terms)
    assert terms[-1]["end"] == spec["observation"]["dim"] == 45
    assert spec["onnx"]["input"]["shape"] == ["batch", 45]
    # the J/K lineage: absolute scale 0.25, read from the config
    assert spec["action"]["scale_mode"] == "absolute"
    assert spec["action"]["scale_per_joint"] == [0.25] * 12
    assert spec["joints"]["names"] == NAMES and spec["joints"]["default_joint_pos"] == DEFAULT
    assert spec["timing"]["control_dt"] == pytest.approx(0.02)
    assert spec["hardware"]["sign"] == SIGN
    assert len(spec["joints"]["position_limits"]) == 12
    assert spec["source"]["iteration"] == 1500


def test_test_vectors_reproduce_the_onnx_outputs(tmp_path):
    """test_vectors.json content: realistic observations (vector 0 standing level), the
    ONNX outputs for them, shapes, dtype and a tolerance; plain JSON that round-trips."""
    import onnxruntime as ort

    from quadruped_rl.algorithms.ppo.networks import EmpiricalNormalization, mlp

    torch.manual_seed(0)
    actor = export.DeployActor(EmpiricalNormalization(45), mlp(45, [32, 16], 12, "elu")).eval()
    path = export.export_onnx(actor, tmp_path / "policy.onnx")
    spec = make_spec()
    spec["onnx"] = {"file": "policy.onnx"}
    spec["commands"] = {"lin_vel_x": [-0.2, 0.3], "lin_vel_y": [-0.15, 0.15], "ang_vel_z": [-0.5, 0.5]}
    tv = json.loads(json.dumps(export.make_test_vectors(path, spec)))
    assert tv["format"] == export.TEST_VECTORS_FORMAT and tv["onnx_file"] == "policy.onnx"
    assert tv["input"] == {"name": "obs", "dtype": "float32", "shape": [64, 45]}
    assert tv["output"] == {"name": "action", "dtype": "float32", "shape": [64, 12]}
    assert tv["tolerance"]["max_abs"] == export.TEST_VECTORS_TOL and tv["generation"]["seed"] == 0
    obs = np.asarray(tv["obs"], np.float32)
    act = np.asarray(tv["action"], np.float32)
    assert obs.shape == (64, 45) and act.shape == (64, 12) and np.isfinite(act).all()
    np.testing.assert_array_equal(obs[0], np.r_[0, 0, 0, 0, 0, -1, np.zeros(39)])   # standing
    np.testing.assert_allclose(np.linalg.norm(obs[:, 3:6], axis=1), 1.0, atol=1e-6)
    assert (obs[:, 3:5] != 0).any(axis=1)[1:].all() and (obs[:, 5] < -0.95).all()   # small tilts
    assert (obs[:, 6] >= -0.2).all() and (obs[:, 6] <= 0.3).all()                   # command ranges
    assert np.abs(obs[:, 9:21]).max() <= 0.3
    # the file's numbers reproduce the network, row by row (as the robot server checks them)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rows = np.concatenate([sess.run(["action"], {"obs": obs[i:i + 1]})[0] for i in range(64)])
    assert np.abs(rows - act).max() < tv["tolerance"]["max_abs"]
    with torch.no_grad():
        assert np.abs(actor(torch.from_numpy(obs)).numpy() - act).max() < 1e-5
    # deterministic
    assert export.make_test_vectors(path, spec)["obs"] == tv["obs"]


def test_action_scales_follow_the_builder():
    from quadruped_rl.robots import load_robot

    robot = load_robot("astra_stance2")
    mode, _, per_joint = export.action_scales(robot, {"scale": 0.5, "scale_mode": "effort_relative"})
    assert mode == "effort_relative"
    assert per_joint[:3] == pytest.approx([0.5 * 30 / 50, 0.5 * 30 / 50, 0.5 * 30 / 80])
    assert export.action_scales(robot, {"scale": 0.25})[2] == [0.25] * 12


# ---- observation builder ----------------------------------------------------------

def test_obs_builder_layout_against_hand_built_example():
    b = ObservationBuilder(make_spec())
    gyro, grav, cmd = [0.1, -0.2, 0.3], [0.0, 0.0, -2.0], [0.5, -0.1, 0.8]
    q = np.array(DEFAULT) + np.arange(12) * 0.01
    dq = np.arange(12) * -0.5
    last = np.linspace(-1, 1, 12)
    obs = b.build(gyro, grav, cmd, q, dq, last)
    expected = np.concatenate([gyro, [0.0, 0.0, -1.0], cmd, np.arange(12) * 0.01, dq, last])
    assert obs.dtype == np.float32 and obs.shape == (45,)
    np.testing.assert_allclose(obs, expected, atol=1e-6)
    parts = b.split(obs)
    np.testing.assert_allclose(parts["joint_vel"], dq, atol=1e-6)
    # last_action None means zeros (start-up)
    assert np.all(b.build(gyro, grav, cmd, q, dq, None)[33:] == 0.0)


def test_projected_gravity_from_quaternion():
    np.testing.assert_allclose(projected_gravity_from_quat([1, 0, 0, 0]), [0, 0, -1], atol=1e-12)
    # roll +90 deg about x: the body's y axis points up, so gravity is along -y
    c = np.cos(np.pi / 4)
    np.testing.assert_allclose(projected_gravity_from_quat([c, c, 0, 0]), [0, -1, 0], atol=1e-12)
    # pitch +90 deg about y (nose down): the body's x axis points down, gravity along +x
    np.testing.assert_allclose(projected_gravity_from_quat([c, 0, c, 0]), [1, 0, 0], atol=1e-12)
    # yaw does not change it
    np.testing.assert_allclose(projected_gravity_from_quat([c, 0, 0, c]), [0, 0, -1], atol=1e-12)
    b = ObservationBuilder(make_spec())
    z = np.zeros(12)
    via_quat = b.build(np.zeros(3), None, np.zeros(3), z, z, z, quat_wxyz=[c, c, 0, 0])
    assert via_quat[3:6] == pytest.approx([0, -1, 0], abs=1e-6)


def test_motor_joint_conversion_round_trip():
    b = ObservationBuilder(make_spec())
    rng = np.random.default_rng(0)
    q = rng.uniform(-2, 2, 12)
    np.testing.assert_allclose(b.motor_to_joint(b.joint_to_motor(q)), q, atol=1e-12)
    np.testing.assert_allclose(b.motor_vel_to_joint(b.joint_vel_to_motor(q)), q, atol=1e-12)
    motor = b.joint_to_motor(DEFAULT)
    assert motor[1] == pytest.approx(np.pi / 2 - 0.65)      # thigh: sign -1, offset pi/2
    assert motor[2] == pytest.approx(np.pi - 1.1)           # calf: sign +1, offset pi
    assert motor[3] == pytest.approx(0.2)                   # FL hip: sign -1


# ---- safety -----------------------------------------------------------------------

def _level():
    return np.array([0.0, 0.0, -1.0])


def test_safety_clamps_limits_and_rate():
    spec = make_spec()
    s = SafetyLayer(spec, SafetyConfig(joint_margin=0.05, max_step=0.1))
    q = np.array(DEFAULT)
    # first step: rate-limited from the measured q
    target = q + 0.3
    out = s.apply(target, q, _level(), 0.0, 0.0)
    assert not out.tripped
    np.testing.assert_allclose(out.q_target, np.minimum(q + 0.1, s.q_max), atol=1e-12)
    assert out.clamped_rate == 12
    # then from the previous target
    out2 = s.apply(target, q, _level(), 0.02, 0.02)
    assert np.all(out2.q_target - out.q_target <= 0.1 + 1e-12)
    # position limits with the margin
    s.reset()
    far = np.full(12, 10.0)
    for i in range(200):
        out = s.apply(far, q, _level(), i * 0.02, i * 0.02)
    lim = np.array(spec["joints"]["position_limits"])
    np.testing.assert_allclose(out.q_target, lim[:, 1] - 0.05, atol=1e-12)
    assert out.clamped_limit == 12
    np.testing.assert_allclose(out.kp, spec["actuator"]["kp"])


def test_default_rate_limit_is_velocity_limit_times_dt():
    s = SafetyLayer(make_spec(velocity_limit=20.0))
    np.testing.assert_allclose(s.max_step, 0.4)


def test_safety_tilt_cutoff_latches():
    s = SafetyLayer(make_spec(), SafetyConfig(max_tilt_rad=0.5))
    q = np.array(DEFAULT)
    assert not s.apply(q, q, _level(), 0, 0).tripped
    tilted = np.array([np.sin(0.6), 0.0, -np.cos(0.6)])       # 0.6 rad
    out = s.apply(q, q, tilted, 0.02, 0.02)
    assert out.tripped and "tilt" in out.reason
    np.testing.assert_allclose(out.kp, 0.0)
    np.testing.assert_allclose(out.kd, make_spec()["actuator"]["kd"])   # damping request
    np.testing.assert_allclose(out.q_target, q)
    # level again: still tripped until the operator resets
    assert s.apply(q, q, _level(), 0.04, 0.04).tripped
    s.reset()
    assert not s.apply(q, q, _level(), 0.06, 0.06).tripped


def test_safety_watchdog_and_estop():
    s = SafetyLayer(make_spec(), SafetyConfig(watchdog_s=0.1))
    q = np.array(DEFAULT)
    assert not s.apply(q, q, _level(), 1.0, 1.05).tripped
    out = s.apply(q, q, _level(), 1.0, 1.2)                   # sensor data 0.2 s old
    assert out.tripped and "watchdog" in out.reason
    s.reset()
    assert not s.apply(q, q, _level(), 2.0, 2.0).tripped
    s.estop("button")
    out = s.apply(q, q, _level(), 2.02, 2.02)
    assert out.tripped and out.reason == "button" and s.trips == ["button"]
    s.estop("again")                                          # latched: first reason kept
    assert s.reason == "button"


def test_safety_zero_torque_mode_and_non_finite():
    s = SafetyLayer(make_spec(), SafetyConfig(fault_mode="zero_torque"))
    q = np.array(DEFAULT)
    out = s.apply(np.full(12, np.nan), q, _level(), 0, 0)
    assert out.tripped and "non-finite" in out.reason
    assert np.all(out.kp == 0) and np.all(out.kd == 0)


def test_safety_damping_kp_holds_the_measured_pose_and_not_a_placeholder():
    """With damping_kp (moteus clamps kd_scale to kp_scale, so damping needs kp > 0) the fault
    target matters: it is the measured pose, and a joint that reads no value gets kp 0 rather
    than a spring towards its placeholder target."""
    dkp = np.array([16.6, 16.6, 26.6] * 4)
    s = SafetyLayer(make_spec(), SafetyConfig(damping_kp=dkp))
    q = np.array(DEFAULT)
    q[4] = np.nan                                             # FL_thigh: no reading
    out = s.apply(np.array(DEFAULT), q, _level(), 0, 0)
    assert out.tripped and "non-finite" in out.reason
    read = np.isfinite(q)
    np.testing.assert_allclose(out.q_target[read], q[read])
    np.testing.assert_allclose(out.kp[read], dkp[read])
    assert out.kp[4] == 0.0 and np.all(np.isfinite(out.q_target))
    np.testing.assert_allclose(out.kd, make_spec()["actuator"]["kd"])


# ---- policy runner ----------------------------------------------------------------

def _counting_onnx(path: Path) -> Path:
    """An ONNX policy whose action is last_action + 1 (shows the feedback)."""
    from torch import nn

    from quadruped_rl.algorithms.ppo.networks import EmpiricalNormalization

    norm = EmpiricalNormalization(45, eps=0.0)
    lin = nn.Linear(45, 12)
    with torch.no_grad():
        lin.weight.zero_()
        lin.weight[:, 33:45] = torch.eye(12)
        lin.bias.fill_(1.0)
    return export.export_onnx(export.DeployActor(norm, nn.Sequential(lin)), path)


class FakeInterface:
    """Simulated clock: a step costs ``step_cost`` seconds, sleep advances the clock."""

    convention = "policy"

    def __init__(self, step_cost: float = 0.005):
        self.t = 0.0
        self.step_cost = step_cost
        self.reads, self.sent = [], []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s

    def read_state(self) -> State:
        self.reads.append(self.t)
        z = np.zeros(12)
        return State(q=np.array(DEFAULT), dq=z, gyro=np.zeros(3), t=self.t,
                     gravity=np.array([0.0, 0.0, -1.0]))

    def send_targets(self, q_target, kp, kd) -> None:
        self.t += self.step_cost
        self.sent.append((np.array(q_target), np.array(kp), np.array(kd)))


def test_policy_runner_rate_feedback_and_safety(tmp_path):
    onnx_path = _counting_onnx(tmp_path / "count.onnx")
    spec = make_spec(scale=0.01)
    hw = FakeInterface(step_cost=0.005)
    safety = SafetyLayer(spec, SafetyConfig(joint_margin=0.0, max_step=1.0))
    runner = PolicyRunner(onnx_path, spec, hw, safety)
    records = []
    stats = runner.run(steps=5, on_step=records.append)
    # fixed rate: reads on the 20 ms grid, no overruns
    np.testing.assert_allclose(hw.reads, [0.0, 0.02, 0.04, 0.06, 0.08], atol=1e-9)
    assert stats.steps == 5 and stats.overruns == 0
    # last_action feedback: action_k = k + 1
    for k, rec in enumerate(records):
        np.testing.assert_allclose(rec.action, k + 1, atol=1e-6)
        np.testing.assert_allclose(rec.obs[33:45], k, atol=1e-6)
        np.testing.assert_allclose(rec.q_target_policy, np.array(DEFAULT) + 0.01 * (k + 1))
    np.testing.assert_allclose(runner.last_action, 5.0)
    # safety applied: thigh upper limit 1.57 is never exceeded once the targets grow
    runner2 = PolicyRunner(onnx_path, make_spec(scale=0.5), FakeInterface(), SafetyLayer(
        make_spec(scale=0.5), SafetyConfig(joint_margin=0.0, max_step=10.0)))
    recs = []
    runner2.run(steps=4, on_step=recs.append)
    assert recs[-1].q_target_policy[1] > 1.57
    assert recs[-1].safety.q_target[1] == pytest.approx(1.57)
    assert recs[-1].safety.clamped_limit > 0


def test_policy_runner_counts_overruns_and_sends_damping_after_trip(tmp_path):
    onnx_path = _counting_onnx(tmp_path / "count.onnx")
    spec = make_spec(scale=0.01)
    hw = FakeInterface(step_cost=0.03)                      # slower than 50 Hz
    runner = PolicyRunner(onnx_path, spec, hw, SafetyLayer(spec))
    stats = runner.run(steps=4)
    assert stats.overruns == 3
    runner.safety.estop("test")
    runner.step()
    _, kp, kd = hw.sent[-1]
    assert np.all(kp == 0) and np.all(kd > 0)
    assert runner.stats.trips == ["test"]


def test_policy_runner_converts_motor_convention(tmp_path):
    onnx_path = _counting_onnx(tmp_path / "count.onnx")
    spec = make_spec(scale=0.0)                             # q_target = default
    b = ObservationBuilder(spec)

    class MotorInterface(FakeInterface):
        convention = "motor"

        def read_state(self):
            s = super().read_state()
            s.q = b.joint_to_motor(s.q)
            return s

    hw = MotorInterface()
    runner = PolicyRunner(onnx_path, spec, hw, SafetyLayer(spec))
    rec = runner.step()
    np.testing.assert_allclose(rec.obs[9:21], 0.0, atol=1e-6)       # q - default = 0
    np.testing.assert_allclose(hw.sent[-1][0], b.joint_to_motor(DEFAULT), atol=1e-9)


# ---- plain MuJoCo backend ---------------------------------------------------------

@needs_ref
def test_mujoco_cpu_backend_stands_with_the_policy(tmp_path):
    pytest.importorskip("mjlab")
    # numpy DC-motor clip == mjlab's
    from mjlab.actuator.dc_actuator import dc_motor_clip as mj_clip

    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend, dc_motor_clip
    from quadruped_rl.robots import robot_from_dict

    rng = np.random.default_rng(0)
    tau, dq = rng.uniform(-60, 60, 50), rng.uniform(-40, 40, 50)
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)
    ref = mj_clip(t64(tau), t64(250.0), t64(22.6), t64(30.0), t64(dq)).numpy()
    np.testing.assert_allclose(dc_motor_clip(tau, dq, 30.0, 250.0, 22.6), ref, atol=1e-9)

    config = export.load_config(REF_RUN)
    spec = export.policy_spec(REF_RUN, REF_CKPT, config=config)
    onnx_path = export.export_onnx(export.load_actor(REF_RUN, REF_CKPT), tmp_path / "p.onnx")
    backend = MujocoCpuBackend(robot_from_dict(config["robot"]), config["task"])
    runner = PolicyRunner(onnx_path, spec, backend, SafetyLayer(spec))
    runner.run(duration_s=2.0)
    assert not runner.safety.tripped
    assert not backend.base_contact() and backend.base_height() > 0.35
    assert abs(backend.now() - 2.0) < 1e-6


@pytest.mark.sim
@needs_ref
def test_observation_builder_matches_training_env():
    """The most valuable check: deployment observation == training observation."""
    pytest.importorskip("mjlab")
    import copy

    from quadruped_rl.envs.backends.mujoco_cpu import check_observations
    from quadruped_rl.robots import robot_from_dict

    config = export.load_config(REF_RUN)
    robot = robot_from_dict(config["robot"])
    spec = export.policy_spec(REF_RUN, REF_CKPT, config=config)
    result = check_observations(robot, config["task"], spec, n_states=6)
    assert result["ok"], result["per_term"]
    # and it catches a mismatch: a wrong default pose or a flipped hardware sign
    bad = copy.deepcopy(spec)
    bad["joints"]["default_joint_pos"][2] += 0.05
    assert not check_observations(robot, config["task"], bad, n_states=2)["ok"]
    bad = copy.deepcopy(spec)
    bad["hardware"]["sign"][1] *= -1
    assert not check_observations(robot, config["task"], bad, n_states=2)["ok"]


# ---- plain MuJoCo backend on an evaluation course (sim2sim.py --course) -------------

RELEASE = ROOT / "policies" / "released" / "ppo_rough_astra_v1"
needs_release = pytest.mark.skipif(
    not (RELEASE / "policy.onnx").exists() or (RELEASE / "policy.onnx").stat().st_size < 10_000,
    reason="release policy not checked out (git lfs pull?)")


def _release_config():
    from quadruped_rl.robots import robot_from_dict

    config = export.load_config(RELEASE / "config.yaml")
    return config, robot_from_dict(config["robot"])


def test_mujoco_cpu_backend_builds_a_course():
    """The gauntlet lane is compiled into the CPU model where mjlab's generator puts it
    (CourseLane's frame), with the course friction; spawn poses stand on it."""
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("mjlab")
    from quadruped_rl.envs import courses as C
    from quadruped_rl.envs.backends.mujoco_cpu import CourseLane, MujocoCpuBackend, build_mj_model

    config, robot = _release_config()
    course = C.load_course("gauntlet")
    backend = MujocoCpuBackend(robot, config["task"], course=course)
    lane = CourseLane(course, backend)
    m, d = backend.model, backend.data
    assert lane.x0 == pytest.approx(-C.course_length(course) / 2) and lane.lane_y == 0.0
    prims = C.lane_primitives(course)
    for k, p in enumerate(prims):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"course_l0_{k}")
        assert g >= 0 and m.geom_friction[g, 0] == pytest.approx(p.friction)
    flat = build_mj_model(robot, config["task"])
    assert not any(flat.geom(i).name.startswith("course") for i in range(flat.ngeom))

    # ground under the lane (rays from above, beside the robot) == the course profile
    gid = np.zeros(1, np.int32)
    for s in lane.sections:
        if s.type in ("rough", "blocks"):
            continue
        x = s.x0 + 0.5 * s.length + 0.01
        y = lane.lane_y + 0.6
        dist = mujoco.mj_ray(m, d, np.array([lane.x0 + x, y, 5.0]), np.array([0.0, 0.0, -1.0]),
                             None, 1, -1, gid)
        assert 5.0 - dist == pytest.approx(float(lane.ground(lane.x0 + x, y)), abs=1e-5), s.label
        # (a wave heightfield is piecewise linear between its nodes)
        assert 5.0 - dist == pytest.approx(float(C.nominal_height(lane.sections, x)), abs=1e-3)
    assert float(lane.ground(lane.x0 - 3.0, 0.0)) == 0.0          # the border, off the lane

    # lane start: as the flat spawn, at the lane origin; feet on the ground
    pos, quat = lane.spawn_pose(lane.spawn_x, clearance=0.0)
    np.testing.assert_allclose(pos, [lane.x0 + lane.spawn_x, 0.0, robot.base_height_nominal], atol=1e-3)
    np.testing.assert_allclose(quat, [1, 0, 0, 0], atol=1e-12)
    # on the 20 deg incline and the first stairs tread: tilted with the slope / level, every
    # foot at or above the ground, the lowest one at the clearance
    radius = m.geom_size[backend.foot_geom_ids[0]][0]
    for label, tilt in (("incline 20", 20.0), ("stairs up", 0.0), ("blocks", 0.0)):
        s = next(s for s in lane.sections if s.label == label)
        pos, quat = lane.spawn_pose(s.x0 + 0.4, clearance=0.02)
        backend.reset(pos, quat)
        assert lane.section_at(lane.course_x(backend.base_pos())) == s.index
        rot = d.xmat[backend.trunk_id].reshape(3, 3)
        assert np.degrees(np.arcsin(rot[2, 0])) == pytest.approx(tilt, abs=1e-6)   # nose up
        feet = backend.foot_positions()
        gap = feet[:, 2] - radius - lane.ground(feet[:, 0], feet[:, 1])
        assert gap.min() == pytest.approx(0.02, abs=1e-6), label
        assert not backend.base_contact()


def test_sim2sim_course_argument():
    script = _load_script("sim2sim")
    course, label = script.load_course_arg("gauntlet")
    assert course["kind"] == "gauntlet" and label == "gauntlet"
    course, label = script.load_course_arg("ladders", "stairs")
    assert course["kind"] == "gauntlet" and label == "ladders/stairs"
    with pytest.raises(ValueError, match="--ladder"):
        script.load_course_arg("ladders")
    with pytest.raises(ValueError, match="beacon"):
        script.load_course_arg("beacon")


@needs_release
def test_sim2sim_course_run_respawns_past_a_failure():
    """The released policy on a short course with a 0.5 m wall it cannot climb: the failure
    is recorded, the robot respawns on top of the wall and walks to the finish line."""
    import argparse

    pytest.importorskip("mjlab")
    from quadruped_rl.envs import courses as C

    script = _load_script("sim2sim")
    course = C.load_course("gauntlet")
    course["sections"] = [
        {"type": "flat", "length_m": 2.0, "label": "start"},
        {"type": "stairs", "n": 3, "rise_m": 0.05, "tread_m": 0.3, "direction": "up", "label": "steps"},
        {"type": "curb", "length_m": 1.0, "height_m": 0.5, "label": "wall"},
        {"type": "flat", "length_m": 2.5, "label": "finish"}]
    course["outcome"] = {"stuck_window_s": 2.0, "stuck_progress_m": 0.3}
    inputs = script.load_inputs(argparse.Namespace(release=RELEASE))
    result = script.run_course(inputs, course, progress=False)
    rows = {r["label"]: r for r in result["sections"]}
    assert result["finished"] and rows["finish"]["cleared"]
    assert rows["start"]["entry"] == "start" and rows["start"]["cleared"]
    assert rows["wall"]["entry"] == "respawn"
    events = [e for e in result["events"] if e["respawn_x_m"] is not None]
    assert len(events) == len(result["events"]) >= 1
    assert result["first_failure"]["section"] in ("steps", "wall")
    assert sum(r["falls"] + len(r["trips"]) + r["stuck"] for r in rows.values()) == len(events)
    assert rows["finish"]["knee_rms"] > 0 and rows["finish"]["knee_peak"] <= 30.0 + 1e-6
    meta = {"label": "x", "onnx": "x", "robot": "astra", "mujoco": "3", "control_hz": 50,
            "physics_dt": 0.005, "actuator": "dc_motor", "check_obs": "skipped", "falls": 0,
            "trips": 0, "stuck": 0, "respawns": len(events), "overruns": 0, "knee_rating": 5.0,
            "course": "test", "course_length_m": 6.4, "course_seed": 0}
    text = script.format_course_summary(meta, result)
    assert "Events:" in text and all(label in text for label in rows)


# ---- export_policy.py -------------------------------------------------------------

def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_ref
def test_export_policy_writes_bundle_and_refuses_overwrite(tmp_path, capsys):
    script = _load_script("export_policy")
    course = tmp_path / "course_x"
    course.mkdir()
    (course / "summary.txt").write_text("course summary line\n")
    (course / "meta.json").write_text("{}")
    argv = [str(REF_RUN), "--checkpoint", REF_CKPT, "--name", "rel", "--out", str(tmp_path / "out"),
            "--eval", str(course)]
    assert script.main(argv) == 0
    rel = tmp_path / "out" / "rel"
    for f in ("policy.onnx", "model.pt", "config.yaml", "robot.yaml", "policy_spec.json",
              "test_vectors.json", "README.md", "eval/course_x/summary.txt", "eval/course_x/meta.json"):
        assert (rel / f).exists(), f
    spec = json.loads((rel / "policy_spec.json").read_text())
    assert spec["observation"]["dim"] == 45 and spec["source"]["release"] == "rel"
    assert spec["onnx"]["test_vectors"] == {"file": "test_vectors.json", "n": 64,
                                            "tolerance_max_abs": export.TEST_VECTORS_TOL}
    assert len(json.loads((rel / "test_vectors.json").read_text())["action"]) == 64
    card = (rel / "README.md").read_text()
    assert "`test_vectors.json`" in card
    front = card.split("---")[1]
    assert "library_name: onnx" in front
    for tag in ("robotics", "reinforcement-learning", "legged-locomotion", "mujoco"):
        assert f"- {tag}" in front
    assert not any(line.startswith("license:") for line in front.splitlines())
    assert "course summary line" in card and "hf upload" in card
    assert not list((tmp_path / "out").glob(".*partial"))

    mtime = (rel / "policy.onnx").stat().st_mtime_ns
    assert script.main(argv) == 2                                  # refuses
    assert "--force" in capsys.readouterr().err
    assert (rel / "policy.onnx").stat().st_mtime_ns == mtime
    assert script.main(argv + ["--force"]) == 0
