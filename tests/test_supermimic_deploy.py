"""SuperMimic deployment: the observation (deploy/supermimic.py), the export
(deploy/supermimic_export.py) and the onboard loop with them.

Runs on the CPU with small random networks; no checkpoint needed. The comparisons with
SuperMimic's own code (third_party/supermimic) skip when it does not import. The check against
SuperMimic's training environment needs a checkpoint and clips:
``scripts/sim2sim_supermimic.py <export> --check-env <checkpoint>``.
"""

import pathlib

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")

from quadruped_rl.deploy import supermimic_export as sx
from quadruped_rl.deploy.policy_runner import PolicyRunner, State
from quadruped_rl.deploy.safety import SafetyLayer
from quadruped_rl.deploy.supermimic import (
    ReferenceMotion,
    SuperMimicObservation,
    goal_features,
    history_layout,
)

NAMES = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]
HOME = [0.0, 0.7854, -1.5708] * 4
SIGN = [1, -1, 1, -1, -1, 1, 1, -1, 1, -1, -1, 1]
OFFSET = [0.0, np.pi / 2, np.pi] * 4
SMALL = {"encoder_hidden": [16, 8], "decoder_hidden": [16, 8], "latent_dim": 4, "history": 10,
         "obs_term_scale": [1.0, 5.0, 2.0, 1.0, 1.0],
         "goal_term_scale": [1.0, 5.0, 1.0, 2.0, 1.0, 2.6], "decoder_last_gain": 0.01,
         "goal_dim": 340, "nj": 12}


def supermimic_or_skip():
    try:
        from quadruped_rl.algorithms.supermimic.backend import ensure_importable

        ensure_importable()
        import supermimic.envs.mdp.motion_library as ml
        import supermimic.policy.nets as nets
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"third_party/supermimic does not import: {e}")
    return ml, nets


def spec(dim: int = 760) -> dict:
    """The parts of policy_spec.json the observation, runner and safety layer read."""
    return {
        "robot": "astra",
        "observation": {"dim": dim, "history": {"length": 10},
                        "goal": {"future_frames": 10, "standing_height": 0.3886}},
        "joints": {"names": NAMES, "default_joint_pos": HOME,
                   "position_limits": [[-3.0, 3.0]] * 12},
        "action": {"scale_per_joint": [0.15, 0.15, 0.09375] * 4},
        "actuator": {"kp": [50.0, 50.0, 80.0] * 4, "kd": [2.0, 2.0, 3.2] * 4,
                     "velocity_limit": [20.0] * 12},
        "timing": {"control_dt": 0.02, "physics_dt": 0.005, "decimation": 4},
        "hardware": {"sign": SIGN, "offset": OFFSET},
        "onnx": {"file": "policy.onnx"},
    }


def random_quats(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ---- observation ---------------------------------------------------------------------------

def test_goal_features_match_supermimic():
    ml, _ = supermimic_or_skip()
    rng = np.random.default_rng(0)
    n = 32
    ref = dict(root_pos_w=rng.normal(size=(n, 3)), root_quat_w=random_quats(rng, n),
               joint_pos=rng.normal(size=(n, 12)), root_lin_vel_w=rng.normal(size=(n, 3)),
               root_ang_vel_w=rng.normal(size=(n, 3)), joint_vel=rng.normal(size=(n, 12)))
    ours = goal_features(**ref, default_joint_pos=HOME)
    t = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in ref.items()}
    theirs = ml.goal_features(ml.RefState(**t), torch.as_tensor(HOME, dtype=torch.float64))
    assert ours.shape == (n, 34)
    np.testing.assert_allclose(ours, theirs.numpy(), atol=1e-9)


def test_history_is_term_major_oldest_first_and_filled_at_start():
    b = SuperMimicObservation(spec(), ReferenceMotion.standing(HOME, 0.3886, 50))
    readings = []
    for k in range(3):
        q = np.asarray(HOME) + 0.01 * (k + 1)
        dq, gyro, act = np.full(12, k + 1.0), np.full(3, 0.1 * (k + 1)), np.full(12, -(k + 1.0))
        obs = b.build(gyro, [0.0, 0.0, -1.0], None, q, dq, act)
        readings.append((q - np.asarray(HOME), dq, gyro, act))
        parts = b.split(obs)
        if k == 0:     # the first reading fills every step
            np.testing.assert_allclose(parts["joint_vel"], np.ones((10, 12)))
    parts = b.split(obs)
    np.testing.assert_allclose(parts["joint_vel"][:8], 1.0)            # oldest: the first reading
    np.testing.assert_allclose(parts["joint_vel"][8:, 0], [2.0, 3.0])  # newest last
    np.testing.assert_allclose(parts["joint_pos_rel"][-1], readings[-1][0], atol=1e-6)
    np.testing.assert_allclose(parts["base_ang_vel"][-1], readings[-1][2], atol=1e-6)
    np.testing.assert_allclose(parts["last_action"][-1], readings[-1][3])
    np.testing.assert_allclose(parts["projected_gravity"], np.tile([0, 0, -1.0], (10, 1)))
    # term-major: the joint velocity block is obs[120:240], [step t-9 ... step t]
    lay = {t["name"]: t for t in history_layout(12)}
    assert (lay["joint_vel"]["start"], lay["joint_vel"]["end"]) == (120, 240)
    assert lay["last_action"]["end"] == 420
    np.testing.assert_allclose(obs[120 + 9 * 12:240], 3.0)
    # the goal of a standing clip: q_ref - default 0, gravity [0, 0, -1], height
    g = parts["goal"]
    assert g.shape == (10, 34)
    np.testing.assert_allclose(g[:, :24], 0.0)
    np.testing.assert_allclose(g[:, 24:27], np.tile([0, 0, -1.0], (10, 1)), atol=1e-7)
    np.testing.assert_allclose(g[:, 33], 0.3886, atol=1e-6)


def test_goal_window_starts_one_frame_ahead_advances_per_tick_and_clamps_at_the_clip_end():
    # SuperMimic's env advances its command once right after a reset, so with the robot at
    # frame 0 the first window starts at frame 1 (checked against the env on a walking clip
    # by scripts/sim2sim_supermimic.py --check-env).
    n = 5
    motion = ReferenceMotion(joint_pos=np.tile(HOME, (n, 1)), joint_vel=np.zeros((n, 12)),
                             root_pos_w=np.c_[np.zeros((n, 2)), [0.30, 0.31, 0.32, 0.33, 0.34]],
                             root_quat_w=np.tile([1.0, 0, 0, 0], (n, 1)),
                             root_lin_vel_w=np.zeros((n, 3)), root_ang_vel_w=np.zeros((n, 3)),
                             default_joint_pos=HOME)
    b = SuperMimicObservation(spec(), motion)
    heights = []
    for _ in range(3):
        obs = b.build(np.zeros(3), [0, 0, -1.0], None, HOME, np.zeros(12), None)
        heights.append(b.split(obs)["goal"][:, 33])
    np.testing.assert_allclose(heights[0], [0.31, 0.32, 0.33] + [0.34] * 7, atol=1e-6)
    np.testing.assert_allclose(heights[2], [0.33] + [0.34] * 9, atol=1e-6)
    assert b.frame == 4 and b.last_frame == 3
    b.reset()
    obs = b.build(np.zeros(3), [0, 0, -1.0], None, HOME, np.zeros(12), None)
    np.testing.assert_allclose(b.split(obs)["goal"][0, 33], 0.31, atol=1e-6)
    b.reset(frame=2)
    obs = b.build(np.zeros(3), [0, 0, -1.0], None, HOME, np.zeros(12), None)
    np.testing.assert_allclose(b.split(obs)["goal"][:2, 33], [0.33, 0.34], atol=1e-6)


def test_npz_clip_reads_the_root_body(tmp_path):
    t = 5
    pos = np.zeros((t, 3, 3))
    pos[:, 1, 2] = 0.4
    quat = np.tile([1.0, 0, 0, 0], (t, 3, 1))
    path = tmp_path / "clip.npz"
    np.savez(path, joint_pos=np.tile(HOME, (t, 1)), joint_vel=np.zeros((t, 12)),
             body_names=np.array(["world_like", "trunk", "FR_thigh"]), body_pos_w=pos,
             body_quat_w=quat, body_lin_vel_w=np.zeros_like(pos), body_ang_vel_w=np.zeros_like(pos))
    m = ReferenceMotion.from_npz(path, HOME)
    assert m.num_frames == t and m.name == "clip"
    np.testing.assert_allclose(m.features[:, 33], 0.4)
    np.savez(path, joint_pos=np.tile(HOME, (t, 1)), joint_vel=np.zeros((t, 12)),
             body_names=np.array(["trunk"]), body_pos_w=pos[:, 1:2], body_quat_w=quat[:, 1:2],
             body_lin_vel_w=np.zeros((t, 1, 3)), body_ang_vel_w=np.zeros((t, 1, 3)),
             fps=np.array(30.0))
    with pytest.raises(ValueError, match="fps"):
        ReferenceMotion.from_npz(path, HOME)


# ---- export ---------------------------------------------------------------------------------

def small_checkpoint(seed: int = 0) -> dict:
    """A trainer-checkpoint-shaped dict with a small random policy (SuperMimic's key names)."""
    torch.manual_seed(seed)
    a = sx.SuperMimicActor(12, 10, 10, SMALL["latent_dim"], SMALL["encoder_hidden"],
                           SMALL["decoder_hidden"])
    for p in a.parameters():
        torch.nn.init.normal_(p, std=0.3)
    sd = {"encoders.motion.scale": torch.rand(340) + 0.2, "decoder.scale": torch.rand(420) + 0.2}
    sd.update({f"encoders.motion.mlp.net.{k}": v for k, v in a.encoder.state_dict().items()})
    sd.update({f"decoder.mlp.net.{k}": v for k, v in a.decoder.state_dict().items()})
    return {"policy": sd, "config": {"policy": dict(SMALL), "robot": "astra",
                                     "log_root": pathlib.PureWindowsPath("C:/runs")},
            "iteration": 7}


def test_actor_matches_supermimic_policy():
    _, nets = supermimic_or_skip()
    ckpt = small_checkpoint()
    actor = sx.SuperMimicActor.from_checkpoint(ckpt)
    ref = sx.reference_policy(ckpt)
    assert ref is not None
    x = torch.randn(64, 760)
    with torch.no_grad():
        np.testing.assert_allclose(actor(x).numpy(), ref(x[:, :420], x[:, 420:]).numpy(), atol=1e-6)


def test_onnx_export_matches_torch(tmp_path):
    ckpt = small_checkpoint()
    actor = sx.SuperMimicActor.from_checkpoint(ckpt)
    path = sx.export_onnx(actor, tmp_path / "policy.onnx")
    obs = np.random.default_rng(0).normal(size=(128, 760)).astype(np.float32)
    s = dict(spec(), observation={**spec()["observation"]})
    res = sx.verify(path, actor, obs=obs, spec=s)
    assert res["max_abs_diff_onnx_vs_torch_given"] < 1e-5
    vec = sx.make_test_vectors(path, s, n=8)
    assert np.asarray(vec["obs"]).shape == (8, 760) and np.asarray(vec["action"]).shape == (8, 12)
    # vector 0: standing still and level, standing reference
    o0 = SuperMimicObservation(s, ReferenceMotion.standing(HOME, 0.3886, 20)).split(
        np.asarray(vec["obs"][0], dtype=np.float32))
    np.testing.assert_allclose(o0["projected_gravity"], np.tile([0, 0, -1.0], (10, 1)))
    np.testing.assert_allclose(o0["goal"][:, 33], 0.3886, atol=1e-6)


def test_load_checkpoint_reads_paths_and_refuses_code(tmp_path):
    ckpt = small_checkpoint()
    ckpt["config"]["data"] = {"npz_dir": pathlib.Path("data/npz")}    # a concrete path class
    torch.save(ckpt, tmp_path / "ok.pt")
    back = sx.load_checkpoint(tmp_path / "ok.pt")
    assert isinstance(back["config"]["log_root"], pathlib.PurePath)
    assert str(back["config"]["data"]["npz_dir"]).replace("\\", "/") == "data/npz"

    torch.save({"policy": {}, "config": {"x": Evil()}}, tmp_path / "bad.pt")
    with pytest.raises(Exception, match="(?i)unsupported global|weights_only"):
        sx.load_checkpoint(tmp_path / "bad.pt")


class Evil:
    def __reduce__(self):
        return (print, ("this must never run",))


# ---- the onboard loop ---------------------------------------------------------------------

class FakeRobot:
    """Holds still at the default pose (motor convention) and records what it is sent."""

    convention = "motor"

    def __init__(self):
        self.t, self.sent = 0.0, []

    def read_state(self):
        q = np.asarray(OFFSET) + np.asarray(SIGN) * np.asarray(HOME)
        return State(q=q, dq=np.zeros(12), gyro=np.zeros(3), t=self.t,
                     gravity=np.array([0.0, 0.0, -1.0]))

    def send_targets(self, q, kp, kd):
        self.sent.append(np.asarray(q))
        self.t += 0.02

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_policy_runner_with_supermimic_observation(tmp_path):
    ckpt = small_checkpoint()
    actor = sx.SuperMimicActor.from_checkpoint(ckpt)
    path = sx.export_onnx(actor, tmp_path / "policy.onnx")
    s = spec()
    builder = SuperMimicObservation(s, ReferenceMotion.standing(HOME, 0.3886, 100))
    robot = FakeRobot()
    runner = PolicyRunner(path, s, robot, SafetyLayer(s), builder=builder)
    recs = [runner.step() for _ in range(5)]
    assert builder.frame == 6       # the first window started at frame 1
    assert builder.last_frame == 5
    # the last action goes back into the history: the newest last_action of tick k is tick k-1's
    for prev, cur in zip(recs, recs[1:]):
        np.testing.assert_allclose(builder.split(cur.obs)["last_action"][-1], prev.action, atol=1e-6)
    # the ONNX output becomes q_target = default + scale * action, sent in motor angles
    with torch.no_grad():
        a = actor(torch.as_tensor(recs[-1].obs[None])).numpy()[0]
    np.testing.assert_allclose(recs[-1].action, a, atol=1e-5)
    q_policy = np.asarray(HOME) + np.asarray(s["action"]["scale_per_joint"]) * a
    q_safe = recs[-1].safety.q_target
    np.testing.assert_allclose(robot.sent[-1], np.asarray(OFFSET) + np.asarray(SIGN) * q_safe)
    assert np.all(np.abs(q_safe - q_policy) <= 0.4 + 1e-9)    # within the rate limit
