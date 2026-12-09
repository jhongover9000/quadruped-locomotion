"""Exports a SuperMimic motion-tracking actor (third_party/supermimic) to ONNX, with test
vectors and its policy spec: the contract deploy/supermimic.py and the robot code follow.

    ckpt = load_checkpoint("supermimic_motion_tracking.pt")   # torch's restricted loader
    actor = SuperMimicActor.from_checkpoint(ckpt)              # obs [B, 760] -> action [B, 12]
    export_onnx(actor, "policy.onnx")                          # input "obs", output "action"
    verify("policy.onnx", actor)                               # onnxruntime == torch
    spec = policy_spec(ckpt, robot, checkpoint_path=...)       # saved as policy_spec.json

The graph is the deterministic policy (SuperMimic's actor has no sampling):

    action = Decoder(cat[tanh(Encoder(goal * goal_scale)), history * history_scale])

with obs = [history (420), goal (340)] as deploy/supermimic.py lays it out; the fixed
per-term scales (1 / obs_term_scale, 1 / goal_term_scale of the training config) are buffers
of the checkpoint and part of the graph. The action mapping is not: the robot code computes
``q_target = default_joint_pos + scale_per_joint * action`` from the spec.

The checkpoint is the trainer's whole state (world model, policy, critic, optimizers, sampler
statistics, config; supermimic training/loop.py). Only ``policy`` and ``config`` are used. It
is read with ``torch.load(weights_only=True)``: tensors and plain containers, plus the path
objects its config holds, read as pure paths; anything else is refused, never executed.

What the checkpoint does not record (its config's env.action_scale and env.stiffness are
null, so they came from the robot spec): the default pose, gains, torque limit and action
scale. The robot spec was generated (robots/supermimic_port.py) from configs/robots/<robot>.yaml
and the velocity task's action block (scale 0.25, effort_relative: 0.25 * torque_limit / kp),
so ``policy_spec`` takes them from there. For Astra the checkpoint's own randomization
ranges (friction 0.3-1.5, encoder bias 0.015) show it was trained with the 12-02 robot YAML
(origin/testdog-training), which has the same pose, gains, torque limits and model as the
current one.
"""

from __future__ import annotations

import datetime
import hashlib
import pathlib
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from quadruped_rl.deploy import supermimic as sm
from quadruped_rl.deploy.export import (ONNX_INPUT, ONNX_OUTPUT, OPSET, ExportError, action_scales,
                                        git_commit, joint_limits, onnx_session)

SPEC_FORMAT = "quadruped_rl.supermimic_policy_spec/1"
TEST_VECTORS_FORMAT = "quadruped_rl.test_vectors/1"
TEST_VECTORS_TOL = 1e-4
VERIFY_TOL = 1e-4
STAND_HEIGHT_TOL = 0.01

# The pickled config holds pathlib.WindowsPath / PosixPath objects (the trainer's Windows
# paths). Read them as pure paths: allowed on any OS, and no filesystem access. Python 3.13
# pickles them as pathlib._local.<class>, older versions as pathlib.<class>.
SAFE_GLOBALS = [(pure, f"{module}.{name}")
                for module in ("pathlib", "pathlib._local")
                for name, pure in (("WindowsPath", pathlib.PureWindowsPath),
                                   ("PureWindowsPath", pathlib.PureWindowsPath),
                                   ("PosixPath", pathlib.PurePosixPath),
                                   ("PurePosixPath", pathlib.PurePosixPath))]


# ---- loading ------------------------------------------------------------------------

def load_checkpoint(path) -> dict:
    """The checkpoint dict, through torch's restricted unpickler only."""
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "policy" not in ckpt or "config" not in ckpt:
        raise ExportError(f"{path}: not a SuperMimic trainer checkpoint (no policy / config)")
    return ckpt


def sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def mlp(in_dim: int, hidden, out_dim: int) -> nn.Sequential:
    """Linear + SiLU per hidden layer, linear output (supermimic world_model/dynamics.MLP)."""
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(in_dim, int(h)), nn.SiLU()]
        in_dim = int(h)
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)


class SuperMimicActor(nn.Module):
    """obs [B, history_dim + goal_dim] -> action [B, nj], scales inside."""

    def __init__(self, nj: int, history: int, future_frames: int, latent_dim: int,
                 encoder_hidden, decoder_hidden):
        super().__init__()
        self.nj, self.history, self.future_frames = nj, history, future_frames
        self.history_dim = history * (3 * nj + 6)
        self.goal_dim = future_frames * (2 * nj + 10)
        self.encoder = mlp(self.goal_dim, encoder_hidden, latent_dim)
        self.decoder = mlp(latent_dim + self.history_dim, decoder_hidden, nj)
        self.register_buffer("goal_scale", torch.ones(self.goal_dim))
        self.register_buffer("history_scale", torch.ones(self.history_dim))

    @property
    def num_obs(self) -> int:
        return self.history_dim + self.goal_dim

    @property
    def num_actions(self) -> int:
        return self.nj

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        hist, goal = obs[..., :self.history_dim], obs[..., self.history_dim:]
        z = torch.tanh(self.encoder(goal * self.goal_scale))
        return self.decoder(torch.cat([z, hist * self.history_scale], dim=-1))

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> SuperMimicActor:
        pc = ckpt["config"]["policy"]
        nj, history = int(pc["nj"]), int(pc["history"])
        feat = 2 * nj + 10
        future, extra = divmod(int(pc["goal_dim"]), feat)
        if extra:
            raise ExportError(f"goal_dim {pc['goal_dim']} is not a whole number of {feat}-value "
                              "frames (anchor observations are not supported)")
        actor = cls(nj, history, future, int(pc["latent_dim"]), pc["encoder_hidden"],
                    pc["decoder_hidden"])
        sd = ckpt["policy"]
        unknown = [k for k in sd if not k.startswith(("encoders.motion.", "decoder."))]
        if unknown:
            raise ExportError(f"policy has parts this export does not know: {unknown[:4]}")
        mapped = {"goal_scale": sd["encoders.motion.scale"], "history_scale": sd["decoder.scale"]}
        for src, dst in (("encoders.motion.mlp.net.", "encoder."), ("decoder.mlp.net.", "decoder.")):
            mapped.update({dst + k[len(src):]: v for k, v in sd.items() if k.startswith(src)})
        actor.load_state_dict(mapped, strict=True)
        actor.iteration = int(ckpt.get("iteration", -1))
        return actor.eval()


def reference_policy(ckpt: dict):
    """SuperMimic's own Policy (third_party/supermimic policy/nets.py) with the checkpoint's
    weights, for checking SuperMimicActor against it; None if it cannot be imported."""
    try:
        from quadruped_rl.algorithms.supermimic.backend import ensure_importable

        ensure_importable()
        from supermimic.policy.nets import Policy, PolicyCfg
    except Exception:  # noqa: BLE001 - the reference code or its dependencies are missing
        return None
    pc = dict(ckpt["config"]["policy"])
    cfg = PolicyCfg(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in pc.items()})
    policy = Policy(cfg)
    policy.load_state_dict(ckpt["policy"], strict=True)
    return policy.eval()


# ---- ONNX ---------------------------------------------------------------------------

def export_onnx(actor: SuperMimicActor, path) -> Path:
    """Write ``actor`` as ONNX (opset 17): input ``obs`` [batch, 760], output ``action``
    [batch, 12], batch dynamic, one file (no external data)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(actor.eval(), (torch.zeros(1, actor.num_obs),), str(path),
                          input_names=[ONNX_INPUT], output_names=[ONNX_OUTPUT],
                          dynamic_axes={ONNX_INPUT: {0: "batch"}, ONNX_OUTPUT: {0: "batch"}},
                          opset_version=OPSET, dynamo=False)
    import onnx

    onnx.checker.check_model(str(path))
    return path


TEST_VECTORS_DOC = (
    "Observations laid out as policy_spec.json describes, from a seeded numpy generator. "
    "Vector 0: standing still and level with a standing reference (history: zeros except "
    "projected_gravity [0, 0, -1] at every step; goal: every frame q_ref - default 0, "
    "dq_ref 0, gravity [0, 0, -1], velocities 0, height = the standing height). Others, per "
    "vector, a state and a reference around standing, then per history step / goal frame a "
    "small change: joint_pos_rel U(-0.3, 0.3) (+-0.02 per step) rad; joint_vel N(0, 1.5) "
    "(+N(0, 0.3)) rad/s; base_ang_vel N(0, 0.3) (+N(0, 0.05)) rad/s; projected_gravity of a "
    "trunk rolled and pitched by U(-0.2, 0.2) rad (+-0.01 per step); last_action N(0, 0.5) "
    "(+N(0, 0.1)); goal q_ref - default U(-0.3, 0.3) (+-0.02 per frame), dq_ref N(0, 1.5), "
    "reference gravity like the state's, angular velocity N(0, 0.3), linear velocity "
    "U(-0.5, 1.0), U(-0.3, 0.3), N(0, 0.05) m/s, height U(0.30, 0.40) m. action = "
    "onnxruntime output of policy.onnx for the whole batch.")


def _gravity(roll, pitch) -> np.ndarray:
    """R^T [0, 0, -1] for R = Rx(roll) Ry(pitch), [..., 3]."""
    return np.stack([np.sin(pitch) * np.cos(roll), -np.sin(roll), -np.cos(pitch) * np.cos(roll)],
                    axis=-1)


def sample_observations(spec: dict, n: int = 64, seed: int = 0) -> np.ndarray:
    """[n, dim] float32 observations near standing (see TEST_VECTORS_DOC)."""
    rng = np.random.default_rng(seed)
    obs_spec = spec["observation"]
    nj = len(spec["joints"]["names"])
    hist_len, k = int(obs_spec["history"]["length"]), int(obs_spec["goal"]["future_frames"])
    height = float(obs_spec["goal"]["standing_height"])
    out = np.zeros((n, int(obs_spec["dim"])))
    for i in range(n):
        h = np.arange(hist_len)[:, None]          # history steps, oldest first
        f = np.arange(k)[:, None]                 # goal frames
        if i == 0:
            jp, jv, gyro = np.zeros((hist_len, nj)), np.zeros((hist_len, nj)), np.zeros((hist_len, 3))
            grav, act = np.tile([0.0, 0.0, -1.0], (hist_len, 1)), np.zeros((hist_len, nj))
            g_jp, g_jv = np.zeros((k, nj)), np.zeros((k, nj))
            g_grav, g_ang, g_lin = np.tile([0.0, 0.0, -1.0], (k, 1)), np.zeros((k, 3)), np.zeros((k, 3))
            g_h = np.full((k, 1), height)
        else:
            jp = rng.uniform(-0.3, 0.3, nj) + rng.uniform(-0.02, 0.02, (hist_len, nj)) * h
            jv = rng.normal(0, 1.5, nj) + rng.normal(0, 0.3, (hist_len, nj))
            gyro = rng.normal(0, 0.3, 3) + rng.normal(0, 0.05, (hist_len, 3))
            rp = rng.uniform(-0.2, 0.2, 2) + rng.uniform(-0.01, 0.01, (hist_len, 2)) * h
            grav = _gravity(rp[:, 0], rp[:, 1])
            act = rng.normal(0, 0.5, nj) + rng.normal(0, 0.1, (hist_len, nj))
            g_jp = rng.uniform(-0.3, 0.3, nj) + rng.uniform(-0.02, 0.02, (k, nj)) * f
            g_jv = rng.normal(0, 1.5, nj) + rng.normal(0, 0.3, (k, nj))
            grp = rng.uniform(-0.2, 0.2, 2) + rng.uniform(-0.01, 0.01, (k, 2)) * f
            g_grav = _gravity(grp[:, 0], grp[:, 1])
            g_ang = rng.normal(0, 0.3, 3) + rng.normal(0, 0.05, (k, 3))
            lin = np.array([rng.uniform(-0.5, 1.0), rng.uniform(-0.3, 0.3), rng.normal(0, 0.05)])
            g_lin = lin + rng.normal(0, 0.03, (k, 3))
            g_h = np.full((k, 1), rng.uniform(0.30, 0.40)) + rng.normal(0, 0.003, (k, 1))
        hist = np.concatenate([jp.reshape(-1), jv.reshape(-1), gyro.reshape(-1),
                               grav.reshape(-1), act.reshape(-1)])
        goal = np.concatenate([g_jp, g_jv, g_grav, g_ang, g_lin, g_h], axis=1).reshape(-1)
        out[i] = np.concatenate([hist, goal])
    return out.astype(np.float32)


def verify(onnx_path, actor: SuperMimicActor, obs: np.ndarray | None = None, n: int = 512,
           tol: float = VERIFY_TOL, seed: int = 1, spec: dict | None = None,
           reference=None) -> dict:
    """onnxruntime against the PyTorch actor (and against SuperMimic's own Policy when
    ``reference`` is given) on ``n`` sampled observations (``sample_observations``, needs
    ``spec``) plus ``obs``. Raises ExportError if a max |difference| reaches ``tol``."""
    sess = onnx_session(onnx_path)
    names = ([i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
    if names != ([ONNX_INPUT], [ONNX_OUTPUT]):
        raise ExportError(f"{onnx_path}: ONNX names {names}")
    sets = {}
    if spec is not None:
        sets["sampled"] = sample_observations(spec, n, seed)
    if obs is not None and len(obs):
        sets["given"] = np.asarray(obs, dtype=np.float32).reshape(-1, actor.num_obs)
    result = {"tol": tol, "num_obs": actor.num_obs, "num_actions": actor.num_actions}
    for name, x in sets.items():
        a_onnx = sess.run([ONNX_OUTPUT], {ONNX_INPUT: x})[0]
        with torch.no_grad():
            xt = torch.from_numpy(x)
            a_torch = actor(xt).numpy()
            pairs = {"onnx_vs_torch": (a_onnx, a_torch)}
            if reference is not None:
                h = actor.history_dim
                a_ref = reference(xt[:, :h], xt[:, h:]).numpy()
                pairs["torch_vs_supermimic"] = (a_torch, a_ref)
        for label, (a, b) in pairs.items():
            if a.shape != b.shape:
                raise ExportError(f"{label}: output shapes {a.shape} vs {b.shape}")
            diff = float(np.max(np.abs(a - b)))
            result[f"max_abs_diff_{label}_{name}"] = diff
            if not np.isfinite(diff) or diff >= tol:
                raise ExportError(f"{label} disagree on {name} observations: max |diff| "
                                  f"{diff:.3g} >= {tol:g}")
        result[f"n_{name}"] = len(x)
        result[f"action_abs_max_{name}"] = float(np.max(np.abs(a_onnx)))
    return result


def make_test_vectors(onnx_path, spec: dict, n: int = 64, seed: int = 0,
                      tol: float = TEST_VECTORS_TOL) -> dict:
    """Observations and the ONNX outputs for them, for a port of the network to check itself
    against at start-up (test_vectors.json next to policy.onnx)."""
    obs = sample_observations(spec, n, seed)
    action = onnx_session(onnx_path).run([ONNX_OUTPUT], {ONNX_INPUT: obs})[0]
    return {
        "format": TEST_VECTORS_FORMAT,
        "onnx_file": spec["onnx"]["file"],
        "input": {"name": ONNX_INPUT, "dtype": "float32", "shape": list(obs.shape)},
        "output": {"name": ONNX_OUTPUT, "dtype": "float32", "shape": list(action.shape)},
        "tolerance": {"max_abs": tol,
                      "note": "run each obs row through the network (alone or as a batch) and "
                              "compare with the action row: every |difference| should be below "
                              "max_abs"},
        "generation": {"seed": seed, "method": TEST_VECTORS_DOC},
        "obs": obs.tolist(),
        "action": np.asarray(action, dtype=np.float32).tolist(),
    }


# ---- the contract -------------------------------------------------------------------

HISTORY_DOC = {
    "joint_pos_rel": ("rad", "joint space, joint_names order, this project's convention",
                      "q - default_joint_pos", "encoders, converted with hardware.sign/offset",
                      "joint_pos"),
    "joint_vel": ("rad/s", "joint space, joint_names order", "dq",
                  "encoder velocity, multiplied by hardware.sign", "joint_vel"),
    "base_ang_vel": ("rad/s", "trunk frame: x forward, y left, z up",
                     "angular velocity of the trunk", "IMU gyro, rotated into the trunk frame",
                     "ang_vel"),
    "projected_gravity": ("unit vector", "trunk frame",
                          "R^T [0, 0, -1]: gravity direction seen from the trunk; [0, 0, -1] "
                          "when level", "IMU attitude, normalized", "gravity"),
    "last_action": ("dimensionless (raw policy output)", "joint space, joint_names order",
                    "the previous tick's ONNX output, before scaling (zeros at the start)",
                    "kept by the policy runner", None),
}
GOAL_DOC = {
    "joint_pos_rel": ("rad", "q_ref - default_joint_pos: reference joint angles"),
    "joint_vel": ("rad/s", "dq_ref: reference joint velocities"),
    "projected_gravity": ("unit vector", "R_ref^T [0, 0, -1]: gravity seen from the reference "
                                         "trunk (its roll and pitch)"),
    "ang_vel_b": ("rad/s", "reference trunk angular velocity in the reference trunk frame"),
    "lin_vel_heading": ("m/s", "reference trunk linear velocity in the reference heading frame "
                               "(rotated by the reference yaw only)"),
    "height": ("m", "reference trunk height above the ground (world z)"),
}
# supermimic robots/<robot>.py ObsNoise: SuperMimic paper Table A.1, uniform half-widths
OBS_NOISE = {"joint_pos": 0.01, "joint_vel": 0.5, "ang_vel": 0.2, "gravity": 0.05}
PHYSICS_DT = 0.005   # SimSettings.timestep of the generated robot specs (supermimic_port.py)


def _xi(ckpt: dict) -> dict:
    """Domain randomization ranges the world model was told about (state_spec xi_*):
    [friction, encoder bias x nj, CoM offset x 3] as centre +- half-width."""
    ss = ckpt["config"]["world_model"]["state_spec"]
    off, scale = ss.get("xi_offset"), ss.get("xi_scale")
    if not off or not scale:
        return {}
    nj = int(ss["nj"])
    out = {"foot_friction": [off[0] - scale[0], off[0] + scale[0]],
           "encoder_bias_halfwidth_rad": scale[1],
           "trunk_com_offset_halfwidth_m": list(scale[1 + nj:1 + nj + 3])}
    rest = len(off) - (1 + nj + 3)  # optional: joint frictionloss x n_friction_joints, then command delay
    if rest >= 1:  # the last entry is the command delay in physics substeps (one per episode)
        lo, hi = off[-1] - scale[-1], off[-1] + scale[-1]
        out["command_delay_physics_steps"] = [round(lo), round(hi)]
        out["command_delay_ms"] = [round(1e3 * PHYSICS_DT * lo, 1), round(1e3 * PHYSICS_DT * hi, 1)]
    if rest >= 2:
        o, w = off[1 + nj + 3], scale[1 + nj + 3]
        out["joint_frictionloss_nm"] = {"joints": rest - 1, "range": [o - w, o + w],
                                        "note": "per joint and episode on the randomized joints (calf on Astra)"}
    return out


def _delay_steps(ckpt: dict) -> list[float]:
    """Command delay of training in control steps, from the xi layout (0 when there was none)."""
    d = _xi(ckpt).get("command_delay_physics_steps")
    return [0, 0] if d is None else [d[0] * PHYSICS_DT / 0.02, d[1] * PHYSICS_DT / 0.02]


def _robot_supermimic_section(robot) -> dict:
    """The robot YAML's supermimic: randomization not recorded in the checkpoint (read at export)."""
    try:
        import yaml
        from quadruped_rl.utils.paths import REPO_ROOT
        y = yaml.safe_load((REPO_ROOT / "configs" / "robots" / f"{robot.name}.yaml").read_text())
    except Exception:  # noqa: BLE001
        return {}
    sm_cfg = y.get("supermimic") or {}
    keep = {k: sm_cfg[k] for k in ("kp_scale", "kd_scale", "armature_scale", "reset_root_z", "torque_speed") if k in sm_cfg}
    if keep:
        keep["note"] = ("from configs/robots/<robot>.yaml at export time (not stored in the checkpoint); "
                        "torque_speed: |tau| <= min(effort, stall (1 - |w|/no_load), power/|w| while motoring), every physics step")
    return keep


def policy_spec(ckpt: dict, robot, action_cfg: dict, checkpoint_path=None,
                onnx_file: str = "policy.onnx", stand_height: float | None = None) -> dict:
    """The machine-readable contract between the exported policy and the robot code."""
    actor = SuperMimicActor.from_checkpoint(ckpt)
    cfg = ckpt["config"]
    pc, env = cfg["policy"], cfg.get("env") or {}
    nj = actor.nj
    if robot.num_joints != nj:
        raise ExportError(f"robot {robot.name} has {robot.num_joints} joints, the policy {nj}")
    if cfg.get("robot") not in (robot.name, None):
        raise ExportError(f"checkpoint robot {cfg.get('robot')!r} != {robot.name!r}")
    for key in ("action_scale", "stiffness"):
        if env.get(key) is not None:
            raise ExportError(f"the checkpoint overrides env.{key} ({env[key]}); add it to "
                              "policy_spec")
    if int(cfg.get("env", {}).get("future_frames", actor.future_frames)) != actor.future_frames:
        raise ExportError("env.future_frames differs from the policy's goal size")
    mode, scale, scales = action_scales(robot, action_cfg)
    act = robot.actuator
    height = float(stand_height if stand_height is not None else robot.base_height_nominal)
    obs_scale = [1.0 / float(s) for s in pc["obs_term_scale"]]
    goal_scale = [1.0 / float(s) for s in pc["goal_term_scale"]]
    hist_terms = []
    for t, s in zip(sm.history_layout(nj, actor.history), obs_scale):
        units, frame, what, source, noise_key = HISTORY_DOC[t["name"]]
        hist_terms.append({**t, "units": units, "frame": frame, "description": what,
                           "hardware_source": source, "network_scale": s,
                           "training_noise_uniform_halfwidth": None if noise_key is None else
                           OBS_NOISE.get(noise_key)})
    goal_feats = []
    for f, s in zip(sm.goal_layout(nj), goal_scale):
        units, what = GOAL_DOC[f["name"]]
        goal_feats.append({**f, "units": units, "description": what, "network_scale": s})
    feat = 2 * nj + 10
    control_dt = float(cfg["world_model"]["state_spec"].get("dt", 0.02))
    decimation = int(round(control_dt / PHYSICS_DT))
    hw = robot.hardware or {}
    path = Path(checkpoint_path) if checkpoint_path is not None else None
    data = cfg.get("data") or {}
    manifest = data.get("manifest")
    bins = ckpt.get("bin_return")
    if abs(decimation * PHYSICS_DT - control_dt) > 1e-9:
        raise ExportError(f"control dt {control_dt} is not a multiple of {PHYSICS_DT}")
    return {
        "format": SPEC_FORMAT,
        "robot": robot.name,
        "algorithm": "supermimic motion tracking (world model + policy trained through it)",
        "source": {
            "checkpoint": None if path is None else path.name,
            "checkpoint_sha256": None if path is None else sha256(path),
            "run_name": cfg.get("run_name"),
            "iteration": int(ckpt.get("iteration", -1)),
            "policy_updates": int(ckpt.get("num_updates", -1)),
            "training_clips": {"manifest": None if manifest is None else
                               pathlib.PureWindowsPath(str(manifest)).name,
                               "groups": data.get("group"),
                               "one_second_bins": None if bins is None else int(len(bins)),
                               "note": "the clip library is not in the repository"},
            "export_git_commit": git_commit(),
            "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        },
        "onnx": {
            "file": onnx_file,
            "opset": OPSET,
            "input": {"name": ONNX_INPUT, "shape": ["batch", actor.num_obs], "dtype": "float32"},
            "output": {"name": ONNX_OUTPUT, "shape": ["batch", nj], "dtype": "float32"},
            "normalization": "baked in: fixed per-term scales (network_scale below) multiply "
                             "the inputs inside the graph; feed raw values",
            "deterministic": "yes (the actor has no sampling)",
            "parameters": actor.num_parameters,
            "network": {"encoder_hidden": list(pc["encoder_hidden"]),
                        "decoder_hidden": list(pc["decoder_hidden"]),
                        "latent_dim": int(pc["latent_dim"]), "activation": "SiLU",
                        "formula": "action = Decoder(cat[tanh(Encoder(goal * goal_scale)), "
                                   "history * history_scale])"},
        },
        "observation": {
            "dim": actor.num_obs,
            "history": {
                "start": 0, "end": actor.history_dim, "length": actor.history,
                "values_per_step": 3 * nj + 6,
                "layout": "term-major: for each term in order, its values at steps t-9, ..., t "
                          "(oldest first); a term's block is [start, end)",
                "terms": hist_terms,
                "at_start": "every step of the history is the first reading (last_action 0)",
            },
            "goal": {
                "start": actor.history_dim, "end": actor.num_obs,
                "future_frames": actor.future_frames, "features_per_frame": feat,
                "layout": "frame-major: frame j (0..9) is obs[start + j*34 : start + (j+1)*34], "
                          "its features in the order below",
                "frames": "reference frames n, n+1, ..., n+9 of the clip, n = control ticks "
                          "since the clip started (0 at the first tick); indices past the "
                          "clip's last frame use the last frame",
                "clip_rate_hz": 1.0 / control_dt,
                "features": goal_feats,
                "standing_height": height,
                "standing_reference": "a clip that holds the default pose, trunk level at "
                                      "standing_height, all velocities 0",
            },
            "noise": "none at deployment (training added the uniform noise listed per term, "
                     "and a constant encoder bias per joint)",
            "not_measured_on_robot": "none: the robot's own trunk height, linear velocity and "
                                     "position are not inputs (the goal holds reference values "
                                     "from the clip)",
        },
        "joints": {
            "names": list(robot.joint_names),
            "default_joint_pos": [float(v) for v in robot.default_joint_pos],
            "position_limits": joint_limits(robot),
            "convention": "this project's: hip 0 = leg vertical, thigh 0 = straight down, calf "
                          "0 = in line with the thigh; positive about the joint axes of the "
                          "MJCF model",
        },
        "action": {
            "dim": nj,
            "type": "joint_position_residual",
            "scale_mode": mode,
            "scale": scale,
            "scale_per_joint": [float(s) for s in scales],
            "formula": "q_target = default_joint_pos + scale_per_joint * action",
            "clip": None,
            "last_action": "the raw action (ONNX output before scaling) goes back into the "
                           "next observation's history",
            "source": "not stored in the checkpoint: the robot spec's action scale, "
                      "0.25 * torque_limit / kp per joint (robots/supermimic_port.py)",
        },
        "actuator": {
            "model": "ideal_pd (MuJoCo position actuator, mjlab BuiltinPositionActuator)",
            "kp": [float(v) for v in act.kp],
            "kd": [float(v) for v in act.kd],
            "torque_limit": [float(v) for v in act.torque_limit],
            "velocity_limit": [float(v) for v in act.velocity_limit],
            "armature": [float(v) for v in act.armature],
            "frictionloss": None if act.frictionloss is None else [float(v) for v in act.frictionloss],
            "continuous_torque": None if act.continuous_torque is None else [float(v) for v in act.continuous_torque],
            "pd_law": "tau = kp * (q_target - q) - kd * dq, clipped to +-torque_limit; "
                      "evaluated every physics step in training (200 Hz)",
            "units": {"kp": "N m/rad", "kd": "N m s/rad", "torque": "N m", "velocity": "rad/s",
                      "armature": "kg m^2"},
            "note": "velocity_limit and continuous_torque are from the robot YAML (safety layer, "
                    "reports); see training.domain_randomization.robot_yaml for the torque-speed limit of training",
        },
        "timing": {
            "physics_dt": PHYSICS_DT,
            "decimation": decimation,
            "control_dt": control_dt,
            "control_hz": 1.0 / control_dt,
            "action_delay_steps_in_training": _delay_steps(ckpt),
        },
        "training": {
            "episode_length_s": float(env.get("episode_length_s", 10.0)),
            "episode_start": "a frame sampled inside a clip (1 s bins, sampling_mode "
                             f"'{env.get('sampling_mode')}'), the robot set to that frame's "
                             "trunk pose and velocities and joint angles, plus reset noise: "
                             "joints U(-0.1, 0.1) rad, trunk position +-2.4 cm (x, y) and "
                             "+-0.5 cm (z), roll and pitch +-0.1 rad, yaw +-0.2 rad, trunk "
                             "velocities up to 0.35 m/s and 0.5-0.8 rad/s",
            "terminations": {
                "root_height_deviation_m": float(cfg["world_model"].get("height_threshold", 0.16)),
                "gravity_z_deviation": float(cfg["world_model"].get("tilt_threshold", 0.5)),
                "note": "|z - z_ref| > 0.16 m, or |g_z - g_z,ref| > 0.5 (60 deg from a level "
                        "reference); also the clip's end (time-out) and the episode length",
            },
            "domain_randomization": {**_xi(ckpt), "robot_yaml": _robot_supermimic_section(robot),
                                     "action_noise_std": env.get("action_noise_std"),
                                     "observation_noise": bool(env.get("obs_noise"))},
        },
        "hardware": {
            "urdf_joint_names": hw.get("urdf_joint_names"),
            "sign": hw.get("sign"),
            "offset": hw.get("offset"),
            "to_motor": "q_motor = offset + sign * q_policy;  dq_motor = sign * dq_policy",
            "from_motor": "q_policy = sign * (q_motor - offset);  dq_policy = sign * dq_motor",
        },
    }


def check_stand_height(robot, height: float) -> float:
    """Trunk height with the default pose and the feet on the ground (FK), compared with
    ``height``; returns the FK height."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(robot.model_file))
    data = mujoco.MjData(model)
    data.qpos[:7] = (0, 0, 0, 1, 0, 0, 0)
    adr = [model.jnt_qposadr[model.joint(j).id] for j in robot.joint_names]
    data.qpos[adr] = robot.default_joint_pos
    mujoco.mj_kinematics(model, data)
    feet = [model.geom(g).id for g in robot.foot_geoms]
    fk = float(-min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in feet))
    if abs(fk - height) > STAND_HEIGHT_TOL:
        raise ExportError(f"standing height {height} m differs from the default pose's "
                          f"{fk:.4f} m")
    return fk
