"""Exports a trained PPO actor (with its observation normalization baked in) to ONNX, and
writes the machine-readable contract the robot code needs (``policy_spec``).

    actor = load_actor(run_dir, "model_1500.pt")         # torch: obs [B, n_obs] -> action [B, 12]
    export_onnx(actor, "policy.onnx")                    # input "obs", output "action"
    verify("policy.onnx", run_dir / "checkpoints/model_1500.pt")   # onnxruntime == torch
    spec = policy_spec(run_dir, "model_1500.pt")         # dict, saved as policy_spec.json

The exported graph is the deterministic policy used for evaluation (``act_inference``):

    action = MLP((obs - mean) / (sqrt(var) + eps))

with ``mean``, ``var`` and ``eps`` from the checkpoint's ``actor_norm``. It does not include
the action mapping: the robot code computes ``q_target = default_joint_pos + scale * action``
from the spec (deploy/policy_runner.py).

Only the PPO family's checkpoint layout (``model`` holding ``actor.*`` and ``actor_norm.*``:
ppo, amp, deepmimic) is supported. rsl_rl and SuperMimic checkpoints are not.
"""

from __future__ import annotations

import datetime
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from quadruped_rl.algorithms.ppo.networks import EmpiricalNormalization, mlp
from quadruped_rl.utils.paths import REPO_ROOT

ONNX_INPUT = "obs"
ONNX_OUTPUT = "action"
OPSET = 17
SPEC_FORMAT = "quadruped_rl.policy_spec/1"
SUPPORTED_FORMATS = ("ppo", "amp", "deepmimic")   # algorithms/checkpoints.py names
GRAVITY_W = (0.0, 0.0, -1.0)                       # unit gravity direction, world frame


class ExportError(RuntimeError):
    """The exported policy does not reproduce the PyTorch one, or cannot be exported."""


# name -> (dim (None: number of joints), units, frame, what it is, where it comes from on
# the robot). Every term an actor may use on hardware must be listed here; others are
# refused by policy_spec (they need sensors the robot does not have).
OBS_TERMS: dict[str, tuple[int | None, str, str, str, str]] = {
    "base_ang_vel": (3, "rad/s", "body (trunk) frame: x forward, y left, z up",
                     "angular velocity of the trunk", "IMU gyro, rotated into the trunk frame"),
    "projected_gravity": (3, "unit vector (dimensionless)", "body (trunk) frame",
                          "R^T [0, 0, -1]: gravity direction seen from the trunk; "
                          "[0, 0, -1] when level",
                          "IMU attitude (quaternion) or accelerometer low-pass, normalized"),
    "velocity_command": (3, "m/s, m/s, rad/s", "body (trunk) frame, (vx, vy, wz)",
                         "commanded planar velocity and yaw rate", "joystick / planner"),
    "joint_pos_rel": (None, "rad", "joint space, joint_names order, this project's convention",
                      "q - default_joint_pos", "encoders, converted with hardware.sign/offset"),
    "joint_vel": (None, "rad/s", "joint space, joint_names order, this project's convention",
                  "dq", "encoder velocity, multiplied by hardware.sign"),
    "last_action": (None, "dimensionless (raw policy output)", "joint space, joint_names order",
                    "the previous step's ONNX output, before scaling (zeros at start)",
                    "kept by the policy runner"),
    "gait_clock": (2, "dimensionless", "none (a clock)",
                   "[sin(2 pi phi), cos(2 pi phi)], phi = frac(k * control_dt * "
                   "gait_clock.frequency), k = control steps since start or reset (0 at the "
                   "first observation, so (0, 1))",
                   "kept by the policy runner (a step counter); see the spec's gait_clock block"),
}


# ---- loading ------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    """A run's (or release's) config.yaml, given the file or its directory."""
    path = Path(path)
    if path.is_dir():
        path = path / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_config(checkpoint: Path) -> Path:
    """config.yaml next to a checkpoint (release) or one level up (run/checkpoints/)."""
    checkpoint = Path(checkpoint)
    for d in (checkpoint.parent, checkpoint.parent.parent):
        if (d / "config.yaml").exists():
            return d / "config.yaml"
    raise FileNotFoundError(f"No config.yaml next to or above {checkpoint}")


def resolve_checkpoint(run_dir: Path, checkpoint: str | Path | None) -> Path:
    from quadruped_rl.evaluation.rollout import resolve_checkpoint as _resolve

    return _resolve(Path(run_dir), None if checkpoint is None else str(checkpoint))


class DeployActor(nn.Module):
    """Normalization + MLP: what runs on the robot. Buffers hold the normalizer."""

    def __init__(self, norm: EmpiricalNormalization, actor: nn.Sequential):
        super().__init__()
        self.register_buffer("obs_mean", norm.mean.detach().clone())
        self.register_buffer("obs_std", torch.sqrt(norm.var.detach().clone()) + norm.eps)
        self.actor = actor

    @property
    def num_obs(self) -> int:
        return int(self.obs_mean.shape[0])

    @property
    def num_actions(self) -> int:
        return int(self.actor[-1].out_features)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor((obs - self.obs_mean) / self.obs_std)


def load_actor(run_dir_or_checkpoint: Path, checkpoint: str | Path | None = None,
               config: dict | None = None) -> DeployActor:
    """Rebuild the actor from a checkpoint and the run config (hidden sizes, activation).

    ``run_dir_or_checkpoint`` is a run directory (``checkpoint`` then names the file, default
    the latest) or a checkpoint path (its config.yaml is found next to it or one level up).
    """
    from quadruped_rl.algorithms.checkpoints import checkpoint_format, load_checkpoint

    p = Path(run_dir_or_checkpoint)
    ckpt_path = resolve_checkpoint(p, checkpoint) if p.is_dir() else p
    if config is None:
        config = load_config(p if p.is_dir() else find_config(ckpt_path))
    algo = config["algo"]
    ckpt = load_checkpoint(ckpt_path, "cpu")
    fmt = checkpoint_format(ckpt)
    if fmt not in SUPPORTED_FORMATS:
        raise ExportError(f"{ckpt_path} is a '{fmt}' checkpoint; export supports the PPO "
                          f"family ({', '.join(SUPPORTED_FORMATS)}) only.")
    state = ckpt["model"]
    n_obs = int(state["actor_norm.mean"].shape[0])
    n_act = int(state["log_std"].shape[0])
    norm = EmpiricalNormalization(n_obs)
    norm.load_state_dict({k.removeprefix("actor_norm."): v for k, v in state.items()
                          if k.startswith("actor_norm.")})
    net = mlp(n_obs, list(algo["actor_hidden"]), n_act, algo["activation"])
    net.load_state_dict({k.removeprefix("actor."): v for k, v in state.items()
                         if k.startswith("actor.")})
    actor = DeployActor(norm, net).eval()
    actor.iteration = int(ckpt.get("iteration", -1))
    actor.checkpoint = ckpt_path
    return actor


# ---- ONNX ---------------------------------------------------------------------------

def export_onnx(actor: DeployActor, path: Path) -> Path:
    """Write ``actor`` as ONNX (opset 17): input ``obs`` [batch, n_obs], output ``action``
    [batch, n_act], batch dynamic. One self-contained file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    actor = actor.eval()
    with warnings.catch_warnings(), torch.no_grad():
        # The TorchScript exporter: a single file, no external data, stable for an MLP.
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(actor, (torch.zeros(1, actor.num_obs),), str(path),
                          input_names=[ONNX_INPUT], output_names=[ONNX_OUTPUT],
                          dynamic_axes={ONNX_INPUT: {0: "batch"}, ONNX_OUTPUT: {0: "batch"}},
                          opset_version=OPSET, dynamo=False)
    import onnx

    onnx.checker.check_model(onnx.load(str(path)))
    return path


def onnx_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1      # a 45 -> 12 MLP: threads only add latency
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def verify(onnx_path: Path, checkpoint: Path, *, obs: np.ndarray | None = None, n: int = 2000,
           tol: float = 1e-5, seed: int = 0, config: dict | None = None) -> dict:
    """onnxruntime against PyTorch. Raises ExportError if any |difference| >= ``tol``.

    Inputs: ``n`` random observations around the normalizer's statistics
    (mean + std * N(0, 1), and a quarter of them at 3x that spread, so the inputs are at
    the scale the policy sees, not unit noise), plus ``obs`` [M, n_obs] real observations
    if given. Returns the max abs differences and the sizes.
    """
    actor = load_actor(Path(checkpoint), config=config)
    sess = onnx_session(onnx_path)
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    if inp.name != ONNX_INPUT or out.name != ONNX_OUTPUT:
        raise ExportError(f"{onnx_path}: names are {inp.name!r} -> {out.name!r}, expected "
                          f"{ONNX_INPUT!r} -> {ONNX_OUTPUT!r}")
    rng = np.random.default_rng(seed)
    mean = actor.obs_mean.numpy().astype(np.float64)
    std = actor.obs_std.numpy().astype(np.float64)
    spread = np.ones((n, 1))
    spread[: n // 4] = 3.0
    sets = {"random": (mean + std * spread * rng.standard_normal((n, actor.num_obs)))
            .astype(np.float32)}
    if obs is not None and len(obs):
        sets["real"] = np.asarray(obs, dtype=np.float32).reshape(-1, actor.num_obs)
    result = {"tol": tol, "num_obs": actor.num_obs, "num_actions": actor.num_actions}
    for name, x in sets.items():
        a_onnx = sess.run([ONNX_OUTPUT], {ONNX_INPUT: x})[0]
        with torch.no_grad():
            a_torch = actor(torch.from_numpy(x)).numpy()
        if a_onnx.shape != a_torch.shape:
            raise ExportError(f"ONNX output shape {a_onnx.shape} != torch {a_torch.shape}")
        diff = float(np.max(np.abs(a_onnx - a_torch)))
        result[f"max_abs_diff_{name}"] = diff
        result[f"n_{name}"] = len(x)
        if not np.isfinite(diff) or diff >= tol:
            raise ExportError(f"ONNX and PyTorch disagree on {name} observations: max |diff| "
                              f"{diff:.3g} >= {tol:g} ({onnx_path} vs {checkpoint})")
    return result


# ---- test vectors -------------------------------------------------------------------

TEST_VECTORS_FORMAT = "quadruped_rl.test_vectors/1"
TEST_VECTORS_FILE = "test_vectors.json"
TEST_VECTORS_TOL = 1e-4     # max |difference| suggested for a float32 port of the network
TEST_VECTORS_DOC = (
    "Observations near the standing pose, built term by term from policy_spec.json's layout "
    "with a seeded numpy generator (vector 0: standing still and level, all zeros except "
    "projected_gravity [0, 0, -1]); the others: base_ang_vel N(0, 0.3) rad/s; "
    "projected_gravity of a trunk rolled and pitched by U(-0.2, 0.2) rad each; "
    "velocity_command uniform in the trained command ranges; joint_pos_rel U(-0.3, 0.3) rad; "
    "joint_vel N(0, 1.5) rad/s; last_action N(0, 0.5). action = onnxruntime output of "
    "policy.onnx for the whole batch.")
TEST_VECTORS_CLOCK_DOC = (" gait_clock: [sin(2 pi phi), cos(2 pi phi)] of a phase phi U(0, 1) "
                          "(vector 0: phi = 0, so (0, 1)).")


def _has_term(spec: dict, name: str) -> bool:
    return any(t["name"] == name for t in spec["observation"]["terms"])


def sample_test_observations(spec: dict, n: int = 64, seed: int = 0) -> np.ndarray:
    """[n, n_obs] float32 observations for the test vectors (see TEST_VECTORS_DOC)."""
    rng = np.random.default_rng(seed)
    cmd = spec.get("commands") or {}
    obs = np.zeros((n, int(spec["observation"]["dim"])), dtype=np.float64)
    for t in spec["observation"]["terms"]:
        a, b, dim = int(t["start"]), int(t["end"]), int(t["dim"])
        name = t["name"]
        if name == "gait_clock":
            phi = rng.uniform(0.0, 1.0, n)
            phi[0] = 0.0
            obs[:, a:b] = np.stack([np.sin(2.0 * np.pi * phi), np.cos(2.0 * np.pi * phi)], axis=1)
            continue
        if name == "projected_gravity":
            roll, pitch = rng.uniform(-0.2, 0.2, n), rng.uniform(-0.2, 0.2, n)
            roll[0] = pitch[0] = 0.0
            # R^T [0, 0, -1] for R = Rx(roll) Ry(pitch)
            obs[:, a:b] = np.stack([np.sin(pitch) * np.cos(roll), -np.sin(roll),
                                    -np.cos(pitch) * np.cos(roll)], axis=1)
            continue
        if name == "base_ang_vel":
            values = rng.normal(0.0, 0.3, (n, dim))
        elif name == "velocity_command":
            ranges = [cmd.get(k) or [-0.5, 0.5] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]
            values = np.stack([rng.uniform(lo, hi, n) for lo, hi in ranges], axis=1)
        elif name == "joint_pos_rel":
            values = rng.uniform(-0.3, 0.3, (n, dim))
        elif name == "joint_vel":
            values = rng.normal(0.0, 1.5, (n, dim))
        elif name == "last_action":
            values = rng.normal(0.0, 0.5, (n, dim))
        else:
            values = np.zeros((n, dim))
        values[0] = 0.0
        obs[:, a:b] = values
    return obs.astype(np.float32)


def make_test_vectors(onnx_path: Path, spec: dict, n: int = 64, seed: int = 0,
                      tol: float = TEST_VECTORS_TOL) -> dict:
    """Observations and the ONNX outputs for them, for a port of the network to check
    itself against at start-up (written as test_vectors.json next to policy.onnx)."""
    obs = sample_test_observations(spec, n, seed)
    action = onnx_session(onnx_path).run([ONNX_OUTPUT], {ONNX_INPUT: obs})[0]
    return {
        "format": TEST_VECTORS_FORMAT,
        "onnx_file": spec["onnx"]["file"],
        "input": {"name": ONNX_INPUT, "dtype": "float32", "shape": list(obs.shape)},
        "output": {"name": ONNX_OUTPUT, "dtype": "float32", "shape": list(action.shape)},
        "tolerance": {"max_abs": tol,
                      "note": "run each obs row through the network (alone or as a batch) and "
                              "compare with the action row: every |difference| should be below "
                              "max_abs (onnxruntime vs a float32 numpy MLP is ~1e-6)"},
        "generation": {"seed": seed, "method": TEST_VECTORS_DOC + (
            TEST_VECTORS_CLOCK_DOC if _has_term(spec, "gait_clock") else "")},
        "obs": obs.tolist(),
        "action": np.asarray(action, dtype=np.float32).tolist(),
    }


# ---- the contract -------------------------------------------------------------------

def git_commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout
        return (head or "unknown") + ("-dirty" if dirty.strip() else "")
    except Exception:  # noqa: BLE001 - not a git checkout
        return "unknown"


def action_scales(robot, action_cfg: dict) -> tuple[str, float, list[float]]:
    """(mode, scale, per-joint scale), exactly as envs/builder.py make_action computes them."""
    scale = float(action_cfg.get("scale", 0.25))
    mode = action_cfg.get("scale_mode", "absolute")
    act = robot.actuator
    if mode == "effort_relative":
        return mode, scale, [scale * tau / kp for tau, kp in zip(act.torque_limit, act.kp)]
    if mode == "absolute":
        return mode, scale, [scale] * robot.num_joints
    raise ExportError(f"Unknown action scale_mode '{mode}'")


def joint_limits(robot) -> list[list[float]] | None:
    """Joint position limits [lo, hi] (rad) from the robot's MJCF, joint_names order."""
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(robot.model_file))
    except Exception:  # noqa: BLE001 - model missing or not loadable on its own
        return None
    out = []
    for name in robot.joint_names:
        j = model.joint(name).id
        lo, hi = (float(v) for v in model.jnt_range[j])
        out.append([lo, hi] if model.jnt_limited[j] else [-np.pi, np.pi])
    return out


def observation_layout(task: dict, num_joints: int) -> list[dict]:
    """The actor observation terms in order, with slices [start, end)."""
    terms, start = [], 0
    noise = (task["observations"].get("noise") or {})
    for name in task["observations"]["actor"]:
        if name not in OBS_TERMS:
            raise ExportError(f"Actor observation '{name}' has no hardware source; this policy "
                              "cannot be deployed as is (see deploy/export.py OBS_TERMS).")
        dim, units, frame, what, source = OBS_TERMS[name]
        dim = num_joints if dim is None else dim
        terms.append({"name": name, "dim": dim, "start": start, "end": start + dim,
                      "scale": 1.0, "units": units, "frame": frame, "description": what,
                      "hardware_source": source,
                      "training_noise_uniform_halfwidth": noise.get(name)})
        start += dim
    return terms


def gait_clock_spec(task: dict) -> dict:
    """The spec's gait_clock block: the task's (envs/gait_clock.py clock_config) and how the
    runtime computes the observation from it."""
    from quadruped_rl.envs.gait_clock import clock_config

    try:
        clock = clock_config(task.get("gait_clock"))
    except ValueError as e:
        raise ExportError(str(e)) from e
    return {**clock,
            "observation": "[sin(2 pi phi), cos(2 pi phi)], phi = frac(k * control_dt * "
                           "frequency) (float64), k = control steps since start or reset: 0 at "
                           "the first observation, +1 after each step (deploy/policy_runner.py); "
                           "duty, offsets and kappa only shaped the training rewards"}


def policy_spec(run_dir: Path, checkpoint: str | Path | None = None,
                config: dict | None = None, onnx_file: str = "policy.onnx") -> dict:
    """The machine-readable contract between the exported policy and the robot code."""
    from quadruped_rl.robots import robot_from_dict

    run_dir = Path(run_dir)
    ckpt_path = resolve_checkpoint(run_dir, checkpoint)
    config = config or load_config(run_dir)
    robot = robot_from_dict(config["robot"])
    task, algo = config["task"], config["algo"]
    actor = load_actor(ckpt_path, config=config)
    n = robot.num_joints
    terms = observation_layout(task, n)
    n_obs = terms[-1]["end"] if terms else 0
    if n_obs != actor.num_obs:
        raise ExportError(f"The task lists {n_obs} actor observations, the checkpoint has "
                          f"{actor.num_obs}")
    if actor.num_actions != n:
        raise ExportError(f"Checkpoint has {actor.num_actions} actions, robot {n} joints")
    action_cfg = task["action"]
    mode, scale, scales = action_scales(robot, action_cfg)
    act = robot.actuator
    sim = task["sim"]
    physics_dt, decimation = float(sim["physics_dt"]), int(sim["decimation"])
    cmd = task.get("commands") or {}
    hw = robot.hardware or {}
    return {
        "format": SPEC_FORMAT,
        "robot": robot.name,
        "source": {
            "run_dir": str(run_dir.resolve()),
            "checkpoint": str(Path(ckpt_path).resolve()),
            "iteration": actor.iteration,
            "algo": algo.get("name"),
            "task": task.get("name"),
            "preset": config.get("preset"),
            "seed": config.get("seed"),
            "overrides": config.get("overrides") or [],
            "export_git_commit": git_commit(),
            "training_git_commit": config.get("git_commit") or "not recorded in the run config",
            "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        },
        "onnx": {
            "file": onnx_file,
            "opset": OPSET,
            "input": {"name": ONNX_INPUT, "shape": ["batch", n_obs], "dtype": "float32"},
            "output": {"name": ONNX_OUTPUT, "shape": ["batch", n], "dtype": "float32"},
            "normalization": "baked in: the graph computes MLP((obs - mean) / (sqrt(var) + "
                             "eps)) with the checkpoint's running statistics; feed raw "
                             "observations",
            "deterministic": "the Gaussian policy's mean action (no sampling)",
        },
        "observation": {
            "dim": n_obs,
            "terms": terms,
            "gravity_reference_world": list(GRAVITY_W),
            "noise": "none at deployment (training added the uniform noise listed per term)",
            "clip": None,
        },
        "joints": {
            "names": list(robot.joint_names),
            "default_joint_pos": list(robot.default_joint_pos),
            "position_limits": joint_limits(robot),
            "convention": "this project's: hip 0 = leg vertical, thigh 0 = straight down, calf "
                          "0 = in line with the thigh; positive about the joint axes of the "
                          "MJCF model",
        },
        "action": {
            "dim": n,
            "type": action_cfg.get("type", "joint_position_residual"),
            "scale_mode": mode,
            "scale": scale,
            "scale_per_joint": scales,
            "formula": "q_target = default_joint_pos + scale_per_joint * action",
            "clip": None,
            "last_action": "the raw action (ONNX output before scaling) goes back into the "
                           "next observation",
        },
        "actuator": {
            "model": act.model,
            "kp": list(act.kp),
            "kd": list(act.kd),
            "torque_limit": list(act.torque_limit),
            "continuous_torque": None if act.continuous_torque is None else list(act.continuous_torque),
            "velocity_limit": list(act.velocity_limit),
            "armature": list(act.armature),
            "frictionloss": None if act.frictionloss is None else list(act.frictionloss),
            "params": {k: (list(v) if isinstance(v, (list, tuple)) else v)
                       for k, v in act.params.items()},
            **({"power_limit_w": list(act.power_limit_w), "efficiency": act.efficiency}
               if act.power_limit_w is not None else {}),
            "pd_law": "tau = kp * (q_target - q) - kd * dq, clipped to +-torque_limit"
                      + (" and to the torque-speed line saturation_effort * (1 -+ dq / "
                         "no_load_speed)" if act.model == "dc_motor" else "")
                      + (", then, while motoring (tau * dq > 0), to |tau| <= efficiency * "
                         "power_limit_w / |dq|" if act.power_limit_w is not None else "")
                      + "; evaluated at the motor driver's rate (training: every physics step)",
            "units": {"kp": "N m/rad", "kd": "N m s/rad", "torque": "N m", "velocity": "rad/s",
                      "armature": "kg m^2",
                      **({"power": "W"} if act.power_limit_w is not None else {})},
        },
        "timing": {
            "physics_dt": physics_dt,
            "decimation": decimation,
            "control_dt": physics_dt * decimation,
            "control_hz": 1.0 / (physics_dt * decimation),
            "action_delay_steps_in_training": robot.domain_randomization.get("action_delay_steps"),
            "action_delay_substeps_in_training": robot.domain_randomization.get("action_delay_substeps"),
        },
        **({"gait_clock": gait_clock_spec(task)}
           if any(t["name"] == "gait_clock" for t in terms) else {}),
        "commands": {
            "lin_vel_x": cmd.get("lin_vel_x"),
            "lin_vel_y": cmd.get("lin_vel_y"),
            "ang_vel_z": cmd.get("ang_vel_z"),
            "units": "m/s, m/s, rad/s",
            "frame": "body (trunk) frame",
            "heading_fraction_in_training": float(cmd.get("heading_fraction", 0.0)),
            "note": "heading commands were a training-only aid: on the robot, command wz "
                    "directly",
        },
        "hardware": {
            "urdf_joint_names": hw.get("urdf_joint_names"),
            "sign": hw.get("sign"),
            "offset": hw.get("offset"),
            "to_motor": "q_motor = offset + sign * q_policy;  dq_motor = sign * dq_policy",
            "from_motor": "q_policy = sign * (q_motor - offset);  dq_policy = sign * dq_motor",
            "note": "motor = the URDF's zero and direction; true for the motors only if the "
                    "firmware uses the URDF's zero. Verify on the bench."
                    if hw else "no hardware section: the model already is the hardware "
                               "convention",
        },
    }
