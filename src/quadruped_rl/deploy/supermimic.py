"""The SuperMimic motion-tracking policy's observation on the robot, numpy only (no torch).

The policy (third_party/supermimic: policy/nets.py, envs/tracking_env_cfg.py) is

    action = Decoder(tanh(Encoder(goal * goal_scale)), history * history_scale)

exported as one ONNX graph (deploy/supermimic_export.py) with the scales inside it. Its input
``obs`` [batch, 760] is the sensor history followed by the reference window:

    obs[0:420]    history: 5 terms x 10 control steps, term-major, oldest step first
                    joint_pos_rel      [0:120]    q - default_joint_pos (rad)
                    joint_vel          [120:240]  dq (rad/s)
                    base_ang_vel       [240:270]  gyro, trunk frame (rad/s)
                    projected_gravity  [270:300]  R^T [0, 0, -1], trunk frame
                    last_action        [300:420]  previous raw ONNX output
                  each term block is [step t-9, ..., step t] (12 or 3 values per step)
    obs[420:760]  goal: reference frames n+1, n+2, ..., n+10 (clamped at the clip's last
                  frame), frame-major, 34 features per frame:
                    [q_ref - default_joint_pos (12), dq_ref (12),
                     projected gravity of the reference trunk (3),
                     reference trunk angular velocity, trunk frame (3),
                     reference trunk linear velocity, heading (yaw-only) frame (3),
                     reference trunk height above the ground (1)]

``n`` is the control tick since the clip started (0 at the first tick, with the robot at
frame 0): a clip runs at the control rate, one frame per tick. As in training:

* the history is filled with the first reading at the start (mjlab's CircularBuffer after
  a reset), and the last action starts at zero;
* the reference frame advances once right after a reset (mjlab's ``reset`` runs the command
  manager before the first observation) and then once per tick, after the observation is
  built (supermimic envs/mdp/commands.py ``_update_command``). So tick n's window starts at
  frame n + 1, the frame the robot should reach by the end of the tick. The window is
  motion_library.py ``goal_window``, its features ``goal_features``. (A standing clip looks
  the same either way; on a walking clip, starting at frame n instead puts the policy one
  frame, 20 ms, behind the clip, and the goal differs from training by up to ~10 rad/s in
  the reference joint velocities);
* no observation noise and no encoder bias at deployment (training added both).

The policy sees no unmeasured quantity of the robot itself: its trunk height and linear
velocity appear only as reference values from the clip.

    motion = ReferenceMotion.standing(spec["joints"]["default_joint_pos"], height=0.3886,
                                      n_frames=500)
    builder = SuperMimicObservation(spec, motion)
    runner = PolicyRunner("policy.onnx", spec, interface, SafetyLayer(spec), builder=builder)
    runner.run(duration_s=10.0)          # builder.reset() before a new start
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from quadruped_rl.deploy.obs_builder import projected_gravity_from_quat

HISTORY = 10
FUTURE_FRAMES = 10
CLIP_RATE_HZ = 50.0
# (name, values per control step) in the order of supermimic world_model/heads.py obs_terms_for
HISTORY_TERMS = (("joint_pos_rel", None), ("joint_vel", None), ("base_ang_vel", 3),
                 ("projected_gravity", 3), ("last_action", None))
# (name, values per frame) in the order of supermimic motion_library.py goal_features
GOAL_FEATURES = (("joint_pos_rel", None), ("joint_vel", None), ("projected_gravity", 3),
                 ("ang_vel_b", 3), ("lin_vel_heading", 3), ("height", 1))


def _sizes(terms, nj: int) -> list[tuple[str, int]]:
    return [(name, nj if d is None else d) for name, d in terms]


def history_layout(nj: int, history: int = HISTORY) -> list[dict]:
    """The history terms with their slices [start, end) of the observation (term-major)."""
    out, start = [], 0
    for name, d in _sizes(HISTORY_TERMS, nj):
        out.append({"name": name, "dim_per_step": d, "start": start, "end": start + history * d})
        start += history * d
    return out


def goal_layout(nj: int) -> list[dict]:
    """The features of one reference frame with their offsets [start, end) in the frame."""
    out, start = [], 0
    for name, d in _sizes(GOAL_FEATURES, nj):
        out.append({"name": name, "dim": d, "start": start, "end": start + d})
        start += d
    return out


# ---- rotations (batched, quaternions w, x, y, z, world from body) --------------------

def quat_to_rotmat(quat_wxyz) -> np.ndarray:
    """[..., 3, 3] rotation matrices of unit quaternions [..., 4]."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def quat_apply_inverse(quat_wxyz, v) -> np.ndarray:
    """R^T v: a world-frame vector in the body frame."""
    rot = quat_to_rotmat(quat_wxyz)
    return np.einsum("...ji,...j->...i", rot, np.asarray(v, dtype=np.float64))


def yaw_quat(quat_wxyz) -> np.ndarray:
    """The heading (yaw-only) part of a quaternion (mjlab / Isaac Lab ``yaw_quat``)."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = np.zeros_like(yaw)
    return np.stack([np.cos(yaw / 2), zero, zero, np.sin(yaw / 2)], -1)


def goal_features(root_pos_w, root_quat_w, joint_pos, root_lin_vel_w, root_ang_vel_w,
                  joint_vel, default_joint_pos) -> np.ndarray:
    """[T, 2 nj + 10] features of reference frames (supermimic motion_library.goal_features):
    [q - default, dq, R^T [0, 0, -1], R^T w_world, R_yaw^T v_world, z]."""
    q = np.asarray(root_quat_w, dtype=np.float64)
    grav = quat_apply_inverse(q, np.broadcast_to([0.0, 0.0, -1.0], q.shape[:-1] + (3,)))
    ang_b = quat_apply_inverse(q, root_ang_vel_w)
    lin_h = quat_apply_inverse(yaw_quat(q), root_lin_vel_w)
    height = np.asarray(root_pos_w, dtype=np.float64)[..., 2:3]
    return np.concatenate([np.asarray(joint_pos, dtype=np.float64) - np.asarray(default_joint_pos),
                           np.asarray(joint_vel, dtype=np.float64), grav, ang_b, lin_h, height],
                          axis=-1)


# ---- the reference clip ----------------------------------------------------------------

@dataclass
class ReferenceMotion:
    """A reference clip at the control rate: the trunk ("root") and joint states per frame.

    ``from_npz`` reads SuperMimic's clip format (its data pipeline's .npz: joint_pos,
    joint_vel [T, nj]; body_names; body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w
    [T, bodies, 3 or 4], world frame, quaternions w, x, y, z); ``standing`` makes a clip
    that holds one pose.
    """

    joint_pos: np.ndarray          # [T, nj] rad
    joint_vel: np.ndarray          # [T, nj] rad/s
    root_pos_w: np.ndarray         # [T, 3] m
    root_quat_w: np.ndarray        # [T, 4] w, x, y, z
    root_lin_vel_w: np.ndarray     # [T, 3] m/s, world frame
    root_ang_vel_w: np.ndarray     # [T, 3] rad/s, world frame
    default_joint_pos: np.ndarray  # [nj] the policy's default pose (features are relative to it)
    name: str = "clip"
    features: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        for k in ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w",
                  "root_ang_vel_w", "default_joint_pos"):
            setattr(self, k, np.asarray(getattr(self, k), dtype=np.float64))
        t, nj = self.joint_pos.shape
        if t < 1:
            raise ValueError("a reference clip needs at least one frame")
        for k, shape in (("joint_vel", (t, nj)), ("root_pos_w", (t, 3)), ("root_quat_w", (t, 4)),
                         ("root_lin_vel_w", (t, 3)), ("root_ang_vel_w", (t, 3)),
                         ("default_joint_pos", (nj,))):
            if getattr(self, k).shape != shape:
                raise ValueError(f"reference {k}: shape {getattr(self, k).shape}, expected {shape}")
        self.features = goal_features(self.root_pos_w, self.root_quat_w, self.joint_pos,
                                      self.root_lin_vel_w, self.root_ang_vel_w, self.joint_vel,
                                      self.default_joint_pos)

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.joint_pos.shape[1])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])

    def duration_s(self, rate_hz: float = CLIP_RATE_HZ) -> float:
        return self.num_frames / rate_hz

    def frame(self, n: int) -> int:
        """Frame index n clamped to the clip (the last frame holds after the end)."""
        return int(min(max(n, 0), self.num_frames - 1))

    def goal_window(self, n: int, k: int = FUTURE_FRAMES) -> np.ndarray:
        """[k * feature_dim] features of frames n .. n+k-1, clamped at the last frame."""
        idx = np.minimum(np.arange(n, n + k), self.num_frames - 1)
        idx = np.maximum(idx, 0)
        return self.features[idx].reshape(-1)

    @classmethod
    def standing(cls, default_joint_pos, height: float, n_frames: int,
                 joint_pos=None, name: str = "stand") -> ReferenceMotion:
        """Hold ``joint_pos`` (default: the default pose) with the trunk level, facing +x,
        ``height`` m above the ground, at rest."""
        q0 = np.asarray(default_joint_pos, dtype=np.float64)
        q = q0 if joint_pos is None else np.asarray(joint_pos, dtype=np.float64)
        t = int(n_frames)
        zeros3 = np.zeros((t, 3))
        return cls(joint_pos=np.tile(q, (t, 1)), joint_vel=np.zeros((t, len(q))),
                   root_pos_w=np.tile([0.0, 0.0, float(height)], (t, 1)),
                   root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (t, 1)),
                   root_lin_vel_w=zeros3, root_ang_vel_w=zeros3.copy(),
                   default_joint_pos=q0, name=name)

    @classmethod
    def from_npz(cls, path, default_joint_pos, root_body: str = "trunk",
                 rate_hz: float = CLIP_RATE_HZ) -> ReferenceMotion:
        """A clip in SuperMimic's .npz format (read without pickle)."""
        path = Path(path)
        with np.load(path, allow_pickle=False) as d:
            names = [str(n) for n in d["body_names"]]
            if root_body not in names:
                raise ValueError(f"{path}: no body '{root_body}' in body_names {names}")
            if "fps" in d.files and abs(float(d["fps"]) - rate_hz) > 1e-6:
                raise ValueError(f"{path}: {float(d['fps'])} fps; the policy runs clips at "
                                 f"{rate_hz} Hz (one frame per control tick)")
            r = names.index(root_body)
            return cls(joint_pos=d["joint_pos"], joint_vel=d["joint_vel"],
                       root_pos_w=d["body_pos_w"][:, r], root_quat_w=d["body_quat_w"][:, r],
                       root_lin_vel_w=d["body_lin_vel_w"][:, r],
                       root_ang_vel_w=d["body_ang_vel_w"][:, r],
                       default_joint_pos=default_joint_pos, name=path.stem)


# ---- the observation ---------------------------------------------------------------------

class SuperMimicObservation:
    """The policy observation, one ``build`` per control tick: the ``builder`` of
    deploy/policy_runner.py (same ``build`` signature as deploy/obs_builder.py; the velocity
    command argument is ignored). Joint values are in the project's convention; the motor
    conversions use the spec's hardware sign / offset as ObservationBuilder does."""

    def __init__(self, spec: dict, motion: ReferenceMotion):
        self.spec = spec
        obs = spec["observation"]
        self.dim = int(obs["dim"])
        self.history = int(obs["history"]["length"])
        self.future_frames = int(obs["goal"]["future_frames"])
        self.joint_names = list(spec["joints"]["names"])
        self.num_joints = n = len(self.joint_names)
        self.default_joint_pos = np.asarray(spec["joints"]["default_joint_pos"], dtype=np.float64)
        self.step_dim = 3 * n + 6
        self.history_dim = self.history * self.step_dim
        if motion.num_joints != n:
            raise ValueError(f"reference clip has {motion.num_joints} joints, the policy {n}")
        if not np.allclose(motion.default_joint_pos, self.default_joint_pos):
            raise ValueError("the reference clip's features use another default pose")
        self.goal_dim = self.future_frames * motion.feature_dim
        if self.history_dim + self.goal_dim != self.dim:
            raise ValueError(f"history {self.history_dim} + goal {self.goal_dim} != "
                             f"observation dim {self.dim}")
        self.motion = motion
        hw = spec.get("hardware") or {}
        sign, offset = hw.get("sign"), hw.get("offset")
        self.sign = np.ones(n) if sign is None else np.asarray(sign, dtype=np.float64)
        self.offset = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
        if not np.all(np.abs(self.sign) == 1.0):
            raise ValueError("hardware.sign must be +-1 per joint")
        # per-step slices of the 42 values (joint_pos_rel, joint_vel, gyro, gravity, action)
        self._step_slices, s = [], 0
        for _, d in _sizes(HISTORY_TERMS, n):
            self._step_slices.append((s, s + d))
            s += d
        self.reset()

    def reset(self, frame: int = 0) -> None:
        """A new start with the robot at reference frame ``frame``: the next build fills the
        history with its reading, and its window starts at ``frame + 1`` (SuperMimic's env
        advances its command once right after a reset; see the module docstring).
        ``last_frame`` is the first frame of the window last built, where the robot should be
        at the end of that tick."""
        self._hist: np.ndarray | None = None
        self.frame = int(frame) + 1
        self.last_frame = int(frame)

    # ---- motor <-> project joint convention (as deploy/obs_builder.py) ------------------

    def motor_to_joint(self, q_motor) -> np.ndarray:
        return self.sign * (np.asarray(q_motor, dtype=np.float64) - self.offset)

    def joint_to_motor(self, q) -> np.ndarray:
        return self.offset + self.sign * np.asarray(q, dtype=np.float64)

    def motor_vel_to_joint(self, dq_motor) -> np.ndarray:
        return self.sign * np.asarray(dq_motor, dtype=np.float64)

    def joint_vel_to_motor(self, dq) -> np.ndarray:
        return self.sign * np.asarray(dq, dtype=np.float64)

    # ---- the observation ---------------------------------------------------------------

    def reading(self, gyro_body, gravity_body, q, dq, last_action) -> np.ndarray:
        """One control step's 3 nj + 6 values in history order."""
        n = self.num_joints
        g = np.asarray(gravity_body, dtype=np.float64).reshape(3)
        return np.concatenate([
            np.asarray(q, dtype=np.float64).reshape(n) - self.default_joint_pos,
            np.asarray(dq, dtype=np.float64).reshape(n),
            np.asarray(gyro_body, dtype=np.float64).reshape(3),
            g / np.linalg.norm(g),
            np.zeros(n) if last_action is None else np.asarray(last_action, dtype=np.float64).reshape(n),
        ])

    def build(self, gyro_body, gravity_body=None, command=None, q=None, dq=None,
              last_action=None, *, quat_wxyz=None, clock_step: int | None = None) -> np.ndarray:
        """The observation [dim] (float32) for this tick; advances the reference frame.

        ``gravity_body`` is the projected gravity, or None when ``quat_wxyz`` (world from
        trunk) is given; a 4-vector passed as ``gravity_body`` is taken as the quaternion.
        ``clock_step`` is accepted and ignored: PolicyRunner passes it to every builder (the
        PPO gait clock), and SuperMimic's clock is its own reference frame.
        """
        del command
        if gravity_body is not None and np.size(gravity_body) == 4:
            quat_wxyz, gravity_body = gravity_body, None
        if gravity_body is None:
            if quat_wxyz is None:
                raise ValueError("give gravity_body or quat_wxyz")
            gravity_body = projected_gravity_from_quat(quat_wxyz)
        x = self.reading(gyro_body, gravity_body, q, dq, last_action)
        if self._hist is None:
            self._hist = np.tile(x, (self.history, 1))
        else:
            self._hist = np.concatenate([self._hist[1:], x[None]], axis=0)
        hist = np.concatenate([self._hist[:, a:b].reshape(-1) for a, b in self._step_slices])
        goal = self.motion.goal_window(self.frame, self.future_frames)
        self.last_frame = self.frame
        self.frame += 1
        return np.concatenate([hist, goal]).astype(np.float32)

    def split(self, obs) -> dict[str, np.ndarray]:
        """An observation cut into its parts: history terms [..., history, d] (oldest first)
        and the goal [..., future_frames, feature_dim]."""
        obs = np.asarray(obs)
        out = {}
        for t in history_layout(self.num_joints, self.history):
            out[t["name"]] = obs[..., t["start"]:t["end"]].reshape(
                obs.shape[:-1] + (self.history, t["dim_per_step"]))
        out["goal"] = obs[..., self.history_dim:].reshape(
            obs.shape[:-1] + (self.future_frames, self.motion.feature_dim))
        return out
