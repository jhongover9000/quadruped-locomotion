"""Logged joint data for actuator identification (PACE, sysid/pace.py).

One ``JointLog`` is one excitation run with the robot's base held still and the legs in the
air: what was commanded and what the encoders read. Everything is in the policy's
convention (configs/robots/<name>.yaml ``joint_names`` order, project angles, rad), the
same as the simulated model's joints, so a log replays in the MJCF without conversion.
Converters from the robot's own logs (motor revolutions, moteus ids) produce this format.

    log = JointLog(t, q_target, q, kp=..., kd=..., torque_limit=..., joint_names=...)
    log.save("data/sysid/processed/chirp_2026-12-10.npz")
    log = JointLog.load("data/sysid/processed/chirp_2026-12-10.npz")

``q_target[i]`` is the command in effect from ``t[i]`` until the next row (zero-order
hold: the motor controllers hold the last target). ``kp``, ``kd`` and ``torque_limit`` are
the gains the controllers actually ran (N m/rad, N m s/rad, N m at the joint), constant over
one log: split a run where the gains change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_ARRAYS = ("t", "q_target", "q", "dq", "tau", "base_quat", "kp", "kd", "torque_limit")


@dataclass
class JointLog:
    t: np.ndarray                       # (T,) s, strictly increasing
    q_target: np.ndarray                # (T, n) rad, command in effect from t[i] on
    q: np.ndarray                       # (T, n) rad, measured joint position
    kp: np.ndarray                      # (n,) N m/rad
    kd: np.ndarray                      # (n,) N m s/rad
    torque_limit: np.ndarray            # (n,) N m
    joint_names: list[str]
    dq: np.ndarray | None = None        # (T, n) rad/s, measured (optional)
    tau: np.ndarray | None = None       # (T, n) N m, controller-reported torque (optional)
    base_quat: np.ndarray | None = None  # (T, 4) w x y z, world from trunk (optional; None: level)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=float)
        n = len(self.joint_names)
        self.q_target = np.asarray(self.q_target, dtype=float)
        self.q = np.asarray(self.q, dtype=float)
        self.kp, self.kd, self.torque_limit = (
            np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy()
            for v in (self.kp, self.kd, self.torque_limit))
        for name in ("dq", "tau", "base_quat"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, np.asarray(v, dtype=float))
        self.validate()

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def validate(self) -> None:
        T, n = len(self.t), self.num_joints
        if T < 2 or np.any(np.diff(self.t) <= 0):
            raise ValueError("JointLog.t must hold at least two strictly increasing times")
        for name in ("q_target", "q", "dq", "tau"):
            v = getattr(self, name)
            if v is not None and v.shape != (T, n):
                raise ValueError(f"JointLog.{name} has shape {v.shape}, expected {(T, n)}")
        if self.base_quat is not None and self.base_quat.shape != (T, 4):
            raise ValueError(f"JointLog.base_quat has shape {self.base_quat.shape}, expected {(T, 4)}")
        if not np.all(np.isfinite(self.q_target)):
            raise ValueError("JointLog.q_target has non-finite values")
        if np.any(self.kp < 0) or np.any(self.kd < 0) or np.any(self.torque_limit <= 0):
            raise ValueError("JointLog gains must be >= 0 and torque_limit > 0")

    def segment(self, t0: float, t1: float) -> JointLog:
        """The rows with t0 <= t <= t1 (times are kept, not shifted)."""
        m = (self.t >= t0) & (self.t <= t1)
        pick = lambda v: None if v is None else v[m]  # noqa: E731
        return JointLog(self.t[m], self.q_target[m], self.q[m], self.kp, self.kd,
                        self.torque_limit, list(self.joint_names), dq=pick(self.dq),
                        tau=pick(self.tau), base_quat=pick(self.base_quat),
                        meta=dict(self.meta, segment=[t0, t1]))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in _ARRAYS if getattr(self, k) is not None}
        np.savez_compressed(path, **arrays, joint_names=np.array(self.joint_names),
                            meta=np.array(json.dumps(self.meta)))
        return path

    @classmethod
    def load(cls, path: str | Path) -> JointLog:
        with np.load(path, allow_pickle=False) as z:
            get = lambda k: z[k] if k in z.files else None  # noqa: E731
            return cls(z["t"], z["q_target"], z["q"], z["kp"], z["kd"], z["torque_limit"],
                       [str(s) for s in z["joint_names"]], dq=get("dq"), tau=get("tau"),
                       base_quat=get("base_quat"),
                       meta=json.loads(str(z["meta"])) if "meta" in z.files else {})
