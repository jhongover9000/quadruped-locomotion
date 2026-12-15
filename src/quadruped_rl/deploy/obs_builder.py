"""Builds the policy observation from hardware sensors (numpy only, no torch).

This must match envs/observations.py exactly: joint order, signs, zero offsets, IMU frame,
scaling, and the previous action. Most failed first deployments are mismatches here, so
``scripts/sim2sim.py --check-obs`` compares this builder against the training
environment's own actor observation at sampled states.

    builder = ObservationBuilder(spec)               # spec: deploy/export.py policy_spec
    obs = builder.build(gyro_b, quat_wxyz, command, q, dq, last_action)   # [n_obs] float32

All inputs are in the project's joint convention (``joint_names`` order); convert raw motor
readings first with ``motor_to_joint`` / ``motor_vel_to_joint`` (hardware.sign / offset):

    q_motor = offset + sign * q        q = sign * (q_motor - offset)       (sign is +-1)

What each term is (training: envs/observations.py, mjlab EntityData):

    base_ang_vel       gyro in the trunk frame (x forward, y left, z up), rad/s
    projected_gravity  R^T [0, 0, -1], R the trunk orientation (world from body); give either
                       this vector directly or the IMU quaternion (w, x, y, z)
    velocity_command   (vx, vy, wz): m/s, m/s, rad/s, trunk frame
    joint_pos_rel      q - default_joint_pos, rad
    joint_vel          dq, rad/s
    last_action        the previous raw ONNX output (zeros at start)
    gait_clock         [sin(2 pi phi), cos(2 pi phi)], phi = frac(k * control_dt * frequency),
                       k = control steps since start or reset (``clock_step``, 0 at the first
                       observation; kept by deploy/policy_runner.py), frequency from the spec's
                       gait_clock block (envs/gait_clock.py on the training side)

No noise and no scaling (every actor term has scale 1 in training).
"""

from __future__ import annotations

import numpy as np

SUPPORTED_TERMS = ("base_ang_vel", "projected_gravity", "velocity_command", "joint_pos_rel",
                   "joint_vel", "last_action", "gait_clock")


def gait_clock_obs(step: int, control_dt: float, frequency: float) -> np.ndarray:
    """[sin(2 pi phi), cos(2 pi phi)], phi = frac(step * control_dt * frequency): the numpy
    twin of envs/gait_clock.py (clock_obs(phase(counter, step_dt, frequency))), same float64
    expression. (0, 1) at step 0."""
    phi = (int(step) * float(control_dt) * float(frequency)) % 1.0
    angle = 2.0 * np.pi * phi
    return np.array([np.sin(angle), np.cos(angle)])


def quat_to_rotmat(quat_wxyz) -> np.ndarray:
    """Rotation matrix (world from body) of a unit quaternion (w, x, y, z)."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64) / np.linalg.norm(quat_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def projected_gravity_from_quat(quat_wxyz) -> np.ndarray:
    """R^T [0, 0, -1]: the gravity direction in the body frame (mjlab projected_gravity_b)."""
    return quat_to_rotmat(quat_wxyz).T @ np.array([0.0, 0.0, -1.0])


class ObservationBuilder:
    def __init__(self, spec: dict):
        self.spec = spec
        self.terms = spec["observation"]["terms"]
        self.dim = int(spec["observation"]["dim"])
        for t in self.terms:
            if t["name"] not in SUPPORTED_TERMS:
                raise NotImplementedError(f"Observation term '{t['name']}' has no hardware "
                                          "builder (deploy/obs_builder.py)")
            if float(t.get("scale", 1.0)) != 1.0:
                raise NotImplementedError(f"Observation term '{t['name']}' has a scale; "
                                          "add it to ObservationBuilder.build")
        if self.terms and self.terms[-1]["end"] != self.dim:
            raise ValueError("policy_spec: observation slices do not end at dim")
        self.joint_names = list(spec["joints"]["names"])
        self.num_joints = len(self.joint_names)
        self.default_joint_pos = np.asarray(spec["joints"]["default_joint_pos"], dtype=np.float64)
        hw = spec.get("hardware") or {}
        sign, offset = hw.get("sign"), hw.get("offset")
        self.sign = np.ones(self.num_joints) if sign is None else np.asarray(sign, dtype=np.float64)
        self.offset = (np.zeros(self.num_joints) if offset is None
                       else np.asarray(offset, dtype=np.float64))
        if not np.all(np.abs(self.sign) == 1.0):
            raise ValueError("hardware.sign must be +-1 per joint")
        self.clock_frequency = None             # gait_clock term: frequency (Hz) and control_dt
        if any(t["name"] == "gait_clock" for t in self.terms):
            clock = spec.get("gait_clock") or {}
            if clock.get("frequency") is None:
                raise ValueError("policy_spec: the gait_clock observation needs the spec's "
                                 "gait_clock block (frequency)")
            self.clock_frequency = float(clock["frequency"])
            self.control_dt = float(spec["timing"]["control_dt"])

    # ---- motor <-> project joint convention -------------------------------------------

    def motor_to_joint(self, q_motor) -> np.ndarray:
        return self.sign * (np.asarray(q_motor, dtype=np.float64) - self.offset)

    def joint_to_motor(self, q) -> np.ndarray:
        return self.offset + self.sign * np.asarray(q, dtype=np.float64)

    def motor_vel_to_joint(self, dq_motor) -> np.ndarray:
        return self.sign * np.asarray(dq_motor, dtype=np.float64)

    def joint_vel_to_motor(self, dq) -> np.ndarray:
        return self.sign * np.asarray(dq, dtype=np.float64)

    # ---- the observation ------------------------------------------------------------

    def build(self, gyro_body, gravity_body=None, command=None, q=None, dq=None,
              last_action=None, *, quat_wxyz=None, clock_step: int | None = None) -> np.ndarray:
        """The actor observation [dim] (float32), in the spec's term order.

        ``gravity_body`` is the projected gravity (a unit vector; normalized here) or None
        when ``quat_wxyz`` (world from body) is given instead. A 4-vector passed as
        ``gravity_body`` is taken as the quaternion. ``clock_step``: control steps since start
        or reset, needed (only) by a policy with the gait_clock term.
        """
        if gravity_body is not None and np.size(gravity_body) == 4:
            quat_wxyz, gravity_body = gravity_body, None
        if gravity_body is None:
            if quat_wxyz is None:
                raise ValueError("give gravity_body or quat_wxyz")
            g = projected_gravity_from_quat(quat_wxyz)
        else:
            g = np.asarray(gravity_body, dtype=np.float64)
            g = g / np.linalg.norm(g)
        n = self.num_joints
        values = {
            "base_ang_vel": np.asarray(gyro_body, dtype=np.float64).reshape(3),
            "projected_gravity": g.reshape(3),
            "velocity_command": np.asarray(command, dtype=np.float64).reshape(3),
            "joint_pos_rel": np.asarray(q, dtype=np.float64).reshape(n) - self.default_joint_pos,
            "joint_vel": np.asarray(dq, dtype=np.float64).reshape(n),
            "last_action": (np.zeros(n) if last_action is None
                            else np.asarray(last_action, dtype=np.float64).reshape(n)),
        }
        if self.clock_frequency is not None:
            if clock_step is None:
                raise ValueError("this policy observes the gait clock: give clock_step (control "
                                 "steps since start or reset)")
            values["gait_clock"] = gait_clock_obs(clock_step, self.control_dt, self.clock_frequency)
        obs = np.empty(self.dim, dtype=np.float64)
        for t in self.terms:
            obs[t["start"]:t["end"]] = values[t["name"]]
        return obs.astype(np.float32)

    def split(self, obs) -> dict[str, np.ndarray]:
        """An observation vector cut into its terms (for logs and comparisons)."""
        obs = np.asarray(obs)
        return {t["name"]: obs[..., t["start"]:t["end"]] for t in self.terms}
