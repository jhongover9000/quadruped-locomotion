"""Safety layer: joint-target clamps, tilt cutoff, sensor watchdog and a latched e-stop.
Hardware independent, pure logic (numpy): it sees the policy's q_target, the measured
state and the time, and returns what to send to the motor drivers.

    safety = SafetyLayer(spec)                       # limits, gains from policy_spec
    out = safety.apply(q_target, q, gravity_b, sensor_time, now)
    driver.send(out.q_target, out.kp, out.kd)        # out.tripped: damping request

Every step:

1. Watchdog: ``now - sensor_time > watchdog_s`` trips (stale or frozen sensor data).
2. Tilt: the angle between the trunk's z axis and vertical, ``acos(-g_z)`` from the
   projected gravity g, above ``max_tilt_rad`` trips.
3. A non-finite q_target or state trips.
4. q_target is clamped to the joint limits shrunk by ``joint_margin`` and its change per
   step to ``max_step`` (rad; default velocity_limit * control_dt). The first step after a
   reset is rate-limited from the measured q, so a policy cannot snap the legs at start-up.

A trip latches: from then on every output is the fault request (``fault_mode``: "damping"
sends kp = ``damping_kp`` (default 0) and kd = ``damping_kd`` with q_target = measured q, and
kp = 0 on a joint that reads no value; "zero_torque" sends kp = kd = 0) until ``reset()`` is
called by the operator. ``estop()`` trips it from outside (the e-stop button, a lost link).
The hardware e-stop must still cut motor power on its own: this layer is the software half.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SafetyConfig:
    joint_margin: float = 0.03          # rad, inside each joint limit
    max_step: float | list[float] | None = None  # rad per control step; None: velocity_limit * dt
    max_tilt_rad: float = 1.0           # ~57 deg from upright
    watchdog_s: float = 0.1             # 5 control steps at 50 Hz
    fault_mode: str = "damping"         # "damping" or "zero_torque"
    damping_kd: float | list[float] | None = None   # N m s/rad; None: the policy's kd
    # On moteus, kd_scale is clamped to kp_scale, so kp=0 gives zero torque. Set this to
    # kd * (kp_ceiling / kd_ceiling) so kp_scale = kd_scale and damping is actually applied.
    # None: kp = 0 (safe default for non-moteus hardware).
    damping_kp: float | list[float] | None = None   # N m/rad; None: 0


@dataclass
class SafetyOutput:
    q_target: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tripped: bool
    reason: str | None = None
    clamped_limit: int = 0              # joints clamped by position limits this step
    clamped_rate: int = 0               # joints clamped by max_step this step


@dataclass
class SafetyLayer:
    spec: dict
    config: SafetyConfig = field(default_factory=SafetyConfig)

    def __post_init__(self):
        joints, act = self.spec["joints"], self.spec["actuator"]
        n = len(joints["names"])
        self.kp = np.asarray(act["kp"], dtype=np.float64)
        self.kd = np.asarray(act["kd"], dtype=np.float64)
        limits = joints.get("position_limits")
        lim = np.asarray(limits if limits is not None else [[-np.inf, np.inf]] * n, dtype=np.float64)
        m = float(self.config.joint_margin)
        self.q_min, self.q_max = lim[:, 0] + m, lim[:, 1] - m
        if np.any(self.q_min >= self.q_max):
            raise ValueError("joint_margin leaves no range for some joint")
        if self.config.max_step is None:
            dt = float(self.spec["timing"]["control_dt"])
            self.max_step = np.asarray(act["velocity_limit"], dtype=np.float64) * dt
        else:
            self.max_step = np.broadcast_to(np.asarray(self.config.max_step, dtype=np.float64), (n,)).copy()
        dkd = self.config.damping_kd
        self.damping_kd = (self.kd.copy() if dkd is None
                           else np.broadcast_to(np.asarray(dkd, dtype=np.float64), (n,)).copy())
        dkp = self.config.damping_kp
        self.damping_kp = (np.zeros(n) if dkp is None
                           else np.broadcast_to(np.asarray(dkp, dtype=np.float64), (n,)).copy())
        if self.config.fault_mode not in ("damping", "zero_torque"):
            raise ValueError(f"Unknown fault_mode '{self.config.fault_mode}'")
        self.reset()

    # ---- state ----------------------------------------------------------------------

    def reset(self) -> None:
        """Clear the latch (operator action) and forget the previous target."""
        self.tripped = False
        self.reason: str | None = None
        self.trips: list[str] = []
        self._prev_target: np.ndarray | None = None

    def estop(self, reason: str = "e-stop") -> None:
        self._trip(reason)

    def _trip(self, reason: str) -> None:
        if not self.tripped:
            self.tripped, self.reason = True, reason
            self.trips.append(reason)

    @staticmethod
    def tilt(gravity_body) -> float:
        g = np.asarray(gravity_body, dtype=np.float64)
        g = g / np.linalg.norm(g)
        return float(np.arccos(np.clip(-g[2], -1.0, 1.0)))

    def fault_output(self, q) -> SafetyOutput:
        q = np.asarray(q, dtype=np.float64)
        n = len(self.kp)
        if self.config.fault_mode == "damping":
            kp, kd = self.damping_kp, self.damping_kd
        else:
            kp, kd = np.zeros(n), np.zeros(n)
        finite = np.isfinite(q)
        q_t = np.where(finite, q, 0.0)
        # A joint that reads no value has a placeholder target: no spring (damping_kp) to it.
        kp = np.where(finite, kp, 0.0)
        return SafetyOutput(q_t, kp, kd.copy(), True, self.reason)

    # ---- one step -------------------------------------------------------------------

    def apply(self, q_target, q, gravity_body, sensor_time: float, now: float) -> SafetyOutput:
        q_target = np.asarray(q_target, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        if not self.tripped:
            if now - sensor_time > self.config.watchdog_s:
                self._trip(f"watchdog: sensor data {now - sensor_time:.3f} s old")
            elif not (np.all(np.isfinite(q)) and np.all(np.isfinite(gravity_body))):
                self._trip("non-finite state")
            elif not np.all(np.isfinite(q_target)):
                self._trip("non-finite q_target")
            else:
                tilt = self.tilt(gravity_body)
                if tilt > self.config.max_tilt_rad:
                    self._trip(f"tilt {tilt:.2f} rad > {self.config.max_tilt_rad:.2f}")
        if self.tripped:
            return self.fault_output(q)

        clamped = np.clip(q_target, self.q_min, self.q_max)
        n_limit = int(np.count_nonzero(clamped != q_target))
        prev = q if self._prev_target is None else self._prev_target
        step = np.clip(clamped - prev, -self.max_step, self.max_step)
        out = prev + step
        n_rate = int(np.count_nonzero(np.abs(clamped - prev) > self.max_step))
        out = np.clip(out, self.q_min, self.q_max)
        self._prev_target = out.copy()
        return SafetyOutput(out, self.kp.copy(), self.kd.copy(), False, None, n_limit, n_rate)
