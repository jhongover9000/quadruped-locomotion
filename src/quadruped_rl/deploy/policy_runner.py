"""Onboard control loop at the training control rate (50 Hz):
read sensors -> build obs -> run policy (ONNX) -> q_target -> safety -> send to motor drivers.

    runner = PolicyRunner("policy.onnx", spec, interface, SafetyLayer(spec))
    runner.command = np.array([0.5, 0.0, 0.0])      # vx m/s, vy m/s, wz rad/s (trunk frame)
    runner.run(duration_s=10.0)

The robot side is a ``HardwareInterface``: this repository has no real driver. What the team
must implement for the robot (CAN-FD to the moteus controllers, the IMU, the e-stop):

``convention``  (attribute) "motor" if read_state / send_targets use motor angles (the URDF's
    zero and direction: q_motor = offset + sign * q, hardware section of policy_spec); the
    runner then converts both ways. "policy" if the interface converts itself.

``read_state() -> State``  the latest sensor readings, non-blocking:
    q, dq      joint positions (rad) and velocities (rad/s), 12 values in ``joint_names``
               order (FR, FL, RR, RL; hip, thigh, calf), in the declared convention;
    gyro       trunk angular velocity (rad/s) in the trunk frame (x forward, y left, z up):
               rotate the IMU's own axes into it;
    quat or gravity  trunk orientation as a unit quaternion (w, x, y, z), world from trunk,
               or the gravity direction in the trunk frame ([0, 0, -1] when level);
    t          time of the reading on the same clock as ``now()`` (the watchdog uses it).

``send_targets(q_target, kp, kd)``  12 position targets (rad, declared convention) with gains
    (N m/rad, N m s/rad), non-blocking. The driver runs tau = kp (q_target - q) - kd dq at its
    own rate (the moteus position mode: kp, kd and the torque limit must be set to the
    policy_spec values, converted to the motor side of the reducer if the firmware wants
    that), clipped at the torque limit. kp = 0 with kd > 0 is the damping request after a
    safety trip.

``now() -> float``  a monotonic clock, seconds.

``sleep(seconds)``  (optional) how to wait for the next tick; default ``time.sleep``. A
    simulated interface advances its own clock in send_targets and never needs to wait.

Timing: ticks are every control_dt (spec timing) on the interface's clock. A step that ends
after the next tick is an overrun: it is counted, and the schedule restarts from now instead
of running late steps back to back.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from quadruped_rl.deploy.export import ONNX_INPUT, ONNX_OUTPUT, onnx_session
from quadruped_rl.deploy.obs_builder import ObservationBuilder, projected_gravity_from_quat
from quadruped_rl.deploy.safety import SafetyLayer, SafetyOutput


@dataclass
class State:
    q: np.ndarray
    dq: np.ndarray
    gyro: np.ndarray
    t: float
    quat: np.ndarray | None = None       # (w, x, y, z), world from trunk
    gravity: np.ndarray | None = None    # trunk frame


@runtime_checkable
class HardwareInterface(Protocol):
    convention: str

    def read_state(self) -> State: ...

    def send_targets(self, q_target: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None: ...

    def now(self) -> float: ...


@dataclass
class StepRecord:
    t: float
    obs: np.ndarray
    action: np.ndarray
    q_target_policy: np.ndarray     # default + scale * action, before safety
    safety: SafetyOutput
    command: np.ndarray
    state: State                    # project convention
    compute_s: float


@dataclass
class RunnerStats:
    steps: int = 0
    overruns: int = 0
    max_compute_s: float = 0.0
    total_compute_s: float = 0.0
    trips: list[str] = field(default_factory=list)


class PolicyRunner:
    def __init__(self, onnx_path, spec: dict, interface: HardwareInterface,
                 safety: SafetyLayer | None = None, builder: ObservationBuilder | None = None,
                 command_fn: Callable[[float], np.ndarray] | None = None,
                 sleep: Callable[[float], None] | None = None):
        self.spec = spec
        self.interface = interface
        self.safety = safety if safety is not None else SafetyLayer(spec)
        self.builder = builder if builder is not None else ObservationBuilder(spec)
        self.session = onnx_session(onnx_path)
        names = ([i.name for i in self.session.get_inputs()],
                 [o.name for o in self.session.get_outputs()])
        if names != ([ONNX_INPUT], [ONNX_OUTPUT]):
            raise ValueError(f"{onnx_path}: ONNX names {names}, expected "
                             f"([{ONNX_INPUT!r}], [{ONNX_OUTPUT!r}])")
        act = spec["action"]
        self.default_joint_pos = np.asarray(spec["joints"]["default_joint_pos"], dtype=np.float64)
        self.scale = np.asarray(act["scale_per_joint"], dtype=np.float64)
        self.dt = float(spec["timing"]["control_dt"])
        self.convention = getattr(interface, "convention", "policy")
        if self.convention not in ("motor", "policy"):
            raise ValueError(f"interface.convention must be 'motor' or 'policy', got "
                             f"{self.convention!r}")
        self.command_fn = command_fn
        self.command = np.zeros(3)
        self._sleep = sleep or getattr(interface, "sleep", None) or time.sleep
        self.reset()

    def reset(self) -> None:
        """Zero the last action, the gait clock and the timing; the safety latch is reset
        separately."""
        self.last_action = np.zeros(len(self.default_joint_pos), dtype=np.float32)
        # control steps since start or reset: the gait clock's counter (gait_clock observation,
        # 0 at the first step as the training env's after a reset); unused without that term
        self.clock_step = 0
        self.stats = RunnerStats()
        self._next_tick: float | None = None

    # ---- pieces ---------------------------------------------------------------------

    def policy(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run([ONNX_OUTPUT], {ONNX_INPUT: obs.reshape(1, -1)})[0][0]

    def action_to_target(self, action: np.ndarray) -> np.ndarray:
        return self.default_joint_pos + self.scale * np.asarray(action, dtype=np.float64)

    def _to_policy(self, s: State) -> State:
        if self.convention == "policy":
            return s
        b = self.builder
        return State(b.motor_to_joint(s.q), b.motor_vel_to_joint(s.dq), s.gyro, s.t, s.quat,
                     s.gravity)

    # ---- one step and the loop -------------------------------------------------------

    def step(self) -> StepRecord:
        t0 = self.interface.now()
        state = self._to_policy(self.interface.read_state())
        command = (np.asarray(self.command_fn(t0), dtype=np.float64) if self.command_fn
                   else np.asarray(self.command, dtype=np.float64))
        gravity = (state.gravity if state.gravity is not None
                   else projected_gravity_from_quat(state.quat))
        obs = self.builder.build(state.gyro, gravity, command, state.q, state.dq,
                                 self.last_action, clock_step=self.clock_step)
        action = self.policy(obs)
        q_policy = self.action_to_target(action)
        out = self.safety.apply(q_policy, state.q, gravity, state.t, self.interface.now())
        q_send = out.q_target
        if self.convention == "motor":
            q_send = self.builder.joint_to_motor(q_send)
        compute_s = self.interface.now() - t0
        self.interface.send_targets(q_send, out.kp, out.kd)
        self.last_action = np.asarray(action, dtype=np.float32)
        self.clock_step += 1
        st = self.stats
        st.steps += 1
        st.total_compute_s += compute_s
        st.max_compute_s = max(st.max_compute_s, compute_s)
        if out.tripped and (not st.trips or st.trips[-1] != out.reason):
            st.trips.append(out.reason)
        return StepRecord(t0, obs, np.asarray(action), q_policy, out, command, state, compute_s)

    def wait_for_tick(self) -> None:
        now = self.interface.now()
        tol = 1e-6
        if self._next_tick is None:
            self._next_tick = now
        elif now > self._next_tick + tol:
            # the last step ended after this tick: an overrun. Late by a whole period or
            # more: restart the schedule from now rather than run missed steps back to back.
            self.stats.overruns += 1
            if now > self._next_tick + self.dt:
                self._next_tick = now
        elif now < self._next_tick - tol:
            self._sleep(self._next_tick - now)
        self._next_tick += self.dt

    def run(self, duration_s: float | None = None, steps: int | None = None,
            on_step: Callable[[StepRecord], bool | None] | None = None) -> RunnerStats:
        """Run at control_dt for ``duration_s`` or ``steps``; ``on_step(record)`` returning
        True stops early."""
        if steps is None:
            steps = int(round((duration_s or 0.0) / self.dt))
        for _ in range(steps):
            self.wait_for_tick()
            rec = self.step()
            if on_step is not None and on_step(rec):
                break
        return self.stats
