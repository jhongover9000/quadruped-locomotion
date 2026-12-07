"""The robot side of the onboard loop: moteus r4.11 controllers on CAN-FD through an mjbots
pi3hat, and the pi3hat's IMU. Implements deploy/policy_runner.py's HardwareInterface in the
motor convention (the URDF's zero and direction; the runner converts to and from the
policy's angles with hardware.sign / offset).

    cfg = load_hardware_config("astra_pi3hat")                 # configs/hardware/<name>.yaml
    io = MoteusIO.connect(cfg, spec["joints"]["names"], spec["actuator"]["torque_limit"])
    io.stop()                                   # motors limp
    state = io.read_state()                     # one query cycle: 12 replies and the IMU
    io.send_targets(q_urdf, kp, kd)             # one position cycle
    io.stop()

What crosses the boundary (docs/robot_requirements.md, section 4):

    position  q = sign * 2 pi * rev + offset   q: URDF angle (rad); rev: the controller's output
                                               position; sign (+-1) and offset (rad) per joint
                                               from the robot's joint calibration (configs/
                                               hardware, from calibration/joint_calibration.json)
    velocity  rad/s = sign * 2 pi * rev/s
    torque    N m at the output (motor_position.rotor_to_output_ratio = 0.1 on every controller)
    gains     kp_scale = kp / kp_ceiling, kd_scale = kd / kd_ceiling: each controller runs its
              configured servo.pid_position kp, kd (the ceiling), scaled down per command. A
              gain above the ceiling is an error, never silently clipped.
    command   position target, velocity 0, feedforward torque 0, maximum_torque = the torque
              limit (or the config's lower bring-up cap), watchdog_timeout = command_timeout_s

read_state() is a query cycle, so the policy sees readings from this tick, not the last one;
send_targets() is a position cycle. A joint whose controller reports a fault, a timeout or
no reply reads NaN: the safety layer then trips (deploy/safety.py, "non-finite state") and
asks for damping. ``faults`` says why. ``cycle_s`` holds the CAN round trip times, which
must fit the 20 ms control period with room to spare.

NOT YET RUN ON THE ROBOT. The moteus / moteus_pi3hat calls follow their Python libraries
(``pip install moteus moteus-pi3hat`` on the Pi); the conversions, the joint map, the fault
handling and the IMU frame are tested against a fake bus (tests/test_moteus_io.py). Before
anything moves, run scripts/robot_check.py with the motors limp and work through
docs/deployment_checklist.md.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from quadruped_rl.deploy.policy_runner import State
from quadruped_rl.utils.config import load_config, load_group

TWO_PI = 2.0 * math.pi
# moteus register numbers (moteus.Register); connect() reads them from the library.
REGISTERS = {"MODE": 0x000, "POSITION": 0x001, "VELOCITY": 0x002, "TORQUE": 0x003,
             "VOLTAGE": 0x00D, "TEMPERATURE": 0x00E, "FAULT": 0x00F}
MODE_FAULT, MODE_TIMEOUT = 1, 11        # moteus.Mode.FAULT, moteus.Mode.TIMEOUT
FAULT_NAMES = {33: "motor driver", 34: "over voltage", 35: "encoder", 38: "over temperature",
               39: "outside limit", 40: "under voltage", 43: "position invalid"}


# ---- configuration --------------------------------------------------------------------

@dataclass
class ServoSpec:
    joint: str
    id: int
    bus: int
    sign: int = 1               # q_urdf = sign * 2 pi * rev + offset_rad
    offset_rad: float = 0.0


@dataclass
class HardwareConfig:
    name: str
    transport: str
    servos: list[ServoSpec]
    kp_ceiling: float           # N m/rad, after the units conversion
    kd_ceiling: float           # N m s/rad
    max_torque_nm: float | None
    command_timeout_s: float
    imu_rotation: np.ndarray    # 3x3, trunk frame from IMU frame
    imu_world_gravity: np.ndarray
    # URDF angle each joint type reads right after power-on in the robot's rest pose (None:
    # not fixed by the pose), and how far off a reading may be before it is flagged
    power_on_urdf_rad: dict[str, float | None]
    power_on_tolerance_deg: float


def rotation_rpy_deg(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll): the IMU's axes expressed in the trunk frame."""
    r, p, y = np.radians([roll, pitch, yaw])
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def load_hardware_config(name_or_path: str | Path) -> HardwareConfig:
    """configs/hardware/<name>.yaml, or a path to such a file."""
    path = Path(name_or_path)
    if path.suffix in (".yaml", ".yml"):
        path = path.resolve()                           # a file, relative to the working directory
        raw = load_config(path)
    else:
        raw = load_group("hardware", str(name_or_path))
    ceiling = raw["gain_ceiling"]
    units = ceiling.get("units", "per_rad")
    if units not in ("per_rad", "per_rev"):
        raise ValueError(f"gain_ceiling.units must be per_rad or per_rev, got '{units}'")
    to_rad = 1.0 if units == "per_rad" else 1.0 / TWO_PI     # N m/rev -> N m/rad
    imu = raw.get("imu") or {}
    gravity = np.asarray(imu.get("world_gravity", [0.0, 0.0, -1.0]), dtype=np.float64)
    servos = [ServoSpec(joint, int(s["id"]), int(s["bus"]), int(s.get("sign", 1)),
                        float(s.get("offset_rad", 0.0)))
              for joint, s in raw["servos"].items()]
    ids = [s.id for s in servos]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name_or_path}: controller ids must be unique, got {ids}")
    bad_sign = [s.joint for s in servos if s.sign not in (1, -1)]
    if bad_sign:
        raise ValueError(f"{name_or_path}: sign must be 1 or -1 on {bad_sign}")
    power_on = raw.get("power_on") or {}
    pose = power_on.get("urdf_rad") or {}
    return HardwareConfig(
        name=str(raw.get("name", path.stem)),
        transport=str(raw.get("transport", "pi3hat")),
        servos=servos,
        kp_ceiling=float(ceiling["kp"]) * to_rad,
        kd_ceiling=float(ceiling["kd"]) * to_rad,
        max_torque_nm=None if raw.get("max_torque_nm") is None else float(raw["max_torque_nm"]),
        command_timeout_s=float(raw.get("command_timeout_s", 0.1)),
        imu_rotation=rotation_rpy_deg(*imu.get("mounting_rpy_deg", [0.0, 0.0, 0.0])),
        imu_world_gravity=gravity / np.linalg.norm(gravity),
        power_on_urdf_rad={k: None if v is None else float(v) for k, v in pose.items()},
        power_on_tolerance_deg=float(power_on.get("tolerance_deg", 8.0)),
    )


# ---- the interface --------------------------------------------------------------------

class GainCeilingError(ValueError):
    """A requested gain is above what the controllers are configured to run."""


class MoteusIO:
    """HardwareInterface for moteus controllers on a pi3hat (motor convention)."""

    convention = "motor"

    def __init__(self, config: HardwareConfig, joint_names, torque_limit, controllers: dict,
                 transport, registers: dict[str, int] | None = None, clock=time.monotonic):
        self.config = config
        self.joint_names = list(joint_names)
        n = len(self.joint_names)
        by_joint = {s.joint: s for s in config.servos}
        missing = [j for j in self.joint_names if j not in by_joint]
        extra = sorted(set(by_joint) - set(self.joint_names))
        if missing or extra:
            raise ValueError(f"Hardware config {config.name} does not match the policy's joints: "
                             f"missing {missing}, unknown {extra}")
        self.servos = [by_joint[j] for j in self.joint_names]
        self.controllers = [controllers[j] for j in self.joint_names]
        self.sign = np.array([float(s.sign) for s in self.servos])
        self.offset = np.array([s.offset_rad for s in self.servos])
        self._index = {s.id: i for i, s in enumerate(self.servos)}
        limit = np.broadcast_to(np.asarray(torque_limit, dtype=np.float64), (n,)).copy()
        if config.max_torque_nm is not None:
            limit = np.minimum(limit, config.max_torque_nm)
        self.max_torque = limit
        self.transport = transport
        self.reg = dict(REGISTERS if registers is None else registers)
        self._clock = clock
        self._loop = asyncio.new_event_loop()
        self.telemetry: list[dict] = [{} for _ in range(n)]
        self.faults: list[str] = []
        self.cycle_s: list[float] = []
        self.attitude_raw: dict | None = None

    @classmethod
    def connect(cls, config: HardwareConfig, joint_names, torque_limit) -> MoteusIO:
        """Open the pi3hat and one moteus.Controller per joint (on the Pi)."""
        if config.transport != "pi3hat":
            raise NotImplementedError(f"transport '{config.transport}': only pi3hat is written "
                                      "(an fdcanusb would also need a separate IMU)")
        import moteus
        import moteus_pi3hat

        bus_map: dict[int, list[int]] = {}
        for s in config.servos:
            bus_map.setdefault(s.bus, []).append(s.id)
        transport = moteus_pi3hat.Pi3HatRouter(servo_bus_map=bus_map)
        controllers = {s.joint: moteus.Controller(id=s.id, transport=transport) for s in config.servos}
        registers = {name: int(getattr(moteus.Register, name)) for name in REGISTERS}
        return cls(config, joint_names, torque_limit, controllers, transport, registers)

    @classmethod
    def fake(cls, config: HardwareConfig, joint_names, torque_limit, q_urdf=None) -> MoteusIO:
        """The same driver on a FakeBus (no hardware): for tests and dry runs off the robot."""
        bus = FakeBus([s.id for s in config.servos])
        if q_urdf is not None:
            by_joint = {s.joint: s for s in config.servos}
            for joint, q in zip(joint_names, q_urdf):
                s = by_joint[joint]
                bus.position[s.id] = s.sign * (float(q) - s.offset_rad) / TWO_PI
        controllers = {s.joint: FakeController(s.id) for s in config.servos}
        return cls(config, joint_names, torque_limit, controllers, bus)

    # ---- HardwareInterface ------------------------------------------------------------

    def now(self) -> float:
        return self._clock()

    def read_state(self) -> State:
        """Joint angles (URDF, rad) and velocities, gyro and gravity in the trunk frame."""
        results = self._cycle([c.make_query() for c in self.controllers], request_attitude=True)
        q, dq = self._joints(results)
        gyro, gravity = self._imu(results)
        return State(q=q, dq=dq, gyro=gyro, t=self.now(), gravity=gravity)

    def send_targets(self, q_target, kp, kd) -> None:
        """12 position targets (URDF angles, rad) with gains (N m/rad, N m s/rad)."""
        n = len(self.controllers)
        q_target = np.broadcast_to(np.asarray(q_target, dtype=np.float64), (n,))
        kp_scale, kd_scale = self.gain_scales(kp, kd)
        rev = self.sign * (q_target - self.offset) / TWO_PI   # NaN stays NaN: moteus holds position
        commands = [c.make_position(position=float(rev[i]), velocity=0.0, feedforward_torque=0.0,
                                    kp_scale=float(kp_scale[i]), kd_scale=float(kd_scale[i]),
                                    maximum_torque=float(self.max_torque[i]),
                                    watchdog_timeout=self.config.command_timeout_s, query=True)
                    for i, c in enumerate(self.controllers)]
        self._joints(self._cycle(commands))

    # ---- more than the interface -------------------------------------------------------

    def gain_scales(self, kp, kd) -> tuple[np.ndarray, np.ndarray]:
        """kp / kp_ceiling and kd / kd_ceiling per joint; raises if one is outside [0, 1]."""
        n = len(self.controllers)
        kp_scale = np.broadcast_to(np.asarray(kp, dtype=np.float64), (n,)) / self.config.kp_ceiling
        kd_scale = np.broadcast_to(np.asarray(kd, dtype=np.float64), (n,)) / self.config.kd_ceiling
        for name, scale, ceiling in (("kp", kp_scale, self.config.kp_ceiling),
                                     ("kd", kd_scale, self.config.kd_ceiling)):
            bad = [self.joint_names[i] for i in np.flatnonzero((scale > 1.0 + 1e-9) | (scale < 0))]
            if bad:
                raise GainCeilingError(
                    f"{name} on {bad} is outside 0..{ceiling:.3g} (the controllers' configured "
                    f"{name}, as a ceiling). Check gain_ceiling in the hardware config, including "
                    "its units, before raising the controllers' gains.")
        return np.clip(kp_scale, 0.0, 1.0), np.clip(kd_scale, 0.0, 1.0)

    def stop(self) -> None:
        """Every controller to stopped: no torque."""
        self._joints(self._cycle([c.make_stop(query=True) for c in self.controllers]))

    def power_on_problems(self, q_urdf) -> list[str]:
        """Joints whose reading is far from the power-on rest pose (``power_on`` in the
        config). The encoder is on the motor, so through the 10:1 gearbox the output angle is
        only known within 36 deg at power-on: the calibration holds only if the robot was
        powered on in its rest pose. A joint off by about 36 deg was not. Meaningful only
        right after power-on, before the robot is moved."""
        pose, tol = self.config.power_on_urdf_rad, math.radians(self.config.power_on_tolerance_deg)
        problems = []
        for name, q in zip(self.joint_names, np.asarray(q_urdf, dtype=np.float64)):
            kind = next((k for k in pose if k in name), None)
            if kind is None or pose[kind] is None:
                continue
            err = q - pose[kind]
            if not math.isfinite(err) or abs(err) > tol:
                problems.append(f"{name} reads {math.degrees(q):+.1f} deg, rest pose "
                                f"{math.degrees(pose[kind]):+.1f}")
        return problems

    def close(self) -> None:
        self._loop.close()

    # ---- internals ----------------------------------------------------------------------

    def _cycle(self, commands, request_attitude: bool = False) -> list:
        kwargs = {"request_attitude": True} if request_attitude else {}
        start = time.perf_counter()
        results = self._loop.run_until_complete(self.transport.cycle(commands, **kwargs))
        self.cycle_s.append(time.perf_counter() - start)
        del self.cycle_s[:-1000]
        return list(results)

    def _joints(self, results) -> tuple[np.ndarray, np.ndarray]:
        """Positions (rad) and velocities (rad/s) from the replies; NaN where a controller
        faulted, timed out or did not answer. Updates telemetry and faults."""
        n = len(self.controllers)
        q, dq = np.full(n, np.nan), np.full(n, np.nan)
        seen = [False] * n
        faults = []
        reg = self.reg
        for r in results:
            i = self._index.get(getattr(r, "id", None))
            values = getattr(r, "values", None)
            if i is None or values is None:
                continue
            seen[i] = True
            mode = int(values.get(reg["MODE"], -1))
            fault = int(values.get(reg["FAULT"], 0))
            self.telemetry[i] = {
                "mode": mode, "fault": fault,
                "position_rev": float(values.get(reg["POSITION"], math.nan)),
                "velocity_rev_s": float(values.get(reg["VELOCITY"], math.nan)),
                "torque_nm": float(values.get(reg["TORQUE"], math.nan)),
                "voltage": float(values.get(reg["VOLTAGE"], math.nan)),
                "temperature": float(values.get(reg["TEMPERATURE"], math.nan)),
            }
            name = self.joint_names[i]
            if mode == MODE_FAULT or fault:
                faults.append(f"{name}: fault {fault} ({FAULT_NAMES.get(fault, 'see moteus docs')})")
                continue
            if mode == MODE_TIMEOUT:
                faults.append(f"{name}: in timeout (no command for command_timeout_s); "
                              "send stop() to clear it")
                continue
            t = self.telemetry[i]
            q[i] = self.sign[i] * TWO_PI * t["position_rev"] + self.offset[i]
            dq[i] = self.sign[i] * TWO_PI * t["velocity_rev_s"]
        faults += [f"{self.joint_names[i]}: no reply" for i in range(n) if not seen[i]]
        self.faults = faults
        return q, dq

    def _imu(self, results) -> tuple[np.ndarray, np.ndarray]:
        """Gyro (rad/s) and gravity direction in the trunk frame from the pi3hat's attitude."""
        att = next((r for r in results if hasattr(r, "attitude")), None)
        if att is None:
            self.faults.append("imu: no attitude in the reply")
            return np.full(3, np.nan), np.full(3, np.nan)
        a, w = att.attitude, att.rate_dps
        quat = np.array([a.w, a.x, a.y, a.z], dtype=np.float64)
        rate_imu = np.radians([w.x, w.y, w.z])
        self.attitude_raw = {"quat_wxyz": quat.tolist(), "rate_dps": [w.x, w.y, w.z]}
        R_world_imu = _quat_to_rotmat(quat)
        R_trunk_imu = self.config.imu_rotation
        gyro = R_trunk_imu @ rate_imu
        gravity = R_trunk_imu @ (R_world_imu.T @ self.config.imu_world_gravity)
        return gyro, gravity / np.linalg.norm(gravity)


# ---- a fake bus, for tests and dry runs off the robot ------------------------------------

class FakeController:
    """Builds commands as (kind, id, arguments), standing in for moteus.Controller."""

    def __init__(self, id: int):
        self.id = id

    def make_query(self):
        return ("query", self.id, {})

    def make_position(self, **kwargs):
        return ("position", self.id, kwargs)

    def make_stop(self, query: bool = False):
        return ("stop", self.id, {})


class FakeBus:
    """Controllers whose output jumps to its target, and an IMU with a settable attitude, level
    by default as the pi3hat reports a level robot: roll 180 deg, its world frame being z-down
    (imu.world_gravity in configs/hardware). Replies shaped like moteus.Result and the pi3hat's
    attitude. ``sent`` keeps every cycle's commands; ``fault`` and ``silent`` inject failures."""

    def __init__(self, ids, registers: dict[str, int] | None = None):
        from types import SimpleNamespace

        self._ns = SimpleNamespace
        self.reg = dict(REGISTERS if registers is None else registers)
        self.position = {i: 0.0 for i in ids}         # rev
        self.velocity = {i: 0.0 for i in ids}         # rev/s
        self.mode = {i: 0 for i in ids}
        self.fault = {i: 0 for i in ids}
        self.silent: set[int] = set()
        self.attitude = (0.0, 1.0, 0.0, 0.0)          # w, x, y, z: level (roll 180 deg)
        self.rate_dps = (0.0, 0.0, 0.0)
        self.sent: list[list] = []

    async def cycle(self, commands, request_attitude: bool = False):
        self.sent.append(list(commands))
        results = []
        for kind, i, kw in commands:
            if self.fault[i]:
                self.mode[i] = MODE_FAULT if kind != "stop" else 0
                if kind == "stop":
                    self.fault[i] = 0
            elif kind == "position":
                self.mode[i] = 10
                if math.isfinite(kw["position"]):
                    self.position[i] = kw["position"]
            elif kind == "stop":
                self.mode[i] = 0
            if i in self.silent:
                continue
            r = self.reg
            results.append(self._ns(id=i, values={
                r["MODE"]: self.mode[i], r["POSITION"]: self.position[i],
                r["VELOCITY"]: self.velocity[i], r["TORQUE"]: 0.0, r["VOLTAGE"]: 24.0,
                r["TEMPERATURE"]: 30.0, r["FAULT"]: self.fault[i]}))
        if request_attitude:
            w, x, y, z = self.attitude
            results.append(self._ns(id=-1, attitude=self._ns(w=w, x=x, y=y, z=z),
                                    rate_dps=self._ns(x=self.rate_dps[0], y=self.rate_dps[1],
                                                      z=self.rate_dps[2])))
        return results


def _quat_to_rotmat(quat_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(quat_wxyz, dtype=np.float64) / np.linalg.norm(quat_wxyz)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
