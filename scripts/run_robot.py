"""Run a released policy on Astra: power-on check, stand up, policy, sit down. The same script
drives the simulated robot (plain MuJoCo, the sim2sim backend) and, on the Pi, the real one
through the moteus driver, so every step can be tried in sim first.

    python scripts/run_robot.py --sim --view                          # sim: watch it
    python scripts/run_robot.py --sim --walk 0.4 0 0 --walk-s 6       # sim: walk forward
    python scripts/run_robot.py --no-policy                           # robot: stand up, sit down
    python scripts/run_robot.py                                       # robot: stand, policy still
    python scripts/run_robot.py --walk 0.2 0 0 --walk-s 3 --torque-cap 30   # robot: slow walk

Phases, all at the policy's control rate (spec timing, 50 Hz):

1. start   Robot: motors stopped; the first reading must be the seated power-on pose (hip and
           calf at 0, ``power_on`` in configs/hardware) or nothing moves. Sim: the robot is
           dropped seated (thighs and knees folded to the model's joint limits, as the real
           seated knee is beyond them; hips held at 0, the rest limp) and settles.
2. stand   The joint targets ramp (smoothstep) from the measured seated pose to the policy's
           start pose (default_joint_pos) over --stand-s, then hold for --hold-s, with the
           policy's kp/kd. A joint more than --stand-tol from its target at the end stops
           here: the policy does not start and the robot sits down again. In sim the lift
           off the ground peaks at 16 N m at the rear knees, and the hips end about 13 deg
           short of stance2's +-0.2 (the loaded feet do not slide inwards).
3. policy  The onboard loop (PolicyRunner + SafetyLayer): --still-s with a zero command, then
           --walk VX VY WZ for --walk-s, then a zero command for --still-s. The policy's
           targets fade in from the held pose over --blend-s: its first output is not the
           held pose (in sim the first tick stepped a knee target by 13 deg and hit the cap).
4. sit     The targets ramp from the last target sent to the seated pose the robot started
           in, over --sit-s; then the motors stop.

A safety trip in phase 3 (tilt, stale or non-finite sensors) latches damping on every joint
(SafetyLayer) for --damp-s, then the motors stop: no sit-down after a trip. Ctrl-C ends the
current phase and goes to the sit-down (from the policy, after a 1 s ramp back to the start
pose); a second Ctrl-C stops the motors at once. On the robot keep the hardware e-stop in
reach: this script is not one.

Torque cap: every command is capped at the hardware config's max_torque_nm (20 N m, for the
first tests), on the robot by the driver and in sim by the same cap on the simulated motors,
so a stand-up that needs more than the cap fails in sim first. --torque-cap overrides it
(30: the policy's own limit, before walking).

Every tick goes to <out>/log.npz (t, phase, q, dq, q_target, kp, kd, torque, gyro, gravity,
command, action, tripped; angles in URDF convention), with <out>/summary.txt.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

PHASES = ["start", "stand", "hold", "policy", "sit", "damp"]


def smoothstep(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


class Ticker:
    """One tick per control_dt. Robot: sleeps to a wall-clock schedule and counts overruns
    (a tick that starts late). Sim: the backend's clock advances in send_targets, so nothing
    waits, unless ``realtime`` (the viewer), which paces to the wall clock."""

    def __init__(self, dt: float, sim: bool, realtime: bool):
        self.dt, self.sim, self.realtime = dt, sim, realtime
        self.next: float | None = None
        self.overruns = 0

    def wait(self) -> None:
        if self.sim and not self.realtime:
            return
        now = time.perf_counter()
        if self.next is None:
            self.next = now
        elif now > self.next + 1e-3:
            if not self.sim:
                self.overruns += 1
            if now > self.next + self.dt:
                self.next = now
        elif now < self.next:
            time.sleep(self.next - now)
        self.next += self.dt


class BlendIn:
    """The interface the policy runner drives: the policy's targets fade in from the held
    stand pose over ``ticks`` control ticks (smoothstep) instead of stepping at the hand-over.
    Once ``safety`` has tripped, its damping request goes out as it is: its kp (damping_kp)
    is not 0 on moteus, so a faded target would pull the legs back towards the stand pose.
    ``last``: the target sent (URDF)."""

    def __init__(self, io, hold_q, ticks: int, safety=None):
        self.io, self.ticks, self.k = io, ticks, 0
        self.hold = np.asarray(hold_q, dtype=np.float64)
        self.safety = safety
        self.convention = io.convention
        self.last = self.hold.copy()

    def read_state(self):
        return self.io.read_state()

    def now(self) -> float:
        return self.io.now()

    def send_targets(self, q_target, kp, kd) -> None:
        q_target = np.asarray(q_target, dtype=np.float64)
        if self.safety is not None and self.safety.tripped:
            self.last = q_target.copy()
        else:
            self.k += 1
            a = smoothstep(self.k / self.ticks) if self.ticks > 0 else 1.0
            self.last = self.hold + a * (q_target - self.hold)
        self.io.send_targets(self.last, kp, kd)


class Log:
    def __init__(self):
        self.rows: dict[str, list] = {k: [] for k in (
            "t", "phase", "q", "dq", "q_target", "kp", "kd", "torque", "gyro", "gravity",
            "command", "action", "tripped")}

    def add(self, **kw) -> None:
        for k, v in kw.items():
            self.rows[k].append(v)

    def save(self, path: Path) -> None:
        if not self.rows["t"]:
            return
        np.savez_compressed(path, phases=np.array(PHASES),
                            **{k: np.asarray(v, dtype=np.float64) for k, v in self.rows.items()})


def load_release(rel: Path) -> tuple[dict, dict, Path]:
    from quadruped_rl.deploy import export

    spec = json.loads((rel / "policy_spec.json").read_text(encoding="utf-8"))
    config = export.load_config(rel / "config.yaml")
    return spec, config, rel / spec["onnx"]["file"]


def make_sim(robot, task: dict, torque_cap: float | None, settle_s: float, dt: float):
    """The sim2sim backend with the robot dropped seated: hip 0, thighs and calves folded to
    the model's limits (the real seated knee, 0 in URDF angles, is outside the model's range),
    settled for ``settle_s`` with the hips held at 0 and the other joints limp (damping)."""
    import mujoco

    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend

    b = MujocoCpuBackend(robot, task, convention="motor")
    if torque_cap is not None:
        b.torque_limit = np.minimum(b.torque_limit, torque_cap)
    m, d = b.model, b.data
    ranges = {int(m.jnt_qposadr[j]): m.jnt_range[j] for j in range(m.njnt)}
    seated = []
    for name, adr in zip(robot.joint_names, b.qadr):
        lo, hi = ranges[int(adr)]
        seated.append(0.0 if "hip" in name else (hi - 0.05) if "thigh" in name else lo + 0.05)
    d.qpos[b.qadr] = seated
    d.qpos[b.free_q + 2] = 0.5
    mujoco.mj_forward(m, d)
    robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
    lowest = min(d.geom_xpos[g, 2] - m.geom_rbound[g] for g in robot_geoms)
    d.qpos[b.free_q + 2] += 0.01 - lowest
    mujoco.mj_forward(m, d)
    n = len(robot.joint_names)
    hips = np.array(["hip" in nm for nm in robot.joint_names])
    kp = np.where(hips, b.kp_model, 0.0)       # hips held at 0 (the real seated pose), rest limp
    for _ in range(int(round(settle_s / dt))):
        b.send_targets(np.where(hips, 0.0, b.read_state().q), kp, np.full(n, 0.5))
    b.torque_log.clear()
    return b


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # v1, not v2. In sim both stand on three legs at zero command: the rear-right foot stays
    # off the ground with no weight on it (v1 about 7.5 cm up, v2 about 19 cm). v1 lifts it
    # less and tracks speed better (0.36 vs 0.27 m/s at 0.4 m/s commanded).
    p.add_argument("--release", type=Path, default=Path("policies/released/ppo_rough_astra_v1"))
    p.add_argument("--hardware", default="astra_pi3hat", help="configs/hardware/<name>.yaml, or a path")
    p.add_argument("--sim", action="store_true", help="the simulated robot instead of the real one")
    p.add_argument("--view", action="store_true", help="with --sim: watch it in the MuJoCo viewer, real time")
    p.add_argument("--fake", action="store_true",
                   help="no robot: the driver on a fake bus (joints jump to their targets), seated "
                        "at power-on; tries the robot path, not the physics")
    p.add_argument("--no-policy", action="store_true", help="stand up, hold, sit down: no policy")
    p.add_argument("--stand-s", type=float, default=3.0)
    p.add_argument("--hold-s", type=float, default=1.0)
    p.add_argument("--stand-tol", type=float, default=0.35, help="rad, at the end of the stand-up")
    p.add_argument("--still-s", type=float, default=3.0, help="policy with a zero command, before and after walking")
    p.add_argument("--blend-s", type=float, default=0.5,
                   help="s: the policy's targets fade in from the held pose (0: switch at once)")
    p.add_argument("--walk", type=float, nargs=3, metavar=("VX", "VY", "WZ"), default=None)
    p.add_argument("--walk-s", type=float, default=0.0)
    p.add_argument("--sit-s", type=float, default=3.0)
    p.add_argument("--damp-s", type=float, default=2.0)
    p.add_argument("--torque-cap", type=float, default=None,
                   help="N m on every command (default: the hardware config's max_torque_nm)")
    p.add_argument("--force", action="store_true", help="robot: start even if the power-on check fails")
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if args.view and not args.sim:
        p.error("--view goes with --sim")
    if args.fake and args.sim:
        p.error("--fake or --sim, not both")
    if args.walk is not None and args.walk_s <= 0:
        p.error("--walk needs --walk-s")

    from quadruped_rl.deploy.moteus_io import MoteusIO, load_hardware_config
    from quadruped_rl.deploy.obs_builder import projected_gravity_from_quat
    from quadruped_rl.deploy.policy_runner import PolicyRunner
    from quadruped_rl.deploy.safety import SafetyConfig, SafetyLayer
    from quadruped_rl.robots import robot_from_dict

    spec, config, onnx_path = load_release(args.release)
    robot = robot_from_dict(config["robot"])
    names = list(spec["joints"]["names"])
    n = len(names)
    dt = float(spec["timing"]["control_dt"])
    hw = spec["hardware"]
    sign, offset = np.asarray(hw["sign"], dtype=np.float64), np.asarray(hw["offset"], dtype=np.float64)
    to_urdf = lambda q: offset + sign * np.asarray(q, dtype=np.float64)        # noqa: E731
    kp = np.asarray(spec["actuator"]["kp"], dtype=np.float64)
    kd = np.asarray(spec["actuator"]["kd"], dtype=np.float64)
    stand = to_urdf(spec["joints"]["default_joint_pos"])
    cfg = load_hardware_config(args.hardware)
    if args.torque_cap is not None:
        cfg.max_torque_nm = args.torque_cap
    cap = cfg.max_torque_nm
    kind = [next(k for k in ("hip", "thigh", "calf") if k in nm) for nm in names]

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    where = "sim" if args.sim else "fake" if args.fake else "robot"
    out = args.out or Path("outputs/run_robot") / f"{stamp}_{where}"
    out.mkdir(parents=True, exist_ok=True)

    if args.sim:
        io = make_sim(robot, config["task"], cap, settle_s=1.5, dt=dt)
        stop = lambda: io.send_targets(io.read_state().q, np.zeros(n), np.zeros(n))  # noqa: E731
    elif args.fake:
        seated = np.array([{"hip": 0.0, "thigh": 0.4, "calf": 0.0}[k] for k in kind])
        io = MoteusIO.fake(cfg, names, spec["actuator"]["torque_limit"], q_urdf=seated)
        stop = io.stop
    else:
        try:
            io = MoteusIO.connect(cfg, names, spec["actuator"]["torque_limit"])
        except ImportError as e:
            raise SystemExit(f"{e}. On the Pi: pip install moteus moteus-pi3hat (or try --sim).") from None
        stop = io.stop
    viewer = None
    if args.view:
        import mujoco
        import mujoco.viewer as mj_viewer

        viewer = mj_viewer.launch_passive(io.model, io.data)
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = io.trunk_id
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.8, 135.0, -15.0

    # The policy is loaded before anything moves: loading it takes a few hundred ms, and on
    # the robot a gap that long in the commands after the stand-up would let the
    # controllers' watchdog (command_timeout_s) fire.
    # moteus clamps kd_scale to kp_scale; kp=0 gives zero damping. Set damping_kp so kp_scale=kd_scale.
    _dkp = kd * (cfg.kp_ceiling / cfg.kd_ceiling)
    safety = SafetyLayer(spec, SafetyConfig(damping_kp=_dkp))
    blend = BlendIn(io, stand, int(round(args.blend_s / dt)), safety)
    runner = None if args.no_policy else PolicyRunner(onnx_path, spec, blend, safety)
    t_start = io.now()
    ticker = Ticker(dt, sim=args.sim, realtime=args.view)
    log = Log()
    abort = {"n": 0}

    def on_sigint(signum, frame):
        abort["n"] += 1
        if abort["n"] == 1:
            print("\nCtrl-C: ending this phase, then sitting down (Ctrl-C again: motors off now)",
                  flush=True)
        else:
            raise KeyboardInterrupt

    prev_sigint = signal.signal(signal.SIGINT, on_sigint)
    summary: list[str] = [f"{where} run {stamp}: {args.release}",
                          f"torque cap {cap} N m; kp {kp[:3].tolist()}, kd {kd[:3].tolist()}"]
    peaks: dict[str, np.ndarray] = {}

    def torque_now() -> np.ndarray:
        if args.sim:
            t = np.abs(np.asarray(io.torque_log)).max(axis=0) if io.torque_log else np.full(n, np.nan)
            io.torque_log.clear()
            return t
        return np.array([abs(tel.get("torque_nm", math.nan)) for tel in io.telemetry])

    def gravity_of(s) -> np.ndarray:
        return s.gravity if s.gravity is not None else projected_gravity_from_quat(s.quat)

    def record(phase: str, s, q_target, kp_, kd_, command=None, action=None, tripped=False):
        tau = torque_now()
        peaks[phase] = np.fmax(peaks.get(phase, np.zeros(n)), np.nan_to_num(tau))
        log.add(t=io.now(), phase=PHASES.index(phase), q=s.q, dq=s.dq, q_target=q_target, kp=kp_,
                kd=kd_, torque=tau, gyro=s.gyro, gravity=gravity_of(s),
                command=np.zeros(3) if command is None else command,
                action=np.full(n, np.nan) if action is None else action, tripped=float(tripped))
        if viewer is not None:
            if viewer.is_running():
                viewer.sync()
            elif ticker.realtime:        # window closed: end the phase, finish unpaced
                abort["n"] = max(abort["n"], 1)
                ticker.realtime = False

    sent = {"q": None}        # the last position target sent (URDF); None while stopped

    def ramp(phase: str, q_from, q_to, seconds: float, interruptible: bool = True) -> bool:
        """Position targets from q_from to q_to (URDF), smoothstep; False if Ctrl-C ended it."""
        steps = max(1, int(round(seconds / dt)))
        for k in range(1, steps + 1):
            if interruptible and abort["n"]:
                return False
            ticker.wait()
            s = io.read_state()
            target = q_from + smoothstep(k / steps) * (q_to - q_from)
            io.send_targets(target, kp, kd)
            sent["q"] = target
            record(phase, s, target, kp, kd)
        return True

    def hold(phase: str, q, seconds: float) -> bool:
        return ramp(phase, q, q, seconds)

    def section(title: str) -> None:
        print(f"[{io.now() - t_start:6.2f} s] {title}", flush=True)
        summary.append(title)

    tripped = False
    q_seated = xy0 = None
    try:
        # 1. start ---------------------------------------------------------------------
        if not args.sim:
            io.stop()
        s0 = io.read_state()
        q_seated = s0.q.copy()
        xy0 = io.data.qpos[io.free_q:io.free_q + 2].copy() if args.sim else None
        record("start", s0, s0.q, np.zeros(n), np.zeros(n))
        section("start: seated pose (URDF, deg) " + " ".join(f"{math.degrees(x):+.0f}" for x in q_seated))
        if not np.all(np.isfinite(q_seated)):
            raise SystemExit(f"Not every joint answered: {getattr(io, 'faults', '')}")
        if not args.sim:
            problems = io.power_on_problems(q_seated)
            if problems:
                section("power-on check FAILED:\n  " + "\n  ".join(problems))
                if not args.force:
                    raise SystemExit("Not the seated power-on pose: nothing moved. Power-cycle "
                                     "seated, or --force if the robot was moved on purpose.")
            else:
                section("power-on check: seated pose OK")

        # 2. stand ---------------------------------------------------------------------
        section(f"stand: ramp to the policy's start pose over {args.stand_s:g} s")
        stood = ramp("stand", q_seated, stand, args.stand_s) and hold("hold", stand, args.hold_s)
        err = np.abs(io.read_state().q - stand)
        worst = int(np.nanargmax(err))
        section(f"stand reached: max error {math.degrees(err[worst]):.1f} deg ({names[worst]}); "
                f"peak torque hip/thigh/calf " + "/".join(
                    f"{max(peaks.get('stand', np.zeros(n))[[i for i in range(n) if kind[i] == k]]):.1f}"
                    for k in ("hip", "thigh", "calf")) + " N m")
        if stood and err[worst] > args.stand_tol:
            stood = False
            section(f"stand FAILED: {names[worst]} is {math.degrees(err[worst]):.1f} deg off "
                    f"(> {math.degrees(args.stand_tol):.0f}): no policy, sitting down")

        # 3. policy --------------------------------------------------------------------
        if stood and runner is not None and not abort["n"]:
            plan = [(args.still_s, np.zeros(3), "still")]
            if args.walk is not None:
                plan += [(args.walk_s, np.asarray(args.walk, dtype=np.float64), "walk"),
                         (args.still_s, np.zeros(3), "still")]
            for seconds, cmd, label in plan:
                section(f"policy: {label} {cmd.tolist()} for {seconds:g} s")
                runner.command = cmd
                for _ in range(int(round(seconds / dt))):
                    if abort["n"]:
                        break
                    ticker.wait()
                    rec = runner.step()
                    tripped = rec.safety.tripped
                    sent["q"] = blend.last
                    if blend.k <= blend.ticks and not tripped:
                        # While fading in, the policy's next observation gets the action that
                        # matches the target actually sent, not its own: otherwise it acts on
                        # targets it believes were reached, and jolts when the fade ends.
                        q_pol = runner.builder.motor_to_joint(blend.last)
                        runner.last_action = ((q_pol - runner.default_joint_pos)
                                              / runner.scale).astype(np.float32)
                    record("policy", _urdf_state(rec.state, to_urdf, sign), blend.last,
                           rec.safety.kp, rec.safety.kd, command=cmd, action=rec.action,
                           tripped=tripped)
                    if tripped:
                        break
                if tripped or abort["n"]:
                    break
            if tripped:
                section(f"SAFETY TRIP: {rec.safety.reason}; damping for {args.damp_s:g} s")
                for _ in range(int(round(args.damp_s / dt))):
                    ticker.wait()
                    rec = runner.step()
                    record("damp", _urdf_state(rec.state, to_urdf, sign), blend.last,
                           rec.safety.kp, rec.safety.kd, tripped=True)
            elif abort["n"]:
                section("policy ended by Ctrl-C: back to the start pose over 1 s")
                abort["n"] = 0
                ramp("hold", sent["q"], stand, 1.0)
            if runner.stats.trips:
                summary.append(f"trips: {runner.stats.trips}")

        # 4. sit -----------------------------------------------------------------------
        if not tripped:
            abort["n"] = 0
            section(f"sit: ramp to the seated pose over {args.sit_s:g} s")
            q_from = sent["q"] if sent["q"] is not None else io.read_state().q
            ramp("sit", q_from, q_seated, args.sit_s, interruptible=False)
    except KeyboardInterrupt:
        section("second Ctrl-C: motors off")
    finally:
        try:
            stop()
        finally:
            section("motors stopped")
            tail = len(summary)
            if args.sim:
                dxy = (io.data.qpos[io.free_q:io.free_q + 2] - xy0) if xy0 is not None else np.full(2, np.nan)
                summary.append(f"sim: trunk moved x {dxy[0]:+.2f} m, y {dxy[1]:+.2f} m; touching the "
                               f"ground at the end: {io.base_contact()}, height {io.base_height():.3f} m")
            else:
                summary.append(f"overruns: {ticker.overruns}")
            for phase, pk in peaks.items():
                summary.append(f"peak |torque| in {phase:<6} hip/thigh/calf " + "/".join(
                    f"{max(pk[[i for i in range(n) if kind[i] == k]]):.1f}" for k in ("hip", "thigh", "calf"))
                    + " N m")
            log.save(out / "log.npz")
            (out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
            print("\n".join(summary[tail:]))
            print(f"log: {out / 'log.npz'}")
            if viewer is not None:
                print("Close the viewer window to exit.")
                while viewer.is_running():
                    time.sleep(0.1)
                viewer.close()
            if not args.sim:
                io.close()
            signal.signal(signal.SIGINT, prev_sigint)
    return 1 if tripped else 0


def _urdf_state(s, to_urdf, sign):
    """A runner StepRecord's state (policy convention) in URDF angles, for the log."""
    from quadruped_rl.deploy.policy_runner import State

    return State(q=to_urdf(s.q), dq=sign * s.dq, gyro=s.gyro, t=s.t, quat=s.quat, gravity=s.gravity)


if __name__ == "__main__":
    sys.exit(main())
