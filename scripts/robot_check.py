"""First checks on the robot, with the motors limp: do the joints and the IMU read what the
policy expects? The joint order, sign, zero offset and IMU frame boxes of
docs/deployment_checklist.md. Runs on the Pi (pip install moteus moteus-pi3hat).

    python scripts/robot_check.py                          # astra_stance2 on astra_pi3hat
    python scripts/robot_check.py --seconds 60 --hz 4
    python scripts/robot_check.py --fake                   # no robot: a fake bus, to try it

The motors are stopped at the start and at the end, and no position is ever commanded.
Joint angles come from the controllers through the robot's joint calibration (sign and
offset per joint in the hardware config); nothing is homed or re-zeroed.

What to check, robot in the harness, motors limp:

0. Power-on pose. Start the script right after powering on, robot still seated. The first
   reading is compared with the seated rest pose (hip and calf at 0 in URDF angles): the
   calibration only holds if the robot was powered on in it. A joint about 36 deg off means
   it was not: power-cycle in the seated pose.
1. Joints. Put the robot in its standing pose, or the alignment jig. Each joint's "policy"
   angle should read its "stand" value within a few degrees. Then move one joint at a time
   by hand: only its row changes.
2. IMU. Level: gravity (0, 0, -1). Gravity points towards the lower side: nose down gives
   x > 0, left side down gives y > 0. Turning the robot left (counterclockwise seen from
   above) gives gyro z > 0, rolling it right side down gyro x > 0, pitching it nose down
   gyro y > 0. If not, fix imu.mounting_rpy_deg or imu.world_gravity in the hardware config.
3. Every controller answers, with no fault, a sane voltage and temperature, and the CAN
   round trip takes a few ms (the control period is 20 ms).
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from quadruped_rl.deploy.moteus_io import GainCeilingError, MoteusIO, load_hardware_config
from quadruped_rl.robots import load_robot


def readout(io: MoteusIO, robot, sign, offset, t: float) -> str:
    s = io.read_state()
    q_policy = sign * (s.q - offset)
    stand = np.asarray(robot.default_joint_pos, dtype=np.float64)
    cycles = np.asarray(io.cycle_s[-200:]) * 1e3
    g = s.gravity
    tilt = math.degrees(math.acos(float(np.clip(-g[2], -1, 1)))) if np.all(np.isfinite(g)) else math.nan
    lines = [
        f"t {t:6.1f} s   CAN round trip {cycles.mean():.1f} ms (max {cycles.max():.1f})   "
        f"tilt {tilt:.1f} deg",
        f"gravity ({g[0]:+.2f}, {g[1]:+.2f}, {g[2]:+.2f})   gyro ({s.gyro[0]:+.2f}, {s.gyro[1]:+.2f}, "
        f"{s.gyro[2]:+.2f}) rad/s",
        f"{'joint':<16}{'policy':>8}{'stand':>8}{'diff':>8}{'URDF':>8}{'mode':>6}{'fault':>7}"
        f"{'temp C':>8}{'volts':>7}   (angles in deg)",
    ]
    for i, name in enumerate(io.joint_names):
        tel = io.telemetry[i]
        p, st = math.degrees(q_policy[i]), math.degrees(stand[i])
        lines.append(f"{name:<16}{p:+8.1f}{st:+8.1f}{p - st:+8.1f}{math.degrees(s.q[i]):+8.1f}"
                     f"{tel.get('mode', -1):>6}{tel.get('fault', 0):>7}"
                     f"{tel.get('temperature', math.nan):>8.0f}{tel.get('voltage', math.nan):>7.1f}")
    lines.append("faults: " + ("; ".join(io.faults) if io.faults else "none"))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default="astra_stance2", help="robot config (joint order, standing pose)")
    p.add_argument("--hardware", default="astra_pi3hat", help="configs/hardware/<name>.yaml, or a path")
    p.add_argument("--seconds", type=float, default=120.0, help="how long to show readings")
    p.add_argument("--hz", type=float, default=2.0, help="readings per second")
    p.add_argument("--fake", action="store_true", help="no robot: a fake bus at the standing pose")
    args = p.parse_args()

    robot = load_robot(args.robot)
    cfg = load_hardware_config(args.hardware)
    n = robot.num_joints
    hw = robot.hardware or {}
    sign = np.asarray(hw.get("sign") or [1.0] * n, dtype=np.float64)
    offset = np.asarray(hw.get("offset") or [0.0] * n, dtype=np.float64)

    if args.fake:
        stand_urdf = offset + sign * np.asarray(robot.default_joint_pos, dtype=np.float64)
        io = MoteusIO.fake(cfg, robot.joint_names, robot.actuator.torque_limit, q_urdf=stand_urdf)
    else:
        try:
            io = MoteusIO.connect(cfg, robot.joint_names, robot.actuator.torque_limit)
        except ImportError as e:
            raise SystemExit(f"{e}. This runs on the Pi: pip install moteus moteus-pi3hat "
                             "(or try --fake here).") from None
    print(f"{robot.name} on {cfg.name} ({'fake bus' if args.fake else cfg.transport}): "
          f"motors stopped, readings only. Ctrl-C ends.")
    try:
        kp_scale, kd_scale = io.gain_scales(robot.actuator.kp, robot.actuator.kd)
        print("gain scales (hip, thigh, calf): kp " + ", ".join(f"{x:.3f}" for x in kp_scale[:3])
              + "; kd " + ", ".join(f"{x:.3f}" for x in kd_scale[:3]))
    except GainCeilingError as e:
        print(f"WARNING: {e}")
    print(f"torque cap per command: {', '.join(f'{x:g}' for x in io.max_torque[:3])} N m (hip, thigh, calf)\n")

    try:
        io.stop()
        if args.fake:
            print("power-on pose: not checked on the fake bus (it starts standing)\n")
        else:
            problems = io.power_on_problems(io.read_state().q)
            if problems:
                print("power-on pose: WARNING, if the robot is still seated as powered on, the "
                      "calibration does not hold for:\n  " + "\n  ".join(problems)
                      + "\n  About 36 deg off: power-cycle in the seated pose. (Ignore this if "
                      "the robot was moved since power-on.)\n")
            else:
                print("power-on pose: hip and calf read the seated rest pose, calibration OK\n")
        start = time.monotonic()
        while time.monotonic() - start < args.seconds:
            print(readout(io, robot, sign, offset, time.monotonic() - start) + "\n", flush=True)
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        pass
    finally:
        io.stop()
        io.close()
        print("Motors stopped.")


if __name__ == "__main__":
    main()
