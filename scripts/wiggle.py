"""Sinusoidal joint wiggle for hardware bring-up.

Sends small, symmetric oscillations around the robot's default standing pose at 50 Hz.
Use this as the first hardware test: it verifies the full command pipeline without any
neural-network policy involved, and can be killed instantly with Ctrl-C.

Usage:
    python scripts/wiggle.py --robot testdog                    # dry-run: print targets
    python scripts/wiggle.py --robot testdog --send             # call send_to_robot()

Robot angles output in URDF convention:
    q_urdf = hardware.offset + hardware.sign * q_sim
so the numbers here match whatever your firmware/SDK expects.

SAFETY:
  - Amplitude is limited to 5 deg by default.  Increase only after a successful run.
  - There is a 2-second linear ramp at start so the robot does not jerk.
  - Each joint oscillates independently at a slightly different phase so motion is
    visually smooth and load is spread across all motors.
  - Ctrl-C stops the loop cleanly and prints a summary.

To hook up to real hardware, implement send_to_robot() below.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Hardware interface stub — fill this in for your robot's SDK
# ---------------------------------------------------------------------------

def send_to_robot(joint_names_urdf: list[str], q_urdf: np.ndarray, dt: float) -> None:
    """Send joint-position targets to the robot.

    Args:
        joint_names_urdf: joint names in URDF order (from robot YAML hardware.urdf_joint_names)
        q_urdf: target angles in radians, URDF convention, shape (n_joints,)
        dt: control period in seconds (1/50 = 0.02 s)

    Replace the print statement below with your SDK's position-control call, e.g.:
        robot.send_joint_position(dict(zip(joint_names_urdf, q_urdf)))
    """
    # --- stub: just print ---------------------------------------------------
    vals = "  ".join(f"{n}={v:+.3f}" for n, v in zip(joint_names_urdf, q_urdf))
    print(f"\r{vals}", end="", flush=True)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_robot(robot_name: str) -> dict:
    path = REPO_ROOT / "configs" / "robots" / f"{robot_name}.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", default="testdog",
                        help="robot name matching configs/robots/<name>.yaml")
    parser.add_argument("--amplitude-deg", type=float, default=5.0,
                        help="peak oscillation amplitude in degrees (default 5)")
    parser.add_argument("--frequency-hz", type=float, default=0.5,
                        help="oscillation frequency in Hz (default 0.5)")
    parser.add_argument("--ramp-s", type=float, default=2.0,
                        help="linear ramp-up duration in seconds (default 2)")
    parser.add_argument("--duration-s", type=float, default=30.0,
                        help="total run time in seconds (default 30; Ctrl-C also stops)")
    parser.add_argument("--dt", type=float, default=0.02,
                        help="control period in seconds (default 0.02 = 50 Hz)")
    parser.add_argument("--send", action="store_true",
                        help="call send_to_robot(); omit to just print (dry-run)")
    args = parser.parse_args()

    cfg = load_robot(args.robot)
    joint_names_sim: list[str] = cfg["joint_names"]          # simulation / training order
    n = len(joint_names_sim)

    # Default standing pose (sim convention, radians)
    default_raw = cfg["default_joint_pos"]
    if len(default_raw) == 3:
        # [hip, thigh, calf] repeated for all 4 legs
        q_default = np.array(default_raw * (n // 3), dtype=float)
    else:
        q_default = np.array(default_raw, dtype=float)
    assert len(q_default) == n, f"default_joint_pos length mismatch: {len(q_default)} vs {n}"

    # Hardware conversion: q_urdf = offset + sign * q_sim
    hw = cfg.get("hardware", {})
    urdf_names: list[str] = hw.get("urdf_joint_names", joint_names_sim)
    sign  = np.array(hw.get("sign",   [1.0] * n), dtype=float)
    offset = np.array(hw.get("offset", [0.0] * n), dtype=float)

    amp_rad = math.radians(args.amplitude_deg)
    freq    = args.frequency_hz
    ramp_s  = args.ramp_s
    dt      = args.dt

    # Spread joint phases evenly so not all joints peak together
    phase_offsets = np.linspace(0, 2 * math.pi, n, endpoint=False)

    print(f"Wiggle: robot={args.robot}  amplitude={args.amplitude_deg:.1f}°  "
          f"freq={freq:.2f} Hz  ramp={ramp_s:.1f}s  duration={args.duration_s:.0f}s")
    print(f"Joints ({n}): {', '.join(joint_names_sim)}")
    if not args.send:
        print("DRY-RUN — add --send to call send_to_robot()\n")

    stopped = False

    def _sigint(sig, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, _sigint)

    t_start = time.monotonic()
    n_steps = 0

    try:
        while not stopped:
            t = time.monotonic() - t_start
            if t > args.duration_s:
                break

            ramp = min(t / ramp_s, 1.0) if ramp_s > 0 else 1.0
            # q in sim convention
            q_sim = q_default + ramp * amp_rad * np.sin(2 * math.pi * freq * t + phase_offsets)
            # convert to URDF/hardware convention
            q_urdf = offset + sign * q_sim

            if args.send:
                send_to_robot(urdf_names, q_urdf, dt)
            else:
                vals = "  ".join(f"{v:+.3f}" for v in q_urdf)
                print(f"\rt={t:5.2f}s  q_urdf: {vals}", end="", flush=True)

            n_steps += 1
            # Sleep to maintain control rate (simple busy-wait correction)
            deadline = t_start + n_steps * dt
            sleep_s = deadline - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        print(f"\nStopped after {n_steps} steps ({n_steps * dt:.1f} s).")
        if args.send:
            # Send default pose as final command so robot settles safely
            q_urdf_default = offset + sign * q_default
            send_to_robot(urdf_names, q_urdf_default, dt)
            print("Sent default pose as final command.")


if __name__ == "__main__":
    main()
