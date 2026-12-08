"""Write PACE excitation trajectories (joint-target chirps) for the robot side to play.

    python scripts/pace_excitation.py --legs FR FL RR RL --out outputs/pace_excitation
    python scripts/pace_excitation.py --legs FL --duration 30 --f1 8 --max-vel 6

One file per leg (or per --group, e.g. --group FL,RL for one side over the box edge): the
listed legs sweep, all other joints hold the centre pose. Each file is a CSV the robot's
server can play at its own loop rate (interpolate or zero-order-hold between rows):

    t_s, then per joint in the policy's order: <moteus_id>_rev  (output revolutions, the
    robot's cmd_pos), then q_<joint>  (policy convention, rad, for reference)

converted with the robot's calibration (q_urdf = sign * 2 pi * rev + offset_rad,
assets/astra_policy_v1_hw_2026-12-06/policy/joint_calibration.json) and the robot YAML's
hardware section (q_urdf = offset + sign * q_policy). Also writes <name>.npz (policy
convention, for scripts/fit_pace.py's replay), a plot, and README.txt with peak range,
speed and acceleration per joint: check them before running anything.

Defaults follow PACE (arXiv 2509.06342 sec. 3.1.1: 0.1 Hz up to <= 10 Hz, 20-40 s) and the
fit's own requirement: the sweep must reach ~8 Hz, or armature, damping and delay cannot be
told apart (tests/test_pace.py). The amplitude is capped at max-vel / (2 pi f), so the peak
target speed stays <= --max-vel at every frequency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quadruped_rl.robots.config import load_robot
from quadruped_rl.sysid.excitation import LEGS, chirp_targets, describe, leg_mask
from quadruped_rl.sysid.pace import build_fixed_base_model
from quadruped_rl.utils.paths import REPO_ROOT

DEFAULT_CAL = REPO_ROOT / "assets/astra_policy_v1_hw_2026-12-06/policy/joint_calibration.json"


def policy_to_motor_rev(q_policy: np.ndarray, robot, cal: dict) -> tuple[np.ndarray, list[int]]:
    """Policy-convention angles (T, 12) -> moteus output revolutions (T, 12) and ids."""
    from quadruped_rl.utils.config import load_group
    hw = load_group("robots", robot.name)["hardware"]
    sign = np.asarray(hw["sign"], float)
    offset = np.asarray(hw["offset"], float)
    q_urdf = offset + sign * q_policy
    by_name = {j["urdf_joint"]: j for j in cal["joints"]}
    ids, cs, co = [], [], []
    for name in hw["urdf_joint_names"]:
        j = by_name[name]
        ids.append(int(j["moteus_id"]))
        cs.append(float(j["sign"]))
        co.append(float(j["offset_rad"]))
    rev = (q_urdf - np.asarray(co)) / (np.asarray(cs) * 2 * np.pi)
    return rev, ids


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default="astra_stance3")
    p.add_argument("--legs", nargs="*", default=list(LEGS), help="one file per leg")
    p.add_argument("--group", action="append", default=[],
                   help="comma-separated legs swept together in one file, e.g. FL,RL")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--f0", type=float, default=0.1)
    p.add_argument("--f1", type=float, default=8.0)
    p.add_argument("--amp", type=float, nargs=3, default=[0.15, 0.3, 0.35],
                   metavar=("HIP", "THIGH", "CALF"), help="amplitude before the speed cap, rad")
    p.add_argument("--max-vel", type=float, default=6.0, help="peak target speed, rad/s")
    p.add_argument("--fade", type=float, default=1.0, help="fade in/out, s")
    p.add_argument("--rate", type=float, default=200.0, help="rows per second")
    p.add_argument("--center", type=float, nargs=3, default=None, metavar=("HIP", "THIGH", "CALF"),
                   help="centre pose, policy convention, rad (default: the robot's default pose)")
    p.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    p.add_argument("--out", type=Path, default=Path("outputs/pace_excitation"))
    args = p.parse_args()

    robot = load_robot(args.robot)
    names = robot.joint_names
    n = len(names)
    _, idx = build_fixed_base_model(robot.model_file, names)
    center = (np.tile(args.center, n // 3) if args.center else
              np.resize(np.asarray(robot.default_joint_pos, float), n))
    cal = json.loads(args.calibration.read_text())
    groups = [g.split(",") for g in args.group] or [[leg] for leg in args.legs]
    args.out.mkdir(parents=True, exist_ok=True)
    readme = [f"PACE excitation for {robot.name}: {args.duration:.0f} s exponential chirp "
              f"{args.f0}-{args.f1} Hz, amplitude {args.amp} rad (hip, thigh, calf) capped at "
              f"{args.max_vel} rad/s peak target speed, {args.fade} s fade, {args.rate:.0f} rows/s.",
              f"Centre pose (policy rad): {np.round(center[:3], 4).tolist()} per leg. "
              f"Gains to run: kp {robot.actuator.kp}, kd {robot.actuator.kd} (the policy's), "
              f"torque cap {robot.actuator.torque_limit} N m.", ""]
    for legs in groups:
        name = "chirp_" + "_".join(legs)
        t, q = chirp_targets(center, np.tile(args.amp, n // 3), duration=args.duration, f0=args.f0,
                             f1=args.f1, max_velocity=args.max_vel, fade_s=args.fade,
                             rate=args.rate, active=leg_mask(*legs), limits=idx["range"].T,
                             joint_names=names)
        rev, ids = policy_to_motor_rev(q, robot, cal)
        header = ["t_s"] + [f"{i}_rev" for i in ids] + [f"q_{nm}" for nm in names]
        np.savetxt(args.out / f"{name}.csv", np.column_stack([t, rev, q]), delimiter=",",
                   header=",".join(header), comments="", fmt="%.6f")
        np.savez_compressed(args.out / f"{name}.npz", t=t, q_target=q, joint_names=np.array(names),
                            moteus_rev=rev, moteus_ids=np.array(ids))
        readme += [f"{name}.csv: legs {legs} sweep, the others hold.", describe(t, q, names), ""]
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            act = np.flatnonzero(leg_mask(*legs))
            fig, axes = plt.subplots(len(act), 1, figsize=(10, 1.8 * len(act)), sharex=True, squeeze=False)
            for ax, j in zip(axes[:, 0], act):
                ax.plot(t, q[:, j], lw=0.6)
                ax.set_ylabel(names[j].replace("_joint", ""), fontsize=8)
            axes[-1, 0].set_xlabel("time (s)")
            fig.tight_layout()
            fig.savefig(args.out / f"{name}.png", dpi=100)
            plt.close(fig)
        except ImportError:
            pass
    (args.out / "README.txt").write_text("\n".join(readme))
    print("\n".join(readme))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
