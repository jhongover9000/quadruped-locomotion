"""Hip splay, standing posture and knee load from recorder rollouts, one row per file.

    python scripts/dev/gait_metrics.py <run>/recordings/<name>/rollout.npz [more files]

Reads the rollout.npz files written by the recorder (evaluation/rollout.py: joint_pos, command,
foot_contact, fell, torques, and foot_pos_w and qpos when present). Joint order FR, FL, RR, RL
(hip, thigh, calf); hip roll joints [0, 3, 6, 9]; the hip outward angle is q_hip times the
leg's outward sign [-1, 1, -1, 1] (positive: the foot moves out, away from the body; negative:
tucked in). Per file:

- walk: forward commands, vx 0.15-0.35 m/s with |vy| < 0.02 and |wz| < 0.05, alive. Hip
  outward angle, mean over stance legs (foot in contact) and p95 over swing legs (deg).
- stand: zero command (|vx|, |vy| < 0.02, |wz| < 0.05), from the 50th alive step after the
  switch on. Hip outward angle per leg, mean (deg), and the front feet spacing (FL - FR in
  the trunk frame, y, mm, steps with all four feet down) if the file has foot_pos_w.
- knee torque RMS (N m, the largest over the legs): standing, and stance legs while walking.

alive: neither the step a robot fell on nor the step after it (its reset).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

LEGS = ("FR", "FL", "RR", "RL")
HIP = [0, 3, 6, 9]
KNEE = [2, 5, 8, 11]
OUTWARD = np.array([-1.0, 1.0, -1.0, 1.0])   # sign of an outward hip roll, per leg
WALK_VX = (0.15, 0.35)                        # m/s
STILL_LIN, STILL_ANG = 0.02, 0.05             # m/s, rad/s: |vy| (and |vx| standing), |wz|
SETTLE_STEPS = 50                             # standing samples from this step after the switch


def alive_mask(fell: np.ndarray) -> np.ndarray:
    """[T, N]: not the step a robot fell on, nor the step after it."""
    prev = np.vstack([np.zeros((1, fell.shape[1]), bool), fell[:-1]])
    return ~fell & ~prev


def held_steps(mask: np.ndarray) -> np.ndarray:
    """[T, N] number of consecutive steps (this one included) that ``mask`` has been True."""
    age = np.zeros(mask.shape, int)
    run = np.zeros(mask.shape[1], int)
    for t in range(mask.shape[0]):
        run = np.where(mask[t], run + 1, 0)
        age[t] = run
    return age


def quat_rotate_inverse(quat_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R^T v for unit quaternions (w, x, y, z) [..., 4] and vectors [..., 3]."""
    w, xyz = quat_wxyz[..., :1], quat_wxyz[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def _rms_max(x: np.ndarray, masks: list[np.ndarray]) -> float:
    """max over legs of RMS(x[..., leg][mask_leg]); nan with no samples."""
    vals = [np.sqrt(np.mean(np.square(x[..., i][m]))) for i, m in enumerate(masks) if m.any()]
    return float(max(vals)) if vals else float("nan")


def metrics(z, walk_vx: tuple[float, float] = WALK_VX) -> dict:
    q = np.asarray(z["joint_pos"], np.float64)
    cmd = np.asarray(z["command"], np.float64)
    contact = np.asarray(z["foot_contact"]).astype(bool)
    tau = np.asarray(z["torques"], np.float64)
    alive = alive_mask(np.asarray(z["fell"]).astype(bool))
    hip_out = np.degrees(q[..., HIP] * OUTWARD)                     # [T, N, 4]
    knee = tau[..., KNEE]
    straight = (np.abs(cmd[..., 1]) < STILL_LIN) & (np.abs(cmd[..., 2]) < STILL_ANG)
    walk = straight & (cmd[..., 0] >= walk_vx[0]) & (cmd[..., 0] <= walk_vx[1]) & alive
    stand = held_steps(straight & (np.abs(cmd[..., 0]) < STILL_LIN) & alive) >= SETTLE_STEPS
    stance = contact & walk[..., None]
    swing = ~contact & walk[..., None]
    out = {"walk_n": int(walk.sum()), "stand_n": int(stand.sum()),
           "walk_stance_out": float(hip_out[stance].mean()) if stance.any() else float("nan"),
           "walk_swing_out_p95": (float(np.percentile(hip_out[swing], 95)) if swing.any()
                                  else float("nan")),
           "stand_out": [float(hip_out[..., i][stand].mean()) if stand.any() else float("nan")
                         for i in range(4)],
           "knee_rms_stand": _rms_max(knee, [stand] * 4),
           "knee_rms_walk": _rms_max(knee, [stance[..., i] for i in range(4)]),
           "front_spacing_mm": None}
    if "foot_pos_w" in z and "qpos" in z:
        qpos = np.asarray(z["qpos"], np.float64)
        feet = np.asarray(z["foot_pos_w"], np.float64)              # [T, N, 4, 3], FR FL RR RL
        sel = stand & contact.all(axis=-1)
        if sel.any():
            rel = feet[sel] - qpos[sel][:, None, :3]
            quat = np.broadcast_to(qpos[sel][:, None, 3:7], rel.shape[:-1] + (4,))
            body = quat_rotate_inverse(quat, rel)                   # trunk frame
            out["front_spacing_mm"] = float(1e3 * np.mean(body[:, 1, 1] - body[:, 0, 1]))
        else:
            out["front_spacing_mm"] = float("nan")
    return out


def _label(path: Path) -> str:
    """<run>/<recording> for .../<run>/recordings/<recording>/rollout.npz, else the path."""
    parts = path.resolve().parts
    if len(parts) >= 4 and parts[-3] == "recordings":
        return f"{parts[-4]}/{parts[-2]}"
    return str(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path, help="rollout.npz files")
    p.add_argument("--vx", nargs=2, type=float, default=list(WALK_VX), metavar=("LO", "HI"),
                   help="forward command band for the walk columns, m/s (default %(default)s; "
                        "record.py's tour walks straight at 0.5 and 1.0 only: use 0.45 0.55)")
    args = p.parse_args(argv)
    head = (f"{'rollout':<36} {'walk n':>7} {'hip out stance':>14} {'swing p95':>9} | "
            f"{'stand n':>7} {'stand hip out FR/FL/RR/RL':>27} {'front feet':>10} | "
            f"{'knee rms stand':>14} {'walk stance':>11}")
    print("hip outward angle in deg (negative: tucked in), front feet spacing in mm, knee torque "
          "RMS in N m (largest leg)")
    print(head)
    print("-" * len(head))
    missing = []
    for f in args.files:
        m = metrics(np.load(f), tuple(args.vx))
        if m["front_spacing_mm"] is None:
            missing.append(str(f))
        spacing = "no feet" if m["front_spacing_mm"] is None else f"{m['front_spacing_mm']:.0f}"
        stand = "/".join(f"{v:.1f}" for v in m["stand_out"])
        print(f"{_label(f):<36} {m['walk_n']:>7} {m['walk_stance_out']:>14.1f} "
              f"{m['walk_swing_out_p95']:>9.1f} | {m['stand_n']:>7} {stand:>27} {spacing:>10} | "
              f"{m['knee_rms_stand']:>14.2f} {m['knee_rms_walk']:>11.2f}")
    for f in missing:
        print(f"{f}: no foot_pos_w / qpos in the file, so no front feet spacing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
