"""Ground softness calibration: how far the feet sink for a foot contact solref timeconst.

    python scripts/dev/ground_softness.py                       # astra_stance3, default sweep
    python scripts/dev/ground_softness.py --timeconst 0.01 0.05 0.1 --dampratio 0.8 1 2

The robot stands in plain CPU MuJoCo on the training scene's flat ground
(envs/backends/mujoco_cpu.py: the same MJCF, collision settings and solver options as the
training, 5 ms physics steps, the config's PD + DC-motor torque law in numpy every physics
step), holding its default pose (q_target = default_joint_pos, the config's kp/kd, nominal
joint friction), dropped from base_height_nominal (feet 0.1 mm above the floor). The four
foot geoms get solref (timeconst, dampratio); the feet have contact priority 1
(envs/builder.py), so their solref is the foot-ground contact's, which is what the
domain_randomization keys foot_solref_timeconst / foot_solref_dampratio randomize. MuJoCo
clamps timeconst to >= 2 physics steps (0.01 s), so 0.01 is the rigid end.

After --settle s (3) it reports per foot the penetration (mm, from the foot-floor contact
distance; the foot sphere's lowest point below z = 0 as a cross-check), the trunk height
and its drop against the first (stiffest) row, the knee RMS torque over the last 0.5 s,
and whether the robot is still up.

Lateral load (--lateral, a fraction of the robot's weight, default 0.15; 0 skips it): after
settling, a sideways force on the trunk for --lateral-s s (2). MuJoCo's contact friction
uses the same solref as the normal direction (solreffriction 0), so soft ground also makes
the friction constraint soft: the report gives how far the feet creep sideways under the
load (mean over the four feet, mm) and the creep rate over its last second (mm/s).

Also a stance check of the default pose (forward kinematics on the same model, trunk level
at the origin): the standing height (lowest foot bottom 0.1 mm above the floor, the way
base_height_nominal is defined) against the config's base_height_nominal, the feet's
lateral spacing (front and rear pair) and each foot's x offset from its hip axis; and the
holding torque per joint kind (mean |tau| over the last 0.5 s, largest over the legs).

Writes a Markdown table (default outputs/debug/astra/ground_softness.md) and prints it.
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path

import mujoco
import numpy as np

from quadruped_rl.robots import load_robot
from quadruped_rl.robots.config import LEGS
from quadruped_rl.utils.config import load_group
from quadruped_rl.utils.paths import REPO_ROOT

TARGET_MM = 20.0        # the sinking per foot the softest training ground should reach


def foot_penetration_mm(backend) -> np.ndarray:
    """Per foot: penetration of its floor contact, mm (0 without contact)."""
    m, d = backend.model, backend.data
    out = np.zeros(len(backend.foot_geom_ids))
    index = {g: i for i, g in enumerate(backend.foot_geom_ids)}
    robot_root = m.body_rootid[backend.trunk_id]
    for c in d.contact[: d.ncon]:
        for g, other in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if g in index and m.body_rootid[m.geom_bodyid[other]] != robot_root:   # not the robot
                out[index[g]] = max(out[index[g]], -1e3 * float(c.dist))
    return out


def foot_low_z_mm(backend) -> np.ndarray:
    """Per foot: lowest point of the foot sphere, mm above z = 0 (negative: below)."""
    m, d = backend.model, backend.data
    return np.array([1e3 * (d.geom_xpos[g][2] - m.geom_size[g][0]) for g in backend.foot_geom_ids])


def stance_check(backend, robot) -> dict:
    """Forward kinematics of the default pose, trunk level at the origin."""
    m = backend.model
    d = mujoco.MjData(m)
    d.qpos[backend.free_q:backend.free_q + 7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    d.qpos[backend.qadr] = robot.default_joint_pos
    mujoco.mj_kinematics(m, d)
    feet = np.array([d.geom_xpos[g] for g in backend.foot_geom_ids])          # FR, FL, RR, RL
    radius = np.array([m.geom_size[g][0] for g in backend.foot_geom_ids])
    hips = [int(np.flatnonzero(m.jnt_qposadr == backend.qadr[3 * i])[0]) for i in range(len(LEGS))]
    anchors = np.array([d.xanchor[j] for j in hips])
    return {"height_m": float(-np.min(feet[:, 2] - radius)) + 0.0001,
            "lateral_front_mm": float(1e3 * abs(feet[1, 1] - feet[0, 1])),
            "lateral_rear_mm": float(1e3 * abs(feet[3, 1] - feet[2, 1])),
            "x_from_hip_mm": (1e3 * (feet[:, 0] - anchors[:, 0])).tolist()}


def run_case(backend, robot, timeconst: float, dampratio: float, settle_s: float,
             lateral: float, lateral_s: float) -> dict:
    m = backend.model
    m.geom_solref[backend.foot_geom_ids] = (timeconst, dampratio)
    backend.reset()
    default = np.asarray(robot.default_joint_pos, float)
    kp, kd = np.asarray(robot.actuator.kp, float), np.asarray(robot.actuator.kd, float)
    control_dt = m.opt.timestep * backend.decimation
    calf = [i for i, n in enumerate(robot.joint_names) if "calf" in n]

    for _ in range(int(round(settle_s / control_dt))):
        backend.send_targets(default, kp, kd)
    keep = int(round(0.5 / m.opt.timestep))
    tau = np.asarray(backend.torque_log[-keep:])
    row = {"timeconst": timeconst, "dampratio": dampratio,
           "pen_mm": foot_penetration_mm(backend), "low_mm": foot_low_z_mm(backend),
           "trunk_m": backend.base_height(),
           "knee_rms": float(np.sqrt(np.mean(tau[:, calf] ** 2, axis=0)).max()),
           "hold": {k: float(np.abs(tau[:, i::3]).mean(axis=0).max())
                    for i, k in enumerate(("hip", "thigh", "calf"))},
           "up": bool(backend.base_height() > 0.7 * robot.base_height_nominal
                      and not backend.base_contact())}
    if lateral > 0:
        d = backend.data
        weight = float(m.body_subtreemass[backend.trunk_id]) * float(-m.opt.gravity[2])
        y0 = np.array([d.geom_xpos[g][1] for g in backend.foot_geom_ids])
        d.xfrc_applied[backend.trunk_id, 1] = lateral * weight
        steps = int(round(lateral_s / control_dt))
        y_mid = y0
        for k in range(steps):
            backend.send_targets(default, kp, kd)
            if k == steps - int(round(1.0 / control_dt)) - 1:
                y_mid = np.array([d.geom_xpos[g][1] for g in backend.foot_geom_ids])
        y1 = np.array([d.geom_xpos[g][1] for g in backend.foot_geom_ids])
        d.xfrc_applied[backend.trunk_id, :] = 0.0
        row["creep_mm"] = float(1e3 * np.mean(y1 - y0))
        row["creep_rate_mm_s"] = float(1e3 * np.mean(y1 - y_mid) / min(1.0, lateral_s))
        row["up_lateral"] = bool(backend.base_height() > 0.7 * robot.base_height_nominal
                                 and not backend.base_contact())
    return row


def timeconst_for(rows: list[dict], target_mm: float) -> float | None:
    """timeconst at which the mean penetration reaches target_mm, interpolated in log
    timeconst between the bracketing rows (dampratio 1 rows only)."""
    pts = sorted((r["timeconst"], float(np.mean(r["pen_mm"]))) for r in rows
                 if abs(r["dampratio"] - 1.0) < 1e-9)
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        if p0 <= target_mm <= p1 and p1 > p0:
            f = (target_mm - p0) / (p1 - p0)
            return float(np.exp(np.log(t0) + f * (np.log(t1) - np.log(t0))))
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default="astra_stance3")
    p.add_argument("--task", default="flat_velocity", help="task whose sim settings to use")
    p.add_argument("--timeconst", nargs="+", type=float,
                   default=[0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3])
    p.add_argument("--dampratio", nargs="+", type=float, default=[1.0])
    p.add_argument("--settle", type=float, default=3.0, help="s standing before measuring")
    p.add_argument("--lateral", type=float, default=0.15,
                   help="sideways trunk force after settling, fraction of the weight (0: skip)")
    p.add_argument("--lateral-s", type=float, default=2.0)
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "outputs" / "debug" / "astra" / "ground_softness.md")
    args = p.parse_args()

    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend, build_mj_model

    robot = load_robot(args.robot)
    task = load_group("tasks", args.task)
    model = build_mj_model(robot, task)
    backend = MujocoCpuBackend(robot, task, model=model, convention="joint")
    rows = []
    for dr in args.dampratio:
        for tc in args.timeconst:
            r = run_case(backend, robot, tc, dr, args.settle, args.lateral, args.lateral_s)
            rows.append(r)
            print(f"tc {tc:6.3f} dr {dr:4.2f}: penetration mm {np.round(r['pen_mm'], 2).tolist()}  "
                  f"trunk {r['trunk_m']:.4f} m  knee rms {r['knee_rms']:.2f}  up {r['up']}"
                  + (f"  creep {r['creep_mm']:+.2f} mm ({r['creep_rate_mm_s']:+.2f} mm/s)"
                     if "creep_mm" in r else ""), flush=True)

    ref = rows[0]["trunk_m"]
    act = robot.actuator
    lat = args.lateral > 0
    lines = [f"# Ground softness: {robot.name}", "",
             f"Written {datetime.datetime.now():%Y-%m-%d %H:%M} by `scripts/dev/ground_softness.py`.", "",
             (f"Plain CPU MuJoCo {mujoco.__version__} on the training scene's flat ground "
              f"(`{args.task}` sim settings, physics dt {model.opt.timestep:g} s), the robot holding its "
              f"default pose with PD kp {act.kp[:3]}, kd {act.kd[:3]} (dc_motor law, nominal joint "
              f"friction {act.frictionloss[:3] if act.frictionloss else 'model'} N m), "
              f"{args.settle:g} s after a drop from {robot.base_height_nominal} m (feet 0.1 mm up). "
              "Foot geoms' solref = (timeconst, dampratio); feet have contact priority, so this is "
              "the foot-ground contact's. timeconst 0.01 is rigid (MuJoCo's floor at 2 physics steps)."), "",
             ("Penetration: per foot, from the contact distance, mm (" + ", ".join(LEGS) + "); "
              "mean in bold. Lowest point: the foot sphere's bottom below z = 0, mm (cross-check). "
              f"Trunk: height, m, and drop against the first row, mm. Knee RMS: last 0.5 s, N m."),
             ""]
    if lat:
        lines += [(f"Lateral load: {args.lateral:g} x the weight sideways on the trunk for "
                   f"{args.lateral_s:g} s after settling. Creep: mean sideways foot motion over the load, "
                   "mm; rate over its last second, mm/s (soft solref softens friction too)."), ""]
    head = "| timeconst s | dampratio | penetration mm | mean | lowest point mm | trunk m | drop mm | knee RMS | up |"
    rule = "|---|---|---|---|---|---|---|---|---|"
    if lat:
        head += " creep mm | creep mm/s | up under load |"
        rule += "---|---|---|"
    lines += [head, rule]
    for r in rows:
        line = (f"| {r['timeconst']:g} | {r['dampratio']:g} | "
                f"{', '.join(f'{v:.2f}' for v in r['pen_mm'])} | **{np.mean(r['pen_mm']):.2f}** | "
                f"{', '.join(f'{v:+.2f}' for v in r['low_mm'])} | {r['trunk_m']:.4f} | "
                f"{1e3 * (ref - r['trunk_m']):.1f} | {r['knee_rms']:.2f} | {'yes' if r['up'] else '**no**'} |")
        if lat:
            line += (f" {r['creep_mm']:+.2f} | {r['creep_rate_mm_s']:+.2f} | "
                     f"{'yes' if r['up_lateral'] else '**no**'} |")
        lines.append(line)
    tc = timeconst_for(rows, TARGET_MM)
    lines += ["", (f"Mean penetration reaches {TARGET_MM:g} mm per foot at timeconst ~{tc:.3f} s "
                   "(log interpolation, dampratio 1): use it as the top of "
                   "domain_randomization.foot_solref_timeconst." if tc is not None else
                   f"No pair of dampratio-1 rows brackets {TARGET_MM:g} mm: extend --timeconst.")]
    st = stance_check(backend, robot)
    hold = rows[0]["hold"]
    lines += ["", "## Stance check", "",
              (f"Default pose {robot.default_joint_pos[:3]} (hip, thigh, calf) by forward kinematics, "
               f"trunk level at the origin: standing height {st['height_m']:.4f} m (lowest foot "
               f"0.1 mm above the floor); config base_height_nominal {robot.base_height_nominal:.4f} m"
               + (" (**differs by more than 0.5 mm**)."
                  if abs(st["height_m"] - robot.base_height_nominal) > 5e-4 else ".")),
              (f"Feet lateral spacing: front {st['lateral_front_mm']:.0f} mm, rear "
               f"{st['lateral_rear_mm']:.0f} mm. Foot x from its hip axis ({', '.join(LEGS)}): "
               + ", ".join(f"{v:+.0f}" for v in st["x_from_hip_mm"]) + " mm (negative: behind)."),
              (f"Holding torque on the first row's ground ({rows[0]['timeconst']:g} s), mean |tau| "
               f"over the last 0.5 s, largest leg: hip {hold['hip']:.2f}, thigh {hold['thigh']:.2f}, "
               f"calf {hold['calf']:.2f} N m.")]
    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print("\n" + text + f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
