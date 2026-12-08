"""Score Matteo's series-elastic actuator model (AstraSEA, astra-robot-side branch) on PACE logs.

    python scripts/eval_sea.py logs/*.npz [--pace RESULT_DIR] [--delay 0.0] [--link-armature 0.0]

The same fixed-base replay as the PACE fit, but the joints are driven by a numpy port of
AstraSEA: the moteus PD acts on a motor angle (rotor inertia Jm), which drives the link through
a spring k, damper c and backlash. The logged encoder is on the motor side, so the score
compares the simulated MOTOR angle with the log. Link-side friction: the robot YAML's, or the
PACE fit's with --pace (which is then also scored on its own for comparison).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from quadruped_rl.robots.config import load_robot
from quadruped_rl.sysid.actuator_data import JointLog
from quadruped_rl.sysid.pace import ParamSpace, PaceFitter, _zoh_integral

# AstraSEA parameters (astra_robot_side/sea/astra_sea_actuator.py, fitted on drop tests), per hip/thigh/knee
K = (106.91398705308619, 428.67882553814684, 248.64972442662418)
C = (3.2470925718000334, 0.1000452679176444, 0.15226518256098664)
JM = (0.03922031726256128, 0.012848078532573378, 0.037253760950736695)
BACKLASH = 0.024776018330852658
W0, T_LINE, P_MAX, CAP = 26.4, 250.0, (425.0, 425.0, 765.0), 30.0


def per_joint(v) -> np.ndarray:
    return np.array([v[i % 3] for i in range(12)], float)


def simulate_sea(fitter: PaceFitter, case, *, friction, link_armature, delay, scale=1.0) -> np.ndarray:
    """Motor-side angle at the log's sample rows (T, n)."""
    log, idx, dt = case.log, fitter.idx, fitter.dt
    m = case.model
    m.actuator_gainprm[:, 0] = 0.0
    m.actuator_biasprm[:, :3] = 0.0
    dof, qadr = idx["dof"], idx["qpos"]
    m.dof_armature[dof] = link_armature
    m.dof_damping[dof] = 0.0
    m.dof_frictionloss[dof] = friction
    d = mujoco.MjData(m)
    mujoco.mj_setState(m, d, case.initial_state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    k, c, jm = per_joint(K) * scale, per_joint(C) * scale, per_joint(JM) * scale
    pmax, hb = per_joint(P_MAX), BACKLASH / 2
    kp, kd = log.kp, log.kd
    act = case.active
    th, w = d.qpos[qadr].copy(), d.qvel[dof].copy()
    a = log.t[0] + dt * np.arange(case.nstep) - delay
    targets = (_zoh_integral(log.t, log.q_target, a + dt) - _zoh_integral(log.t, log.q_target, a)) / dt
    out = np.empty((case.nstep, len(dof)))
    for s in range(case.nstep):
        q, dq = d.qpos[qadr], d.qvel[dof]
        tau = kp * (targets[s] - th) - kd * w
        aw = np.abs(w)
        lim = np.where(tau * w > 0, np.minimum(np.minimum(T_LINE * np.clip(1 - aw / W0, 0, 1), pmax / (aw + 1e-6)), CAP), CAP)
        tau = np.clip(tau, -lim, lim)
        dl = th - q
        engaged = np.abs(dl) > hb
        ts = k * np.sign(dl) * np.maximum(np.abs(dl) - hb, 0.0) + np.where(engaged, c * (w - dq), 0.0)
        w = w + dt * (tau - ts) / jm
        th = th + dt * w
        th = np.where(act, th, q)
        d.qfrc_applied[dof] = np.where(act, ts, 0.0)
        mujoco.mj_step(m, d)
        out[s] = th
    return out[case.step_of_sample]


def load_values(result_dir: Path) -> dict[str, np.ndarray]:
    r = json.loads((result_dir / "result.json").read_text())
    return {"armature": np.array(r["armature_kg_m2"]), "damping": np.array(r["viscous_damping_Nm_s_per_rad"]),
            "friction": np.array(r["frictionloss_Nm"]), "bias": np.array(r["bias_rad"]),
            "delay": np.array(r["delay_s"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--robot", default="astra_stance3")
    p.add_argument("--pace", type=Path, default=None, help="PACE result folder: its friction, and its own score")
    p.add_argument("--delay", type=float, default=0.0, help="target delay for the SEA model, s")
    p.add_argument("--link-armature", type=float, default=0.0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    robot = load_robot(args.robot)
    names = robot.joint_names
    space = ParamSpace.default(names)
    yaml_vals = space.base_values(robot=robot)
    pace = load_values(args.pace) if args.pace else None
    models = {"SEA, YAML friction": yaml_vals["friction"]}
    if pace is not None:
        models["SEA, PACE friction"] = pace["friction"]

    rows = [f"{'log':<12}{'model':<20}{'hip':>7}{'thigh':>7}{'knee':>7}   (joint RMSE, deg)"]
    totals: dict[str, list] = {}
    sims_all = {}
    for f in args.logs:
        log = JointLog.load(f)
        fitter = PaceFitter(robot.model_file, [log], space, robot=robot)
        case = fitter.cases[0]
        joints = np.flatnonzero(case.active)
        sims = {}
        if pace is not None:
            sims["PACE fit"] = fitter.simulate([pace])[0][0]
        for label, fr in models.items():
            sims[label] = simulate_sea(fitter, case, friction=fr, link_armature=args.link_armature, delay=args.delay)
        for label, q in sims.items():
            e = np.where(case.valid, q - log.q, np.nan)[:, joints]
            rmse = np.degrees(np.sqrt(np.nanmean(e ** 2, 0)))
            totals.setdefault(label, []).append(rmse)
            rows.append(f"{f.stem:<12}{label:<20}" + "".join(f"{x:7.2f}" for x in rmse))
        sims_all[f.stem] = (log, joints, sims)
    for label, r in totals.items():
        rows.append(f"{'mean':<12}{label:<20}" + "".join(f"{x:7.2f}" for x in np.mean(r, 0)))
    text = "\n".join(rows)
    print(text)
    if args.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "eval_sea.txt").write_text(text + "\n")
        for stem, (log, joints, sims) in sims_all.items():
            fig, axes = plt.subplots(len(joints), 1, figsize=(11, 2.3 * len(joints)), sharex=True, squeeze=False)
            for ax, j in zip(axes[:, 0], joints):
                ax.plot(log.t, np.degrees(log.q_target[:, j]), color="0.75", lw=0.8, label="target")
                ax.plot(log.t, np.degrees(log.q[:, j]), lw=1.0, label="real")
                for label, q in sims.items():
                    ax.plot(log.t, np.degrees(q[:, j]), lw=0.9, ls="--", label=label)
                ax.set_ylabel(names[j].replace("_joint", "") + " (deg)")
            axes[0, 0].legend(loc="upper left", ncol=5, fontsize=8)
            fig.suptitle(stem)
            fig.tight_layout()
            fig.savefig(args.out / f"{stem}.png", dpi=100)
            plt.close(fig)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
