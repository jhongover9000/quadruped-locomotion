"""Score a PACE fit on logs it was not fitted to, against the robot YAML's current actuator values.

    python scripts/eval_pace.py RESULT_DIR logs/*.npz [--out DIR]

Prints the joint RMSE (deg) per log and joint type for: the fit, and the robot's current
actuator model (robot YAML; zero bias, 10 ms delay). Writes eval.txt and one plot per log.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quadruped_rl.robots.config import load_robot
from quadruped_rl.sysid.actuator_data import JointLog
from quadruped_rl.sysid.pace import ParamSpace, PaceFitter


def load_values(result_dir: Path) -> dict[str, np.ndarray]:
    r = json.loads((result_dir / "result.json").read_text())
    return {"armature": np.array(r["armature_kg_m2"]), "damping": np.array(r["viscous_damping_Nm_s_per_rad"]),
            "friction": np.array(r["frictionloss_Nm"]), "bias": np.array(r["bias_rad"]),
            "delay": np.array(r["delay_s"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("result", type=Path)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--robot", default="astra_stance3")
    p.add_argument("--dt", type=float, default=0.001)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or args.result / "eval"
    out.mkdir(parents=True, exist_ok=True)

    robot = load_robot(args.robot)
    names = robot.joint_names
    fitted = load_values(args.result)
    space = ParamSpace.default(names)
    current = space.base_values(robot=robot)
    current["bias"] = np.zeros(len(names))
    current["delay"] = np.array(0.01)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [f"{'log':<14}{'model':<9}{'hip':>7}{'thigh':>7}{'knee':>7}   (joint RMSE, deg)"]
    totals = {"fit": [], "current": []}
    for f in args.logs:
        log = JointLog.load(f)
        fitter = PaceFitter(robot.model_file, [log], space, robot=robot, dt=args.dt)
        case = fitter.cases[0]
        joints = np.flatnonzero(case.active)
        sims = {}
        for label, v in (("fit", fitted), ("current", current)):
            q_sim = fitter.simulate([v])[0][0]
            e = np.where(case.valid, q_sim - log.q, np.nan)[:, joints]
            rmse = np.degrees(np.sqrt(np.nanmean(e ** 2, 0)))
            totals[label].append(rmse)
            rows.append(f"{f.stem:<14}{label:<9}" + "".join(f"{x:7.2f}" for x in rmse))
            sims[label] = q_sim
        fig, axes = plt.subplots(len(joints), 1, figsize=(11, 2.3 * len(joints)), sharex=True, squeeze=False)
        t = log.t - log.t[0]
        for ax, j in zip(axes[:, 0], joints):
            ax.plot(t, np.degrees(log.q_target[:, j]), color="0.75", lw=0.8, label="target")
            ax.plot(t, np.degrees(log.q[:, j]), lw=1.0, label="real")
            ax.plot(t, np.degrees(sims["fit"][:, j]), lw=1.0, ls="--", label="sim, fit")
            ax.plot(t, np.degrees(sims["current"][:, j]), lw=0.8, ls=":", label="sim, current")
            ax.set_ylabel(names[j].replace("_joint", "") + " (deg)")
        axes[0, 0].legend(loc="upper left", ncol=4, fontsize=8)
        axes[-1, 0].set_xlabel("time (s)")
        fig.suptitle(f.stem)
        fig.tight_layout()
        fig.savefig(out / f"{f.stem}.png", dpi=100)
        plt.close(fig)
    for label, r in totals.items():
        rows.append(f"{'mean':<14}{label:<9}" + "".join(f"{x:7.2f}" for x in np.mean(r, 0)))
    text = "\n".join(rows)
    print(text)
    (out / "eval.txt").write_text(text + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
