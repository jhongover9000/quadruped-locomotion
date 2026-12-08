"""PACE actuator identification: fit armature, damping, friction, bias and delay to in-air logs.

    # real logs (JointLog .npz, sysid/actuator_data.py), e.g. one per leg over the box edge
    python scripts/fit_pace.py data/sysid/processed/chirp_*.npz --robot astra_stance3

    # check the method first: fake logs from known parameters (one leg per log, sensor noise,
    # finer simulation step), fitted back; prints the recovery error per parameter
    python scripts/fit_pace.py --synthetic --robot astra_stance3

Options: --share joint (one value per joint, PACE's 4n+1) or type (hip/thigh/calf shared over
legs); --kinds armature,damping,friction,bias,delay to fit a subset; --popsize, --iters.
Writes <out>/result.json, summary.txt (with the lines for configs/robots/<robot>.yaml),
history.json and plots (fit_<log>.png, loss.png). See src/quadruped_rl/sysid/pace.py.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np

from quadruped_rl.robots.config import load_robot
from quadruped_rl.sysid.actuator_data import JointLog
from quadruped_rl.sysid.excitation import LEGS, chirp_targets, leg_mask
from quadruped_rl.sysid.pace import DEFAULT_BOUNDS, KINDS, ParamSpace, PaceFitter, build_fixed_base_model
from quadruped_rl.utils.paths import OUTPUT_DIR


def per_joint(v, n: int) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.tile(v, n // v.size) if v.size != n else v


def synthetic_truth(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Plausible Astra values, different per joint (hip, thigh, calf pattern plus spread)."""
    rep = lambda a: np.tile(a, n // 3)  # noqa: E731
    jitter = lambda: rng.uniform(0.8, 1.25, n)  # noqa: E731
    return {
        "armature": rep([0.035, 0.015, 0.035]) * jitter(),
        "damping": rep([0.3, 0.1, 0.15]) * jitter(),
        "friction": rep([0.5, 0.2, 2.2]) * jitter(),
        "bias": rng.uniform(-0.015, 0.015, n),
        "delay": np.array(0.012),
    }


def make_synthetic_logs(robot, truth, *, duration, f1, rate, noise, dt_true, seed):
    """One chirp log per leg (the others held), simulated with ``truth`` at ``dt_true``."""
    rng = np.random.default_rng(seed)
    names = robot.joint_names
    n = len(names)
    _, idx = build_fixed_base_model(robot.model_file, names)
    center = per_joint(robot.default_joint_pos, n)
    kp, kd = per_joint(robot.actuator.kp, n), per_joint(robot.actuator.kd, n)
    tl = per_joint(robot.actuator.torque_limit, n)
    logs = []
    for leg in LEGS:
        t, qt = chirp_targets(center, per_joint([0.15, 0.3, 0.35], n), duration=duration, f1=f1,
                              rate=rate, active=leg_mask(leg), limits=idx["range"].T)
        t = t + rng.uniform(-0.25, 0.25, t.size) / rate      # irregular rows, like the robot's logs
        t[0] = 0.0
        t = np.maximum.accumulate(t + np.arange(t.size) * 1e-9)
        log = JointLog(t, qt, np.tile(center, (t.size, 1)), kp, kd, tl, names,
                       meta={"synthetic": True, "leg": leg})
        sim = PaceFitter(robot.model_file, [log], ParamSpace(names, []), base_values=truth,
                         dt=dt_true)
        q = sim.simulate([truth])[0][0]
        log.q = q + rng.normal(0.0, noise, q.shape)
        logs.append(log)
    return logs


def plot(fitter: PaceFitter, result, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = result.history
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.semilogy([h["iter"] for h in hist], [np.degrees(np.sqrt(h["best"])) for h in hist], label="best")
    ax.semilogy([h["iter"] for h in hist], [np.degrees(np.sqrt(h["median"])) for h in hist], label="median")
    ax.set_xlabel("CMA-ES iteration")
    ax.set_ylabel("joint RMSE (deg)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss.png", dpi=120)
    plt.close(fig)

    sims = fitter.simulate([result.values])
    for i, (case, q_sim) in enumerate(zip(fitter.cases, sims)):
        joints = np.flatnonzero(case.active)
        fig, axes = plt.subplots(len(joints), 1, figsize=(10, 2.2 * len(joints)), sharex=True,
                                 squeeze=False)
        t = case.log.t - case.log.t[0]
        for ax, j in zip(axes[:, 0], joints):
            ax.plot(t, case.log.q_target[:, j], color="0.75", lw=0.8, label="target")
            ax.plot(t, case.log.q[:, j], lw=1.0, label="real")
            ax.plot(t, q_sim[0][:, j], lw=1.0, ls="--", label="sim (fit)")
            ax.set_ylabel(fitter.joint_names[j].replace("_joint", ""))
        axes[0, 0].legend(loc="upper right", ncol=3, fontsize=8)
        axes[-1, 0].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(out / f"fit_{i}_{case.log.meta.get('leg', 'log')}.png", dpi=110)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="*", help="JointLog .npz files")
    p.add_argument("--robot", default="astra_stance3")
    p.add_argument("--synthetic", action="store_true", help="fit fake logs from known parameters")
    p.add_argument("--share", choices=("joint", "type"), default="joint")
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--popsize", type=int, default=32)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--sigma0", type=float, default=0.2)
    p.add_argument("--dt", type=float, default=0.001, help="physics step of the fit, s")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bounds", action="append", default=[], metavar="KIND=LO:HI",
                   help="override a search range, e.g. delay=-0.02:0.04 or armature=1e-4:0.15 (repeatable)")
    p.add_argument("--init", type=Path, default=None, help="start from an earlier fit's result.json folder")
    p.add_argument("--out", type=Path, default=None)
    # synthetic data
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--f1", type=float, default=8.0)
    p.add_argument("--rate", type=float, default=150.0, help="log rows per second")
    p.add_argument("--noise", type=float, default=0.0005, help="encoder noise, rad")
    p.add_argument("--dt-true", type=float, default=0.0005, help="physics step of the fake robot, s")
    args = p.parse_args()

    robot = load_robot(args.robot)
    names = robot.joint_names
    truth = None
    if args.synthetic:
        truth = synthetic_truth(np.random.default_rng(args.seed + 1), len(names))
        logs = make_synthetic_logs(robot, truth, duration=args.duration, f1=args.f1, rate=args.rate,
                                   noise=args.noise, dt_true=args.dt_true, seed=args.seed + 2)
    elif args.logs:
        logs = [JointLog.load(f) for f in args.logs]
        for f, log in zip(args.logs, logs):
            log.meta.setdefault("leg", Path(f).stem)
    else:
        p.error("give log files or --synthetic")

    out = args.out or OUTPUT_DIR / "pace" / (
        datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ("_synthetic" if truth else ""))
    bounds = {}
    for b in args.bounds:
        kind, rng = b.split("=")
        lo, hi = (float(x) for x in rng.split(":"))
        bounds[kind] = (lo, hi, DEFAULT_BOUNDS[kind][2])
    space = ParamSpace.default(names, share=args.share, kinds=tuple(args.kinds.split(",")), bounds=bounds)
    fitter = PaceFitter(robot.model_file, logs, space, robot=robot, dt=args.dt)
    print(f"{len(logs)} logs, {sum(l.duration for l in logs):.0f} s; {len(space)} parameters; "
          f"popsize {args.popsize}, up to {args.iters} iterations")
    x0 = None
    if args.init is not None:
        r = json.loads((args.init / "result.json").read_text())
        x0 = {"armature": np.array(r["armature_kg_m2"]), "damping": np.array(r["viscous_damping_Nm_s_per_rad"]),
              "friction": np.array(r["frictionloss_Nm"]), "bias": np.array(r["bias_rad"]),
              "delay": np.array(r["delay_s"])}
    result = fitter.fit(x0=x0, popsize=args.popsize, max_iter=args.iters, sigma0=args.sigma0, seed=args.seed)
    result.save(out)
    plot(fitter, result, out)
    print(result.summary())
    if truth is not None:
        rows = ["\nRecovery (fit vs truth):",
                f"{'joint':<16}{'armature %':>11}{'damping %':>10}{'friction %':>11}{'bias deg':>9}"]
        rel = lambda k: 100 * (result.values[k] - truth[k]) / truth[k]  # noqa: E731
        for j, nm in enumerate(names):
            rows.append(f"{nm:<16}{rel('armature')[j]:11.1f}{rel('damping')[j]:10.1f}"
                        f"{rel('friction')[j]:11.1f}{np.degrees(result.values['bias'][j] - truth['bias'][j]):9.3f}")
        rows.append(f"delay: fit {float(result.values['delay']) * 1e3:.2f} ms, "
                    f"truth {float(truth['delay']) * 1e3:.2f} ms")
        text = "\n".join(rows)
        print(text)
        (out / "recovery.txt").write_text(text + "\n")
        (out / "truth.json").write_text(json.dumps({k: np.asarray(v).tolist() for k, v in truth.items()}))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
