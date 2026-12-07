"""Run a policy trained on the GPU backend in plain CPU MuJoCo, through the onboard code.
If it fails here, it has overfit to simulator quirks and will not survive hardware.

    python scripts/sim2sim.py outputs/ppo/rough_velocity/<run>/ [--checkpoint model_1500.pt]
    python scripts/sim2sim.py --release policies/released/<name>/
    python scripts/sim2sim.py <run> --check-obs        # observation self-check only
    python scripts/sim2sim.py --release policies/released/<name>/ --tour slow \\
        --robot-config configs/robots/astra_stance2.yaml --foot-timeconst 0.1 --out <dir>

What runs is what will run on the robot: the exported ONNX policy (a run is exported to a
temporary file first), deploy/obs_builder.py, deploy/safety.py and deploy/policy_runner.py at
50 Hz, on envs/backends/mujoco_cpu.py (mujoco.mj_step, the training scene on flat ground, no
randomization, the PD + DC-motor torque law in numpy every physics step, motor-angle
convention through hardware.sign/offset).

A scripted tour (stand, forward 0.5 and 1.0 m/s, backward 0.5, sideways +-0.4, turn +-1.0,
stand; ``--tour slow``: stand 3 s, forward 0.05, 0.15, 0.25 m/s, stop, sideways +-0.1, turn
+-0.3 rad/s, stop, 4 s each). ``--robot-config`` simulates another robot YAML instead of the
run's (or release's) robot section, e.g. the current configs/robots/<name>.yaml.
``--foot-timeconst`` softens the ground: the foot contact solref timeconst in seconds (the
training scene's 0.01 is rigid). Per segment: falls (a trunk geom touching the ground), safety trips, tracking RMSE
(planar velocity and yaw rate, trunk frame, excluding each segment's first second and the
second after a reset), knee (calf) RMS and peak torque. After a fall or a trip the robot is
put back at the spawn pose and the safety latch cleared. ONNX is also checked against
PyTorch on every observation the tour produced (when the checkpoint is at hand).

Before the tour, the observation self-check (``--check-obs`` runs only it): at sampled
states the deployment observation (backend read_state -> ObservationBuilder) must equal the
training environment's actor observation (mjlab on the CPU) within 1e-5.

Writes <run>/sim2sim/<time>/summary.txt and summary.json (--release: the release's source run
if it exists, else <release>/sim2sim/; --out overrides). Exit code 1 on a fall, a safety trip
or a failed check.
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

# (seconds, vx m/s, vy m/s, wz rad/s, label)
TOUR = [
    (3.0, 0.0, 0.0, 0.0, "stand"),
    (4.0, 0.5, 0.0, 0.0, "forward 0.5 m/s"),
    (4.0, 1.0, 0.0, 0.0, "forward 1.0 m/s"),
    (4.0, -0.5, 0.0, 0.0, "backward 0.5 m/s"),
    (4.0, 0.0, 0.4, 0.0, "sideways left 0.4 m/s"),
    (4.0, 0.0, -0.4, 0.0, "sideways right 0.4 m/s"),
    (4.0, 0.0, 0.0, 1.0, "turn left 1.0 rad/s"),
    (4.0, 0.0, 0.0, -1.0, "turn right 1.0 rad/s"),
    (3.0, 0.0, 0.0, 0.0, "stand"),
]
# The slow speeds the team needs first (RESULTS_AND_REQUESTS 12-06, R3), and a clean stop.
SLOW_TOUR = [
    (3.0, 0.0, 0.0, 0.0, "stand"),
    (4.0, 0.05, 0.0, 0.0, "forward 0.05 m/s"),
    (4.0, 0.15, 0.0, 0.0, "forward 0.15 m/s"),
    (4.0, 0.25, 0.0, 0.0, "forward 0.25 m/s"),
    (4.0, 0.0, 0.0, 0.0, "stop"),
    (4.0, 0.0, 0.1, 0.0, "sideways left 0.1 m/s"),
    (4.0, 0.0, -0.1, 0.0, "sideways right 0.1 m/s"),
    (4.0, 0.0, 0.0, 0.3, "turn left 0.3 rad/s"),
    (4.0, 0.0, 0.0, -0.3, "turn right 0.3 rad/s"),
    (4.0, 0.0, 0.0, 0.0, "stop"),
]
TOURS = {"default": TOUR, "slow": SLOW_TOUR}
SETTLE_S = 1.0         # excluded from the RMSE and torque stats at each segment start / reset
FALL_HEIGHT = 0.15      # m: trunk below this also counts as a fall


def load_inputs(args) -> dict:
    """spec, config, onnx path, checkpoint path, source run, default output dir."""
    from quadruped_rl.deploy import export

    if args.release:
        rel = Path(args.release)
        spec = json.loads((rel / "policy_spec.json").read_text())
        config = export.load_config(rel / "config.yaml")
        run_dir = Path(spec["source"]["run_dir"])
        out_root = (run_dir if run_dir.is_dir() else rel) / "sim2sim"
        ckpt = rel / "model.pt"
        return {"spec": spec, "config": config, "onnx": rel / spec["onnx"]["file"],
                "checkpoint": ckpt if ckpt.exists() else None, "label": str(rel),
                "out_root": out_root}
    run_dir = Path(args.run_dir)
    config = export.load_config(run_dir)
    ckpt = export.resolve_checkpoint(run_dir, args.checkpoint)
    spec = export.policy_spec(run_dir, ckpt, config=config)
    tmp = Path(tempfile.mkdtemp(prefix="sim2sim_")) / "policy.onnx"   # removed at exit
    atexit.register(shutil.rmtree, tmp.parent, ignore_errors=True)
    export.export_onnx(export.load_actor(ckpt, config=config), tmp)
    return {"spec": spec, "config": config, "onnx": tmp, "checkpoint": ckpt,
            "label": str(run_dir), "out_root": run_dir / "sim2sim"}


def run_tour(inputs: dict, tour=TOUR, progress: bool = True,
             foot_timeconst: float | list[float] | None = None) -> dict:
    from quadruped_rl.deploy.policy_runner import PolicyRunner
    from quadruped_rl.deploy.safety import SafetyLayer
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend
    from quadruped_rl.robots import robot_from_dict

    spec, config = inputs["spec"], inputs["config"]
    robot = robot_from_dict(config["robot"])
    backend = MujocoCpuBackend(robot, config["task"], convention="motor",
                               foot_timeconst=foot_timeconst)
    safety = SafetyLayer(spec)
    runner = PolicyRunner(inputs["onnx"], spec, backend, safety)
    dt = runner.dt
    calf = [i for i, n in enumerate(spec["joints"]["names"]) if "calf" in n]
    cont = (spec["actuator"].get("continuous_torque") or [None] * len(spec["joints"]["names"]))
    segments, all_obs = [], []
    for dur, vx, vy, wz, label in tour:
        cmd = np.array([vx, vy, wz])
        runner.command = cmd
        seg = {"label": label, "duration_s": dur, "command": cmd.tolist(), "falls": 0,
               "trips": [], "v": [], "w": [], "tau": [], "clamped_limit": 0, "clamped_rate": 0}
        steps = int(round(dur / dt))
        since_reset = 0.0
        for k in range(steps):
            t_seg = k * dt
            n_tau = len(backend.torque_log)
            rec = runner.step()
            all_obs.append(rec.obs)
            seg["clamped_limit"] += rec.safety.clamped_limit
            seg["clamped_rate"] += rec.safety.clamped_rate
            since_reset += dt
            fell = backend.base_contact() or backend.base_height() < FALL_HEIGHT
            if rec.safety.tripped or fell:
                if fell:
                    seg["falls"] += 1
                if rec.safety.tripped:
                    seg["trips"].append(rec.safety.reason)
                backend.reset()
                safety.reset()
                runner.last_action[:] = 0.0
                since_reset = 0.0
                continue
            if t_seg >= SETTLE_S and since_reset >= SETTLE_S:
                v = backend.base_lin_vel_b()
                seg["v"].append(v[:2] - cmd[:2])
                seg["w"].append(backend.base_ang_vel_b()[2] - cmd[2])
                seg.setdefault("v_actual", []).append([v[0], v[1], backend.base_ang_vel_b()[2]])
                seg["tau"].extend(backend.torque_log[n_tau:])
        segments.append(_segment_stats(seg, calf, cont))
        if progress:
            s = segments[-1]
            print(f"  {label:<24} falls {s['falls']}  trips {len(s['trips'])}  rmse xy "
                  f"{s['rmse_xy']:.3f}  wz {s['rmse_wz']:.3f}  knee rms {s['knee_rms']:.2f} "
                  f"peak {s['knee_peak']:.2f}", flush=True)
        backend.torque_log.clear()
    return {"segments": segments, "obs": np.asarray(all_obs, dtype=np.float32),
            "overruns": runner.stats.overruns, "steps": runner.stats.steps,
            "mean_compute_ms": 1e3 * runner.stats.total_compute_s / max(1, runner.stats.steps)}


def _segment_stats(seg: dict, calf: list[int], cont) -> dict:
    v = np.asarray(seg["v"]).reshape(-1, 2)
    w = np.asarray(seg["w"])
    tau = np.asarray(seg["tau"]).reshape(-1, len(cont))
    actual = np.asarray(seg.get("v_actual", [])).reshape(-1, 3)
    nan = float("nan")
    knee = tau[:, calf] if len(tau) else np.zeros((0, len(calf)))
    knee_rms = np.sqrt(np.mean(knee ** 2, axis=0)) if len(knee) else np.full(len(calf), nan)
    knee_cont = [cont[i] for i in calf]
    return {
        "label": seg["label"], "duration_s": seg["duration_s"], "command": seg["command"],
        "actual_mean": actual.mean(axis=0).tolist() if len(actual) else [nan] * 3,
        "falls": seg["falls"], "trips": seg["trips"],
        "rmse_xy": float(np.sqrt(np.mean(np.sum(v ** 2, axis=1)))) if len(v) else nan,
        "rmse_wz": float(np.sqrt(np.mean(w ** 2))) if len(w) else nan,
        "knee_rms": float(np.max(knee_rms)), "knee_rms_per_leg": knee_rms.tolist(),
        "knee_peak": float(np.max(np.abs(knee))) if len(knee) else nan,
        "knee_continuous_rating": knee_cont[0] if knee_cont and len(set(knee_cont)) == 1 else knee_cont,
        "clamped_limit": seg["clamped_limit"], "clamped_rate": seg["clamped_rate"],
        "samples": len(v),
    }


def _fmt_tc(tc) -> str:
    """A foot timeconst for the summary: one value, or the four (FR FL RR RL)."""
    return f"{tc:g}" if isinstance(tc, (int, float)) else " / ".join(f"{v:g}" for v in tc)


def format_summary(meta: dict, segments: list[dict]) -> str:
    ground = ("flat ground" if meta.get("foot_timeconst") is None else
              f"flat soft ground (foot solref timeconst {_fmt_tc(meta['foot_timeconst'])} s)")
    lines = [f"Policy: {meta['label']}",
             f"ONNX: {meta['onnx']}   checkpoint: {meta.get('checkpoint')}",
             f"Robot: {meta['robot']}"
             + (f" (from {meta['robot_config']})" if meta.get("robot_config") else "")
             + f"   plain MuJoCo {meta['mujoco']} (CPU mj_step), {ground}, "
             f"nominal model, no randomization, no delay",
             f"Tour: {meta.get('tour', 'default')}",
             f"Control {meta['control_hz']:.0f} Hz, physics {meta['physics_dt']} s, actuator "
             f"{meta['actuator']} (PD + torque-speed clip"
             f"{' + power cap' if meta.get('power_limit_w') else ''} in numpy every physics step)",
             f"Observation self-check: {meta['check_obs']}",
             f"ONNX vs PyTorch on the tour's observations: {meta.get('onnx_vs_torch')}",
             f"Total falls: {meta['falls']}   safety trips: {meta['trips']}   control overruns: "
             f"{meta['overruns']}",
             "",
             f"{'segment':<24}{'command':>18}{'actual (mean)':>21}{'rmse xy':>9}{'rmse wz':>9}"
             f"{'falls':>7}{'trips':>7}{'knee rms':>10}{'knee peak':>11}"]
    for s in segments:
        c, a = s["command"], s["actual_mean"]
        rating = s["knee_continuous_rating"]
        star = "*" if isinstance(rating, (int, float)) and s["knee_rms"] > rating else " "
        lines.append(f"{s['label']:<24}{c[0]:+6.2f}{c[1]:+6.2f}{c[2]:+6.2f}   "
                     f"{a[0]:+6.2f}{a[1]:+6.2f}{a[2]:+6.2f}{s['rmse_xy']:9.3f}{s['rmse_wz']:9.3f}"
                     f"{s['falls']:7d}{len(s['trips']):7d}{s['knee_rms']:9.2f}{star}"
                     f"{s['knee_peak']:11.2f}")
    lines += ["",
              "Columns: command and actual are vx m/s, vy m/s, wz rad/s (trunk frame); rmse "
              f"excludes the first {SETTLE_S:.0f} s of each segment and after each reset.",
              "Knee = calf joints, N m, from the applied motor torque at every physics step; rms "
              "is the largest over the four legs, peak the largest |torque|.",
              f"* knee RMS above the continuous rating ({meta.get('knee_rating')} N m)."]
    trips = [(s["label"], t) for s in segments for t in s["trips"]]
    if trips:
        lines.append("Safety trips: " + "; ".join(f"{lab}: {t}" for lab, t in trips))
    clamps = [(s["label"], s["clamped_limit"], s["clamped_rate"]) for s in segments
              if s["clamped_limit"] or s["clamped_rate"]]
    if clamps:
        lines.append("Safety clamps (joint-steps clamped by limit / by rate): " + "; ".join(
            f"{lab} {a}/{b}" for lab, a, b in clamps))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?", type=Path, help="training run directory")
    p.add_argument("--release", type=Path, help="a release folder (export_policy.py) instead of a run")
    p.add_argument("--checkpoint", help="with a run: checkpoint file name or path (default: latest)")
    p.add_argument("--out", type=Path, help="output directory (default: see above)")
    p.add_argument("--check-obs", action="store_true", help="run only the observation self-check")
    p.add_argument("--no-check-obs", action="store_true", help="skip the observation self-check")
    p.add_argument("--obs-states", type=int, default=8, help="states for the self-check")
    p.add_argument("--tour", choices=sorted(TOURS), default="default",
                   help="default: up to 1 m/s; slow: 0.05-0.25 m/s, +-0.1 m/s, +-0.3 rad/s")
    p.add_argument("--robot-config", type=Path, metavar="YAML",
                   help="robot YAML (or a configs/robots name) to simulate instead of the "
                        "run's / release's robot section")
    p.add_argument("--foot-timeconst", type=float, nargs="+", metavar="S",
                   help="soft ground: foot contact solref timeconst, s (0.01 = the training's "
                        "rigid); one value, or four (FR FL RR RL) for uneven ground")
    args = p.parse_args(argv)
    if args.foot_timeconst is not None:
        if len(args.foot_timeconst) not in (1, 4):
            p.error("--foot-timeconst takes one value or four (FR FL RR RL)")
        args.foot_timeconst = (args.foot_timeconst[0] if len(args.foot_timeconst) == 1
                               else list(args.foot_timeconst))
    if (args.run_dir is None) == (args.release is None):
        p.error("give a run directory or --release DIR (one of them)")

    import mujoco

    from quadruped_rl.deploy import export
    from quadruped_rl.envs.backends.mujoco_cpu import check_observations
    from quadruped_rl.robots import robot_from_dict

    inputs = load_inputs(args)
    spec, config = inputs["spec"], inputs["config"]
    if args.robot_config is not None:
        from quadruped_rl.utils.config import load_config, load_group

        rc = args.robot_config
        config["robot"] = load_config(rc.resolve()) if rc.exists() else load_group("robots", str(rc))
    robot = robot_from_dict(config["robot"])
    tour = TOURS[args.tour]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or inputs["out_root"] / (stamp + ("_check_obs" if args.check_obs else ""))
    out.mkdir(parents=True, exist_ok=True)

    check = None
    if not args.no_check_obs:
        print("Observation self-check (training env on the CPU vs deployment builder) ...", flush=True)
        check = check_observations(robot, config["task"], spec, n_states=args.obs_states)
        worst = max(check["per_term"], key=check["per_term"].get)
        print(f"  {'PASS' if check['ok'] else 'FAIL'}: max |diff| {check['max_abs_diff']:.2e} "
              f"over {check['n_states']} states (worst term {worst}); tol {check['tol']:g}")
        for name, d in check["per_term"].items():
            print(f"    {name:<20} {d:.2e}")
    check_text = ("skipped" if check is None else
                  f"{'PASS' if check['ok'] else 'FAIL'}, max |diff| {check['max_abs_diff']:.2e} "
                  f"over {check['n_states']} states (tol {check['tol']:g})")
    if args.check_obs:
        (out / "check_obs.json").write_text(json.dumps(check, indent=2))
        print(f"Wrote {out / 'check_obs.json'}")
        return 0 if check["ok"] else 1

    print(f"Tour '{args.tour}' in plain MuJoCo ({sum(t[0] for t in tour):.0f} s"
          + ("" if args.foot_timeconst is None else f", foot timeconst {_fmt_tc(args.foot_timeconst)} s")
          + ") ...", flush=True)
    result = run_tour(inputs, tour=tour, foot_timeconst=args.foot_timeconst)
    segments = result["segments"]
    onnx_vs_torch = None
    if inputs["checkpoint"] is not None:
        try:
            v = export.verify(inputs["onnx"], inputs["checkpoint"], obs=result["obs"], n=200,
                              config=config)
            onnx_vs_torch = f"max |diff| {v['max_abs_diff_real']:.2e} on {v['n_real']} observations"
        except export.ExportError as e:
            onnx_vs_torch = f"FAIL: {e}"
    falls = sum(s["falls"] for s in segments)
    trips = sum(len(s["trips"]) for s in segments)
    rating = segments[0]["knee_continuous_rating"] if segments else None
    meta = {"label": inputs["label"], "onnx": str(inputs["onnx"]),
            "checkpoint": None if inputs["checkpoint"] is None else str(inputs["checkpoint"]),
            "robot": robot.name, "mujoco": mujoco.__version__,
            "robot_config": None if args.robot_config is None else str(args.robot_config),
            "tour": args.tour, "foot_timeconst": args.foot_timeconst,
            "control_hz": spec["timing"]["control_hz"], "physics_dt": spec["timing"]["physics_dt"],
            "actuator": robot.actuator.model, "power_limit_w": robot.actuator.power_limit_w,
            "check_obs": check_text,
            "onnx_vs_torch": onnx_vs_torch, "falls": falls, "trips": trips,
            "overruns": result["overruns"], "knee_rating": rating,
            "mean_compute_ms": result["mean_compute_ms"], "stamp": stamp,
            "source": spec["source"]}
    text = format_summary(meta, segments)
    (out / "summary.txt").write_text(text)
    (out / "summary.json").write_text(json.dumps(
        {"meta": meta, "segments": segments,
         "check_obs": None if check is None else {k: v for k, v in check.items() if k != "samples"}},
        indent=2))
    print()
    print(text)
    print(f"Wrote {out / 'summary.txt'} and summary.json")
    failed = (falls > 0 or trips > 0 or (check is not None and not check["ok"])
              or (onnx_vs_torch or "").startswith("FAIL"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
