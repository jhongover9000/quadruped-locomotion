"""Export a trained PPO actor to ONNX and package it for the robot, as a release folder.

    python scripts/export_policy.py outputs/ppo/rough_velocity/<run>/ --checkpoint model_1500.pt \\
        --name astra_rough_v1 [--eval outputs/courses/<course>/ ...] [--sim2sim]

Writes policies/released/<name>/ (--out DIR: DIR/<name>/), tracked with Git LFS:

    policy.onnx        obs [batch, n_obs] -> action [batch, 12], normalization baked in
    model.pt           the checkpoint it came from
    config.yaml        the run's resolved training config (algo, task, robot)
    robot.yaml         the robot section of that config (what the policy was trained with)
    policy_spec.json   the machine-readable contract (deploy/export.py policy_spec)
    test_vectors.json  64 observations and the ONNX outputs for them, for a port of the
                       network to check itself against (deploy/export.py make_test_vectors)
    eval/              copies of the --eval summaries (summary.txt + meta.json), and with
                       --sim2sim the plain-MuJoCo result (eval/sim2sim/)
    README.md          a Hugging Face model card

ONNX is checked against PyTorch on 2000 observations (max |diff| < 1e-5) before anything is
kept. An existing release is never overwritten without --force. --sim2sim runs
scripts/sim2sim.py on the finished release (output in <run>/sim2sim/<time>/, summary copied
into eval/) and the exit code is 1 if it fails (the release is still written).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from quadruped_rl.utils.paths import POLICY_DIR, REPO_ROOT

SIM2SIM = Path(__file__).resolve().parent / "sim2sim.py"


def copy_evals(paths: list[Path], dest: Path) -> list[dict]:
    """Copy each summary.txt (a file, or the directory holding it) and its meta.json."""
    copied = []
    for p in paths:
        p = Path(p)
        summary = p / "summary.txt" if p.is_dir() else p
        if not summary.exists():
            raise FileNotFoundError(f"--eval {p}: no summary.txt")
        name = summary.parent.name
        target = dest / name
        i = 2
        while target.exists():
            target = dest / f"{name}_{i}"
            i += 1
        target.mkdir(parents=True)
        shutil.copy2(summary, target / "summary.txt")
        meta = summary.parent / "meta.json"
        if meta.exists():
            shutil.copy2(meta, target / "meta.json")
        copied.append({"name": target.name, "source": str(summary.parent),
                       "summary": (target / "summary.txt").read_text(errors="replace")})
    return copied


def run_sim2sim(release: Path, run_dir: Path) -> tuple[int, Path | None]:
    import datetime

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = run_dir / "sim2sim" / stamp
    cmd = [sys.executable, str(SIM2SIM), "--release", str(release), "--out", str(out)]
    print("Running", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=REPO_ROOT).returncode
    if not (out / "summary.txt").exists():
        return code or 1, None
    target = release / "eval" / "sim2sim"
    target.mkdir(parents=True, exist_ok=True)
    for f in ("summary.txt", "summary.json"):
        shutil.copy2(out / f, target / f)
    return code, out


def _fmt(values, digits: int = 3) -> str:
    """Per-joint values, compacted: one value if all equal, a [hip, thigh, calf] triple if
    the four legs agree."""
    values = list(values)
    if len(set(values)) == 1:
        return f"{values[0]:.{digits}g}"
    if len(values) == 12 and values == values[:3] * 4:
        return "hip, thigh, calf " + ", ".join(f"{v:.{digits}g}" for v in values[:3])
    return ", ".join(f"{v:.{digits}g}" for v in values)


def model_card(name: str, spec: dict, evals: list[dict], sim2sim: dict | None,
               license_id: str | None = None) -> str:
    src, obs, act, joints = spec["source"], spec["observation"], spec["action"], spec["joints"]
    actuator, timing, cmd, hw = spec["actuator"], spec["timing"], spec["commands"], spec["hardware"]
    n_obs, n_act = obs["dim"], act["dim"]
    rows = "\n".join(f"| `{t['name']}` | {t['start']}:{t['end']} | {t['dim']} | {t['units']} | "
                     f"{t['frame']} | {t['description']} |" for t in obs["terms"])
    cont, sign, offset = actuator.get("continuous_torque"), hw["sign"], hw["offset"]

    def cell(values, i, fmt):
        return "-" if values is None else format(values[i], fmt)

    jrows = "\n".join(
        f"| {i} | `{j}` | {joints['default_joint_pos'][i]:+.3f} | {act['scale_per_joint'][i]:.3g} | "
        f"{actuator['kp'][i]:g} | {actuator['kd'][i]:g} | {actuator['torque_limit'][i]:g} | "
        f"{cell(cont, i, 'g')} | {cell(sign, i, '+g')} | {cell(offset, i, '.4f')} |"
        for i, j in enumerate(joints["names"]))
    tv = spec["onnx"].get("test_vectors")
    tv_rows = [f"| `{tv['file']}` | {tv['n']} test vectors: `obs` [{tv['n']}, {n_obs}] and the "
               f"ONNX `action` for each, float32; a port of the network should reproduce every "
               f"action within {tv['tolerance_max_abs']:g} (max abs). How the observations were "
               "made: `generation` in the file |"] if tv else []
    knee_note = ""
    if sim2sim:
        rms = [s["knee_rms"] for s in sim2sim["segments"]]
        knee_note = (f" In plain MuJoCo (eval/sim2sim) the knee RMS torque is "
                     f"{min(rms):.1f} to {max(rms):.1f} N m per tour segment.")
    lines = [
        "---",
        "library_name: onnx",
        "tags:",
        "- robotics",
        "- reinforcement-learning",
        "- legged-locomotion",
        "- mujoco",
        f"license: {license_id}" if license_id else "# license: TODO, the team picks one before publishing",
        "---",
        "",
        f"# {name}",
        "",
        f"A velocity-tracking locomotion policy for the quadruped **{spec['robot']}**, trained "
        f"with {src['algo'].upper()} in MuJoCo Warp (mjlab) on the `{src['task']}` task and "
        "exported to ONNX for onboard inference.",
        "",
        f"- Source run: `{src['run_dir']}`",
        f"- Checkpoint: `{Path(src['checkpoint']).name}` (iteration {src['iteration']}), "
        f"copied here as `model.pt`",
        f"- Preset: `{src.get('preset')}`, seed {src.get('seed')}, overrides "
        f"{src.get('overrides') or 'none'}",
        f"- Exported from commit `{src['export_git_commit']}` on {src['exported_at']}; training "
        f"commit: {src['training_git_commit']}",
        "",
        "## Files",
        "",
        "| File | What |",
        "|---|---|",
        f"| `policy.onnx` | the actor, opset {spec['onnx']['opset']}: input `{spec['onnx']['input']['name']}` "
        f"[batch, {n_obs}] float32, output `{spec['onnx']['output']['name']}` [batch, {n_act}] float32 |",
        "| `policy_spec.json` | the machine-readable contract below: observation layout, joint order, "
        "action mapping, gains, rate, conventions |",
        *tv_rows,
        "| `model.pt` | the PyTorch checkpoint |",
        "| `config.yaml` | the full training config (algorithm, task, robot) |",
        "| `robot.yaml` | the robot section of that config |",
        "| `eval/` | evaluation summaries |",
        "",
        "## Observation",
        "",
        f"One float32 vector of {n_obs} values, terms in this order. Feed raw values: the "
        "observation normalization (running mean and std from training) is baked into the "
        "ONNX graph. No noise, no clipping, no extra scaling. Joints are in `joint_names` order "
        "and in this project's joint convention (see Conventions). Projected gravity is "
        "R^T [0, 0, -1] with R the trunk orientation (world from trunk), so a level robot reads "
        "[0, 0, -1].",
        "",
        "| Term | Slice | Dim | Units | Frame | Meaning |",
        "|---|---|---|---|---|---|",
        rows,
        "",
        "## Action",
        "",
        f"{n_act} values, one per joint in `joint_names` order. The target joint position is",
        "",
        "    q_target = default_joint_pos + scale_per_joint * action",
        "",
        f"with scale mode `{act['scale_mode']}` and scale {act['scale']:g} (per joint: "
        f"{_fmt(act['scale_per_joint'])} rad per unit action). No clipping. The raw `action` (before scaling) is the "
        "`last_action` term of the next observation; it starts at zeros.",
        "",
        f"The motor drivers run a PD law `tau = kp (q_target - q) - kd dq`, clipped at the "
        f"torque limit ({actuator['model']} model in training: {actuator['pd_law']}).",
        "",
        "## Rate, joints and conventions",
        "",
        f"- Policy rate: **{timing['control_hz']:.0f} Hz** (control dt {timing['control_dt']:g} s = "
        f"physics dt {timing['physics_dt']:g} s x decimation {timing['decimation']}). Training "
        "randomized a command delay of "
        + (f"{timing['action_delay_substeps_in_training']} physics steps."
           if timing.get("action_delay_substeps_in_training") is not None else
           f"{timing['action_delay_steps_in_training']} control steps."),
        f"- Commands: vx in {cmd['lin_vel_x']} m/s, vy in {cmd['lin_vel_y']} m/s, wz in "
        f"{cmd['ang_vel_z']} rad/s, trunk frame.",
        "- Frames: trunk frame x forward, y left, z up. The gyro must be rotated into it.",
        f"- Joint convention: {joints['convention']}.",
        f"- Motor convention: `{hw['to_motor']}` (inverse `{hw['from_motor']}`). {hw['note']}",
        "",
        "| # | Joint | Default (rad) | Action scale | kp | kd | Torque limit (N m) | "
        "Continuous (N m) | hw sign | hw offset (rad) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        jrows,
        "",
        f"Armature in the model: {_fmt(actuator['armature'])} kg m^2; joint friction "
        f"{'-' if actuator['frictionloss'] is None else _fmt(actuator['frictionloss'])} N m.",
        "",
        "## Evaluation",
        "",
    ]
    if not evals and not sim2sim:
        lines += ["No evaluation summaries were attached to this release.", ""]
    if sim2sim:
        lines += ["### Sim2sim (plain CPU MuJoCo, the onboard code path)", "",
                  "`scripts/sim2sim.py`: this ONNX file, the observation builder, the safety layer "
                  "and the 50 Hz runner on `mujoco.mj_step` with the PD + DC-motor torque law in "
                  "numpy at physics rate, flat ground, nominal model. Full output in "
                  "`eval/sim2sim/`.", "", "```", sim2sim["text"].rstrip(), "```", ""]
    for e in evals:
        text = e["summary"].rstrip().splitlines()
        short = text[:40] + ([f"... ({len(text) - 40} more lines in eval/{e['name']}/summary.txt)"]
                             if len(text) > 40 else [])
        lines += [f"### {e['name']}", "", f"Source: `{e['source']}`", "", "```", *short, "```", ""]
    lines += [
        "## Known limits",
        "",
        f"- The joint armature ({_fmt(actuator['armature'])} kg m^2) is an estimate, not a "
        "measurement; training randomized it (see `robot.yaml`, `domain_randomization`).",
        f"- The knee (calf) RMS torque is above the {'unknown' if cont is None else _fmt(cont)} "
        f"N m continuous rating in walking.{knee_note} Watch motor temperatures; keep runs short.",
        "- Heading commands were a training-only aid "
        f"({cmd['heading_fraction_in_training']:.0%} of training environments turned to a sampled "
        "heading). On the robot, command wz directly.",
        "- Hardware test outcome: **TODO** (hanging, standing, gantry, free walking; see "
        "docs/deployment_checklist.md).",
        "",
        "## Run it with onnxruntime",
        "",
        "```python",
        "import json, numpy as np, onnxruntime as ort",
        "",
        "spec = json.load(open(\"policy_spec.json\"))",
        "sess = ort.InferenceSession(\"policy.onnx\", providers=[\"CPUExecutionProvider\"])",
        "default = np.array(spec[\"joints\"][\"default_joint_pos\"])",
        "scale = np.array(spec[\"action\"][\"scale_per_joint\"])",
        "",
        f"obs = np.zeros((1, {n_obs}), dtype=np.float32)   # build it as in the Observation table",
        "action = sess.run([\"action\"], {\"obs\": obs})[0][0]",
        "q_target = default + scale * action                 # rad, project joint convention",
        "```",
        "",
        "The repository's `quadruped_rl.deploy` package has the full loop: `ObservationBuilder` "
        "(sensors to observation, motor/joint conversion), `SafetyLayer` (joint and rate clamps, "
        "tilt cutoff, watchdog, latched e-stop) and `PolicyRunner` (50 Hz loop over a "
        "`HardwareInterface` the robot code implements).",
        "",
        "## Upload",
        "",
        "```bash",
        "hf auth login                      # once, with a write token",
        f"hf upload <user>/{name} policies/released/{name} . --private",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="training run directory")
    p.add_argument("--checkpoint", help="checkpoint file name or path (default: latest)")
    p.add_argument("--name", required=True, help="release name, e.g. ppo_rough_astra_v1")
    p.add_argument("--out", type=Path, default=POLICY_DIR / "released",
                   help="parent directory of the release (default: policies/released)")
    p.add_argument("--eval", type=Path, nargs="*", default=[],
                   help="course/tour summary.txt files or their directories to include")
    p.add_argument("--sim2sim", action="store_true", help="run scripts/sim2sim.py on the release")
    p.add_argument("--force", action="store_true", help="replace an existing release")
    p.add_argument("--license", help="Hugging Face license id for the model card, e.g. apache-2.0 "
                   "(policies trained on the CC BY-NC motion clips: cc-by-nc-4.0)")
    args = p.parse_args(argv)

    from quadruped_rl.deploy import export

    dest = args.out / args.name
    if dest.exists():
        if not args.force:
            print(f"error: {dest} exists; use --force to replace it", file=sys.stderr)
            return 2
        shutil.rmtree(dest)
    run_dir = args.run_dir
    config = export.load_config(run_dir)
    ckpt = export.resolve_checkpoint(run_dir, args.checkpoint)
    actor = export.load_actor(ckpt, config=config)
    spec = export.policy_spec(run_dir, ckpt, config=config, onnx_file="policy.onnx")
    spec["source"]["release"] = args.name

    stage = args.out / f".{args.name}.partial"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        export.export_onnx(actor, stage / "policy.onnx")
        result = export.verify(stage / "policy.onnx", ckpt, config=config)
        print(f"ONNX matches PyTorch: max |diff| {result['max_abs_diff_random']:.2e} on "
              f"{result['n_random']} observations")
        spec["onnx"]["verification"] = result
        vectors = export.make_test_vectors(stage / "policy.onnx", spec)
        (stage / export.TEST_VECTORS_FILE).write_text(json.dumps(vectors))
        spec["onnx"]["test_vectors"] = {"file": export.TEST_VECTORS_FILE,
                                        "n": vectors["input"]["shape"][0],
                                        "tolerance_max_abs": vectors["tolerance"]["max_abs"]}
        shutil.copy2(ckpt, stage / "model.pt")
        shutil.copy2(run_dir / "config.yaml", stage / "config.yaml")
        header = (f"# Robot section of {run_dir / 'config.yaml'}: the robot exactly as this "
                  f"policy was trained.\n# Original file: configs/robots/{config['robot']['name']}"
                  ".yaml (may have changed since).\n")
        (stage / "robot.yaml").write_text(header + yaml.safe_dump(config["robot"], sort_keys=False))
        (stage / "policy_spec.json").write_text(json.dumps(spec, indent=2))
        evals = copy_evals(args.eval, stage / "eval")
        stage.rename(dest)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    code, sim = 0, None
    if args.sim2sim:
        code, out = run_sim2sim(dest, run_dir)
        if out is not None:
            sim = json.loads((out / "summary.json").read_text())
            sim["text"] = (out / "summary.txt").read_text()
        else:
            print("sim2sim wrote no summary", file=sys.stderr)
    (dest / "README.md").write_text(model_card(args.name, spec, evals, sim, args.license))
    print(f"Wrote {dest}")
    for f in sorted(dest.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(dest)}")
    if code:
        print(f"sim2sim failed (exit {code}); see eval/sim2sim/summary.txt", file=sys.stderr)
    return 1 if code else 0


if __name__ == "__main__":
    sys.exit(main())
