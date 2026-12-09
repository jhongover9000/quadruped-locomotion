"""Stage and upload the Linux-box SuperMimic runs (ssoftb, ssoftb2) to lair-nyu/Astra_policies, in the folder
layout of Kamil's Sparterr/Astra_policies (scripts/hf_upload_releases.py): one folder per checkpoint,
<run>-step<N>/ with policy.onnx, policy_spec.json, eval/ (test vectors + rollout screens where run), checkpoint/
and a README card; the repo README is an index.

    python scripts/hf_upload_lair.py --stage <dir>             # export + stage only (dry run)
    python scripts/hf_upload_lair.py --stage <dir> --upload    # also create the public repo and upload

Run from the repository root with the astra-sm environment. Exports use
third_party/supermimic/scripts/export_release.py (ONNX checked against PyTorch). Token: HF_TOKEN or `hf auth login`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

QL = Path(__file__).resolve().parents[1]
SM = QL / "third_party" / "supermimic"
SPEC_FROM = QL / "policies" / "released" / "supermimic_astra_50k" / "policy_spec.json"
EVAL_DIR = QL / "docs" / "specs" / "ssoftb_eval"
REPO = "lair-nyu/Astra_policies"
BRANCH = "ssoftb-delay-fixes"
GITHUB = "https://github.com/jhongover9000/quadruped-locomotion"
BASE = "Sparterr/Astra_policies supermimic_astra_P_dtight-step60000"

CLIPS = ("Kamil's Astra pipeline (data/npz/astra_hw/manifest_astra_p2.csv): 130 Astra hardware trot clips + synthetic "
         "hold-still, 130 left-right mirrors, 60 hold -> turn -> hold -> walk -> hold chains; 321 clips (299 train, 22 holdout)")

RUNS = {
    "ssoftb": dict(
        overrides=SM / "configs" / "ssoftb_overrides.json",
        steps=(64000, 68000, 70000),
        delay_trained=False,
        warning=("**Not for hardware.** Trained before the delay fixes on this branch, so it never saw a command delay "
                 "(its overrides ask for 0-40 ms), and it stands about 8 deg nose-down (mean lean +6.3 deg). Kept to "
                 "reproduce the comparison in docs/specs/ssoftb.md; use ssoftb2."),
        summary="P_dtight 60k + PACE, real mass, soft contact; trained WITHOUT delay (bug); leans ~8 deg nose-down",
    ),
    "ssoftb2": dict(
        overrides=SM / "configs" / "ssoftb2_overrides.json",
        steps=(64000, 68000, 70000),
        delay_trained=True,
        warning=("**Not for hardware.** Level trunk when standing (|pitch| 1.2-1.4 deg on a stiff floor), but it gets there by "
                 "straightening its knees: it stands 4.5 cm above the clip with the rear-right knee 57 deg straighter than the hold "
                 "pose, and joints end 55-60 deg off the hold pose after a clip. See docs/specs/ssoftb.md (ssoftb2)."),
        summary="ssoftb + real 0-40 ms delay + standing-pitch penalty; level (<1.5 deg) but stands tall on straightened knees",
    ),
    "edpose": dict(
        overrides=SM / "configs" / "edpose_overrides.json",
        steps=(60000, 64000, 68000, 72000),
        start=56000,
        base="Sparterr/Astra_policies supermimic_astra_ED-step56000",
        delay_trained=True,
        warning=("**Candidate, not yet cleared for hardware.** Our screen of step 72000: hold pose as good as ED_56k (end-of-hold "
                 "joint error 8 deg, standing within 5 deg on every joint, height 43.8 of 44.1 cm, pitch 0.0 deg), 0 falls; "
                 "but rear feet lift 2.3x the front, avanti_02466 travel 0.77 of the clip, 30 N m peaks, |hip| up to 20 deg "
                 "on soft ground. Waiting for the robot side's screen. Intermediate steps are unscreened."),
        summary="ED_56k + S_soft_d recipe + standing joint-pose and trunk-height terms; hold pose fixed (8 deg), rear lift 2.3x front",
    ),
}


def git_head() -> str:
    return subprocess.run(["git", "-C", str(QL), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def export(ckpt: Path, out: Path) -> None:
    subprocess.run([sys.executable, str(SM / "scripts" / "export_release.py"), "--ckpt", str(ckpt), "--out", str(out),
                    "--spec-from", str(SPEC_FROM)], check=True, cwd=SM, env={**__import__("os").environ, "PYTHONPATH": "src"})


def fix_spec(path: Path, run: str, step: int, cfg: dict, overrides: dict, commit: str) -> None:
    """The exporter copies the 50k reference spec; give this run its own provenance, DR and clip notes."""
    s = json.loads(path.read_text())
    dr = overrides.get("dr", {})
    s["run"], s["checkpoint"], s["training_iterations"] = run, f"ckpt_{step:07d}.pt", step
    s["source"] = {"repo": "quadruped-locomotion", "branch": BRANCH, "commit": commit, "fine_tuned_from": cfg.get("base", BASE),
                   "spec_overrides": overrides}
    s["training_dr"] = {
        "note": f"What was and was NOT in this training run ({run}).",
        "included": ["PACE actuator model", "real mass 19.05 kg / COM -40 mm, trunk mass +-10 %, COM x +-66 mm",
                     f"contact solref {dr.get('contact_solref_range')}", "friction, encoder bias", "observation noise", "action noise 0.1"]
                    + ([f"action delay {[5 * x for x in dr.get('action_delay_substeps', [0, 0])]} ms"] if cfg["delay_trained"] else []),
        "not_included": ([] if cfg["delay_trained"] else
                         ["action delay: configured 0-40 ms but reset to 0 every episode (bug fixed after this run)"]),
    }
    s["motion_library"] = {"description": CLIPS, "total_clips": 321}
    path.write_text(json.dumps(s, indent=2))


def card(run: str, step: int, cfg: dict, overrides: dict, commit: str, evals: list[str]) -> str:
    sub = f"supermimic_astra_{run}-step{step}"
    L = [f"# supermimic_astra_{run} -- step {step}", ""]
    if cfg["warning"]:
        L += [f"> {cfg['warning']}", ""]
    L += ["SuperMimic motion-tracking policy for the Astra quadruped (12 joints, position control at 50 Hz). Same interface as "
          "Kamil's releases (obs 420, goal 340, action 12, q0 = HOME): see `policy_spec.json`.", "",
          "## Training provenance", "",
          f"Code: [`quadruped-locomotion` @ `{commit[:7]}`]({GITHUB}/tree/{commit}) (branch [`{BRANCH}`]({GITHUB}/tree/{BRANCH})); "
          f"write-up [`docs/specs/ssoftb.md`]({GITHUB}/blob/{BRANCH}/docs/specs/ssoftb.md).",
          f"Fine-tuned from `{cfg.get('base', BASE)}` (iterations {cfg.get('start', 60000)} -> {step}, 4096 envs) on {CLIPS}.",
          f"Action delay in training: **{'0-40 ms' if cfg['delay_trained'] else 'none (bug)'}**. Spec overrides (`SM_SPEC_OVERRIDES`):", "",
          "```json", json.dumps(overrides, indent=2), "```", "", "## Evaluation", ""]
    if evals:
        L += ["`eval/rollout_<screen>.json`: `scripts/eval_rollout.py`, 10 envs per clip, DR and observation noise on, PACE actuator "
              "and real mass: `accept` (stiff contact 0.01-0.02, 20 ms), `soft` (contact 0.005-0.08, 20 ms), `delay40` (stiff, 40 ms). "
              f"Summary and comparison with P_dtight 60k in [`docs/specs/ssoftb.md`]({GITHUB}/blob/{BRANCH}/docs/specs/ssoftb.md).", ""]
    else:
        L += ["No rollout screen for this intermediate checkpoint (only the final step 70000 is screened).", ""]
    L += ["## Files", "", "- `policy.onnx`: actor, inputs `obs_hist` [B, 420] and `goal` [B, 340] (raw physical values), output `action` [B, 12]",
          "- `policy_spec.json`: the interface contract and this run's provenance",
          "- `eval/test_vectors.npz`: 64 random obs / goal pairs and the ONNX actions",
          f"- `checkpoint/ckpt_{step:07d}.pt`: SuperMimic training checkpoint (world model, policy, critic, optimizers), saved on Linux",
          "", "## Loading", "", "```python", "import numpy as np, onnxruntime as ort", "from huggingface_hub import snapshot_download", "",
          f'root = snapshot_download("{REPO}", allow_patterns="{sub}/*") + "/{sub}"',
          'sess = ort.InferenceSession(f"{root}/policy.onnx")',
          'action = sess.run(["action"], {"obs_hist": np.zeros((1, 420), np.float32), "goal": np.zeros((1, 340), np.float32)})[0]',
          "```", ""]
    return "\n".join(L)


def index(rows: list[tuple[str, str, str]], commit: str) -> str:
    L = ["---", "license: other", "tags: [robotics, reinforcement-learning, legged-locomotion, quadruped, astra, supermimic, motion-tracking]", "---", "",
         "# Astra policies (LAIR)", "",
         "SuperMimic motion-tracking policies for the Astra quadruped trained on the lab Linux box, continuing Kamil's "
         "releases in [Sparterr/Astra_policies](https://huggingface.co/Sparterr/Astra_policies) with the same folder layout and interface.",
         "", f"Code: [`quadruped-locomotion`, branch `{BRANCH}`]({GITHUB}/tree/{BRANCH}) (commit `{commit[:7]}`). "
         f"Write-up with the fixes, settings and results: [`docs/specs/ssoftb.md`]({GITHUB}/blob/{BRANCH}/docs/specs/ssoftb.md).", "",
         "| Folder | Notes |", "|---|---|"] + [f"| [`{s}`](./{s}) | {n} |" for s, n, _ in rows] + [
         "", "Download one folder:", "", "```bash", f'hf download {REPO} --include "supermimic_astra_ssoftb2-step70000/*" --local-dir .', "```", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, type=Path)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    a = ap.parse_args()
    commit = git_head()
    rows = []
    for run in a.runs:
        cfg = RUNS[run]
        overrides = json.loads(cfg["overrides"].read_text())
        for step in cfg["steps"]:
            ckpt = SM / "logs" / run / f"ckpt_{step:07d}.pt"
            if not ckpt.exists():
                print(f"skip {run} {step}: {ckpt} missing")
                continue
            sub = f"supermimic_astra_{run}-step{step}"
            d = a.stage / sub
            if not (d / "policy.onnx").exists():
                export(ckpt, d)
            fix_spec(d / "policy_spec.json", run, step, cfg, overrides, commit)
            (d / "checkpoint").mkdir(exist_ok=True)
            if not (d / "checkpoint" / ckpt.name).exists():
                shutil.copy(ckpt, d / "checkpoint" / ckpt.name)
            evals = []
            if step == cfg["steps"][-1]:
                for scr in ("accept", "soft", "delay40"):
                    src = EVAL_DIR / f"{run}_{step // 1000}k_{scr}.json"
                    if not src.exists():
                        src = EVAL_DIR / f"{run}70k_{scr}.json"
                    if src.exists():
                        shutil.copy(src, d / "eval" / f"rollout_{scr}.json")
                        evals.append(scr)
            (d / "README.md").write_text(card(run, step, cfg, overrides, commit, evals))
            rows.append((sub, cfg["summary"] + ("" if step == cfg["steps"][-1] else " (intermediate)"), str(d)))
            print(f"staged {sub}  eval: {evals or '-'}")
    # The index lists every folder staged so far (earlier invocations included), not only this one's.
    staged = []
    for d in sorted(a.stage.glob("supermimic_astra_*-step*")):
        run, step = d.name.removeprefix("supermimic_astra_").rsplit("-step", 1)
        if run in RUNS and (d / "policy.onnx").exists():
            staged.append((d.name, RUNS[run]["summary"] + ("" if int(step) == RUNS[run]["steps"][-1] else " (intermediate)"), str(d)))
    (a.stage / "README.md").write_text(index(staged, commit))
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
        for sub, _, d in rows:
            api.upload_folder(repo_id=REPO, folder_path=d, path_in_repo=sub, commit_message=f"{sub} ({BRANCH} {commit[:7]})")
            print(f"uploaded {sub}")
        api.upload_file(repo_id=REPO, path_or_fileobj=str(a.stage / "README.md"), path_in_repo="README.md", commit_message="index")
        print(f"https://huggingface.co/{REPO}")


if __name__ == "__main__":
    main()
