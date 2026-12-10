"""Upload the releases in policies/released/ to one Hugging Face model repo, one folder per checkpoint.

    python scripts/hf_upload_releases.py --repo <user>/Astra_policies --stage <dir>            # dry run
    python scripts/hf_upload_releases.py --repo <user>/Astra_policies --stage <dir> --upload   # public repo + upload

Folder name: <release>-step<iteration>. Each folder holds the release as-is (README kept as RELEASE_NOTES.md),
the training checkpoint it was exported from under checkpoint/, and its own README (card). The repo README is an
index. Local absolute paths in text files are reduced to paths relative to the project. The token comes from
HF_TOKEN or the normal huggingface_hub login.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

QL = Path(__file__).resolve().parents[1]
ROOT = QL.parent
REL = QL / "policies" / "released"
RUNS = ROOT / "overnight" / "runs"
QUEUE = ROOT / "overnight" / "queue.json"
SM_OUT = QL / "outputs" / "supermimic" / "motion_tracking"

# release dir -> (folder name, step, training checkpoint, overnight run name or None, one-line summary)
RELEASES = {
    "supermimic_astra_W_clean_80k": ("supermimic_astra_W_clean", 80000, RUNS / "W_clean" / "ckpt_0080000.pt", "W_clean",
                                     "W_pace_c recipe in one clean run from ED_56k; final ACCEPT, best hold pose (7.0 deg), 19 N m peaks"),
    "supermimic_astra_W_pace_c_80k": ("supermimic_astra_W_pace_c", 80000, RUNS / "W_pace_c" / "ckpt_0080000.pt", "W_pace_c",
                                      "W_pace_c final, ACCEPT: 19 N m peaks, hold pose 8.8 deg"),
    "supermimic_astra_W_pace_c_76k": ("supermimic_astra_W_pace_c", 76000, RUNS / "W_pace_c" / "ckpt_0076000.pt", "W_pace_c",
                                      "first ACCEPT: hard floor, fixed knee, foot-slip penalty, standing-pose weight -30; 19 N m peaks, hold pose 9.8 deg"),
    "supermimic_astra_W_pace_b_60k": ("supermimic_astra_W_pace_b", 60000, RUNS / "W_pace_b" / "ckpt_0060000.pt", "W_pace_b",
                                      "hard-floor contact + fixed knee model + foot-slip penalty; walks with 21 N m peaks, fails only the hold-pose error"),
    "supermimic_astra_V_pose_60k": ("supermimic_astra_V_pose", 60000, RUNS / "V_pose" / "ckpt_0060000.pt", "V_pose",
                                    "real mass + real 0-40 ms delay + standing pose/height terms, no PACE; ED-level hold pose (10.3 deg)"),
    "supermimic_astra_T_mass_64k": ("supermimic_astra_T_mass", 64000, RUNS / "T_mass" / "ckpt_0064000.pt", "T_mass",
                                    "diagnostic: ED_56k + real mass/COM only; rear feet lift as high as the front (0.99), pose kept"),
    "supermimic_astra_P_dtight_60k": ("supermimic_astra_P_dtight", 60000, RUNS / "P_dtight" / "ckpt_0060000.pt", "P_dtight",
                                      "PACE actuator, stiff contact, torque penalty; passes every sim accept check (24.1 N m peak)"),
    "supermimic_astra_ED_56k": ("supermimic_astra_ED", 56000, RUNS / "ED" / "ckpt_0056000.pt", "ED",
                                "all-joint tracking; holds the standing pose best on hardware"),
    "supermimic_astra_D_tight_56k": ("supermimic_astra_D_tight", 56000, RUNS / "D_tight" / "ckpt_0056000.pt", "D_tight",
                                     "strong hip / foot terms, tight hip tracking; best turning torque"),
    "supermimic_astra_R2_hip01_60k": ("supermimic_astra_R2_hip01", 60000, RUNS / "R2_hip01" / "ckpt_0060000.pt", "R2_hip01",
                                      "foot-speed fix + hip std 0.1; largest steps and travel"),
    "supermimic_astra_R2_hip01_64k": ("supermimic_astra_R2_hip01", 64000, RUNS / "R2_hip01" / "ckpt_0064000.pt", "R2_hip01",
                                      "lowest gira torque, under-turns"),
    "supermimic_astra_R2_hip01_68k": ("supermimic_astra_R2_hip01", 68000, RUNS / "R2_hip01" / "ckpt_0068000.pt", "R2_hip01",
                                      "turns at low torque, smaller steps"),
    "supermimic_astra_D_strong_60k": ("supermimic_astra_D_strong", 60000, RUNS / "D_strong" / "ckpt_0060000.pt", "D_strong",
                                      "3x hip / foot penalties"),
    "supermimic_astra_A_tight_b_64k": ("supermimic_astra_A_tight_b", 64000, RUNS / "A_tight_b" / "ckpt_0064000.pt", "A_tight_b",
                                       "hip tracking std 0.05; tightest hold-still"),
    "supermimic_astra_A_full_56k": ("supermimic_astra_A_full", 56000, RUNS / "A_full" / "ckpt_0056000.pt", "A_full",
                                    "first hip / foot reward terms"),
    "supermimic_astra_50k": ("supermimic_astra_base", 50000, SM_OUT / "20261202_234246_astra_s0" / "ckpt_0050000.pt", None,
                             "base policy trained from scratch, 50k iterations; first hardware-validated release"),
    "astra_hw_finetune_75k": ("supermimic_astra_hw_finetune", 75000, REL / "astra_hw_finetune_75k" / "ckpt_0075000.pt", None,
                              "DO NOT DEPLOY: hip splay (kept for reference)"),
    "ppo_rough_astra_v2": ("ppo_rough_astra_v2", 3000, None, None, "PPO velocity-command policy, rough terrain"),
    "ppo_rough_astra_v1": ("ppo_rough_astra_v1", 1500, None, None, "PPO velocity-command policy, rough terrain"),
}

WARNINGS = {
    "astra_hw_finetune_75k": "**Do not deploy.** This checkpoint splays the hips (about ±9° standing, up to the ±26° stop while walking) "
                             "and lifts a front leg. It is kept for reference; see the later checkpoints for the fix.",
}

SM_LOADING = """```python
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download

root = snapshot_download("{repo}", allow_patterns="{sub}/*") + "/{sub}"
spec = json.load(open(f"{{root}}/policy_spec.json"))
sess = ort.InferenceSession(f"{{root}}/policy.onnx")

# obs_hist: 10 steps x 42 (joint pos - q0, joint vel, angular velocity, projected gravity, previous action),
# goal: 10 future reference frames x 34; layouts in policy_spec.json ("obs_layout", "goal_layout").
obs_hist = np.zeros((1, 420), np.float32)
goal = np.zeros((1, 340), np.float32)
action = sess.run(["action"], {{"obs_hist": obs_hist, "goal": goal}})[0]
q0 = np.array(spec["q0_home_rad"], np.float32)  # joint targets: q0 + action * ACTION_SCALE (policy_spec.json "action")

# Check against the shipped test vectors:
tv = np.load(f"{{root}}/eval/test_vectors.npz")
```

The training checkpoint (`checkpoint/*.pt`: world model, policy, critic, optimizer states) loads with
`torch.load(..., weights_only=False)` and resumes training with SuperMimic's `scripts/train.py --resume`."""

PPO_LOADING = """```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download

root = snapshot_download("{repo}", allow_patterns="{sub}/*") + "/{sub}"
sess = ort.InferenceSession(f"{{root}}/policy.onnx")
action = sess.run(["action"], {{"obs": np.zeros((1, 45), np.float32)}})[0]  # layout in policy_spec.json
```"""

TAGS = ["robotics", "reinforcement-learning", "legged-locomotion", "quadruped", "astra", "supermimic", "motion-tracking", "world-model", "ppo"]


def git_commit(path: Path) -> str:
    out = subprocess.run(["git", "-C", str(QL), "log", "-1", "--format=%H", "--", str(path.relative_to(QL))], capture_output=True, text=True)
    return out.stdout.strip()


def scrub(text: str) -> str:
    """Drop the local project prefix from absolute paths (any user, either slash style)."""
    text = re.sub(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\"]+[\\/]+Documents[\\/]+RL_dog_flip[\\/]+", "", text)
    return text.replace("\\\\", "/")


def run_info(run: str | None) -> dict:
    if run is None:
        return {}
    q = json.loads(QUEUE.read_text(encoding="utf-8-sig"))
    r = next((x for x in q["runs"] if x["name"] == run), None)
    if r is None:
        return {}
    resume = r.get("resume", "")
    return {"overrides": r.get("overrides", {}), "resume": scrub(resume) if resume else "", "manifest": r.get("manifest", "manifest_astra.csv"),
            "start": r.get("start_iteration"), "end": r.get("max_iterations")}


def card(rel: str, repo: str, sub: str, step: int, commit: str, info: dict, notes: str, ppo: bool, has_onnx: bool) -> str:
    lines = [f"# {sub.rsplit('-step', 1)[0]} -- step {step}", ""]
    if rel in WARNINGS:
        lines += [f"> {WARNINGS[rel]}", ""]
    if ppo:
        lines += ["Velocity-command locomotion policy (PPO) for the Astra quadruped (12 joints, position control at 50 Hz).", ""]
    else:
        lines += ["SuperMimic motion-tracking policy for the Astra quadruped (12 joints, position control at 50 Hz): "
                  "a world-model-based policy that tracks reference motion clips (hold-still, trot forward / sideways / backward, "
                  "turn in place) recorded on the real robot. Input: 10-step proprioceptive history and 10 future reference frames; "
                  "output: 12 joint position offsets.", ""]
    lines += ["## Training provenance", "", f"Code: `quadruped-locomotion`, branch `hardware-interface`, release commit `{commit}`."]
    if info:
        lines += [f"Fine-tuned from `{info['resume']}` (iterations {info['start']} -> {info['end']}) on clip library `{info['manifest']}`, "
                  "with these run overrides of the Astra robot spec:", "", "```json", json.dumps(info["overrides"], indent=2), "```"]
    if not has_onnx:
        lines += ["", "## Contents", "", "- `checkpoint/`: the SuperMimic training checkpoint (world model, policy, critic, optimizer states); no ONNX export.", "",
                  "## Loading", "", "```python", "import torch", "from huggingface_hub import hf_hub_download", "",
                  f'ck = torch.load(hf_hub_download("{repo}", "{sub}/checkpoint/ckpt_{step:07d}.pt"), map_location="cpu", weights_only=False)',
                  'print(ck.keys())  # iteration, wm, policy, critic, *_opt, config', "```"]
        return "\n".join(lines).rstrip() + "\n"
    lines += ["", "## Contents", "",
              "- `policy.onnx`, `policy_spec.json`: the deployable policy and its full interface (observation / goal layout, joint order, q0, action scale, PD gains).",
              "- `eval/`: " + ("held-out course evaluations and sim-to-sim checks." if ppo else
                              "`test_vectors.npz` (random inputs and the ONNX outputs), closed-loop rollout evaluation (`rollout_eval.json`, `eval_per_clip.csv`)."),
              "- `checkpoint/`: the training checkpoint this release was exported from." if not ppo else "- `model.pt`: the PPO training checkpoint (actor-critic and optimizer).",
              "- `RELEASE_NOTES.md`: the release notes written at export time.", "",
              "## Loading", "", (PPO_LOADING if ppo else SM_LOADING).format(repo=repo, sub=sub), "",
              "## Release notes", "", re.sub(r"^# .*\n+", "", notes, count=1).replace("\n# ", "\n### ")]
    return "\n".join(lines).rstrip() + "\n"


def index(repo: str, rows: list[tuple[str, str]]) -> str:
    lines = ["---", "library_name: onnx", "pipeline_tag: robotics", "tags:"] + [f"- {t}" for t in TAGS] + ["---", "",
             "# Astra policies", "",
             "Locomotion policies for the Astra quadruped (12 joints, position control at 50 Hz): SuperMimic motion-tracking "
             "policies trained on motion clips recorded on the real robot, and PPO velocity-command policies. "
             "One folder per checkpoint, named `<run>-step<iteration>`; each folder has its own README with the training "
             "provenance, contents, a loading snippet and the release notes.", "",
             "| Checkpoint | Notes |", "|---|---|"]
    lines += [f"| [`{sub}`]({sub}/README.md) | {note} |" for sub, note in rows]
    lines += ["", "All SuperMimic folders share one interface (`policy_spec.json`): inputs `obs_hist` (1, 420) and `goal` (1, 340), "
              "output `action` (1, 12); joint targets = q0 + action x action scale. Load one folder with "
              f'`snapshot_download("{repo}", allow_patterns="<folder>/*")`.', ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="<user or org>/<name>")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--only", nargs="*", help="release dirs to upload (others keep their Hub folders); the index lists all")
    a = ap.parse_args()
    stage = Path(a.stage)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    rows = []
    for rel, (name, step, ckpt, run, note) in RELEASES.items():
        src = REL / rel
        sub = f"{name}-step{step}"
        if a.only and rel not in a.only:
            rows.append((sub, note))
            continue
        d = stage / sub
        d.mkdir()
        for f in src.rglob("*"):
            if not f.is_file() or (ckpt is not None and f == ckpt):
                continue
            rel_path = f.relative_to(src)
            out = d / ("RELEASE_NOTES.md" if rel_path.as_posix() == "README.md" else rel_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix in (".json", ".md", ".txt", ".csv", ".yaml"):
                out.write_text(scrub(f.read_text(encoding="utf-8")), encoding="utf-8")
            else:
                shutil.copy2(f, out)
        if ckpt is not None:
            assert ckpt.exists(), ckpt
            (d / "checkpoint").mkdir(exist_ok=True)
            shutil.copy2(ckpt, d / "checkpoint" / ckpt.name)
        notes = (src / "README.md").read_text(encoding="utf-8") if (src / "README.md").exists() else ""
        (d / "README.md").write_text(card(rel, a.repo, sub, step, git_commit(src), run_info(run), scrub(notes), rel.startswith("ppo"),
                                          (src / "policy.onnx").exists()), encoding="utf-8")
        rows.append((sub, note))
        size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e6
        print(f"{sub:45s} {size:7.1f} MB")
    (stage / "README.md").write_text(index(a.repo, rows), encoding="utf-8")
    leftover = [p for p in stage.rglob("*") if p.is_file() and p.suffix in (".json", ".md", ".txt", ".csv", ".yaml")
                and re.search(r"Users[\\/]+\w|RL_dog_flip", p.read_text(encoding="utf-8"))]
    assert not leftover, leftover
    print(f"total {sum(p.stat().st_size for p in stage.rglob('*') if p.is_file()) / 1e9:.2f} GB")
    if a.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(a.repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(repo_id=a.repo, folder_path=str(stage), commit_message="Upload Astra policies")
        print(f"uploaded https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
