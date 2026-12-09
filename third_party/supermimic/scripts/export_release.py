"""Export a SuperMimic checkpoint as a hardware release: policy.onnx (raw physical inputs, scaling
inside the network), policy_spec.json (copied from a reference release, run fields updated),
eval/test_vectors.npz (64 obs/goal/action triples from the ONNX), README.md.

  python scripts/export_release.py --ckpt <ckpt.pt> --out policies/released/<name> \
      --spec-from policies/released/supermimic_astra_50k/policy_spec.json [--check-against <ref.onnx>]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class _Wrap(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs_hist, goal):
        return self.policy(obs_hist, goal)


def export_onnx(policy, path: Path, obs_dim: int, goal_dim: int) -> None:
    w = _Wrap(policy).eval().cpu()
    torch.onnx.export(w, (torch.zeros(1, obs_dim), torch.zeros(1, goal_dim)), str(path), input_names=["obs_hist", "goal"],
                      output_names=["action"], dynamic_axes={"obs_hist": {0: "B"}, "goal": {0: "B"}, "action": {0: "B"}}, opset_version=17,
                      dynamo=False)


def run_onnx(path: Path, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return s.run(["action"], {"obs_hist": obs.astype(np.float32), "goal": goal.astype(np.float32)})[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--spec-from", required=True)
    p.add_argument("--check-against", help="reference ONNX + its test_vectors.npz dir, to validate the export path")
    p.add_argument("--notes", default="")
    a = p.parse_args()

    from supermimic.eval.benchmark import load_policy_from_checkpoint

    policy, _ = load_policy_from_checkpoint(a.ckpt, device="cpu")
    policy.eval()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    it = int(ck.get("iteration", -1))
    out = Path(a.out)
    (out / "eval").mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(a.spec_from).read_text(encoding="utf-8"))
    obs_dim, goal_dim = spec["obs_hist_dim"], spec["goal_dim"]

    onnx_path = out / "policy.onnx"
    export_onnx(policy, onnx_path, obs_dim, goal_dim)

    rng = np.random.default_rng(0)
    if a.check_against:
        ref = Path(a.check_against)
        tv = np.load(ref.parent / "eval" / "test_vectors.npz")
        obs, goal = tv["obs_hist"], tv["goal"]
    else:
        obs = rng.normal(0, 0.3, (64, obs_dim)).astype(np.float32)
        goal = rng.normal(0, 0.3, (64, goal_dim)).astype(np.float32)
    with torch.no_grad():
        act_t = policy(torch.from_numpy(obs), torch.from_numpy(goal)).numpy()
    act_o = run_onnx(onnx_path, obs, goal)
    err = float(np.abs(act_t - act_o).max())
    print(f"torch vs onnx max abs err {err:.2e}")
    assert err < 1e-4, err
    if a.check_against:
        act_ref = tv["action"]
        e_ref = float(np.abs(act_ref - act_o).max())
        print(f"reference test vectors vs this export: max abs err {e_ref:.2e}")
        return
    np.savez(out / "eval" / "test_vectors.npz", obs_hist=obs, goal=goal, action=act_o)

    spec.update(checkpoint=Path(a.ckpt).name, run=Path(a.ckpt).parent.name, training_iterations=it)
    (out / "policy_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    mb = onnx_path.stat().st_size / 1e6
    (out / "README.md").write_text(
        f"# {out.name}\n\nSuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` "
        f"(see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).\n\n"
        f"| Field | Value |\n|---|---|\n| Run | {Path(a.ckpt).parent.name} |\n| Checkpoint | {Path(a.ckpt).name} (iteration {it}) |\n"
        f"| ONNX | {mb:.1f} MB, opset 17, raw physical inputs |\n\n{a.notes}\n\n"
        f"Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), "
        f"`eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).\n", encoding="utf-8")
    print("exported", out)


if __name__ == "__main__":
    main()
