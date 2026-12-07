"""Export a SuperMimic Policy checkpoint to ONNX.

Inputs  (raw physical values, scaling baked into the graph):
  obs_hist  float32[B, 420]  — 10-step proprioceptive history, term-major
                                oldest→newest within each term:
                                [joint_pos×120, joint_vel×120,
                                 ang_vel×30, proj_gravity×30, actions×120]
  goal      float32[B, 340]  — 10 future reference frames × 34 dims/frame
                                [joint_pos_ref−q0×12, joint_vel_ref×12,
                                 proj_gravity_ref×3, ang_vel_ref_body×3,
                                 lin_vel_ref_heading×3, height_ref×1]

Output  (raw, before PD):
  action    float32[B, 12]   — q_target = q0_home + action × ACTION_SCALE
                                hip/thigh: 0.15 rad/unit  calf: 0.09375 rad/unit

Usage:
  cd supermimic-quadruped
  uv run python scripts/export_policy.py \\
    --ckpt logs/e2/ckpt_0050000.pt --out policy_astra.onnx

Verify with --verify (runs 64 random vectors through both PyTorch and ONNX;
max absolute error should be < 1e-5).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class _PolicyInferenceModule(nn.Module):
    """Thin wrapper that fixes the 'motion' interface and removes the kwarg."""

    def __init__(self, policy):
        super().__init__()
        self.encoder = policy.encoders["motion"]
        self.decoder = policy.decoder

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(goal), obs_hist)


def export(ckpt_path: str | Path, out_path: str | Path, opset: int = 17) -> dict:
    from supermimic.eval.benchmark import load_policy_from_checkpoint

    policy, cfg = load_policy_from_checkpoint(ckpt_path, device="cpu")
    pcfg = policy.cfg
    wrapper = _PolicyInferenceModule(policy).eval()

    obs_hist = torch.zeros(1, pcfg.obs_hist_dim)
    goal = torch.zeros(1, pcfg.goal_dim)

    import tempfile, onnx as _onnx

    # Export to a temp dir so external-data files don't pollute the target dir,
    # then inline the weights and write a single self-contained file.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "policy.onnx"
        torch.onnx.export(
            wrapper,
            (obs_hist, goal),
            str(tmp_path),
            input_names=["obs_hist", "goal"],
            output_names=["action"],
            dynamic_axes={
                "obs_hist": {0: "batch"},
                "goal": {0: "batch"},
                "action": {0: "batch"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
        model = _onnx.load(str(tmp_path))
        _onnx.load_external_data_for_model(model, tmp)
        _onnx.save(model, str(out_path), save_as_external_data=False)

    return {"obs_hist_dim": pcfg.obs_hist_dim, "goal_dim": pcfg.goal_dim, "action_dim": pcfg.nj, "robot": cfg.get("robot", "unknown")}


def verify(ckpt_path: str | Path, out_path: str | Path, n_vectors: int = 64, rtol: float = 1e-4, atol: float = 1e-5) -> float:
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping verification", file=sys.stderr)
        return float("nan")

    from supermimic.eval.benchmark import load_policy_from_checkpoint

    policy, _ = load_policy_from_checkpoint(ckpt_path, device="cpu")
    wrapper = _PolicyInferenceModule(policy).eval()
    pcfg = policy.cfg

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    obs_hist_np = rng.standard_normal((n_vectors, pcfg.obs_hist_dim)).astype(np.float32)
    goal_np = rng.standard_normal((n_vectors, pcfg.goal_dim)).astype(np.float32)

    with torch.no_grad():
        pt_out = wrapper(torch.from_numpy(obs_hist_np), torch.from_numpy(goal_np)).numpy()

    ort_out = sess.run(["action"], {"obs_hist": obs_hist_np, "goal": goal_np})[0]

    max_err = float(np.abs(pt_out - ort_out).max())
    ok = np.allclose(pt_out, ort_out, rtol=rtol, atol=atol)
    status = "PASS" if ok else "FAIL"
    print(f"verify [{status}]  max_abs_err={max_err:.2e}  n={n_vectors}")
    if not ok:
        sys.exit(1)
    return max_err


def main():
    p = argparse.ArgumentParser(description="Export SuperMimic policy to ONNX.")
    p.add_argument("--ckpt", required=True, help="Path to .pt checkpoint")
    p.add_argument("--out", required=True, help="Output .onnx path")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--verify", action="store_true", help="Run numerical verification after export")
    p.add_argument("--verify-n", type=int, default=64, help="Number of random test vectors")
    args = p.parse_args()

    info = export(args.ckpt, args.out, opset=args.opset)
    size_mb = Path(args.out).stat().st_size / 1e6
    print(f"Exported {args.out}  ({size_mb:.1f} MB)")
    print(f"  robot={info['robot']}  obs_hist={info['obs_hist_dim']}  goal={info['goal_dim']}  action={info['action_dim']}")

    if args.verify:
        verify(args.ckpt, args.out, n_vectors=args.verify_n)


if __name__ == "__main__":
    main()
