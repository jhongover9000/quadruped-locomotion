"""Export a SuperMimic motion-tracking checkpoint for the robot (deploy/supermimic_export.py):

    python scripts/export_supermimic.py <checkpoint.pt> --out <dir> [--robot astra]

writes <dir>/policy.onnx (input "obs" [batch, 760], output "action" [batch, 12]),
policy_spec.json (observation layout, reference window, action mapping, gains, timing,
training details), test_vectors.json (64 observations and their actions; also as
eval/test_vectors.npz with obs_hist / goal / action, the robot side's format) and
export_check.json (the checks below and the inference time on this machine).

The checkpoint is read with torch's restricted loader (weights_only). The ONNX graph is
checked against the PyTorch actor rebuilt from the weights and, when third_party/supermimic
imports, that actor against SuperMimic's own Policy class, on 512 sampled observations
(max |difference| below 1e-4).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def inference_time_ms(onnx_path: Path, obs: np.ndarray, runs: int = 300) -> dict:
    """onnxruntime, one thread, batch 1, as on the robot."""
    from quadruped_rl.deploy.export import ONNX_INPUT, ONNX_OUTPUT, onnx_session

    sess = onnx_session(onnx_path)
    x = obs[:1]
    for _ in range(20):
        sess.run([ONNX_OUTPUT], {ONNX_INPUT: x})
    t = []
    for i in range(runs):
        x = obs[i % len(obs)][None]
        t0 = time.perf_counter()
        sess.run([ONNX_OUTPUT], {ONNX_INPUT: x})
        t.append(time.perf_counter() - t0)
    t = 1e3 * np.asarray(t)
    return {"mean": float(t.mean()), "p99": float(np.percentile(t, 99)), "max": float(t.max()),
            "runs": runs, "threads": 1}


def write_test_vectors_npz(vectors: dict, path: Path, n_hist: int = 420) -> None:
    """The robot-side format (astra_robot_side/robot/astra_mimic.py, and the releases on
    hardware-interface): obs_hist [64, 420], goal [64, 340], action [64, 12], float32."""
    obs = np.asarray(vectors["obs"], np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, obs_hist=obs[:, :n_hist], goal=obs[:, n_hist:],
             action=np.asarray(vectors["action"], np.float32))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--robot", default="astra", help="configs/robots/<name>.yaml (default astra)")
    p.add_argument("--task", default="flat_velocity",
                   help="task whose action block set the action scale (default flat_velocity)")
    args = p.parse_args(argv)

    from quadruped_rl.deploy import supermimic_export as sx
    from quadruped_rl.robots.config import load_robot
    from quadruped_rl.utils.config import load_group

    ckpt = sx.load_checkpoint(args.checkpoint)
    robot = load_robot(args.robot)
    action_cfg = load_group("tasks", args.task)["action"]
    fk = sx.check_stand_height(robot, robot.base_height_nominal)
    actor = sx.SuperMimicActor.from_checkpoint(ckpt)
    print(f"checkpoint {args.checkpoint.name}: run {ckpt['config'].get('run_name')}, iteration "
          f"{ckpt.get('iteration')}, robot {ckpt['config'].get('robot')}")
    print(f"actor: {actor.num_obs} inputs (history {actor.history_dim} + goal {actor.goal_dim}) "
          f"-> {actor.num_actions}, {actor.num_parameters:,} parameters")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = sx.export_onnx(actor, out / "policy.onnx")
    spec = sx.policy_spec(ckpt, robot, action_cfg, checkpoint_path=args.checkpoint,
                          onnx_file=onnx_path.name)
    reference = sx.reference_policy(ckpt)
    if reference is None:
        print("note: third_party/supermimic did not import; checked against the rebuilt "
              "actor only")
    check = sx.verify(onnx_path, actor, spec=spec, reference=reference)
    vectors = sx.make_test_vectors(onnx_path, spec)
    check["inference_ms_this_machine"] = inference_time_ms(
        onnx_path, sx.sample_observations(spec, 64, seed=2))
    check["stand_height_fk_m"] = fk
    check["checked_against_supermimic_policy"] = reference is not None

    (out / "policy_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    (out / "test_vectors.json").write_text(json.dumps(vectors) + "\n")
    write_test_vectors_npz(vectors, out / "eval" / "test_vectors.npz")
    (out / "export_check.json").write_text(json.dumps(check, indent=2) + "\n")
    for k, v in check.items():
        print(f"  {k}: {v}")
    print(f"action scale per joint: {spec['action']['scale_per_joint'][:3]} (hip, thigh, calf)")
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB), policy_spec.json, "
          f"test_vectors.json, eval/test_vectors.npz, export_check.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
