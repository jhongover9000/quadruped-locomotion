# supermimic_astra_50k

SuperMimic motion-tracking policy for the Astra quadruped, trained for 50 000 iterations.

| Field | Value |
|---|---|
| Algorithm | SuperMimic (arXiv 2610.28480) |
| Robot | astra |
| Run | 20261202_234246_astra_s0 |
| Checkpoint | ckpt_0050000.pt |
| Hardware | RTX 4090, ~17 h |
| obs_hist | float32[B, 420] |
| goal | float32[B, 340] |
| action | float32[B, 12] |

## Files

| File | Description |
|---|---|
| `policy.onnx` | Self-contained ONNX (28.6 MB, opset 17). Pass raw physical values — scaling is baked in. |
| `policy_spec.json` | Full machine-readable contract (obs/goal/action layout, PD gains, action scale). |
| `eval/benchmark.json` | Per-clip benchmark results: 156 clips, 0 failures, mean return 0.756. |

## Benchmark summary

- 156 motion clips (tencent_labrador + deepmimic_dog3d), 0 failed
- Mean norm return: **0.756** (step-weighted: 0.708)
- Tencent labrador: mean 0.783 (best: jump_006 → 0.975)
- DeepMimic dog3d: mean 0.484 (worst: trot → 0.357)

## Quick start

```python
import numpy as np, onnxruntime as ort

sess = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])
obs_hist = np.zeros((1, 420), dtype=np.float32)  # fill with real values
goal     = np.zeros((1, 340), dtype=np.float32)  # fill from motion library
action,  = sess.run(["action"], {"obs_hist": obs_hist, "goal": goal})
# q_target = q0_home + action * ACTION_SCALE
#   ACTION_SCALE: hip/thigh=0.15 rad/unit, calf=0.09375 rad/unit
#   q0_home: hip=0, thigh=0.7854, calf=-1.5708 rad
```

See `policy_spec.json` for the full obs/goal layout and `scripts/run_robot.py` for the
on-robot inference loop.
