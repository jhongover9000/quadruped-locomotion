# supermimic_astra_A_full_56k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | A_full |
| Checkpoint | ckpt_0056000.pt (iteration 56000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run A_full (fine-tune from supermimic_astra_50k, Astra clips only; hip tracking, hip-target and foot-contact reward terms), iteration 56000. Fallback candidate: passes hold-still (lift 6 mm, |hip| 4.4 deg) and every screened clip with |hip| <= 11.9 deg, 0 falls. Peak force reaches 30 N m in single control steps (p99 <= 18.5 N m, longest stretch > 27 N m: 100 ms), so it does not meet the < 25 N m peak accept limit.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
