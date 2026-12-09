# supermimic_astra_ED_56k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | ED |
| Checkpoint | ckpt_0056000.pt (iteration 56000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run ED (fine-tune from supermimic_astra_50k, Astra clips only; hip tracking, all-12-joint tracking w 0.5 std 0.3, hip target -300, foot contact -30), iteration 56000. Second fallback candidate: hold-still foot lift 4 mm, |hip| 4.1 deg, tilt 6.4 deg; every screened clip |hip| <= 14.0 deg, 0 falls. Peak force reaches 30 N m in single control steps (p99 <= 21.0 N m, longest stretch > 27 N m: 140 ms), so it does not meet the < 25 N m peak accept limit.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
