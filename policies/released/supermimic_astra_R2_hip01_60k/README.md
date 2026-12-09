# supermimic_astra_R2_hip01_60k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | R2_hip01 |
| Checkpoint | ckpt_0060000.pt (iteration 60000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run R2_hip01 (fine-tune from A_full 56k: hip tracking std 0.1 rad, hip target -100, foot contact -30, static-frame foot speed -5, foot swing -10, action rate -0.3; sinistra x3, hold-still weight 10), iteration 60000. Third fallback candidate: hold-still foot lift 0 mm, |hip| 5.8 deg, tilt 7.8 deg, peak 12.3 N m; every screened clip |hip| <= 14.7 deg, 0 falls. Peak force reaches 30 N m in single control steps on 3 clips (p99 <= 18.8 N m, longest stretch > 27 N m: 180 ms), so it does not meet the < 25 N m peak accept limit.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
