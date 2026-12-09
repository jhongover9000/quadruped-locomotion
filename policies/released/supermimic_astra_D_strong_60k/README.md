# supermimic_astra_D_strong_60k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | D_strong |
| Checkpoint | ckpt_0060000.pt (iteration 60000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run D_strong (fine-tune from supermimic_astra_50k, Astra clips only: hip tracking std 0.1 rad, hip target -300, foot contact -30, static-frame foot speed -5), iteration 60000. Hold-still lift 0 mm, |hip| 3.6 deg, tilt 6.3 deg, peak 13.0 N m; clips |hip| <= 11.4 deg, 0 falls on 9 clips; gira_02472 yaw 92/102 deg. Peak force reaches 30 N m on 4 clips (longest stretch > 27 N m: 160 ms on gira), so it does not meet the < 25 N m peak accept limit.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
