# supermimic_astra_A_tight_b_64k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | A_tight_b |
| Checkpoint | ckpt_0064000.pt (iteration 64000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run A_tight_b (fine-tune from supermimic_astra_50k via A_tight 54400: hip tracking std 0.05 rad, hip target -100, foot contact -10, static-frame foot speed -5), iteration 64000. Hold-still lift 0 mm, |hip| 2.1 deg, tilt 7.9 deg, peak 13.9 N m; clips |hip| <= 10.8 deg, 0 falls on 9 clips; gira_02472 yaw 87/102 deg at peak 27.2 N m (20 ms > 27). Peak force reaches 30 N m on avanti and curva (up to 180 ms > 27 N m), so it does not meet the < 25 N m peak accept limit. Small steps: max foot lift 5-44 mm per leg.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
