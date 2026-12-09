# supermimic_astra_D_tight_56k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | D_tight |
| Checkpoint | ckpt_0056000.pt (iteration 56000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run D_tight (fine-tune from supermimic_astra_50k, Astra clips only: hip tracking std 0.05 rad, hip target -300, foot contact -30, static-frame foot speed -5), iteration 56000. Hold-still lift 0 mm, |hip| 2.6 deg, tilt 8.4 deg, peak 12.8 N m; clips |hip| <= 11.9 deg, 0 falls on 9 clips; gira_02472 yaw 88/102 deg at peak 24.0 N m with 0 ms > 27 N m. Peak force reaches 30 N m on both avanti clips and curva (up to 160 ms > 27 N m), so it does not meet the < 25 N m peak accept limit. Small steps: max foot lift 0-34 mm per leg.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
