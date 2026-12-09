# supermimic_astra_R2_hip01_64k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | R2_hip01 |
| Checkpoint | ckpt_0064000.pt (iteration 64000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run R2_hip01 (fine-tune from A_full 56k: hip tracking std 0.1 rad, hip target -100, foot contact -30, static-frame foot speed -5, foot swing -10, action rate -0.3; sinistra x3, hold-still weight 10), iteration 64000. Exported at the robot side's request as a low-torque gira candidate: gira_02472 peak 23.1 N m, 0 ms > 27 N m, but it turns only 42 of the clip's 102 deg. Not ACCEPTED: peak force above 25 N m on some clips.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
