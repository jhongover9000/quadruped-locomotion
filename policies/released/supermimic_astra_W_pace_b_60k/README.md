# supermimic_astra_W_pace_b_60k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | W_pace_b |
| Checkpoint | ckpt_0060000.pt (iteration 60000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

W_pace_b: ED_56k fine-tuned 56k->60k. Real mass 19.05 kg / COM -40 mm, real 0-40 ms delay, hard-floor contact (solref 0.005-0.01), PACE actuator with knee armature 0.015 (DR 0.01-0.04) and knee friction DR 1.5-3.5 N m; rewards: ED recipe + standing pose/height/vel terms, hip tracking 0.1 rad, joint velocity tracking, action rate -0.2, torque penalty above 22 N m, foot_slip -2 (foot speed beyond the clip's). Screen (own sim): 0 falls, peak force 21.0 N m, rear knee 18.5 / p99 16.3, pitch 3.8 deg, hold-still 0 mm / hips 3.9 deg, step lift 28 mm, avanti_02466 travel 0.83, rear/front lift 0.95; fails only hold-still thigh/knee error (15.6 deg vs < 10).

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
