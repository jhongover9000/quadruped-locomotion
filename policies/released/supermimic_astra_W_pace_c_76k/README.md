# supermimic_astra_W_pace_c_76k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | W_pace_c |
| Checkpoint | ckpt_0076000.pt (iteration 76000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

W_pace_c: ED_56k -> W_pace_b (56k-72k) -> W_pace_c 72k-76k with standing-pose weight -30. Real mass 19.05 kg / COM -40 mm, real 0-40 ms delay, hard-floor contact (solref 0.005-0.01), PACE actuator with knee armature 0.015 (DR 0.01-0.04), knee friction DR 1.5-3.5 N m; rewards: ED recipe + standing pose(-30)/height(-30)/vel terms, hip tracking 0.1 rad, joint velocity tracking, action rate -0.2, torque penalty above 22 N m, foot_slip -2 (foot speed beyond the clip's). Screen (own sim): ACCEPT. 0 falls, peak force 19.0 N m, rear knee 17.9 / p99 15.7, pitch 3.8 deg, hold-still 0 mm / hips 4.2 deg / thigh-knee error 9.8 deg, after-clip hold error 5.6 deg / pitch 1.0, step lift 28 mm, avanti_02466 travel 0.87, rear/front lift 1.34, front speed 0.98x the clip.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
