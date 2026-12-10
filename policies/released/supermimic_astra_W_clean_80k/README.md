# supermimic_astra_W_clean_80k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | W_clean |
| Checkpoint | ckpt_0080000.pt (iteration 80000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

W_clean final (80k): W_pace_c's recipe in one clean run from ED_56k (56k-80k). Real mass 19.05 kg / COM -40 mm, real 0-40 ms delay, hard-floor contact (solref 0.005-0.01), PACE actuator with knee armature 0.015 (DR 0.01-0.04), knee friction DR 1.5-3.5 N m; rewards: ED recipe + standing pose(-30)/height(-30)/vel terms, hip tracking 0.1 rad, joint velocity tracking, action rate -0.2, torque penalty above 22 N m, foot_slip -2. Final screen (own sim): ACCEPT. 0 falls, peak force 19.0 N m, rear knee 19.0 / p99 16.9, pitch 3.5 deg, hold-still 0 mm / hips 3.2 deg / thigh-knee error 7.0 deg, after-clip hold 5.2 deg / pitch 1.5, step lift 33 mm, avanti_02466 travel 0.87, rear/front lift 1.32, front speed 1.05x the clip. Accepted at 60k, 72k, 76k, 80k (failed hold pose at 64k, 68k).

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
