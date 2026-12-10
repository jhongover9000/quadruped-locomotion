# supermimic_astra_W_pace_c_80k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | W_pace_c |
| Checkpoint | ckpt_0080000.pt (iteration 80000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

W_pace_c final (80k): ED_56k -> W_pace_b (56k-72k) -> W_pace_c 72k-80k with standing-pose weight -30; same recipe as W_pace_c_76k. Final screen (own sim): ACCEPT. 0 falls, peak force 19.2 N m, rear knee 18.2 / p99 15.9, pitch 3.6 deg, hold-still 0 mm / hips 4.0 deg / thigh-knee error 8.8 deg, after-clip hold error 6.4 deg / pitch 1.4, step lift 30 mm, avanti_02466 travel 0.87, rear/front lift 1.40, front speed 0.90x the clip.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
