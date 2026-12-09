# supermimic_astra_V_pose_60k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | V_pose |
| Checkpoint | ckpt_0060000.pt (iteration 60000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

V_pose: ED_56k fine-tuned 56k->60k with ED's recipe + real mass 19.05 kg / COM -40 mm + real 0-40 ms delay + foot_stance_vel -5, base_stance_vel -20, base_stance_pose -10, base_stance_height -30; default actuator (no PACE), default contact. Screen (own sim): end-of-hold joint error 10.3 deg (ED_56k 9.5), hold-still thigh/knee error 16.6, 0 falls, rear/front lift 0.58, peak force 30 N m. Not an accept.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
