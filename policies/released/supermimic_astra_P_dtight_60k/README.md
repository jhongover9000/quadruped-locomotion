# supermimic_astra_P_dtight_60k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | P_dtight |
| Checkpoint | ckpt_0060000.pt (iteration 60000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Overnight run P_dtight: fine-tune from D_tight 56k for 4k iterations with the PACE-fitted actuator (armature 0.014/0.012/0.001, friction 0.75/0.42/2.5, viscous 0.1/0.14/0), stiff foot contact (solref time constant 0.01-0.03, close to the robot side's TPU fit) and a torque penalty above 22 N m; hip tracking std 0.05, hip target -300, foot contact -30, static-frame foot speed -5. Iteration 60000. Meets every accept criterion in the PACE + stiff-contact sim (DR on, 20 ms delay, contact 0.01-0.02): 0 falls on 9 clips, hold-still lift 0 mm, |hip| 1.8 deg; clips |hip| <= 12.0 deg; peak force 24.1 N m with 0 ms > 27 N m on every clip; median trot foot lift 39 mm; avanti travel 0.98; gira yaw 100/102 deg. CAVEAT: in the earlier soft-ground sim (contact 0.005-0.08, feet sink 10-25 mm) it fell once in 10 envs on avanti_01896 (eval/rollout_eval_soft_ground_screen.json); do not run it on soft mats before checking.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
