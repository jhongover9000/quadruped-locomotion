# supermimic_astra_T_mass_64k

SuperMimic motion-tracking policy for Astra. Same interface as `supermimic_astra_50k` (see `policy_spec.json`: obs 420, goal 340, action 12, q0 = HOME, same action scale and PD gains).

| Field | Value |
|---|---|
| Run | T_mass |
| Checkpoint | ckpt_0064000.pt (iteration 64000) |
| ONNX | 28.6 MB, opset 17, raw physical inputs |

Diagnostic run T_mass: ED_56k fine-tuned 56k->64k with ED's recipe + real mass 19.05 kg / COM -40 mm, delay 0-5 ms (after the delay fixes), default actuator and contact. Rear/front foot clearance 0.99 (ED_56k 0.45). Not an accept: hold-still foot lift 17 mm, peak force 30 N m. Screen numbers in eval/ are from the stiff-contact, real-mass, real-delay harness.

Files: `policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz` (64 random obs/goal pairs and the ONNX actions), `eval/eval_per_clip.csv` and `eval/rollout_eval.json` (closed-loop screen, DR on, 20 ms delay).
