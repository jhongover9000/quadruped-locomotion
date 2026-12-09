# Retrain checklist for Luca (8 Dec 2026)

Review of `docs/specs/astra_supermimic_pace_retrain.md` (branch `supermimic-astra-pace`, commit 991a036). Good plan. We agree on training from scratch, since the world-model input width changes anyway, and on the PACE-fitted actuator, which beats our SEA on your held-out runs. Before the full 50k-iteration run, please do the items below, rerun the 3000-iteration smoke test with them on, then launch.

1. **Hold-still.** Use the CORRECTED `synthetic_hold_still`: hips 0°, thigh 0.680 rad, calf −1.240 rad, trunk 0.442 m, zero velocities, 10 s at 50 fps. Please write this in the doc.
   The "hip flexion issue" in your open items is not in 50k. It appeared in the 75k/100k fine-tune and came from the old hold-still, which had our measured STAND_JP hip offsets (−1.8 / −4.4 / +1.2 / +3.6°) while the 130 trot clips keep the hips at about 0. Full analysis: `ANSWERS_75K.md`. You can close that open item.

2. **Start state.** Use `init_state` at our real stance (thigh 0.680, calf −1.240, z 0.442), not HOME (thigh 45°, z 0.389), which the robot never uses. q0 stays HOME, so the interface does not change.

3. **The "to add" items, all before the full run:**
   - action delay 0–20 ms per episode (inference ~8 ms plus CAN; PACE saw about 0 between log and motion);
   - knee friction range 1.5–3.5 N m per episode (PACE nominal 2.5);
   - torque–speed line 250·(1−|ω|/26.4) N m (8S battery) and power limit 0.85·500/500/900 W (hip/thigh/knee) while motoring, on top of the 30 N m cap;
   - ground friction 0.3–2.5 (the spec still has 0.3–1.0);
   - foot-height reset noise 0–10 mm, plus the joint offsets you already have;
   - a hip penalty beyond ±22°; check that the MJCF hip range matches the ±26° hard stop.

4. **Compliance under load.** PACE was measured with the leg in the air. In stance, belt and reducer compliance matter, and a rigid PD has none. Please add a small randomization of joint stiffness and armature, or at least check the model against our 7 Dec trot black boxes (release `astra-data-2026-12-08`) before trusting it for stepping.

5. **State scales.** Recalibrate them on the Astra library (your step 1).

6. **Mass.** The model has 17 kg. We will send the measured value as soon as we weigh the robot. If it is not there at launch, go with 17 kg plus your mass DR.

7. **Checks during training.** Keep the step check at 20–30k iterations: the feet lift more than 15–20 mm and the trunk travels as in the clip. Add the static probe from `ANSWERS_75K.md`: a perfect stand at the hold pose, zero velocities and the hold goal must give |hip action| < 2° on every leg. If either check fails, stop and tell us rather than training longer.

8. **Deliverables when done** (same interface as 50k):
   - ONNX, `policy_spec.json`, 64 test vectors, and the clip `.npz` files exactly as used;
   - `eval_per_clip.csv` (DR on, 20 ms delay, 10 seeds): survival, max |hip| per leg, max foot lift, peak torque and speed, and final displacement and yaw against the clip;
   - the three tests: a 10 s hold from our stance; the chained turn → forward → sideways; two 0.3 m/s pushes;
   - acceptance: static probe |hip| < 2°; hold-still with all feet down (lift < 10 mm) and |hip| < 8°; clips with |hip| ≤ 22° and peak torque < 25 N m;
   - a training summary listing every sim-to-real item, on or off, with its range.

   Push them to `policies/released/` and tell us. We screen in our own model first, then on the robot: hold-still → turn in place → forward → sideways → chained.

Thanks, and go when the smoke test passes!
