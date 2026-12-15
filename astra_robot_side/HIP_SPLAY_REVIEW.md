# Hip splay review (8 Dec 2026, robot side)

## Same failure in three runs
- Kamil, fine-tune from 50k: 75k and 74k (the 74k with the corrected hold-still). In rollouts the hips sit at the ±26° stop and a rear leg is lifted 75–190 mm, hold-still included.
- Luca, from scratch with the PACE actuator: v2 at 14k. Max |hip| 26.5° (median of per-clip maxima 20°), hold-still 25°. The feet lift and the trunk travels.

The three runs differ in data, start point and actuator model, and all three fail the same way. So the cause is in the shared SuperMimic reward and task, not in the clips (the hip convention has been checked and is fine) or in the actuator model.

## Why
- **The hip is almost unobserved by the reward.** Tracking uses trunk, thigh and calf positions with a 0.15 m width. There is no joint-space hip term, and the joint-limit penalty starts only at ±22°, the stop being ±26°.
- **A wide stance pays.** Under DR (delay, friction, noise, slow actuators) a wider support polygon falls less often, so survival and return go up. Our clips are narrow: hips within ±1.5°, feet under the hips. The policy drifts to the stop because nothing stops it.
- **Why 50k was fine:** it was trained on dog mocap, where the hips move a lot. On the narrow Astra clips the gap between "track the clip" and "be stable" opens up.
- The lifted rear leg in Kamil's runs exploits the same weak tracking: body-position tracking alone tolerates it.

## Fix: apply to v3 and to the next fine-tune, the same in both setups
1. **Joint-space hip tracking term** with a tight width (~0.05 rad). Ideally joint-space tracking for all 12 joints at a modest weight.
2. **Hip-target penalty** starting at ±22°, growing up to the ±26° stop.
3. **Foot-contact term:** stance labels from the clip foot heights (foot < ~15 mm = stance); penalize a foot in the air when the clip says stance.
4. **Astra clips only** (no stand_006 or idle_004) plus the corrected hold-still.
5. **Early detection:** run `astra_step_check.py` every ~5k iterations. Stop early if hold-still max |hip| > 8°, or any foot lifts > 30 mm in hold-still, or clip max |hip| > 22°.

Drop the action-based static probe (it measures the PD target, not the joint angle). Judge on rollouts.

## Before hardware
- A checkpoint must pass hold-still (all feet down, |hip| ≤ 8°) and the clips with |hip| ≤ 22° and no lifted leg.
- Ship ONNX + `policy_spec.json` + test vectors + `eval_per_clip.csv`. We re-screen independently in our MuJoCo model before the robot.
- Turn tracking at 0.61 of the clip (v2 14k) is worth watching, after the hips.
