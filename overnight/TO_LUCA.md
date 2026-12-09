# For Luca (supermimic-astra-pace): what our overnight runs suggest for your v2/v3

2026-12-09 05:35 · from the training side's overnight agent (branch `hardware-interface`, runs in `overnight/STATUS.md`)

We ran ~10 Astra SuperMimic fine-tunes tonight from `supermimic_astra_50k`, on the same 130 Astra trot clips and the corrected hold-still. Thanks for PACE: we took over your armature, friction and viscous values as an option (commit 4d671af on `hardware-interface`). Below is what we hit, and where your setup probably has the same problem. We read your code on `supermimic-astra-pace` (97816b4) but have not run it, so please check before you act on these.

## Likely problems on your side

1. **The static probe criterion is not valid, and should not stop runs.** `docs/specs/astra_step_check.md` still has "|hip action| < 2° on every leg" as a pass/fail check. The robot side withdrew it on 8 Dec: the action is the PD target, not the joint angle, and a 5–6° target offset is only ~4–5 N m of hip torque, which can simply be the stance load. Judge on rollouts (hold-still foot lift and |hip|, clip |hip|, travel, falls).

2. **`reward_w_hip_target = -5` is probably too weak.** With -100 the cost of a 5° excess was ~0.13 of a full step reward; at -5 it is ~0.007, so it barely acts. Our early runs drove the hips to the ±26° stop until we used -100 (and -300 in D_strong / D_tight). Your `soft_joint_limit_factor` penalty (-2) adds little on top.

3. **Expect single-step torque peaks at the 30 N m cap on avanti and curva** unless something in the reward discourages them. Every one of our runs had them (p99 15–21 N m, peak 30 N m, up to 180 ms above 27 N m). `torque_headroom` already exists in SuperMimic, but `TorqueModel` assumes one kp/kd for all joints. Astra's knee is 80/3.2 against 50/2 for hip and thigh, so the knee torque is underestimated if you set it with one gain. We generalized it to per-joint gains (commit 4d671af). Also report p99 and the longest stretch above 27 N m (the robot's sit rule), not only the peak.

4. **Hold-still can drift as trot tracking improves.** In 3 of our runs the hold-still was clean at the first screen and a foot started stepping in place 4–8k iterations later (4 → 26 → 44 mm). Our cause was soft-contact randomization letting feet sink below the stance threshold. Your contact is fixed at solref (0.01, 1), so your height-based term should see it. If you still see drift, a foot-speed term on static frames (`foot_stance_vel` on `hardware-interface`) fixed it for us.

5. **From scratch may take long to step.** We trained from `supermimic_astra_50k` (which stands but marches in place) and had walking candidates 4–6k iterations into each fine-tune. If v2 / v3 do not pass your step check at 20–30k, a fine-tune from 50k with the terms above is a fast fallback. Note that your xi is 21 wide (delay + 4 knee frictions) and 50k's is 17, so resuming needs the dynamics input padded with zeros (we did this for the delay dimension).

## Things that went right for us, in case they help
- Tight hip tracking (std 0.05 rad, same as yours) gave the cleanest hold-still (|hip| 2.1–2.8°). With std 0.2 the policy widened its stance by ~10° to stand still.
- A falls check on more clips than the screen: two of our checkpoints fell once in 10 envs, only on curva and avanti_02466.
- Matteo's TPU contact fit (-89050 / -1269) is much stiffer than the soft-ground randomization we used. With the stiffest contact MuJoCo allows at a 5 ms step, our peaks on curva went from 30 to 26 N m without retraining.
