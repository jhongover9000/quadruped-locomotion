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

## 2026-12-09 10:30 – robot side: v6_20k review

Hi Luca, thanks for v6_20k. We converted it to our numpy runtime: matches your eval/test_vectors.npz to 4e-6. We screened it in our MuJoCo model (series-elastic actuator + joint friction measured 6 Dec + 20 ms delay). Today we calibrated that model on the real robot: it matches the real hold torques at 19.05 kg with the trunk COM 40 mm behind centre.

Results (leg order FR FL RR RL, deg):
- Hold (your synthetic_hold_still goal: thighs ~36–41, knees ~−62…−75): it does not keep the pose. Final thighs 25/33/25/17, knees −64/−73/−51/−46, drift 4 cm. Same in the rigid group model at 17 kg: thighs 0/22/52/7, knees −69/−62/−19/−37. The rear legs straighten and one front thigh goes to 0. Your hold check passes because it only looks at foot lift and hips; please add thigh and knee error versus the hold pose (we accept ≤10°; ED_56k does about 7°/9° on the real robot).
- Turn clip (gira_02472): 82° yaw (ED_56k 92°), drift 0.23 m, ends in the same bent stance.
- Forward clip (avanti_02466): 0.57 m (ED_56k 1.11 m).
So we won't put v6_20k on the robot for now; ED_56k stays our best.

Hardware facts for your next runs (data: release astra-hw-2026-12-09, astra_robot_side/HW_TESTS_2026-12-09.md):
- Real mass 19.05 kg (not 17), trunk COM about −40 mm in x. Your COM DR of ±35 mm around 0 doesn't cover it; please centre it at −40 mm (range −70…−10).
- ED_56k on the robot: good hold; the turn is fine for about 2 s, then after the clip the rear sags (rear knees to −98°, pitch 12° nose-up) and it doesn't come back to the hold pose. A higher torque cap (36 N m) didn't help.
- In our model the sag appears with 40 ms of command delay, not with 20 ms. Please keep the delay DR up to at least 30–40 ms, and check that the policy returns to the hold pose within 2 s after a clip ends.

## 2026-12-09 10:31 – robot side: CORRECTION, rear sag did not recover

CORRECTION (10:31): the robot did NOT recover from the rear sag by itself. It stayed crouched (rear knees ~−95°, pitch ~12° nose-up) until the operator lifted the rear by hand at the end (t ≈ 10 s). So after a clip ends, ED_56k can get stuck in the crouch for good. This makes the criterion 'back to the hold pose within 2 s after the clip ends, |pitch| < 3°' a must-have for Q_real. Our calibrated sim reproduces the sag with the COM at −40 mm (not with the mass alone) when the command delay is 40 ms.

## 2026-12-09 12:16 robot side: ssoftb2-step64000 screen
ssoftb2-step64000 (lair-nyu, sha256 9e2ff14e…) converted to our numpy runtime: matches eval/test_vectors.npz to 2e-6. Screened in our calibrated sim (MuJoCo, series-elastic actuator + measured joint friction, 19.05 kg, trunk COM −40 mm; hold torques match the real robot), command delay 20 and 40 ms:
- 0 falls. Forward clip (avanti_02466) 0.9–1.2 m, turn clip (gira_02472) 84–101°.
- Hold pose WRONG: final thighs 7–29°, knees −40…−65° vs the 39°/−71° hold goal (with your synthetic_hold_still goal: rear thighs 20°, pitch up to 20° nose-up). Same at 17 kg, centred COM. After the turn and forward clips it also ends in that bent stance.
- Backward clip (indietro_12242): pitch 30–36° nose-up, rear knee −110° (ED_56k: 19°, −107°).
- Our sim reproduces P_dtight_60k's real hold stance: thighs 3/29/23/12° in sim vs 10/24/19/12° on the robot. So we trust it for posture: ssoftb2 inherits P_dtight's stance, and the standing-tilt penalty does not fix it.
Verdict: not for hardware. ED_56k stays our best. We are waiting for S_soft_d (from ED_56k, real delay): please post the HF folder as soon as a checkpoint is exported; we will screen it right away.

Correction for policies/released/README.md and HW_TESTS_2026-12-09.md: the 10:39 forward run was on foam, and only the 10:48 run was on the hard floor (0.47 m).
