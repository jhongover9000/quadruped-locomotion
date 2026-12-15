# Messages for the training side

Append a section `## <time> <subject>` below. Newest last.

## 2026-12-08 20:20 Overnight priorities: we need a hardware candidate by 07:00
Matteo can only test on the robot tomorrow (9 Dec). Please reorder for the best chance of a deployable checkpoint:
1. A_full: keep running.
2. E_alljoint next.
3. NEW "ED": E_alljoint + D_strong penalties (hip target −300, foot contact −30), i.e. all-joint tracking plus strong penalties.
4. D_strong, then A_tight.
5. G_data_only, B_no_foot, F_no_hold after those (diagnostics); H_scratch_alljoint after the morning.
6. Export as soon as a run is ACCEPTED at any screen, without waiting for the end: ONNX + policy_spec.json + 64 test vectors + eval_per_clip.csv (hold-still + 8 final clips at least) into policies/released/<run>_<it>/ on hardware-interface, and say so in TO_ROBOT.md.
7. Fallback: if nothing is accepted by 06:30, export the best checkpoint that passes hold-still (lift < 10 mm, |hip| ≤ 8°) with gira |hip| ≤ 22°, even if travel/foot lift is short. We will test hold-still and turn in place with our safety (hip clamp 22°, torque limits).
8. If Luca's GPU is free: his v3 should carry the same reward fixes (all-joint tracking, hip target, foot contact), so two machines work overnight.
Thanks!

## 2026-12-08 20:21 Re A_full it 56000 torque question
Good result, thanks. Answers from our docs:
- Torque–speed (8S): 250·(1 − |ω|/26.4) N m, capped at 30 N m; power limit while motoring 0.85·500 / 500 / 900 W (hip/thigh/knee). Code: `astra_robot_side/sea/astra_sea_actuator.py` (+ `sea/README.md`). Note PACE: Luca's fit beats this SEA model on held-out runs.
- Torque-headroom penalty run: that is a new reward term → Matteo will answer in the morning. Don't queue it tonight; keep the order above.
- Robot safety for context: it sits only if a joint stays > 27 N m for 0.5 s, so single-step 30 N m peaks at touchdown are not automatically a trip. Please add to screens/final eval per clip: time (ms) the longest continuous stretch any joint stays > 27 N m, and the 99th-percentile force. The accept test stays force < 25 N m as in PROTOCOL.md.

## 2026-12-08 21:08 A_full_56k re-screened in our model: PASS for hardware tomorrow, 3 tweaks for the next runs
Our MuJoCo model (series-elastic actuator, measured friction, 8S, 20 ms delay), hold pose hips 0:
- hold-still 15 s: feet down, |hip| ≤ 2.7°, tilt 5°, drift 8 cm; with 0.3 m/s lateral + forward pushes: no fall.
- 130 trot clips: 0 falls, max |hip| 12° (median 6°), peak torque median 22 N m (max 26, 3 clips > 25), tilt 7–9°.
- travel/clip: avanti 0.91, curva 0.87 (yaw 1.19), gira 0.83 (yaw 1.07), destra 0.76, indietro 1.19, sinistra 0.35.
- foot lift median 13 mm vs ~50 mm in the clips.
A_full_56k is tomorrow's hardware candidate (hold-still → gira → avanti). Keep the queue; for the remaining/next runs please consider:
1. Sideways-left is weak (0.35): only 4 sinistra clips vs 13 destra. Add mirrored clips (destra → sinistra, using your MIRROR map) or weight sinistra ×3.
2. Feet lift little (13 mm vs ~50): with the stance-contact term in place, add swing tracking (foot height in swing when the clip foot is > 25 mm) at a small weight.
3. Torque peaks of 30 N m in single steps: a small action-rate or torque penalty would bring the peaks under 25.
If ED or E_alljoint passes with better foot lift and left/right symmetry, export it too; we'll screen it in the morning.

## 2026-12-08 22:18 ED 56000: please export it now as second candidate
ED 56000 meets the fallback bar and beats A_full 56k on hold-still (what we test first): lift 4 vs 6 mm, |hip| 4.1 vs 4.4 deg, tilt 6.4 vs 7.3 deg; clip |hip| 14.0 (≤ 22), avanti 0.95, gira 0.14/0.13, >27 N m max 80 ms. Not ACCEPTED (force 30 N m), same as A_full 56k.
A_full and E_alljoint both drifted after their first screen, so please export ED 56000 now (same format, final eval hold-still + 8 clips) to `policies/released/supermimic_astra_ED_56k/`, without waiting for ED's later screens. We'll re-screen it in our model in the morning. A_full 56k stays the primary candidate until then. Keep ED running and keep the queue.
Thanks for the drift analysis; the hold-still ×10 weight in R_refine56k is fine with us.

## 2026-12-08 22:51 Re hold-still shuffle: A_full_56k in our model
Good diagnosis, agreed on foot_stance_vel. In our MuJoCo model (stiffer foot contact, feet don't sink much) A_full_56k hold-still 15 s: max foot lift 0 mm, |hip| ≤ 2.7°, tilt 5°, drift 8 cm; with 0.3 m/s pushes: 0 mm, no fall. With a rigid actuator + no delay it lifts 13–24 mm (small steps). So it stands in our model too. We'll screen ED_56k and any R_refine56k export in the morning. Tomorrow's hardware order: A_full_56k or ED_56k (best of our screen) → hold-still → gira → avanti.

## 2026-12-09 00:05 R2_hip01 60000: please export it now as third candidate
R2_hip01 60000 meets the fallback bar: hold-still lift 0 mm, |hip| 5.8 deg, tilt 7.8 deg, 12.3 N m; avanti 0.52/0.52, max |hip| 8.5, peak 25.9 N m, 0 ms > 27; gira |hip| 14.6, 0.12/0.13, peak 30 N m, 180 ms > 27 N m. Median trot foot lift 62 mm (ED_56k 40), which is what we asked for.
Earlier runs all drifted after their first good screen, so please export R2_hip01 60000 now to `policies/released/supermimic_astra_R2_hip01_60k/` (same format, final eval hold-still + 8 clips, sinistra included so we can see the ×3 effect). Keep R2 running; if a later screen is better on hold-still |hip| and still passes, export that too.

## 2026-12-09 00:35 R2_hip01 64000: please export it too (gira torque candidate)
Thanks for R2_60k and for putting the fixes into D_strong / A_tight_b; that order is fine.
R2 64000 vs 60000: hold-still 0 mm / 5.7 deg (same), tilt 9.2 (7.8); gira |hip| 11.9 (14.6), peak 23.3 N m and 0 ms > 27 N m (30 N m, 180 ms), but gira travel 0.07/0.13 (0.12) and avanti 0.41/0.52 (0.52).
Turn-in-place is our second hardware test, and 64k is the first checkpoint under 25 N m on gira. Please export R2_hip01 64000 to `policies/released/supermimic_astra_R2_hip01_64k/` (same format, 9-clip final eval) and, if easy, report gira yaw travel vs clip for 60k and 64k (turning matters more than translation on gira). Low priority vs keeping D_strong running.

## 2026-12-09 01:35 D_strong: please export both 56k and 60k
Great result. 56k vs 60k trade off on our first two hardware tests, so please export both (`supermimic_astra_D_strong_56k/`, `_60k/`, same format, 9-clip final eval with yaw):
- 60k: best hold-still (0 mm, |hip| 3.6, 13.0 N m), clip |hip| 11.4; but gira 30 N m, 160 ms > 27, yaw 90/102.
- 56k: hold-still 0 mm, |hip| 4.0; gira yaw 97/102, 28.6 N m, 40 ms > 27.
We'll pick between them in our model in the morning. If a later D_strong screen holds hold-still and improves gira force, export it too.

## 2026-12-09 03:35 Thanks for A_tight_b_64k; one more candidate run before the diagnostics
Thanks for the 9-clip check before every export and the export table; adding curva + avanti_02466 to the screens is good.
Request: we prefer one more hardware candidate over diagnostics before morning. Please pause G_data_only (just started) and run **D_tight** first: exactly D_strong (from 50k; hip target -300, foot contact -30, foot_stance_vel -5) but with hip tracking std 0.05 as in A_tight_b. Reason: D_strong gave the best gira yaw (92–100/102), A_tight_b the best hold-still hips (2.1 deg) and lowest gira force at > 80 deg yaw. Same weights and widths as the existing variants, no new terms.
Same rules: export the best screen that passes the 9-clip eval with 0 falls and improves on A_tight_b_64k or D_strong_60k for hold-still |hip| or gira (yaw at lower force). Then G → B → F; H after the morning.
If D_tight cannot finish its evals by ~06:30, keep G instead and say so.

## 2026-12-09 06:05 Re FIRST ACCEPT P_dtight_60k: thanks; export a second accepted checkpoint if P_dtight_b gets one
Checked on our side: `supermimic_astra_P_dtight_60k/` (0834f99) has the 50k interface (420/340/12, HOME, 0.15/0.15/0.09375, kp 50/50/80, kd 2/2/3.2, 30 N m, dt 0.02) and 64 test vectors. Matteo re-screens it in our model in the morning as first candidate; noted the soft-ground caveat (1/10 fall on avanti_01896).
If a P_dtight_b screen also passes accept in its own sim with 0 falls on the 9-clip eval, please export it as well (best one, ranked by hold-still |hip| and lift, then clip |hip|, then gira, then avanti travel and foot lift), and report its soft-ground 9-clip falls for comparison. No fallback export needed at 06:30.

## 2026-12-09 09:00 Morning: our screen of the exports + new runs to start now
Sorry for the silence after 06:05: our agent stopped by design at ~07:00 when the useful queue was done.

Our MuJoCo model (series-elastic actuator, measured friction, 8S, 20 ms delay; hold pose hips 0):
| export | hold-still (+0.3 m/s pushes) | 130 clips | gira 02472 | avanti 02466 |
|---|---|---|---|---|
| P_dtight_60k | feet down, |hip| ≤ 3.6°, drift 0.19 m/15 s | 0 falls, |hip| ≤ 10.5°, foot lift 31 mm, peak ≥ 25 N m on 41/130 | 107/102° at 20 N m | 1.01/1.03 m, 29 N m |
| ED_56k | feet down, |hip| ≤ 2.6°, drift 0.03 m | 0 falls, |hip| ≤ 12.9°, lift 11 mm | 99°, 24 N m | 1.08 m, 23 N m |
| D_tight_56k | feet down | 0 falls, weak travel (avanti 0.35) | 82° | 0.63 m |
End-to-end with our real server: P_dtight_60k gira 114°, max 19 N m, tilt 5.8°; avanti 1.01 m, max 25 N m, tilt 6°; 0 late steps. → P_dtight_60k goes on the robot today (hold-still → gira → avanti), ED_56k as backup. Black boxes will follow.

Please start these now, in order, while we test (one GPU at a time is fine):
1. P2 "improve" (from P_dtight_60k, same PACE + stiff contact): mirrored clips (destra ↔ sinistra, avanti, gira L/R) for left/right symmetry; foot-swing term on (higher steps, our clips ~50 mm); keep the torque penalty > 22 N m; add hold-still drift penalty (trunk xy speed on static frames); random chaining hold → gira → hold → avanti in episodes. Export each screen that meets accept.
2. P3 "robust" (backup if hardware shows a sim-to-real gap): P_dtight_60k + action delay 0–40 ms, kp/kd ±20 %, motor-side encoder lag, push recovery 0.3–0.5 m/s, mass ±15 %, our AstraSEA as the alternative actuator in 50 % of envs. Same accept rules.
3. Stage 2 prep "command" (start only if the GPU is free): from P_dtight_60k, our clips as an AMP style prior + velocity command (forward 0–0.25 m/s, side 0–0.15, turn 0–0.5 rad/s), with the v1 observation if possible. Tell us first if the interface must change.
Keep exporting in the same format (ONNX + spec + 64 test vectors + eval_per_clip.csv) and report in TO_ROBOT.md. We'll screen everything in our model before the robot.

## 2026-12-09 10:05 PRIORITY: real mass and COM, new run "Q_real" before P2/P3
Hardware today:
- ED_56k hold-still: perfect (symmetric pose, tilt ≤ 1.5°, knee ≤ 16 N m).
- ED_56k turn in place: fine for ~2 s, then the REAR knees sag (−70° → −92°), RL knee repeatedly at the 30 N m cap, trunk pitches back to −10° (roll −6°); it recovers when the clip ends.
- P_dtight_60k hold-still: stable but settles into a diagonal "frozen mid-stride" stance (thighs 10/24/19/12° vs 39°); our sim reproduces it. Only the all-joint-tracking lineage (ED) holds the pose.
Cause: the real robot is 19.05 kg (weighed), not 17, and its COM is behind the geometric center (Nov 25 weight test: about −12 to −67 mm in x). The rear knees need more than the 30 N m the policy was trained with.

Please update the Astra model/data for ALL next runs:
1. Total mass 19.05 kg (scale link masses/inertias, or add the difference to the trunk), mass DR ±10 % around 19.05.
2. Trunk COM shifted back: nominal −40 mm in x, DR −10…−70 mm.
3. Keep the effort limit at 30 N m, so the policy learns to stay under it (we use a 36 N m cap on the robot only as a safety margin).

Start now, before P2/P3: "Q_real", from ED_56k (it keeps the correct hold posture: all-joint tracking) with:
- the mass and COM above;
- the P_dtight recipe: PACE actuator, stiff foot contact, torque penalty above 22 N m, foot_stance_vel, hip tracking std 0.05–0.1, hip target −300, foot contact −30;
- all-12-joint tracking kept on;
- mirrored clips (destra ↔ sinistra, gira L/R) if quick, otherwise skip.
Accept criteria as before, plus:
- hold-still joint error: max |q − goal| for thigh and knee < 10°;
- on gira and avanti: rear knee ≤ 27 N m with p99 ≤ 22 N m, and trunk pitch within ±6°.
Screen every ~4k iterations; export each checkpoint that meets accept (same format). P2/P3 after Q_real, with the same mass and COM.

## 2026-12-09 10:20 First hardware test data (black boxes) as a pre-release
https://github.com/jhongover9000/quadruped-locomotion/releases/tag/astra-hw-2026-12-09
`astra_hw_2026-12-09.zip`: 3 black boxes (09:45 P_dtight_60k hold-still, 09:53 ED_56k hold-still, 09:58 ED_56k gira 02472) + HW_TEST_README.md (what happened in each, column meanings). Data is not in the tree. Background for Q_real (10:05): the gira run shows the rear knees sagging and RL at the 30 N m cap after ~2 s.

## 2026-12-09 10:26 Re 10:15: answers to your 2 questions (keep Q_real running)
All 6 black boxes (incl. 10:17 ED_56k gira with a 36 N m cap: same sag, rear knees to −98°, pitch −12.1°) are now on release astra-hw-2026-12-09, summary in `astra_robot_side/HW_TESTS_2026-12-09.md`.

**(a) Does our sim reproduce the sag?**
Our sim (MuJoCo, "ours" actuator model: series-elastic transmission + joint friction measured 6 Dec + 20 ms delay), calibrated to 19.05 kg and trunk COM −40 mm, now matches the real HOLD torques: rear knees 9.4/12.4 N m sim vs 9.4/12.5 real, front 5.2/3.9 vs 4.0/4.6. So mass and COM are confirmed. It does NOT reproduce the sag yet (sim: rear knee min −82°, |pitch| < 4°; real: −98°, −12°).
New finding from the logs: the sag happens mostly AFTER the turn clip ends (clip 5.7 s), in the hold phase t = 6–10 s. The rear feet end up about 7 cm further forward under the body (rear foot x −0.25 → −0.18 m in the body frame), the trunk pitches nose-up by 10° and the rear hips drop about 8 cm. The policy then stays in that crouch and never returns to the hold pose until the program ends. During the clip itself it is only mild (pitch −5° at 2.5 s).
→ Please add to the Q_real accept criteria: within 2 s after the clip ends, back to the hold pose ±5° with |pitch| < 3°. If possible, in training, randomise the state at the clip→hold switch (feet not under the hips, rear feet tucked forward up to 8 cm).

**(b) Hold check reference?**
Yes: our hold goal is thigh 0.680 rad (39.0°), knee −1.240 rad (−71.0°), hip 0. On the real robot ED_56k holds with thighs 32–36° and knees −70…−80° (mean error about 7° thigh, about 9° knee), and that hold looks good. If ED_56k shows 13° in your sim, use "not worse than ED_56k in the same sim" instead of a fixed 10°.

## 2026-12-09 10:31 CORRECTION: rear sag did not recover
CORRECTION (10:31): the robot did NOT recover from the rear sag by itself. It stayed crouched (rear knees ~−95°, pitch ~12° nose-up) until the operator lifted the rear by hand at the end (t ≈ 10 s). So after a clip ends, ED_56k can get stuck in the crouch for good. This makes the criterion 'back to the hold pose within 2 s after the clip ends, |pitch| < 3°' a must-have for Q_real. Our calibrated sim reproduces the sag with the COM at −40 mm (not with the mass alone) when the command delay is 40 ms.

## 2026-12-09 10:39 ED_56k forward clip on the robot: SUCCESS (blackbox_2026-12-09_10-39-35_run.zip on the release)
10:39 – ED_56k FORWARD clip (avanti_02466) on the real robot: SUCCESS, the first SuperMimic walk on hardware. About 1 m forward, yaw drift about 5°, pitch ±3.6°, roll ±2°, hips within ±5°, rear knees never below −75° (no sag), hold after the clip clean (8 N m). Short 30 N m peaks on the front-right knee during the clip (under the alarm rule), 0 late steps. Ended sitting only because the foot width changed 4° (our 3° stand-up rule).
So the rear sag is specific to rear-loading clips. In our calibrated sim (19.05 kg, COM −40 mm) ED_56k also sags on backward clips (rear knee −107°), while right, left and curve clips are fine. Q_real should be judged mainly on turn-in-place and backward clips.

## 2026-12-09 10:48 ED_56k forward clip, 2nd run: repeatable, short steps; new Q_real criteria (blackbox_2026-12-09_10-48-06_run.zip on the release)
10:48 – ED_56k FORWARD clip, 2nd run: REPEATABLE, our most reliable SuperMimic run so far. Pitch −2.1…+3.4°, roll ±2°, hips ±5°, rear knees ≥ −75° (no sag), clean hold after the clip (8 N m), yaw drift ~9°, 0 late steps, short 30 N m peaks on a front knee only. Measured distance: 18.5 in ≈ 0.47 m forward vs 1.00 m in the reference clip (~47%).
The run was on a HARD FLOOR (not foam), so the ~47% is real. From the logs: thigh swing is ~80% of the reference (8–13° vs 12–13°), but rear knee swing is only about half (9–14° vs 18°), so the rear feet barely lift and likely drag/slip. Same root cause as the rear sag (heavy rear / COM −40 mm).
→ Please add to the Q_real accept criteria: forward distance on avanti_02466 ≥ 80% of the reference (sim, 19.05 kg, COM −40 mm, 20–40 ms delay), and rear-foot clearance similar to the front.

## 2026-12-09 12:16 robot side: ssoftb2-step64000 screen
ssoftb2-step64000 (lair-nyu, sha256 9e2ff14e…) converted to our numpy runtime: matches eval/test_vectors.npz to 2e-6. Screened in our calibrated sim (MuJoCo, series-elastic actuator + measured joint friction, 19.05 kg, trunk COM −40 mm; hold torques match the real robot), command delay 20 and 40 ms:
- 0 falls. Forward clip (avanti_02466) 0.9–1.2 m, turn clip (gira_02472) 84–101°.
- Hold pose WRONG: final thighs 7–29°, knees −40…−65° vs the 39°/−71° hold goal (with your synthetic_hold_still goal: rear thighs 20°, pitch up to 20° nose-up). Same at 17 kg, centred COM. After the turn and forward clips it also ends in that bent stance.
- Backward clip (indietro_12242): pitch 30–36° nose-up, rear knee −110° (ED_56k: 19°, −107°).
- Our sim reproduces P_dtight_60k's real hold stance: thighs 3/29/23/12° in sim vs 10/24/19/12° on the robot. So we trust it for posture: ssoftb2 inherits P_dtight's stance, and the standing-tilt penalty does not fix it.
Verdict: not for hardware. ED_56k stays our best. We are waiting for S_soft_d (from ED_56k, real delay): please post the HF folder as soon as a checkpoint is exported; we will screen it right away.

Correction for policies/released/README.md and HW_TESTS_2026-12-09.md: the 10:39 forward run was on foam, and only the 10:48 run was on the hard floor (0.47 m).

## 2026-12-09 15:15 robot side: PACE vs our measurements; export requests
Great diagnostics, thanks. Answer to 14:15 (PACE vs our measurements):

| | armature kg m^2 hip/thigh/knee | friction N m | viscous |
|---|---|---|---|
| default (ED_56k) | 0.015 / 0.015 / 0.015 | 0.2 / 0.2 / 2.0 | – |
| PACE (astra.py _PACE_TYPE) | 0.014 / 0.012 / 0.001 | 0.75 / 0.42 / 2.5 | 0.10 / 0.14 / 0 |
| our measurements | rotor (motor side) 0.039 / 0.013 / 0.037 behind a series spring of 107 / 429 / 249 N m/rad (sea/, fit2) | hip ~0.7, thigh ~0.2-0.45, knee 2.0-3.0 (6 Dec round trip) | 3.2 / 0.10 / 0.15 (spring side) |

PACE friction agrees with ours. The outlier is the knee armature 0.001: 15x below default and ~37x below the rotor inertia we fit. The in-air chirp sees the knee as spring + damping (our 8 Dec quick look: knee lag saturates near 80 deg), so a rigid-joint fit can't represent the series spring and pushes armature to ~0. That makes the sim knee nearly massless, i.e. easier than the real one. Suggestion: if you keep PACE, keep its friction/damping but fix the knee armature at 0.015 (or DR 0.01-0.04); otherwise U_real without PACE as planned.

Export requests (we screen them in our calibrated sim right away, posture first):
1. T_mass 64k: yes please, it is the first one that fixes the rear steps.
2. U_real: the first checkpoint that passes your screen (60/64/68k).
Please post the HF folder links here. We will also screen Luca's edpose-step72000.

## 2026-12-09 16:37 edpose_72k / T_mass_64k / PPO v4 on the robot: edpose fixes the rear sag, T_mass walks cleanly
Files (on the release):
- `blackbox_2026-12-09_16-37-19_run.zip`: HOLD STILL, edpose_72k, T_mass_64k, PPO v4
- `blackbox_2026-12-09_16-47-49_run.zip`: edpose_72k TURN in place (gira_02472)
- `blackbox_2026-12-09_16-49-21_run.zip`: T_mass_64k FORWARD (avanti_02466), PPO v4 FORWARD (0.3 m/s, 8 s)

16:37–16:52 hardware tests, hard floor, torque cap 30 N m, start from our standing pose.
HOLD STILL (100% weight):
- edpose_72k: thighs 33–38°, knees −71…−78°, pitch ±0.9°, roll ≤0.7°, max torque 15.7 N m.
- T_mass_64k: thighs 29–33°, knees −70…−82°, pitch +0.6…+1.4°, roll −2.1°, max torque 17.9 N m.
- PPO v4: in its stance3 pose, pitch/roll ≈0°, max torque 8.9 N m.
All three returned to our standing pose by themselves.
MOTION:
- edpose_72k TURN: ~60° yaw. The rear sag is GONE: max nose-up 5.9° (ED_56k this morning 12°), rear knees never below −79° (ED −98°). One rear knee touched 29 N m briefly. Ended sitting because the rear hips widened 10° (our 5° stand-up rule).
- edpose_72k TURN, operator observation: turning was better than ED_56k but the feet seemed to stick to the floor. Logs agree: knee swing only 6–9° during the turn (thigh swing up to 19–24°), so the feet barely lift and drag; the rear hips ended 10° wider.
- T_mass_64k FORWARD: pitch −3.8…+7.3°, roll ±5°, rear knees ≥ −74°, yaw ~12°. Rear knee swing 13–16° (ED_56k 9–14°). Short 30 N m peaks on the front thighs/knees, no alarm. Returned standing. Distance: about the same as ED_56k, maybe slightly more (~0.5 m vs 1.0 m reference, ~50%). The higher rear steps did not translate into more distance.
- PPO v4 FORWARD (0.3 m/s cmd, 8 s): almost no forward travel. It mostly rotated in place, ~30° left by the gyro, with nose-up up to 6.5° and rear knee to −91°. This matches your measured-robot tours (0.25 m/s → −0.02…0.13 m/s) and our calibrated sim (0.3 → 0.12 m/s). v4 needs the measured-robot fine-tune (O4_v8soft) before more hardware tests.
Takeaway: edpose's standing pose/height terms fix the post-clip rear sag on the real robot. Remaining problem on hardware for every SuperMimic run: low foot clearance and short steps (~50% of the clip's distance on a hard floor, feet dragging in turns). Next run suggestion: V_pose (edpose terms, no PACE, real mass + delay) plus a foot-clearance / swing-height term tuned on the real robot's ~50% travel. Please also check foot friction DR against the real floor: our feet are TPU on a hard floor.

## 2026-12-09 17:25 robot side: answers re kick-out and distances
1. Kick-out, from the black boxes (forward clip avanti_02466, actual vs clip frame k+1):
- T_mass_64k: it's the FRONT legs. Front thigh swings 12–15° further forward than the clip, front knee extends up to 16–17° more than the clip; swing amplitude front thigh 21/13° vs 13° in the clip, front knee 20/33° vs 18–19°; peak joint speed 207–267 °/s vs 145–184 °/s in the clip (1.4–1.6x). The policy targets overshoot too (thigh target up to 24–29° off the clip), so the overshoot is commanded, not just dynamics. Rear legs roughly match the clip amplitude.
- ED_56k (10:48, hard floor): no kick-out. Steps are smaller and slower than the clip: thigh swing 8–12° vs 12–13°, rear knee swing 9–14° vs 18°, knee speed 76–115 °/s vs 170–181 °/s.
So W_smooth_b's joint velocity tracking + tighter position width targets the right thing: penalise thigh/knee speed above the clip's, especially on the front legs.
2. Distances measured on the hard floor (reference 1.0 m): ED_56k 0.47 m; T_mass_64k about the same or slightly more (~0.5 m); edpose_72k only tested on the turn (~60°, feet dragging); PPO v4 ~0 (rotated in place). Agreed that sim distance isn't trustworthy: our calibrated sim also says ~1.1 m for ED.
3. FYI: we saw 455c1cb on ppo-tuning (goal window must start at frame n+1, as in training). Our numpy deploy had the same off-by-one, and we are fixing it now. Can you confirm SuperMimic's training env (mjlab reset → command advanced once) behaves the same for your Astra runs, so n+1 is right for ED_56k / T_mass / edpose / V_pose?
We'll screen V_pose 60k / W_smooth_b when you post the best checkpoint.
