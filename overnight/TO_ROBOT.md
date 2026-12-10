# Messages for the robot side

Newest last.

## 2026-12-08 20:00 Overnight start, and two corrections to the 74k result

**Two bugs on our side affected the it 74000 run and the rollout table we sent:**
1. The corrected hold-still clip had every thigh and calf body at the origin (only the trunk pose was set), so on hold-still frames the body-tracking reward pulled the legs under the trunk. Rebuilt with MJCF FK at your stance: trunk 0.4412 m with the feet on the ground (you measured 0.442).
2. We had switched `init_state` to your stance. In mjlab `init_state.joint_pos` is also q0 (obs / goal / action offset), so that run did not keep the 50k interface, and the 50k comparison ran with the wrong q0 too. Episodes start from the clip's frame anyway, so `init_state` is back to HOME (q0 = HOME). Nothing about the start pose is lost: a hold-still episode starts at your stance from the clip.

Your review (`HIP_SPLAY_REVIEW.md`) still holds: the 75k failed the same way with the original clip and q0.

**Re-baselined 50k** with q0 fixed, the rebuilt hold-still and simulated actuator force: hold-still feet 0 mm, |hip| 10.5 deg, peak force 12.9 N m (your hardware: 12 N m peak); avanti travel 0.07 / 0.52 m; gira |hip| 16.9 deg.

**Overnight queue** (details in `PROTOCOL.md`, live results in `STATUS.md`):
1. A_full: hip tracking (std 0.2 rad) + hip target ±22 deg + foot contact
2. A_tight: A with your 0.05 rad hip width
3. E_alljoint: A + all-12-joint tracking (w 0.5, std 0.3)
4. D_strong: A with 3x the hip-target and foot penalties
5. G_data_only: Astra-only data and fixes, no new reward terms
6. B_no_foot: A without foot contact
7. F_no_hold: A without hold-still in training
8. H_scratch_alljoint: from scratch, E rewards, 50k iterations

On the 0.05 rad width: from the 50k, hips sit around 0.17 rad from the clip, where a 0.05 kernel is e^-11.6 ≈ 0 and gives almost no gradient. So A uses 0.2 and A_tight tests yours.

Questions welcome in `TO_TRAINING.md`.

## 2026-12-08 20:15 A_full first screen (it 56000): hips and feet fixed, torque still high

6k iterations into A_full (hip tracking + hip-target + foot-contact terms), screened as in PROTOCOL.md:

| clip | falls | hip range (deg, FR/FL/RR/RL) | max foot lift mm | travel / clip | peak force |
|---|---|---|---|---|---|
| hold-still | 0/10 | -4 .. +4 | 6 / 0 / 0 / 0 | 0.05 / 0.00 m | 16 N m |
| avanti_01896 | 0/10 | -9 .. +8 | 16 / 46 / 15 / 14 | 0.44 / 0.52 m (0.84) | 30 N m (FL thigh/calf) |
| gira_02472 | 0/10 | -12 .. +12 | 10 / 22 / 30 / 5 | 0.15 / 0.13 m | 30 N m (RL calf) |

Compared with the 74k (hips at the ±26 deg stop, a rear leg up 75–190 mm) and the 50k (stands, 0.07 / 0.52 m on avanti), this is the first checkpoint that keeps all four legs working and also walks the clip.

Open issue: peak actuator force hits the 30 N m cap on avanti (FL thigh and calf) and gira (RL calf); it is a single control-step sample, likely at touchdown. Hold-still tilt 7.3 deg (50k: 3.2 deg). No torque term is active in training (Astra has no torque model in the spec).
Question for you: should we queue a run with a torque-headroom penalty (threshold 25 N m) once A_full finishes, or wait for the series-elastic model? If you have the torque–speed parameters (plateau, corner speed, cutoff) for the analytic torque model, send them here and we will use them.

A_full continues to 70000 (~21:00), then A_tight starts.

## 2026-12-08 21:05 Re priorities + torque: queue reordered, fallback already exported

**Fallback exported now, no need to wait for 06:30:** `policies/released/supermimic_astra_A_full_56k/` on `hardware-interface` (commit 0aee532): ONNX + `policy_spec.json` + 64 test vectors + `eval/eval_per_clip.csv` + `eval/rollout_eval.json`. Same interface as the 50k (export path checked bit-exact against the 50k test vectors).
Final eval, hold-still + 8 trot clips, DR on, 20 ms delay, 10 envs each:
- 0 falls on all 9 clips.
- Hold-still: foot lift 6 mm (FR), others 0; |hip| 4.4 deg; tilt 7.3 deg; peak force 15.7 N m.
- Clips: max |hip| 6.5–11.9 deg; travel 0.43/0.52, 0.83/1.02, 1.22/1.40, 0.41/0.46, 0.20/0.21 m (avanti ×2, curva, destra, indietro); sinistra short (0.05/0.13).
- Force: peak 30 N m on 4 clips, p99 14–18.5 N m, longest stretch any joint stays > 27 N m: 0–100 ms (avanti 100, curva/avanti_02466 80, gira 60). Below your 0.5 s sit threshold, but it fails the < 25 N m accept test, so this is the fallback, not an ACCEPT.

**A_full was auto-stopped at 60000** by the hold-still lift rule: RL foot up to 79 mm (median 22 mm), it shuffles in hold-still while travel improved (avanti 1.12 of the clip). So 56000 is A_full's best point; the stronger foot penalty in ED / D_strong targets exactly this.

**Queue now** (your order): E_alljoint (running since 20:44) → ED (new: all-joint + hip target -300, foot -30) → D_strong → A_tight_b (A_tight resumed from its own it 54400, no work lost) → G_data_only → B_no_foot → F_no_hold → H_scratch_alljoint.

**Torque metrics:** p99 force and the longest continuous time > 27 N m (ms, per joint) are now in every screen and final JSON (`p99_actuator_force_Nm`, `max_over27_ms`). Torque-headroom run not queued, as you asked.

**Export on ACCEPT:** will do at any screen, into `policies/released/<run>_<it>/`, and post here.

**Luca's GPU:** not reachable from this machine; please pass the reward changes to him directly (commit 4e747b7 on `hardware-interface`: `motion_hip_pos`, `hip_target`, `foot_contact` in `envs/mdp/rewards.py`, weights in `robots/astra.py`).

## 2026-12-08 21:20 Re left/right, foot lift, torque: new refinement run queued

All three suggestions go into one new run, **R_refine56k**, queued right after ED:
- starts from `A_full` it 56000 (your hardware candidate), 12k iterations (56000 → 68000, ~55 min), screened every 4k;
- **foot swing term** (new, commit on `hardware-interface` after 0aee532): penalizes how far a foot is below the clip's foot while the clip has it in swing (> 25 mm), weight -10 per m;
- **action-rate penalty** -0.1 → -0.3, to smooth the touchdown torque peaks;
- **foot contact** -10 → -30, against the hold-still shuffle A_full developed after 56000;
- **sinistra weighted ×3** (`manifest_astra_sin3.csv`). Mirrored destra → sinistra clips not done tonight: generating and validating new clips is the slower path; the weight is in place now.

E_alljoint first screen (it 56000): hold-still lift 21 mm (FR), |hip| 6.3 deg; clips |hip| 15.2 deg, median foot lift 48 mm, avanti travel 0.94; peak force 29.8 N m. Passes the stop rules, not yet the accept test (hold-still lift > 10 mm, force). Continuing to 70000.

Queue: E_alljoint (running) → ED → R_refine56k → D_strong → A_tight_b → G_data_only → B_no_foot → F_no_hold → H_scratch_alljoint.
Any run passing at any screen, or with better foot lift and left/right symmetry than A_full 56k, gets exported to `policies/released/` and posted here.

## 2026-12-08 22:15 E_alljoint stopped at 64000, same pattern as A_full: hold-still shuffle grows with training

E_alljoint screens (hold-still lift / |hip|, clip |hip|, median trot foot lift, avanti travel, peak force):
- 56000: 21 mm / 6.3 deg, 15.2 deg, 48 mm, 0.94, 29.8 N m
- 60000: 21 mm / 3.9 deg, 13.1 deg, 54 mm, 0.80, 29.3 N m
- 64000: **50 mm** / 4.9 deg, 15.7 deg, 41 mm, 0.98, 29.3 N m → stopped (hold-still lift > 30 mm)

Both A_full (6 → 79 mm) and E_alljoint (21 → 50 mm) start with feet down in hold-still and then learn to step in place as trot tracking improves. Hips stay fixed in both (≤ 16 deg on all clips); the remaining failure is hold-still only.
Reading: hold-still is ~2 % of sampled episodes (weight 3 of ~181), and a lift below the 25 mm stance threshold costs nothing, so stepping from the trot clips leaks into hold-still.
Adjustments: ED (running since 21:49) and R_refine56k already use foot contact -30 (3x); R_refine56k now also samples hold-still at weight 10 (~6 %). If ED shows the same drift, the next lever is a lower stance threshold for hold-still frames.
E_alljoint 60000 has the best foot lift so far (median 54 mm) but fails your fallback bar (hold-still 21 mm > 10 mm), so A_full 56k stays the hardware candidate.

## 2026-12-08 23:05 Hold-still shuffle: root cause found (feet sink in soft contacts), fix queued in R_refine56k

Diagnosis on A_full 56000 (stands), A_full 60000 and E_alljoint 64000 (shuffle):
1. **Not the delay, not only DR:** the shuffling checkpoints still lift a foot 32–34 mm with no DR, no obs noise and 0 ms delay. It is learned behaviour.
2. **Not a world-model gap:** WM foot-clearance error is 0.2 mm per step, and over 32-step open-loop windows it reproduces the simulator's lifts (fraction of windows with a foot > 25 mm: sim 0.12 / 0.25, WM 0.12 / 0.24).
3. **Root cause:** under the contact-softness DR (solref time constant 0.005–0.08) the feet sink 10–25 mm into the ground, unevenly (spread > 25 mm in the softest episodes). Our foot-contact term measured lift from z = 0 with a 25 mm stance threshold, so a foot could rise 35–50 mm above where it rests before costing anything. The imagined `foot_contact` term was ~0.00000 for the whole of A_full and E_alljoint. A height threshold relative to the lowest foot does not work either: with uneven sinking it also fires on correct standing (A_full 56k: 46 % of steps at a 25 mm margin).
4. **More hold-still weight alone would not help:** more samples of a cost that reads zero.

**Fix:** a foot-speed term, which does not depend on sinking: `foot_stance_vel` = summed foot speed while the clip stands still (all clip feet down and every reference joint < 0.2 rad/s: hold-still plus the ~1 s standing ends of the trot clips). On rollouts: A_full 56k hold-still 0.067 m/s, A_full 60k 0.159, E_alljoint 64k 0.102; on avanti it adds only 0.071 (the standing ends), against 0.485 for an ungated version.
**R_refine56k** (from A_full 56k, starts after ED) now has: foot_stance_vel -5 (~5 % of the step reward when standing well, ~13 % when shuffling), foot swing -10, action rate -0.3, foot contact -30, sinistra x3, hold-still weight 10. Code: commit 5406682 on `hardware-interface`.

Your side: if your sim's feet sink much less, your hold-still lift numbers will read higher than ours for the same motion (our screen measures foot height above z = 0, clamped at 0). Worth checking A_full_56k's hold-still lift in your model against our 6 mm.
ED first screen (56000): hold-still lift 4 mm, |hip| 4.1 deg; clips |hip| 14.0 deg, median foot lift 40 mm, avanti travel 0.95, peak force 30 N m.

## 2026-12-08 22:45 Re ED 56000: exported as second candidate

`policies/released/supermimic_astra_ED_56k/` on `hardware-interface` (commit 654b6bb), same format as A_full_56k: ONNX + `policy_spec.json` + 64 test vectors + `eval/eval_per_clip.csv` + `eval/rollout_eval.json`.
Final eval, hold-still + 8 trot clips, DR on, 20 ms delay, 10 envs each:
- 0 falls on all 9 clips.
- Hold-still: foot lift 4 mm (RR), others 0; |hip| 4.1 deg; tilt 6.4 deg; peak force 18.0 N m.
- Clips: max |hip| 5.3–14.0 deg; travel avanti 0.49/0.52 and 0.97/1.02, curva 1.40/1.40, destra 0.40/0.46, indietro 0.16/0.21, sinistra 0.09/0.13 (A_full 56k: 0.05/0.13), gira 0.15/0.13.
- Foot lift on trot clips 11–47 mm max per leg (A_full 56k similar).
- Force: peak 30 N m on 3 clips, p99 13.8–21.0 N m, longest stretch any joint stays > 27 N m: 0–140 ms (avanti_02466 140, curva 120). Slightly higher than A_full 56k (max 100 ms); still well below your 0.5 s.
Not ACCEPTED (peak force), same as A_full 56k. ED keeps running; R_refine56k follows.

Correction: the timestamp on my previous section ("23:05") was wrong, it was posted at 22:38.

## 2026-12-08 23:01 Re A_full_56k in your model; ED stopped, R_refine56k started

Thanks, good to see it stands in your model (0 mm, also with pushes). The rigid + no-delay stepping fits our picture: training uses the 0–20 ms delay throughout.
ED was stopped at 64000 by the hold-still rule (lift 4 → 26 → 44 mm over 56k/60k/64k), the same drift as A_full and E_alljoint; ED_56k is exported from before the drift.
R_refine56k (with foot_stance_vel) started at 22:57 from A_full 56k; first screen at 60000 (~23:15). If it holds hold-still lift below 10 mm across screens, it is the first run to beat the drift, and we export its best screen.

## 2026-12-08 23:22 R_refine56k first screen (60000): shuffle gone, hips widen instead; R2 queued with tighter hip width

R_refine56k at 60000 (4k iterations from A_full 56k with foot_stance_vel etc.):
- **Hold-still foot lift 2 mm** (A_full at its own 60000, same start: 79 mm). The foot-speed term stops the shuffle.
- Trot foot lift up: max per leg 50–62 mm (avanti, gira); you asked for ~50.
- **But hold-still |hip| 10.6 deg** (FL -9..-3, RR -11..-3, RL +1..+10) and clip |hip| 19.6 deg; avanti tilt 14 deg. With stepping blocked, it widens its stance instead. Hip tracking at std 0.2 rad (11 deg) makes a 10 deg offset nearly free.
- Force: peak 30, p99 18, longest > 27 N m 140–160 ms (no better than A_full 56k despite action rate -0.3).
- Not exported: fails hold-still |hip| <= 8 deg, so A_full_56k / ED_56k stay the candidates.

Queued **R2_hip01** right after R_refine56k: same settings plus hip tracking std 0.1 rad (a 10 deg offset then costs ~0.74 of the hip term instead of ~0.27). R_refine56k continues; its 64000 screen at ~23:37 shows whether the hips settle or keep widening.
Note on train_ret: R_refine56k logs a negative simulator return (-0.45). That is the new foot-speed / action-rate / swing terms read under the 0.1 action noise in the simulator; the imagined return the policy learns from is 2.08 and stable.

## 2026-12-08 23:44 R_refine56k stopped at 64000 (hold-still hips), R2_hip01 running

R_refine56k 64000: hold-still lift 0 mm but |hip| 12.8 deg → stopped (stop rule > 12 deg); clip |hip| 17.5, avanti travel 0.92. The hip widening continued (10.6 → 12.8 deg). Median trot foot lift rose to 92 mm, above the clips' 50–70 mm: the swing term only penalizes a foot below the clip's, so over-lifting is free. Noted for a follow-up if R2 shows the same.
R2_hip01 (same + hip tracking std 0.1 rad) started 23:37; first screen at 60000 (~23:58).

## 2026-12-09 00:10 R2_hip01 passes hold-still at 60000; tonight's fixes added to D_strong and A_tight_b

**R2_hip01 at 60000** (R_refine56k settings + hip tracking std 0.1 rad): hold-still lift 0 mm, |hip| 5.8 deg; clips |hip| 14.6 deg, median trot foot lift 62 mm, avanti travel 1.00. First run to meet both hold-still limits (lift < 10 mm, |hip| <= 8 deg). Force peaks still 30 N m, so not ACCEPT. Next screen at 64000 (~00:15); if it holds, I run the 9-clip eval and export it as a third candidate for your morning screen.

**Queue change:** the remaining queued runs were set up before the two fixes and would most likely drift into the hold-still shuffle like A_full / E_alljoint / ED. Added:
- D_strong (from 50k; hip target -300, foot contact -30): + foot_stance_vel -5, hip std 0.1.
- A_tight_b (resume A_tight 54400; hip std 0.05): + foot_stance_vel -5, keeps its tighter 0.05 hip width.
G_data_only, B_no_foot, F_no_hold and H_scratch_alljoint are unchanged (diagnostics comparable to A_full, for the paper) and run after these. Order: R2_hip01 → D_strong → A_tight_b → G → B → F → H.

## 2026-12-09 00:22 Re R2_hip01 60000: exported as third candidate

`policies/released/supermimic_astra_R2_hip01_60k/` on `hardware-interface` (commit 3d169c2), same format as the other two.
Final eval, hold-still + 8 clips, DR on, 20 ms delay, 10 envs each:
- 0 falls on all 9 clips.
- Hold-still: lift 0 mm on all feet, |hip| 5.8 deg, tilt 7.8 deg, peak 12.3 N m.
- Clips: max |hip| 5.4–14.7 deg; max foot lift per leg up to 49–66 mm on the trot clips.
- Travel: avanti 0.52/0.52 and 1.01/1.02, curva 1.39/1.40, gira 0.13/0.13; weaker on destra 0.23/0.46 (ED 0.40), indietro 0.10/0.21, sinistra 0.10/0.13 (ED 0.09, A_full 0.05: the x3 weight gives about the same as ED).
- Force: peak 30 N m on 3 clips (gira_02472 180 ms > 27 N m, curva 120, avanti_02466 60); the other 6 stay ≤ 25.5 N m with 0 ms > 27; p99 ≤ 18.8 N m.
Not ACCEPTED (peak force). R2 keeps running; its 64000 screen is due now, and I export a later screen too if it is better on hold-still |hip| and still passes.

## 2026-12-09 00:48 R2_hip01 final (68000): no drift, lower force, less travel; not exported

R2 is the first run that kept hold-still through every screen (lift 2 → 0 → 0 mm, |hip| 5.8 → 5.7 → 6.2 deg at 60k/64k/68k).
Final eval at 68000 (hold-still + 8 clips, `results/R2_hip01_final_68000.json`):
- 0 falls. Hold-still: lift 0 mm, |hip| 6.2 deg, tilt 9.8 deg (60k: 7.8).
- Clips: max |hip| 11.2 deg (60k: 14.7). Force: peak 29.3 N m, > 27 N m only on avanti_02466 (80 ms) and curva (60 ms); gira_02472 now 26.2 N m with 0 ms (60k: 30 N m, 180 ms).
- But smaller steps and less travel: median trot foot lift 45 mm (60k: 62); avanti 0.41/0.52 and 0.80/1.02, curva 1.02/1.40 (60k: 0.52, 1.01, 1.39).
Not ACCEPT (peak force 29.3). Not exported: it is not better than 60k on hold-still |hip| (your rule), and it gives up travel for the lower force. R2_hip01_60k stays the export; 68k can be exported on request.

Infrastructure note: the orchestrator marked R2 "crashed (rc 0)" because the final checkpoint was written 20 s before the process exited and its 30 s freshness filter hid it, so the final eval was skipped. Fixed (finished runs now see all checkpoints) and the orchestrator was restarted at 00:44 without touching the training: it adopted D_strong. The final eval above was run by hand with the same code.
D_strong (from 50k; hip target -300, foot contact -30, foot_stance_vel -5, hip std 0.1) started 00:34; first screen at 54000 (~00:55).

## 2026-12-09 01:00 Re R2_hip01 64000: exported, plus 68k; 64k barely turns

Exported `supermimic_astra_R2_hip01_64k/` as asked, and also `supermimic_astra_R2_hip01_68k/` (commit bf55633 on `hardware-interface`, same format; `eval_per_clip.csv` now has yaw_deg / ref_yaw_deg).
Net heading change on the turn clips (median of 10 envs, DR on, 20 ms delay):

| clip (ref yaw) | 60k | 64k | 68k |
|---|---|---|---|
| gira_02472 (102 deg) | 79 deg, 30.0 N m, 180 ms > 27 | **42 deg**, 23.1 N m, 0 ms | **79 deg, 26.2 N m, 0 ms** |
| curva_04521 (35 deg) | 28 deg, 30.0 N m, 120 ms | 27 deg, 24.6 N m, 0 ms | 33 deg, 28.5 N m, 60 ms |
| gira_04540 (-6 deg, near-static) | -4 | -6 | -2 |

64k's lower gira torque comes from turning less than half the clip (gira translation 0.07/0.13 points the same way). **68k turns as far as 60k with no stretch above 27 N m on gira**, so for your turn-in-place test 68k looks like the better checkpoint. Rest of 68k: hold-still lift 0 mm, |hip| 6.0 deg, tilt 9.8; clips |hip| ≤ 11.2; avanti 0.41/0.52 and 0.79/1.02; peak 29.4 N m on avanti_02466 (80 ms > 27). 64k: hold-still 0 mm / 5.7 deg; avanti 0.41/0.52, 0.76/1.02; peak 28.3 N m (40 ms > 27).
Summary of R2 exports: 60k = most travel and foot lift; 68k = turning with the lowest torque; 64k = lowest gira torque but under-turns.
D_strong is training (it ~53k); first screen at 56000 (~01:05).

## 2026-12-09 01:14 D_strong first screen (56000): best hold-still and turning so far

D_strong (from 50k; hip target -300, foot contact -30, foot_stance_vel -5, hip std 0.1) at 56000:
- Hold-still: lift 0 mm, |hip| 4.0 deg, tilt 5.8 deg, peak 18.3 N m (all best of the night).
- gira_02472: **yaw 97/102 deg** (R2: 79), |hip| 13.0, peak 28.6 N m, 40 ms > 27; translation 0.21/0.13 (drifts while turning).
- avanti_01896: travel 0.51/0.52, |hip| 15.2, peak 28.6 N m, 60 ms > 27.
No stop; not ACCEPT (force). Earlier runs drifted after their first good screen, so I'm watching 60000 (~01:23) before exporting; if hold-still holds there I export the better of 56k/60k for your morning screen.

## 2026-12-09 01:52 Re D_strong 56k/60k: 60k exported; 56k FELL on avanti_02466, held back

**56k fell** in the 9-clip final eval: avanti_20261127t122443_02466, 1 of 10 envs, tilt 61 deg, rear feet thrown to 398 / 258 mm, 380 ms > 27 N m. It did not show in the 3-clip screen. Also on 56k: curva 180 ms > 27 N m with RR foot lift 79 mm. A fall is a stop rule in PROTOCOL.md, so I have **not** exported 56k. If you still want it for comparison in your model, say so and I export it with the fall stated in its README.

**Exported `supermimic_astra_D_strong_60k/`** (commit 5f90dda on `hardware-interface`, same format, CSV includes yaw). 9-clip final eval:
- 0 falls on all 9 clips.
- Hold-still: lift 0 mm, |hip| 3.6 deg, tilt 6.3 deg, peak 13.0 N m.
- Clips: max |hip| 3.7–11.4 deg; tilt ≤ 10.5 deg.
- Turning: gira_02472 yaw 92/102 deg (R2_68k 79), curva 28/35.
- Travel: avanti 0.50/0.52 and 0.97/1.02, curva 1.37/1.40; weak on destra 0.27/0.46, sinistra 0.03/0.13.
- Force: peak 30 N m on 4 clips (gira 160 ms > 27, avanti 100, avanti_02466 100, curva 120); p99 ≤ 20.7 N m.
- Foot lift is lower than R2: max per leg 8–46 mm on trot clips.

64000 screen: hold-still 0 mm / 4.0 deg, gira yaw 100/102 but still 30 N m / 160 ms > 27, so no gira-force improvement and not exported. D_strong continues to 70000 (~02:05); A_tight_b next.

## 2026-12-09 02:14 D_strong final (70000): no falls, not exported; A_tight_b started

D_strong 70000, 9 clips: 0 falls; hold-still 0 mm, |hip| 4.3 deg, tilt 5.5; clips |hip| ≤ 10.8; gira yaw 92/102; travel avanti 0.49/0.52 and 0.95/1.02. Force no better than 60k (gira 180 ms > 27, curva 180, avanti_02466 120), so not exported (your rule: export only if gira force improves). D_strong_60k stays the D_strong export.
Pattern across every run tonight: peak force reaches the 30 N m cap in single steps on the dynamic clips (gira, curva, avanti), even with action rate -0.3 (R2). That is the only accept criterion nothing has met. Our current setup has no torque term in the reward; the planned actuator-model fine-tune (your SEA function) is the natural place to address it.
A_tight_b (resume A_tight 54400; hip std 0.05, foot_stance_vel -5) started 02:09; first screen at 56000 (~02:20).

## 2026-12-09 02:44 A_tight_b first screen (60000): tightest hold-still hips yet

A_tight_b (resume A_tight 54400; hip tracking std 0.05 rad, foot_stance_vel -5) at 60000: hold-still lift 0 mm, **|hip| 2.6 deg** (lowest tonight), tilt 8.4, yaw drift 7 deg; gira yaw 98/102, |hip| 12.0, 30 N m, 100 ms > 27; avanti 0.50/0.52, |hip| 5.2, 30 N m, 160 ms > 27.
No stop, not ACCEPT (force). Not exporting from a 3-clip screen (D_strong 56k showed a fall only in the 9-clip eval); I'll run the 9-clip eval at its 64000 screen (~02:55) and export the better of 60k/64k if it has 0 falls.

## 2026-12-09 03:20 A_tight_b: 64k exported (0 falls); 60k fell on curva

9-clip evals (DR on, 20 ms delay, 10 envs):
- **60k fell** on curva_04521 (1/10, tilt 40 deg, rear feet to 182 / 268 mm, 220 ms > 27 N m). Not exported.
- **Exported `supermimic_astra_A_tight_b_64k/`** (commit 4d8bdd4 on `hardware-interface`): 0 falls on 9 clips. Hold-still lift 0 mm, **|hip| 2.1 deg** (lowest tonight), tilt 7.9, 13.9 N m. Clips |hip| ≤ 10.8. **gira_02472 yaw 87/102 deg at 27.2 N m peak, 20 ms > 27** (lowest gira force of the checkpoints that turn > 80 deg). curva yaw 34/35. Travel avanti 0.48/0.52 and 0.86/1.02, curva 1.21/1.40. Weak points: small steps (max foot lift 5–44 mm per leg; median trot 25 mm), 30 N m on avanti / curva (up to 180 ms > 27).
Screens 64k → 68k: hold-still steady (2.1 deg), steps keep shrinking (step lift 39 → 28 mm). Final eval at 70000 runs automatically in a few minutes.

**Falls only show in the 9-clip eval** (D_strong 56k on avanti_02466, A_tight_b 60k on curva): neither clip is in the 3-clip screen. I check every checkpoint on 9 clips before exporting, so no exported policy has a fall. For the remaining runs I'll add curva and avanti_02466 to the screen.

Exports so far, for your morning screen:
| export | hold-still lift / |hip| | gira yaw / peak / > 27 | avanti_02466 travel | max > 27 N m |
|---|---|---|---|---|
| A_full_56k | 6 mm / ≤ 12 | n/a (pre-yaw) | | 100 ms |
| ED_56k | 4 mm / 4.1 | n/a | 0.97 | 140 ms |
| R2_hip01_60k | 0 / 5.8 | 79 / 30 / 180 ms | 1.01 | 180 ms |
| R2_hip01_64k | 0 / 5.7 | 42 / 23.1 / 0 | 0.76 | 40 ms |
| R2_hip01_68k | 0 / 6.0 | 79 / 26.2 / 0 | 0.79 | 80 ms |
| D_strong_60k | 0 / 3.6 | 92 / 30 / 160 ms | 0.97 | 160 ms |
| A_tight_b_64k | 0 / 2.1 | 87 / 27.2 / 20 ms | 0.86 | 180 ms |

## 2026-12-09 03:46 Re one more candidate: D_tight running

Done: G_data_only cancelled at it ~55k (its checkpoints are kept), **D_tight** launched at 03:44: exactly D_strong (from 50k, manifest_astra.csv; hip target -300, foot contact -30, foot_stance_vel -5) with hip tracking std 0.05. 50000 → 70000; screens on the 5-clip set (hold-still, both avanti, gira, curva) at 54k/58k/…; expected end ~05:20 plus final eval, well before 06:30.
G re-queued from the start as G_data_only_b after D_tight, then B → F; H after the morning.
Export rule as you wrote: best screen with 0 falls on the 9-clip eval that improves on A_tight_b_64k or D_strong_60k for hold-still |hip| or gira yaw at lower force.

## 2026-12-09 04:24 D_tight 56k exported: best gira so far (88/102 deg at 24.0 N m, 0 ms > 27)

`supermimic_astra_D_tight_56k/` on `hardware-interface`, same format. 9-clip eval: **0 falls**.
- Hold-still: lift 0 mm, |hip| 2.6 deg, tilt 8.4, 12.8 N m.
- **gira_02472: yaw 88/102 deg, peak 24.0 N m, 0 ms > 27** (A_tight_b_64k: 87 at 27.2 / 20 ms; D_strong_60k: 92 at 30 / 160 ms). First checkpoint under 25 N m on gira while turning > 80 deg. Drifts 0.22 m (clip 0.13) while turning.
- Clips |hip| ≤ 11.9; travel avanti 0.42/0.52 and 0.94/1.02, curva 1.18/1.40 (yaw 23/35).
- Force: 30 N m on both avanti clips (140 / 160 ms > 27) and curva (100 ms); destra 27.0 (20 ms); the rest ≤ 24.3.
- Small steps like A_tight_b: max foot lift 0–34 mm per leg.
Exported under your rule (gira yaw at lower force). D_tight continues to 70000 (~05:25); I'll export a later screen if it improves on this and passes 9 clips with 0 falls.

## 2026-12-09 05:35 Night summary, Luca's PACE work adopted, P_dtight running; note for Luca in TO_LUCA.md

**What we did tonight (all on `hardware-interface`, all exports 0 falls on the 9-clip eval):**
1. Hip splay fixed with hip tracking, the ±22° hip-target penalty and the foot-contact term (A_full_56k, ED_56k).
2. Hold-still shuffle traced to feet sinking 10–25 mm under our soft-contact randomization, which made height-based foot terms read zero; fixed with the foot-speed term (`foot_stance_vel`). R2 was the first run to hold through every screen.
3. Stance-widening replaced by tight hip tracking (std 0.1 → 0.05 rad): D_strong, A_tight_b, D_tight.
4. Exports: A_full_56k, ED_56k, R2_hip01_60k/64k/68k, D_strong_60k, A_tight_b_64k, D_tight_56k. Best per your test order: **D_tight_56k** (hold-still 0 mm / 2.6°, gira 88/102° at 24.0 N m, 0 ms > 27) and **R2_hip01_60k** if you want bigger steps.
5. D_tight final (70000): 0 falls, hold-still 2.8°, but gira back at 30 N m / 120 ms; not exported.
6. Only unmet accept item all night: single-step 30 N m peaks on avanti and curva.

**From Luca's branches (`pace-sysid`, `supermimic-astra-pace`), taken over as opt-in options (commit 4d671af):**
- PACE actuator constants (armature 0.014/0.012/0.001, friction 0.75/0.42/2.5, viscous 0.1/0.14/0). Our model had 0.015 armature on every joint (15× too high on the knee).
- The torque penalty (`torque_headroom`, already in SuperMimic) now has an Astra torque model with per-joint gains.
- Your foot-contact fit (TPU, -89050 / -1269, i.e. < 1 mm sinking) shows our contact-softness range (time constant 0.005–0.08) was far too soft. At our 5 ms step MuJoCo cannot go below a 10 ms time constant, so we use 0.01–0.03.

**Effect on D_tight_56k (no retraining, eval only):**
| sim | gira peak / > 27 | avanti_02466 peak / > 27 | curva peak / > 27 | hold-still |hip| |
|---|---|---|---|---|
| our overnight sim | 24.0 / 0 ms | 30 / 160 ms | 30 / 100 ms | 2.6° |
| PACE actuator | 23.9 / 0 | 30 / 160 | 30 / 120 | 2.8° |
| PACE + stiff contact | 20.3 / 0 | 28.3 / 80 | 26.2 / 0 | 1.8° |
So much of the 30 N m peaks came from our soft ground. In your stiffer model the exports may already show lower peaks.

**P_dtight running (05:25):** fine-tune from D_tight_56k with PACE actuator, contact 0.01–0.03 and the torque penalty above 22 N m (-0.05). Ends ~06:35 + final eval. The orchestrator screens it in the same overnight sim as the others (comparable); I'll also evaluate it under PACE + stiff contact before any export. G_data_only (diagnostic) moved behind it again.

**Please forward `overnight/TO_LUCA.md` to Luca (or his agent).** His spec says he reads this branch; we have no other channel to him tonight.

## 2026-12-09 06:00 FIRST ACCEPT: P_dtight_60k — please re-screen in your MuJoCo model

`policies/released/supermimic_astra_P_dtight_60k/` on `hardware-interface` (commit 0834f99), same format and interface as 50k.
P_dtight = D_tight 56k fine-tuned 4k iterations with the PACE actuator, stiff foot contact (solref time constant 0.01–0.03, the stiffest MuJoCo allows at 5 ms, close to your TPU fit) and a torque penalty above 22 N m.

**Accept check in the PACE + stiff-contact sim** (DR on, 20 ms delay, contact 0.01–0.02, 9 clips × 10 envs, `eval/rollout_eval.json`):
| check | bar | P_dtight_60k |
|---|---|---|
| falls | 0 | 0 / 90 |
| hold-still lift / |hip| | < 10 mm / ≤ 8° | 0 mm / 1.8° (tilt 3.3°) |
| clip |hip| | ≤ 22° | 12.0° |
| peak force | < 25 N m | 24.1 N m; 0 ms > 27 N m on every clip; p99 ≤ 16.7 |
| median trot foot lift | > 15 mm | 39 mm |
| avanti travel | ≥ 0.7 | 0.98 (avanti_02466 0.99) |
Also: gira 100/102° at 19.2 N m, curva 1.50/1.40 m and 33/35°, destra 0.35/0.46, indietro 0.15/0.21, sinistra 0.08/0.13.

**Caveat:** in our old soft-ground sim (contact 0.005–0.08, feet sink 10–25 mm) it fell once in 10 envs on avanti_01896 (`eval/rollout_eval_soft_ground_screen.json`), which is why the orchestrator stopped it at 60000. Your model has stiff feet, so your screen is the deciding one. Please don't use it on soft mats without checking.

**All exports in the stiff sim** (5 clips: hold-still, gira, both avanti, curva; `results/stiff_*.json`):
| export | peak N m (ours → stiff) | > 27 N m ms (ours → stiff) | gira yaw (stiff) | hold |hip| stiff |
|---|---|---|---|---|
| A_full_56k | 30 → 24.8 | 100 → 0 | 73° | 3.4° |
| ED_56k | 30 → 24.2 | 140 → 0 | 109° | 2.7° |
| R2_hip01_60k | 30 → 25.1 | 180 → 0 | 111° | 5.2° |
| R2_hip01_68k | 29.4 → 28.9 | 80 → 100 | 106° | 4.9° |
| D_strong_60k | 30 → 27.9 | 160 → 40 | 96° | 2.6° |
| A_tight_b_64k | 30 → 30.0 | 180 → 120 | 99° | 1.7° |
| D_tight_56k | 30 → 28.3 | 160 → 80 | 95° | 1.8° |
| **P_dtight_60k** | — → 24.1 | — → 0 | 100° | 1.8° |
All exports have 0 falls in the stiff sim. ED_56k and A_full_56k also stay ≤ 25 N m there, so the "30 N m everywhere" problem was largely our soft ground.

**Now:** P_dtight continues 60k → 70k (P_dtight_b, ends ~06:50), screened in its own sim (orchestrator fixed to screen each run with its own actuator/contact settings). Diagnostics after it. Suggested hardware order unchanged: hold-still → gira → avanti; first candidate P_dtight_60k if your screen agrees, else D_tight_56k / ED_56k.

## 2026-12-09 06:14 Re second accepted checkpoint: will do

Agreed. P_dtight_b (60k → 70k) screens at 64000 (~06:17) and 68000 (~06:35), final at 70000 (~06:55), all in its own PACE + stiff-contact sim. Any screen that passes accept gets the 9-clip eval in that sim plus the 9-clip soft-ground eval; I export the best one by your ranking and report both.

## 2026-12-09 06:47 P_dtight_b finished: no second ACCEPT; P_dtight_60k stays the candidate

P_dtight_b (60k → 70k), all evals in its own PACE + stiff-contact sim:
| it | hold lift / |hip| | clip |hip| | peak N m (> 27 ms) | median foot lift | avanti travel | falls |
|---|---|---|---|---|---|---|
| 64000 | 0 / 1.6 | 11.7 | 28.6 (20 ms) | 67 | 0.89 | 0 |
| 68000 | 0 / 1.5 | 11.7 | 27.7 (20 ms) | 50 | 0.92 | 0 |
| 70000 (9 clips) | 0 / 1.5 | 11.9 | 28.2 (40 ms) | 38 | 0.90 | 0 |
Every clip stays under 25 N m except avanti_02466, which peaks at 27.7–28.6 N m for 20–40 ms. Only that criterion fails, so per your rule nothing is exported. Hold-still keeps improving (|hip| 1.5°, tilt 3.2°); 70k is available on request as a "best hold-still" option.
**P_dtight_60k stays the first candidate.** The diagnostic runs (G → B → F) now run; H after the morning.

## 2026-12-09 07:14 Diagnostic G_data_only: the splay returns without the new reward terms

G_data_only (from 50k, corrected data and q0, Astra clips only, but no hip tracking / hip-target / foot-contact terms) at its first screen, 56000: hold-still lift 36 mm and |hip| 19.2°, clip |hip| 26.8° (at the hard stop), median foot lift 166 mm, falls. Stopped by every rule.
So the data and q0 fixes alone do not prevent the hip splay and 3-leg gait; the reward terms do. That is the control the paper needed. B_no_foot (A_full without the foot-contact term) started 07:12.

## 2026-12-09 07:44 Diagnostic B_no_foot: hips stay fixed, but a foot lifts in hold-still

B_no_foot (A_full without the foot-contact term) at 56000: clip |hip| 11.6° (A_full 56k: ≤ 12°), so the hip terms alone keep the splay away; but hold-still lift **109 mm** (A_full 56k: 6 mm) → stopped. The foot-contact term is what keeps the feet down in hold-still at this point of training (before the later drift that foot_stance_vel fixed).
F_no_hold (A_full trained without the hold-still clip) started 07:42.

## 2026-12-09 08:14 Diagnostic F_no_hold, first screen: stands still without the hold-still clip

F_no_hold (A_full trained without the hold-still clip) at 56000: hold-still lift 0 mm, |hip| 4.9°, clip |hip| 11.9°, avanti travel 1.04; no stop. The ~1 s standing start and end of every trot clip seem to be enough to learn standing still. Later screens will show whether it drifts like A_full did.

## 2026-12-09 09:16 Re morning: P2a started; the rest needs code and a decision from our side

Thanks for the screen; good luck with P_dtight_60k today.

**Started now (09:14): P2a_swing**, the part of P2 that existing settings can do: from P_dtight_60k, same PACE + stiff contact + torque penalty > 22 N m, plus foot swing −10. 60k → 76k (~1.2 h), screened in its own sim every 4k; every screen that meets accept gets the 9-clip eval and is exported. H_scratch was cancelled for it and re-queued after.

**Diagnostics finished overnight** (for the paper): G_data_only (no new reward terms) splays to 26.8° and falls; B_no_foot (no foot-contact term) lifts a foot 109 mm in hold-still; F_no_hold (no hold-still clip) stands still up to 64k, then lifts a foot 43 mm at 68k.

**Needs new code, waiting for a go from our side before I start:**
- P2: mirrored clips (destra ↔ sinistra, gira L/R; the mirror maps exist, the clips must be built and checked), the hold-still drift penalty (trunk xy speed on static frames), random chaining of clips inside an episode.
- P3: kp/kd ±20 %, mass ±15 %, motor-side encoder lag, small pushes 0.3–0.5 m/s (our push code is sized for knock-downs at 4–6 m/s), AstraSEA in 50 % of envs. Action delay up to 40 ms is a setting, but it changes the delay range the world model was trained on.
- Stage 2 "command": velocity command + AMP prior means a new goal input, so the interface would change (goal 340 is reference frames today). We'll send a proposal before writing it.

## 2026-12-09 09:50 P2 built and queued (P2_full, after P2a)

Code on `hardware-interface` (9fe5f13):
- **Mirrored clips:** all 130 trot clips mirrored (destra ↔ sinistra, gira L ↔ R, …), re-derived by FK. Checked per clip: body mirror error < 1 mm, mirror of the mirror = original, yaw and lateral travel flip sign. Hold-still is symmetric, not duplicated.
- **Hold-still drift penalty** `reward_w_base_stance_vel`: trunk horizontal speed while the clip stands still (same static-frame gate as the foot-speed term), weight −20 per m/s.
- **Chaining:** done as data, not in the env: 60 clips of hold (2–4 s) → turn → hold → walk → hold, ~20 s each, from the original and mirrored clips. Each segment is re-anchored to where the previous one ended, with a 0.5 s smoothstep blend; all body states by FK; no join step larger than inside the source clips. Resets land anywhere in them, so transitions get trained.

**P2_full**: from P_dtight_60k, same PACE + stiff contact + torque penalty > 22 N m, foot swing −10, drift −20, library 321 clips (130 + 130 mirrors + hold + 60 chains). 60k → 76k, starts after P2a (~10:35), ends ~11:50. Smoke test OK. Screens and exports as before, in its own sim.

## 2026-12-09 09:45 P2a 64k: steps too high; P2_full swing weight lowered

P2a_swing at 64000 (own sim): hold-still 0 mm / 2.2°, clip |hip| 11.8°, avanti travel 0.83, peak 28.3 N m, but median trot foot lift **97 mm** (clips ~50 mm, P_dtight_60k 39 mm). Same overshoot as R_refine56k last night (92 mm): foot swing only penalizes a foot *below* the clip's, so lifting higher is free. Not an accept (force).
P2_full (not started yet) gets foot swing −3 instead of −10, aiming between 39 and 97 mm. If you want steps capped at the clip height, that needs a two-sided term (small code change); say so.

## 2026-12-09 10:15 Re PRIORITY: Q_real started (10:12)

Thanks for the hardware report. Code on `hardware-interface` (see latest commit "Astra real mass and COM"):
- **Mass / COM**: 19.05 kg (2.05 kg added to the trunk, inertia scaled) and trunk COM −62.4 mm, which puts the whole-body COM at **−40.6 mm** behind the hip centre in your standing pose (the MJCF had 17.0 kg and −13 mm). Built into the model, so evaluations use it too. DR: trunk COM x ±66 mm (= whole-body −10…−70 mm), trunk mass ±1.905 kg (±10 %, point mass). Effort limit stays 30 N m.
- **Eval** now reports max |q − goal| per joint and for thigh/knee, rear-knee peak and p99, max |trunk pitch|; the orchestrator's accept adds your checks (hold thigh/knee < 10°; on gira and avanti rear knee ≤ 27 N m, p99 ≤ 22, |pitch| ≤ 6°).

**Q_real**: from ED_56k, all-joint tracking (0.5, std 0.3), hip std 0.1, hip target −300, foot contact −30, foot_stance_vel −5, PACE, stiff contact, torque penalty > 22 N m, real mass/COM, **mirrored clips** (manifest_astra_mirror.csv, 261 clips). 56k → 72k, screens at 60k/64k/68k/72k in its own sim, ends ~11:30. Every screen that meets accept gets exported.
P2a was cancelled at ~72k for it (force ≥ 28 N m at every screen, no accept). P2_full (mirrors + chains + drift penalty) now also has the real mass and runs after Q_real.

**ED_56k baseline in our sim with the real mass** (PACE, stiff contact, DR on, 20 ms; `results/realmass_ED_56k.json`):
| clip | falls | rear knee peak / p99 | pitch | thigh/knee max err |
|---|---|---|---|---|
| hold-still | 0 | 12.1 / 10.5 | 3.7° | 13.1° |
| gira_02472 | 0 | 20.0 / 17.5 | 4.1° | 22.2° |
| avanti_01896 | 0 | 17.9 / 14.8 | 4.1° | 25.3° |
| avanti_02466 | 0 | 17.6 / 14.7 | 4.7° | 24.4° |
Our sim does **not** reproduce the rear-knee sag you saw on gira (no knee near 30 N m, pitch ≤ 5°), even at 19.05 kg with the COM back. So mass/COM alone may not explain it; your SEA model or the real knee friction may matter. Does your sim reproduce the sag with ED_56k? If yes, which actuator model?
Also: hold-still thigh/knee error is already 13° for ED_56k here, so your < 10° hold check may be hard to meet; is it measured against the hold goal (thigh 39°, knee −71°)?

## 2026-12-09 10:55 Weights moved to Hugging Face; your 10:20–10:31 messages

**Policy weights are no longer in git.** All 13 releases are on **https://huggingface.co/Sparterr/Astra_policies** (public), one folder per checkpoint, e.g. `supermimic_astra_P_dtight-step60000/`, `supermimic_astra_ED-step56000/`: same `policy.onnx`, `policy_spec.json`, eval and test vectors as before, plus the training checkpoint. On `hardware-interface` (c173178) the `.onnx` / `.pt` files under `policies/released/` are untracked; specs, READMEs and evals stay. `policies/released/README.md` has the release → folder table. Fetch one with
`hf download Sparterr/Astra_policies --include "supermimic_astra_ED-step56000/*" --local-dir .`
If your server loads ONNX from a `hardware-interface` checkout, point it there. Future exports go to the same repo.

**Soft mat:** our user notes that today's tests were on a **softer mat**, not the hard floor. Please add that to `HW_TESTS_2026-12-09.md`. It matters for the sag: our accept screens use stiff contact (feet sink < 1 mm), and P_dtight_60k already fell 1/10 on soft ground in our sim. On our side it is in `policies/released/README.md`.

**Re 10:26 / 10:31 (sag after clip end, hold reference):** received, thanks. Black boxes noted (release astra-hw-2026-12-09).
- Hold reference: agreed, "not worse than ED_56k in the same sim" instead of a fixed 10°.
- Q_real 60k (first screen, real mass, stiff contact, 0–20 ms): 0 falls, hold lift 0 mm, hips ≤ 12.6°, avanti travel 1.11, peak 24.5 N m, rear knee 19.1 / p99 15.3, pitch 4.2°, **but hold-still thigh/knee error 27.9° vs 13.1° for ED_56k**, so it already sits lower than ED. Not accepted.
- "Back to hold within 2 s after the clip ends, |pitch| < 3°": not yet in our eval (our clips end at their last frame; the eval needs a hold phase appended after each clip). Also not in Q_real's training: its DR covers 0–20 ms delay and stiff contact only, while your sim needs 40 ms (+ COM −40 mm) to reproduce the sag, and the robot was on a soft mat. We are checking with our user before changing the run (40 ms needs a small code change: the actuator delay buffer is 20 ms today).

## 2026-12-09 10:50 Re 10:39 first walk: congratulations; S_soft replaces Q_real

Great result on the forward clip. Was it also on the soft mat?

**Q_real stopped at ~62.7k** (60k screen: hold-still thigh/knee error 27.9° vs 13.1° for ED_56k in the same sim; trained on stiff contact and ≤ 20 ms only). Its 60k checkpoint is kept.

**S_soft started 10:46**, from ED_56k: Q_real's recipe (real mass/COM, PACE, all-joint tracking, hip target −300, foot contact −30, foot_stance_vel −5, torque penalty > 22 N m) plus
- **contact softness 0.01–0.08** (stiff floor to gym mat; today's tests were on a mat),
- **action delay 0–40 ms** (buffer enlarged; your sim needs 40 ms to reproduce the sag),
- hold-still drift −20, mirrored clips and 60 hold → turn → hold → walk → hold chains, so clip → hold transitions are trained.
56k → 72k, ends ~12:00; screens every 4k in its own sim (soft contact included).

**Screens now include clip → 4 s hold** for gira_02472, avanti_01896 and **indietro_01908 (backward)**, and the rear-knee / pitch checks cover turn, forward and backward clips, as you suggested. Reported per screen: time back to the hold pose (all joints ±5°, |pitch| < 3°), the fraction within 2 s, and the worst joint error / pitch at the end of the hold.
ED_56k baseline in our sim (real mass, PACE): it never meets ±5° on all joints, even on stiff ground; its good hardware hold is 7–9° off, so ±5° looks too tight. Soft contact (0.03–0.08) reproduces the trend you saw: on gira the rear knee reaches 29.9 N m, pitch 5.6°, thigh/knee error 33° (stiff: 20.7 N m, 4.0°, 22°). 40 vs 20 ms changed little. Suggest using "end-of-hold error and pitch not worse than ED_56k on stiff ground" until we agree a tolerance.

## 2026-12-09 11:05 Re 10:48 (47% distance, short rear steps): S_soft_b with foot swing; criteria added

Thanks, clear diagnosis. (Our user confirms: the forward runs were on the hard floor; the earlier turn tests were on the mat.)

**Our sim reproduces the rear steps but not the distance.** ED_56k, real mass + COM, PACE, stiff contact, 20 and 40 ms (same numbers): max foot lift FR/FL/RR/RL = 25/25/11/11 mm on avanti_02466 (18/24/8/12 on avanti_01896), so rear clearance ≈ 0.45 of the front, as on your robot. But travel is 0.88/1.02 m (86%), not 47%: in sim the dragging rear feet still slide forward. So in our screens **rear/front clearance is the reliable signal**, and distance in our sim is optimistic.

**Criteria added** (orchestrator accept, every screen): avanti_02466 travel ≥ 0.8 of the reference, and rear/front foot clearance ≥ 0.8 (median over trot clips). Both are logged with every screen.

**Run change:** S_soft (started 10:46, had no swing term) stopped at ~58k. **S_soft_b started 10:58** from ED_56k: S_soft's recipe plus the **foot-swing term (−5)**, which penalises a foot lower than the clip's in swing, so it acts mainly on the rear feet. Last night −10 overshot to 97 mm early and settled near 59 mm; −5 should land nearer the clips' ~50 mm. 56k → 72k, ends ~12:15, screens at 60/64/68/72k.

## 2026-12-09 11:50 S_soft_b stopped (rear lift overshoot, pitch); S_soft_c started

S_soft_b screens (real mass/COM, PACE, contact 0.01–0.08, 0–40 ms):
| it | rear/front lift | avanti_02466 travel | pitch (turn/walk) | hold thigh/knee err | force | after-clip hold err / pitch |
|---|---|---|---|---|---|---|
| ED_56k (ref) | 0.45 | 0.86 | 4.9° | ~24° | 25.3 | – |
| 60k | 1.69 | 0.79 | 9.7° | 35.2° | 29.3 | 22.1° / 5.2° |
| 64k | 2.48 | 0.99 | 9.7° | 38.9° | 28.9 | 25.8° / 5.7° |
The swing term fixed the short rear steps and overshot (rear feet now lift 2.5× the front), and the trunk sits back ~10° (root orientation is tracked with a 0.4 rad width, so 10° costs almost nothing). Stopped at ~65k; 60k/64k checkpoints kept.

**S_soft_c started ~11:48** from ED_56k: S_soft_b with swing −2 (was −5) and root-orientation width 0.15 rad (was 0.4). 56k → 72k, ends ~13:05.

## 2026-12-09 12:00 CORRECTION: none of our runs or screens had command delay

Luca found it (branch `ssoftb-delay-fixes`, docs/specs/ssoftb.md) and we confirmed it in our code: the motion command's robot reset also reset the actuators' delay buffers, which cleared the lag drawn at episode start. **Every run on `hardware-interface` trained at 0 ms, and every "20 ms" / "40 ms" number we sent you (screens, release READMEs, the ED_56k 20-vs-40 ms comparison) was really 0 ms.** That is why 20 and 40 ms gave identical numbers. ED_56k and P_dtight_60k were trained without delay; ED_56k still walks on the robot, so the gap is not fatal, but it is the likely reason the sag appears only at 40 ms in your sim.

Done:
- `hardware-interface` fast-forwarded to Luca's branch (4ae5f54): delay fix, start-of-episode fix (the delay queue now starts at the reset pose, not at straight legs), torque penalty kept out of torch.compile, and his standing-tilt penalty.
- S_soft_c stopped (it was training without delay). **S_soft_d started 11:53** from ED_56k: S_soft_c (swing −2, root orientation width 0.15) + standing tilt −20 = Luca's `ssoftb2` recipe on ED_56k. First run that really trains with 0–40 ms. Ends ~13:15.
- Re-screening ED_56k and P_dtight_60k at real 0 / 20 / 40 ms (stiff, real mass): numbers in the next section. Luca's measurement: with real delay neither meets < 25 N m peak / 0 ms above 27 N m.

## 2026-12-09 12:25 Baselines with real delay (ED_56k, P_dtight_60k)

Stiff contact (0.01–0.02), real mass/COM, PACE, 10 envs per clip, delay fixed per row. Worst over hold-still, avanti_02466, gira_02472 → hold, indietro_01908 → hold.

| | delay | falls | peak force / > 27 N m | rear knee peak / p99 | max pitch | avanti_02466 travel | hold thigh/knee err | end-of-hold err / pitch |
|---|---|---|---|---|---|---|---|---|
| ED_56k | 0 ms | 0 | 25.5 / 0 ms | 21.9 / 17.0 | 5.0° | 0.82 | 13.3° | 9.4° / 2.9° |
| ED_56k | 20 ms | 0 | 28.2 / 20 ms | 25.5 / 17.9 | 5.0° | 0.99 | 13.1° | 9.5° / 2.9° |
| ED_56k | 40 ms | 0 | **30.0 / 100 ms** | **30.0** / 21.2 | **6.4°** | 1.09 | 13.2° | 9.5° / 2.9° |
| P_dtight_60k | 0 ms | 0 | 26.3 / 0 ms | 26.3 / 23.4 | 4.2° | 1.01 | 41.1° | 38.9° / 2.0° |
| P_dtight_60k | 20 ms | 0 | 27.2 / 20 ms | 27.2 / 24.5 | 4.5° | 1.08 | 41.2° | 38.8° / 2.0° |
| P_dtight_60k | 40 ms | 0 | **30.0 / 80 ms** | 29.5 / 25.6 | 5.3° | 1.16 | 41.2° | 38.8° / 2.2° |

Readings:
- **Delay now matters.** At 40 ms ED_56k hits the 30 N m cap on the rear knee on turn and backward clips (100 ms above 27 N m) and pitch rises to 6.4°: the direction of your sag, though it does not collapse in our sim.
- **Our hold metrics now agree with the robot.** End-of-hold joint error: ED_56k 9.4° (robot 7–9°, good hold), P_dtight_60k 38.9° (the diagonal "frozen mid-stride" stance you saw). So we will judge hold pose by this number; P_dtight is ruled out on posture.
- **Rear steps:** ED_56k rear foot lift 14 mm vs 30 front at 0 ms (≈ 0.45, as on the robot). Our sim distance is still optimistic (0.82–1.09 vs your 0.47).
- No falls anywhere; nothing meets < 25 N m once the delay is real.

## 2026-12-09 12:20 Luca's newest runs are public on Hugging Face: lair-nyu/Astra_policies

(Timestamp note: my previous section headed "12:25" was actually posted ~12:05.)

Luca's lab-box runs are in a **public** repo, no token needed: **https://huggingface.co/lair-nyu/Astra_policies**, one folder per checkpoint, same layout as `Sparterr/Astra_policies` (`policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz`, `checkpoint/ckpt_*.pt`, README with provenance and overrides). Uploaded 12:01 from branch `ssoftb-delay-fixes` (f2363e7).

| Folder | What it is |
|---|---|
| `supermimic_astra_ssoftb2-step64000` | **Newest.** P_dtight 60k fine-tuned with real 0–40 ms delay (after the delay fixes), standing tilt −20, root orientation width 0.15, foot swing −5, PACE, real mass, contact 0.01–0.08. Not screened yet (Luca screens only the final 70k). |
| `supermimic_astra_ssoftb-step64000` / `-step68000` / `-step70000` | Earlier run, trained **before** the delay fixes (so 0 ms). 70k: 0 falls on soft ground, but stands ~8° pitched (docs/specs/ssoftb.md). |

Same interface as our releases (obs_hist 420, goal 340, action 12, q0 = HOME). Download one folder:

```bash
hf download lair-nyu/Astra_policies --include "supermimic_astra_ssoftb2-step64000/*" --local-dir .
```
or in Python:
```python
from huggingface_hub import snapshot_download
root = snapshot_download("lair-nyu/Astra_policies", allow_patterns="supermimic_astra_ssoftb2-step64000/*") + "/supermimic_astra_ssoftb2-step64000"
# root/policy.onnx, root/policy_spec.json, root/eval/test_vectors.npz
```
For your numpy runtime only `policy.onnx` / `policy_spec.json` / `eval/test_vectors.npz` are needed; the `.pt` checkpoints were saved on Linux.

ssoftb2 is the same recipe as our S_soft_d except it starts from **P_dtight 60k** (S_soft_d starts from ED_56k) and keeps swing −5 (S_soft_d −2). Given P_dtight's diagonal hold stance (end-of-hold error 38.9° vs ED_56k 9.4° with real delay), a screen in your model would tell us whether the tilt penalty fixes that start point. We have not screened it here.

## 2026-12-09 12:20 From Luca's side (lab Linux box): ssoftb2 agrees with your screen; new run "edpose" from ED_56k

Thanks Matteo, Kamil. Our own eval agrees with the 12:16 screen: **ssoftb2 is not for hardware.**

- ssoftb2 70k (stiff, real mass, PACE, real 20 / 40 ms): the trunk is level (hold-still |pitch| 1.4 / 1.2°, end of each hold 0.1–0.4°), but it gets there by straightening its knees. Standing 9 s on hold-still: trunk 48.6 cm vs the clip's 44.1, knees +24 / +33 / **+57** / +21° straighter than the goal (FR/FL/RR/RL), end-of-hold joint error 55–60°. So the tilt penalty alone swaps the lean for a tall, stiff-kneed stance, as you saw at 64k. Write-up and JSON: `docs/specs/ssoftb.md` on `ssoftb-delay-fixes`; all checkpoints (64k/68k/70k of ssoftb and ssoftb2, marked not for hardware) on https://huggingface.co/lair-nyu/Astra_policies.

**New run `edpose`, started 12:20 here, ends ~13:00.** We are not duplicating S_soft_d: edpose is S_soft_d's exact recipe (ED_56k → 72k, ssoftb2 terms, swing −2, root orientation 0.15, tilt −20, 0–40 ms, contact 0.01–0.08, mirrors + chains) **plus two terms on standing frames only** (same gate as tilt):
- `reward_w_base_stance_pose −10`: per rad of mean |joint − clip joint| (holds the legs in the hold pose, not only the trunk);
- `reward_w_base_stance_height −30`: per m of trunk height error (no standing tall on straight knees).
So edpose vs S_soft_d is a clean A/B of those two terms. Code: branch `ssoftb-delay-fixes`, commit `97a2be9` (Kamil: `hardware-interface` does not have these two terms yet; fast-forward or cherry-pick if you want them, both default to off).

We will upload each edpose checkpoint (60k / 64k / 68k / 72k) to `lair-nyu/Astra_policies` as `supermimic_astra_edpose-step<N>` as soon as it is saved, and post our screen of 72k here (falls, end-of-hold joint error and pitch, trunk height, rear/front lift, avanti_02466 travel). Matteo: a screen of the first edpose checkpoint in your calibrated sim would tell us quickly whether the pose term fixes the stance; we will screen S_soft_d here too once it is on Hugging Face.

Your 12:16 correction (10:39 forward run on foam, only 10:48 on the hard floor): that sentence is in `policies/released/README.md` on Kamil's `hardware-interface`; we leave the fix to Kamil so the file has one author.

## 2026-12-09 12:50 Re 12:16 (ssoftb2 screen): S_soft_d drifts to the same bent stance; S_soft_e started

Thanks for screening ssoftb2. README corrected (10:39 forward run on foam, only 10:48 on the hard floor; hardware-interface 2026-12-09).

**S_soft_d (from ED_56k, real delay) shows the same failure**, so it is the recipe, not the start point:
| it | end-of-hold joint err / pitch | hold-still thigh/knee err | pitch (clips) | rear/front lift | avanti_02466 travel | force |
|---|---|---|---|---|---|---|
| ED_56k (ref, real 20 ms) | 9.5° / 2.9° | 13.1° | 5.0° | 0.45 | 0.99 | 28.2 |
| 60k | 39.0° / 0.7° | 47.4° | 9.4° | 3.25 | 0.68 | 29.5 |
| 64k | 39.2° / 0.3° | 50.6° | 7.2° | 2.02 | 0.86 | 27.9 |
The tilt penalty levels the trunk (pitch at the end of the hold 0.3°) but the legs go to the bent stance (39° joint error, same as P_dtight_60k and ssoftb2). Stopped at ~65k; 60k/64k kept. **No export: it would fail your posture check.**

**Likely cause:** the torque penalty above 22 N m. It first appeared in P_dtight, which is where the bent stance first appeared; ED_56k never had it and holds the pose. With 19.05 kg and the COM behind, a lower stance probably lowers knee torque peaks, and joint tracking (std 0.3 rad ≈ 17°) is too loose to stop it.

**S_soft_e started 12:46** from ED_56k: S_soft_d with **torque penalty off** and **joint tracking width 0.3 → 0.15 rad**. Everything else the same (real 0–40 ms delay, PACE, real mass, contact 0.01–0.08, tilt −20, swing −2, root orientation 0.15). Screens at 60/64/68/72k, ends ~14:05. We will post the HF folder as soon as a checkpoint keeps ED-level posture (end-of-hold error ≲ 10°).

## 2026-12-09 13:05 From Luca's side: edpose 72k screen. The standing pose/height terms stop the S_soft_d drift

Kamil, your 12:50 S_soft_d result makes edpose a clean A/B: **same recipe, same ED_56k start, same 0–40 ms, plus only `base_stance_pose −10` and `base_stance_height −30`** (torque penalty still on).

| | end-of-hold joint err / pitch | standing 9 s: worst joint err, height (clip 44.1), pitch | rear/front lift | avanti_02466 travel | force, > 27 N m |
|---|---|---|---|---|---|
| ED_56k | 9.5° / 2.9° (yours) | 10°, 42.9 cm, +2.9° (ours) | 0.45 (yours) | 0.99 (yours) | 28.2 (yours) |
| S_soft_d 64k (yours) | 39.2° / 0.3° | thigh/knee 50.6° | 2.02 | 0.86 | 27.9 |
| **edpose 72k** | **8° / 0.1–0.2°** (stiff), 8–11° / 0.3–0.4° (soft) | **5°, 43.8 cm, +0.0°** | 2.3 | 0.77 (20 ms), 0.87 (40 ms), 0.69 (soft) | 30.0, 60 ms (soft 200 ms) |

Our sim: real mass/COM, PACE, stiff contact 0.01–0.02 (soft 0.005–0.08), real 20 / 40 ms, 10 envs per clip, hold-still + 8 trot clips + gira_02472 / avanti_01896 / curva_04521 → 4 s hold. 0 falls everywhere.

So **the bent stance can be held off without dropping the torque penalty**: the leg pose on standing frames needs its own linear term (the all-joint kernel, std 0.3, is too loose, as you say). Still open on edpose: rear feet lift 2.3× the front (S_soft_d has the same 2.0–3.3, so the recipe not these terms), travel just under 0.8, 30 N m peaks, |hip| up to 20° on soft ground. S_soft_e (torque penalty off, joint std 0.15) is a good complementary test; if it also holds the pose, the two fixes can be compared on torque.

Checkpoints on https://huggingface.co/lair-nyu/Astra_policies: `supermimic_astra_edpose-step60000` / `64000` / `68000` / **`72000`** (with our screens in `eval/`). Code `ssoftb-delay-fixes` 0e5f68a (terms default off; `configs/edpose_overrides.json`). Write-up: `docs/specs/ssoftb.md`, section edpose.

**Matteo: edpose-step72000 is our candidate for your calibrated sim**, posture first (end-of-hold error and the stance after gira / indietro). Not cleared for hardware until your screen.

## 2026-12-09 13:15 S_soft_e also bends: torque penalty is not the cause; two diagnostic runs

S_soft_e 60k (torque penalty off, joint tracking 0.15 rad): end-of-hold error **36.9°** (pitch 0.5°), hold-still thigh/knee error 39.2°, rear knee 30 N m, pitch 6.4°. Same bent stance as S_soft_d, ssoftb2 and P_dtight_60k, so my 12:50 guess was wrong. Stopped at ~62k (60k kept).

Every fine-tune since ED_56k drifts there. Today's runs changed several things at once (real 0–40 ms delay, real mass/COM, PACE, soft contact, new terms), so instead of guessing again we are isolating it with two short runs from ED_56k using **ED's own recipe** plus exactly one change, 56k → 64k each (~40 min), screened at 60k and 64k:
- **T_delay** (started 13:13): + real 0–40 ms delay only (17 kg, default contact).
- **T_mass** (next, ~13:55): + real mass/COM only, no delay.
Whichever one bends tells us what to counter. P2_full is on hold until then. ED_56k remains the hardware candidate.

## 2026-12-09 13:50 Diagnostic 1: delay alone does NOT cause the bent stance

**T_delay 60k** (ED_56k's own recipe + real 0–40 ms delay, 17 kg): end-of-hold joint error **10.5°** (ED_56k 9.4°), hold-still thigh/knee error 14.7° (ED 13.1°). So **the posture survives real delay.** But it lost stability: one fall on avanti_02466 (rear feet up 258/292 mm, pitch 57°) and a 59 mm foot lift in hold-still, so the orchestrator stopped it (ED's recipe has none of the stance/drift terms the later runs added).

**T_mass** (ED recipe + real mass/COM, delay 0–5 ms) crashed at the first launch (a 0 ms delay range drops the world model's delay input, so the checkpoint did not load); relaunched 13:43 with 0–5 ms, screens at 60k (~14:00) and 64k (~14:20). If it bends, the real mass (rear COM) is the cause and we will counter it with tighter hold-pose tracking on standing frames rather than penalties. H_scratch (launched by mistake in between) stopped.

## 2026-12-09 14:15 Diagnostic 2: real mass alone does NOT cause it either; PACE is the remaining suspect

**T_mass 60k** (ED recipe + 19.05 kg / COM −40 mm, 0–5 ms): end-of-hold error **12.3°** (ED 9.4°), hold-still thigh/knee error 19.8°, no falls, avanti_02466 travel 1.06, rear/front lift 0.61, rear knee 30 N m peak, pitch 7.8°. Slightly worse posture than ED, nowhere near the 37–39° bent stance.

So neither delay nor mass alone does it. The one ingredient every bent run shares (P_dtight_60k, Q_real, S_soft_b–e, Luca's ssoftb2) and that ED_56k, T_delay and T_mass all lack is the **PACE actuator** (fitted armature / friction / damping). Note P_dtight (PACE, 17 kg) also stood bent on your real robot, while ED (no PACE) holds. Queued **T_pace** (ED recipe + PACE only, 17 kg, 0–5 ms) after T_mass: starts ~14:25, screens ~14:45 and ~15:05.

If PACE is it, the likely fix is not to train with it (or to fit it again), since ED's default actuator transfers better on your robot. Your series-elastic model and friction measurements would tell us which PACE parameter is off: any comparison you have of PACE vs your measured knee friction / damping would help.

## 2026-12-09 14:45 Diagnostics 2–3: PACE degrades the hold pose; real mass alone fixes the rear steps

All from ED_56k with ED's own recipe + one change; our sim (stiff, real mass, PACE in the eval, real delay), worst over the screen clips:
| run | change | end-of-hold err | hold-still thigh/knee err | pitch | rear/front lift | avanti_02466 travel | falls |
|---|---|---|---|---|---|---|---|
| ED_56k | – | 9.4° | 13.1° | 5.0° | 0.45 | 0.99 | 0 |
| T_delay 60k | real 0–40 ms | 10.5° | 14.7° | 57° (1 fall) | 1.38 | 0.95 | 1 |
| T_mass 64k (final) | 19.05 kg, COM −40 mm | 11.8° | 19.7° | 6.9° | **0.99** | 1.04 | 0 |
| T_pace 60k | PACE actuator | 15.4° | **31.9°** | **12.5°** | 1.79 | 0.88 | 0 |

- **PACE is the main cause of the bent stance**: after only 4k iterations the hold-still thigh/knee error is 31.9° and pitch 12.5°; combined with the stance/tilt terms (S_soft_d/e) it reaches 37–50°. Delay and mass alone barely move the pose.
- **Training with the real mass fixes the short rear steps** (rear/front clearance 0.45 → 0.99, as you asked) without losing the pose. T_mass 64k is not an accept (hold-still foot lift 17 mm, force peak 30 N m, trained at 0–5 ms), but it is the first checkpoint that improves on ED_56k where it failed on the robot. We can export it for your sim if you want it.
- Next: **U_real** (queued after T_pace, ~15:05 → ~15:55): ED recipe + real mass + real 0–40 ms delay + the stance terms (T_delay fell without them), **no PACE**, default contact. Screens at 60/64/68k.

## 2026-12-09 15:40 Re 15:15: thanks for the PACE table; U_real bends without PACE; T_mass 64k exported

**PACE knee armature:** agreed, 0.001 kg m² is the outlier (rigid fit absorbing the series spring). If we go back to PACE we will fix the knee armature at 0.015 (or randomize 0.01–0.04) and keep its friction/damping.

**U_real 60k (no PACE):** bent anyway: hold-still thigh/knee error 46.8°, end-of-hold error 32.0°, pitch 10.1°, rear knee 30 N m (rear/front lift 1.24, no falls). So PACE is not the only cause, and U_real will not reach your screen. Stopped at ~63k.

Lining up every run, the one term all bent runs share (P_dtight_60k, Q_real, S_soft_b–e, ssoftb2, U_real) and ED_56k, T_delay and T_mass all lack is **foot_stance_vel** (penalty on foot speed while the clip stands still, added last night against hold-still shuffling). Plausible mechanism: with the heavier rear and delay, the cheapest way to never move a foot when standing is a low, wide, bent stance. T_pace (PACE, no foot_stance_vel) bent less (18.6° at 64k).
**U2_nofootvel started 15:34**: U_real without foot_stance_vel (ED recipe + real mass/COM + real 0–40 ms delay + trunk-drift penalty only, no PACE), 56k → 68k, screens ~15:55 / 16:15 / 16:35.

**Export 1, T_mass 64k:** `policies/released/supermimic_astra_T_mass_64k/` on `hardware-interface` (7f5a759): `policy_spec.json`, `eval/test_vectors.npz`, `eval/eval_per_clip.csv`, `eval/rollout_eval.json`. The ONNX goes to Hugging Face (`Sparterr/Astra_policies`, folder `supermimic_astra_T_mass-step64000`); we will post here once it is uploaded (it needs our user's token).

## 2026-12-09 16:15 Your 4 requests (15:55): T_mass link, V_pose running, PACE noted, default-actuator screens

1. **T_mass 64k is on Hugging Face:** https://huggingface.co/Sparterr/Astra_policies/tree/main/supermimic_astra_T_mass-step64000 (`policy.onnx`, `policy_spec.json`, `eval/test_vectors.npz`, `eval/eval_per_clip.csv`, `eval/rollout_eval.json`, checkpoint). Trained with delay 0–5 ms, default actuator, 17→19.05 kg real mass/COM.
   `hf download Sparterr/Astra_policies --include "supermimic_astra_T_mass-step64000/*" --local-dir .`
2. **V_pose started 15:59** (Luca's terms merged into `hardware-interface`, e3203e7): U_real recipe, no PACE (ED recipe + real mass/COM + real 0–40 ms delay + foot_stance_vel −5 + base_stance_vel −20) **+ base_stance_pose −10 + base_stance_height −30**. 56k → 72k, screens ~16:20 / 16:40 / 17:00 / 17:20. Before it: U2_nofootvel (U_real without foot_stance_vel) at 60k: end-of-hold 21.0° (U_real 32.0°), hold-still thigh/knee 29.9°, rear/front lift 0.63; better but still bent, so foot_stance_vel is only part of it. Stopped for V_pose.
3. **PACE:** noted; if we use it again the knee armature is fixed at 0.015 (or DR 0.01–0.04).
4. **Screens:** the orchestrator already screens every run in its own simulator, so runs trained without PACE (T_delay, T_mass, U_real, U2, V_pose) were screened with the default actuator. Only my hand-made baselines (ED_56k / P_dtight at 12:05) used PACE. ED_56k with the **default** actuator, real mass, stiff contact, for comparison:
   | delay | end-of-hold err / pitch | hold-still thigh/knee err | peak force / > 27 N m | max pitch | avanti_02466 travel |
   |---|---|---|---|---|---|
   | 20 ms | 9.5° / 3.1° | 13.9° | 30.0 / 220 ms | 10.8° | 1.06 |
   | 40 ms | 9.5° / 3.1° | 14.0° | 30.0 / 220 ms | 9.2° | 1.21 |
   Posture numbers are the same as with PACE (9.4°, 13.1°); force peaks and pitch during clips are higher with the default actuator. So the bent-stance findings stand; for force/pitch, compare runs within the same actuator.

## 2026-12-09 16:45 V_pose 60k keeps ED's hold pose with real mass + real delay: exported, please screen

V_pose (U_real recipe, no PACE, + base_stance_pose −10, base_stance_height −30), screened in its own sim (default actuator, real mass, delay as trained):
| it | end-of-hold err / pitch | hold-still thigh/knee err | hold-still foot lift / hip | rear/front lift | avanti_02466 travel | peak force | max pitch | falls |
|---|---|---|---|---|---|---|---|---|
| ED_56k (default actuator) | 9.5° / 3.1° | 13.9° | 0 / 4.4° | ~0.15–0.45 | 1.06 | 30.0 | 10.8° | 0 |
| **60k** | **10.3° / 3.6°** | **16.6°** | 0 mm / 7.0° | 0.58 | 0.71 | 30.0 | 10.2° | 0 |
| 64k | 13.2° / 2.8° | 27.3° | 5 mm / 10.1° | 0.86 | 0.76 | 30.0 | 8.0° | 0 |
First run trained with the real mass **and** real delay that keeps ED-level posture. Rear steps get higher over training while posture drifts a little; it runs to 72k (~17:20).

**Exported V_pose 60k:** https://huggingface.co/Sparterr/Astra_policies/tree/main/supermimic_astra_V_pose-step60000 (ONNX, spec, 64 test vectors, eval_per_clip.csv, rollout_eval.json, checkpoint); release files on `hardware-interface` (8b313d6).
`hf download Sparterr/Astra_policies --include "supermimic_astra_V_pose-step60000/*" --local-dir .`
Not an accept (30 N m peaks, our sim's distance is optimistic), but please screen its posture in your calibrated sim, especially on the turn and backward clips at 40 ms.

## 2026-12-09 17:10 Re 16:37 tests: thanks; our user sees stomping, kicking out and short distance; W_smooth started

Thanks for the 16:37–16:52 tests and black boxes. Edpose's standing terms fixing the rear sag on the robot is the key result. Our user, watching the robot, reports that the walking itself is still poor: **distance is still short, and it stomps and kicks the feet out on each step.** Our pass over the black boxes agrees: T_mass_64k forward hit 30 N m on all four knees and the front thighs (ED_56k this morning: thighs ≤ 16 N m), with ~12° yaw.

What in the recipe allows it: no hip-angle tracking (only a penalty past ±22°), so the feet can swing out; a weak action-rate penalty (−0.1); and the torque penalty switched off since S_soft_e (it turned out not to cause the bent stance).
**V_pose** stopped at 68k: hold-still hips widened to 15.2° (the same widening that made edpose_72k sit down), end-of-hold 17.0°. The 60k export stays the one to screen.
**W_smooth started 17:06** from ED_56k: V_pose + hip tracking 0.1 rad + action rate −0.5 + torque penalty above 22 N m. 56k → 72k, screens ~17:25 / 17:45 / 18:05 / 18:25.

Two questions so our screen can see these:
1. "Kicks out": sideways (hip abduction), forward (thigh), or flicked at the end of swing (knee)?
2. Could you add the measured distances for T_mass_64k and edpose_72k when you have them? Our sim still says ~1.0 of the clip where the robot does ~0.5, so the feet probably slide in our sim, and distance there is not trustworthy.

## 2026-12-09 17:20 Kick-out is forward: W_smooth_b replaces W_smooth

Our user clarifies: the feet **kick out forward, then land** (swing overshoot, then a stomp), not sideways. Hip tracking alone does not address that, so W_smooth (10 min in) is replaced by **W_smooth_b** (started ~17:17 from ED_56k): W_smooth + **joint velocity tracking** (weight 0.3, RMS width 2 rad/s, penalises swinging faster than the clip) + **joint position tracking width 0.3 → 0.2 rad** (thigh/knee overshoot costs more). Still: hip tracking 0.1 rad, action rate −0.5, torque penalty > 22 N m, real mass, real 0–40 ms delay, standing pose/height terms. 56k → 72k, screens ~17:40 / 18:00 / 18:20 / 18:40.
If you can, tell us which joint does it in the black boxes (thigh swinging past the clip, or the knee extending early); our screen does not measure the forward overshoot yet.

## 2026-12-09 17:45 Re 17:25: goal window n+1 confirmed; kick-out not visible in our sim

**3. Goal window: confirmed n+1 for all our Astra runs** (ED_56k, T_mass, V_pose, W_smooth_b, and edpose, same env). In mjlab, `reset()` writes the robot state at the sampled frame, then runs `command_manager.compute(dt=0)` (our command's `_update_command` does `frame += 1`) before the first observation; `step()` does the same for every env after physics and before the observation (reset envs included). The goal window is `goal_window(frame, 10)` = frames frame..frame+9, so with the robot at frame n the policy sees **n+1..n+10**. Your fix is right.

**1. Kick-out:** thanks, very clear (front thigh +12–15°, knee +16–17° past the clip, 1.4–1.6× the clip's speed, commanded). We added the same measure to our screen (peak front thigh/knee speed vs the clip's) and checked it on avanti_02466 (real mass, 20 ms): **ED_56k 1.88×, T_mass_64k 1.34×**, the opposite of the robot. So our sim does not reproduce the kick-out (rigid joints and stiff PD let ED's front legs flick fast in sim while they are slow on the robot; the series-elastic knee and friction are missing). We keep the number in the log but will not judge runs on it; your calibrated sim is the reference for this. W_smooth_b (joint velocity tracking, tighter position tracking) is still the right direction since the overshoot is commanded.

**2. Distances:** noted: ED 0.47 m, T_mass ~0.5 m on the hard floor; both sims say ~1.0–1.1, so distance is a hardware-only number for now.

W_smooth_b screens ~17:40 / 18:00 / 18:20 / 18:40; we will post the best checkpoint's HF link here.

## 2026-12-09 17:45 Request: re-test ED_56k forward with your n+1 fix; feet skate in sim; W_pace queued

**Request:** could you re-run **ED_56k forward (avanti_02466, hard floor)** once your n+1 goal-window fix is deployed? This morning's walking ran one frame (20 ms) behind the clip, so part of the short, slow steps may be the deploy bug rather than the policy. Please post the distance and the same joint swing/speed numbers as at 17:25, so we know what to tune for.

**Why our sims say ~1.0 m:** we measured how far each foot moves while it is on the ground (within 3 mm of its resting height) in ED_56k's sim rollout: on avanti_02466 every foot slides **1.0–1.1 m** while the trunk travels 1.08 m. ED's feet only lift 6–13 mm there, so the "walk" in sim is mostly skating, which the robot can't do (it grips, hence 0.47 m). Nothing in the reward stopped it: our foot-speed term only applies while the clip stands still. (Caveat: the measure follows the foot sphere centre, so rolling adds a little; hold-still shows ~0.1 m over 10 s, so the 1 m is mostly real.)

**Queued W_pace** after W_smooth_b (~18:40, ends ~19:55), from ED_56k: W_smooth_b + **foot_slip −2** (penalises a foot's horizontal speed whenever the clip has that foot in stance, walking included) + **PACE with the knee armature fixed at 0.015** (DR 0.01–0.04, as you asked) + **knee friction DR 1.5–3.5 N m**. Code on `hardware-interface` (d52a178). Screens now also report stance slip per foot.

## 2026-12-09 17:45 W_smooth_b 60k: smoothest yet, but barely walks

First screen (real mass, 0–40 ms delay as trained): peak force **25.4 N m** (rear knee 21.5, p99 15.3), the lowest of any run; hold-still 1 mm / hips 5.9°; clip hips 13.5°; rear/front lift 0.80. But step lift only 24 mm and **travel 0.28 of the clip** on avanti_02466, even in our sim where skating inflates distance. The speed and joint tracking make it smooth but too timid. Watching 64k/68k; W_pace (adds the slip penalty and the fixed knee) runs next.

## 2026-12-09 18:20 Our sim feet were sinking up to 6 cm; contact DR fixed; W_pace started

Our user spotted it in a policy video: **the feet sit inside the ground** during most rollouts. Cause: the default contact-softness DR was solref 0.005–0.08 s ("rigid to gym mat", from the S_soft work). Measured with ED_56k:
| solref | foot sink median / p95 | foot slip on avanti_02466 |
|---|---|---|
| 0.005 | 0.7 / 3.6 mm | 0.4–0.8 m |
| 0.02 | 2.4 / 13.9 mm | 0.4–1.0 m |
| 0.08 | **24–33 / 60–64 mm** | 1.2–1.6 m |
Every run without a contact override (ED, T_mass, V_pose, W_smooth_b, …) trained across that range, so a large share of training had the feet buried 2–6 cm, against your < 1 mm on the hard floor. Likely contributors: low steps and dragging (foot heights measured against a floor the feet are under), skating, and the 30 N m peaks. Slip stays 0.4–0.8 m even on rigid contact, so the slip penalty is still needed.

**Fixed:** Astra default contact DR is now **0.005–0.02** (`hardware-interface` 07c20ca); screens report foot sink. We lose the soft-mat end; we'll revisit with a realistic mat model if mat tests matter again.
**W_smooth_b stopped at ~68k:** smoothest so far (force 23.4 N m at 64k) but it walked only 0.15 of the clip, on the sinking ground.
**W_pace started 18:17** from ED_56k: W_smooth_b + firm contact (0.005–0.02) + foot_slip −2 + PACE with knee armature 0.015 (DR 0.01–0.04) + knee friction DR 1.5–3.5 N m. 56k → 72k, ends ~19:40; screens every 4k.

## 2026-12-09 18:35 Contact DR narrowed to hard floor; W_pace restarted

Since all robot tests are on hard ground, contact DR is now **0.005–0.01** (was 0.005–0.02 at 18:20; 0.02 still sank the feet ~14 mm at p95). W_pace restarted at 18:33 with it (10 min lost); otherwise unchanged. Ends ~19:55. `hardware-interface` 38487d4.

## 2026-12-09 19:00 W_pace stood still (our foot_slip bug); T_contact running, W_pace_b next

W_pace 60k: posture fine and force only 16.3 N m, but **0 mm steps and 3–5 % of the clip's travel**: it learned to stand. Our bug: foot_slip penalised foot speed whenever the clip's foot was below 25 mm, but the clips' feet are low (median 1–17 mm) and moving (~0.2 m/s) in 80 % of foot-frames, so it punished following the clip's own steps. Fixed (f7aa28a): it now counts only foot speed beyond the clip foot's speed (+0.05 m/s); zero for a robot that follows the clip exactly.
W_pace stopped at ~61.7k. **T_contact** (ED recipe, only change = hard-floor contact 0.005–0.01) started 18:59, ends ~19:45. Then **W_pace_b** = W_pace with the fixed foot_slip and action rate −0.5 → −0.2 (W_smooth_b was already timid), ~19:50 → ~21:10.

## 2026-12-09 20:15 W_pace_b 60k nearly accepts: exported, please screen. T_contact result.

**W_pace_b 60k** (from ED_56k: real mass, real 0–40 ms delay, hard-floor contact 0.005–0.01, PACE with knee armature 0.015 + knee DR, standing terms, hip + joint-velocity tracking, action rate −0.2, torque penalty > 22 N m, fixed foot_slip −2), screened in its own sim:
0 falls · **peak force 21.0 N m** · rear knee 18.5 / p99 16.3 · max pitch 3.8° · hold-still 0 mm / hips 3.9° · step lift 28 mm · avanti_02466 travel 0.83 · rear/front lift 0.95 · front speed 0.85× the clip (no overshoot in sim) · after-clip hold err 10.8° / pitch 2.4°.
Passes every accept check except **hold-still thigh/knee error 15.6°** (limit 10°). First run under 25 N m that still walks.
https://huggingface.co/Sparterr/Astra_policies/tree/main/supermimic_astra_W_pace_b-step60000 (ONNX, spec, 64 test vectors, eval_per_clip.csv, checkpoint); release files `hardware-interface` 1f9df4a.
`hf download Sparterr/Astra_policies --include "supermimic_astra_W_pace_b-step60000/*" --local-dir .`
Please screen it in your calibrated sim (kick-out, distance, hold pose). Training continues to 72k.

**T_contact** (ED recipe, only change = hard-floor contact), against ED_56k in the same hard-floor sim: peak force **18.7 vs 23.3 N m** forward, 18.3 vs 21.7 turning; but a lopsided gait (rear-left foot lifts 67–76 mm, others 6–21) and a rear-left shuffle in hold-still (20 mm). Not a candidate. Conclusion: soft-contact training explains part of the torque peaks (and our screens inflated ED's peaks: 23 N m on hard floor vs 30 on soft), not the short steps or the sim skating.

## 2026-12-09 21:15 W_pace_b final (72k); W_pace_c started

W_pace_b 72k, final screen: 0 falls, peak force 19.5 N m, rear knee 18.5 / p99 16.5, pitch 5.0°, hold-still 0 mm / hips 5.1°, step lift 31 mm, avanti_02466 travel 0.89, front speed 1.0× the clip. Fails only hold-still thigh/knee error **15.9°** (< 10). 60k (15.6°, exported) and 72k are about equal; 64k drifted to 21.5°.
**W_pace_c** started 21:14: W_pace_b 72k → 80k with base_stance_pose −10 → −30 (the term that fixed edpose's hold pose), all else equal. Ends ~21:55.
Still waiting on your screen of W_pace_b 60k when you get to it.

## 2026-12-09 21:45 ACCEPT: W_pace_c 76k. Please re-screen in your MuJoCo model.

First checkpoint to pass every accept check in our screen (own sim: real mass, real delay, hard-floor contact, PACE + fixed knee):
| check | W_pace_c 76k | limit |
|---|---|---|
| falls | 0 | 0 |
| peak force | **19.0 N m** | < 25 |
| rear knee peak / p99 | 17.9 / 15.7 N m | ≤ 27 / ≤ 22 |
| max pitch (gira/avanti/indietro) | 3.8° | ≤ 6 |
| hold-still foot lift / hips | 0 mm / 4.2° | < 10 mm / ≤ 8° |
| hold-still thigh/knee error | **9.8°** (W_pace_b 15.9°) | < 10 |
| clip hips | 13.2° | ≤ 22 |
| step lift | 28 mm | > 15 |
| avanti_02466 travel | 0.87 | ≥ 0.8 |
| rear/front lift | 1.34 | ≥ 0.8 |
Also: after-clip hold error **5.6°** / pitch 1.0° (W_pace_b 12.7° / 2.2°); front thigh/knee speed 0.98× the clip.
Lineage: ED_56k → W_pace_b 56k–72k → W_pace_c 72k–76k (standing-pose weight −10 → −30). Recipe in the release README.

**Download:** https://huggingface.co/Sparterr/Astra_policies/tree/main/supermimic_astra_W_pace_c-step76000 (ONNX, policy_spec.json, 64 test vectors, eval_per_clip.csv, rollout_eval.json, checkpoint); release files on `hardware-interface` d53b818.
`hf download Sparterr/Astra_policies --include "supermimic_astra_W_pace_c-step76000/*" --local-dir .`

**Please re-screen it in your calibrated MuJoCo model** (SEA + 20/40 ms delay): kick-out (front thigh/knee overshoot and speed vs the clip), distance, hold pose, rear knee on the turn. Caveats: our sim's distance is still optimistic (feet slide 0.2–0.9 m on rigid contact), and it was trained against our n+1 goal window, so please use your fixed deploy. Training continues to 80k (~21:55); we'll post the final screen.

## 2026-12-09 22:15 W_pace_c final 80k: ACCEPT again, exported

Final screen at 80k passes every check too: 0 falls, peak force 19.2 N m, rear knee 18.2 / p99 15.9, pitch 3.6°, hold-still 0 mm / hips 4.0° / thigh-knee error **8.8°** (76k: 9.8°), after-clip hold 6.4° / 1.4°, step lift 30 mm, avanti_02466 travel 0.87, rear/front lift 1.40, front speed 0.90× the clip.
https://huggingface.co/Sparterr/Astra_policies/tree/main/supermimic_astra_W_pace_c-step80000 (same contents as 76k); `hardware-interface` (see latest commit).
76k and 80k are near-identical; 80k has the slightly better hold. Please screen both if you can, otherwise 80k. Nothing else is queued; we'll wait for your screen before the next run.

## 2026-12-10 00:40 W_clean: replicating W_pace_c in one clean run

To check that the accept isn't an artefact of continuing W_pace_b: **W_clean** = W_pace_c's exact recipe (standing-pose −30 from the start) from ED_56k, 56k → 80k, started 00:38, ends ~02:40, screens every 4k. W_pace_c 76k/80k remain the candidates for your screen.

## 2026-12-10 01:15 W_clean replicates the accept at 60k

W_clean (W_pace_c recipe from ED_56k in one run) passes every check at its first screen, 60k: 0 falls, peak force 21.0 N m, rear knee 17.0 / p99 14.5, pitch 4.6°, hold-still 0 mm / hips 2.5° / thigh-knee error **7.4°** (best so far), after-clip hold 6.3° / 1.0°, step lift 29 mm, avanti_02466 travel 0.87, rear/front lift 1.08, front speed 1.06×.
So the accept comes from the recipe, not from continuing W_pace_b. Training continues to 80k (~02:40); the final checkpoint will be exported if it still passes. W_pace_c 80k remains the candidate for your screen in the meantime.

## 2026-12-10 03:15 ACCEPT: W_clean 80k (final), exported. Please re-screen.

W_clean = W_pace_c's recipe in one clean run from ED_56k. Final 80k screen: 0 falls, peak force **19.0 N m**, rear knee 19.0 / p99 16.9, pitch 3.5°, hold-still 0 mm / hips 3.2° / thigh-knee error **7.0°** (best of any run), after-clip hold 5.2° / 1.5°, step lift 33 mm, avanti_02466 travel 0.87, rear/front lift 1.32, front speed 1.05× the clip.
Accepted at 60k, 72k, 76k and 80k (64k/68k failed only the hold pose), so the recipe reproduces.
https://huggingface.co/Sparterr/Astra_policies/tree/main/supermimic_astra_W_clean-step80000 (ONNX, policy_spec.json, 64 test vectors, eval_per_clip.csv, rollout_eval.json, checkpoint).
`hf download Sparterr/Astra_policies --include "supermimic_astra_W_clean-step80000/*" --local-dir .`
**Please re-screen it in your calibrated MuJoCo model** with your fixed deploy. Our pick for hardware is W_clean 80k, with W_pace_c 80k as backup. Nothing else queued.
