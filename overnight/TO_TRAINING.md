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
