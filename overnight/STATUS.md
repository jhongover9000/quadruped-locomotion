# Overnight ablations: status

Updated 2026-12-09 15:23. Screen = hold-still + 1 avanti + 1 gira; final = hold-still + 8 trot clips. DR on, 20 ms delay, 10 envs, no reset kick / action noise. Stop: hold-still lift > 30 mm or |hip| > 12 deg, clip |hip| > 22 deg, any fall. Accept: hold-still lift < 10 mm and |hip| <= 8 deg, clips |hip| <= 22 deg, force < 25 N m, median trot foot lift > 15 mm, avanti travel >= 0.7 of the clip.

| run | changes | status | it | hold lift mm | hold \|hip\| | clip \|hip\| | force N m | step lift mm | avanti travel | accept |
|---|---|---|---|---|---|---|---|---|---|---|
| A_full | hip track std 0.2 (w 1), hip target -100, foot contact -10 (25 mm) | stopped (hold_lift_mm) | 60000 | 79 | 4.7 | 14.2 | 30.0 | 29 | 1.12 |  |
| A_tight | A with hip track std 0.05 (Matteo's width) | cancelled |  |  |  |  |  |  |  |  |
| E_alljoint | A + all-12-joint tracking (w 0.5, std 0.3) | stopped (hold_lift_mm) | 64000 | 50 | 4.9 | 15.7 | 29.3 | 41 | 0.98 |  |
| ED | E_alljoint + D_strong penalties (hip target -300, foot contact -30) | stopped (hold_lift_mm) | 64000 | 44 | 3.1 | 15.4 | 30.0 | 75 | 0.90 |  |
| R_refine56k | from A_full 56k: + static-frame foot speed -5, foot swing -10, action rate -0.3, foot contact -30, sinistra x3, hold-still weight 10 | stopped (hold_hip_deg) | 64000 | 0 | 12.8 | 17.5 | 30.0 | 92 | 0.92 |  |
| R2_hip01 | R_refine56k + hip tracking std 0.1 rad (R_refine60k stood still by splaying hips ~10 deg) | done (below accept) | 68000 | 0 | 6.2 | 11.2 | 29.3 | 45 | 0.79 |  |
| D_strong | A with hip target -300, foot contact -30 | + foot_stance_vel -5, hip std 0.1 (tonight's fixes) | done (below accept) | 70000 | 0 | 4.3 | 10.8 | 30.0 | 37 | 0.94 |  |
| A_tight_b | A_tight resumed from its own it 54400 checkpoint | + foot_stance_vel -5 (tonight's fix; hip std stays 0.05) | done (below accept) | 70000 | 0 | 1.9 | 10.2 | 30.0 | 29 | 0.80 |  |
| G_data_only | Astra-only data + fixed hold-still + q0 fix, no new reward terms (isolates the data/q0 change) | cancelled |  |  |  |  |  |  |  |  |
| D_tight | D_strong with hip tracking std 0.05 (robot side request 03:35) | done (below accept) | 70000 | 0 | 2.8 | 11.7 | 30.0 | 41 | 0.91 |  |
| G_data_only_b | Astra-only data + fixed hold-still + q0 fix, no new reward terms (isolates the data/q0 change) | re-queued after D_tight | cancelled |  |  |  |  |  |  |  |  |
| P_dtight | from D_tight 56k: + PACE actuator (Luca), stiff foot contact (Matteo's fit, clamped at 2 dt), torque penalty above 22 N m | stopped (falls) | 60000 | 0 | 4.4 | 12.6 | 30.0 | 68 | 1.04 |  |
| G_data_only_c | Astra-only data + fixed hold-still + q0 fix, no new reward terms (isolates the data/q0 change) | re-queued after D_tight | re-queued after P_dtight | cancelled |  |  |  |  |  |  |  |  |
| P_dtight_b | P_dtight continued 60k -> 70k; screens now run in the run's own sim (PACE + stiff contact) | done (below accept) | 70000 | 0 | 1.5 | 11.9 | 28.2 | 38 | 0.90 |  |
| G_data_only_d | Astra-only data + fixed hold-still + q0 fix, no new reward terms (isolates the data/q0 change) | re-queued after D_tight | re-queued after P_dtight | stopped (hold_lift_mm, hold_hip_deg, clip_hip_deg, falls) | 56000 | 36 | 19.2 | 26.8 | 30.0 | 166 | 0.83 |  |
| B_no_foot | A without the foot contact term | stopped (hold_lift_mm) | 56000 | 109 | 5.8 | 11.6 | 30.0 | 85 | 0.88 |  |
| F_no_hold | A without the hold-still clip in training (still screened on it) | stopped (hold_lift_mm) | 68000 | 43 | 5.1 | 13.6 | 30.0 | 50 | 0.91 |  |
| H_scratch_alljoint | from scratch, Astra-only, E_alljoint rewards, 50k iterations | cancelled |  |  |  |  |  |  |  |  |
| P2a_swing | Matteo 09:00 P2, settings-only part: P_dtight_60k + foot swing -10 (PACE, stiff contact, torque penalty > 22 N m kept); cancelled ~it 72k for priority Q_real (force >= 28 N m at every screen) | cancelled | 68000 | 0 | 1.6 | 12.4 | 28.2 | 59 | 0.90 |  |
| Q_real | Matteo 10:05 priority: ED_56k + real mass 19.05 kg (DR +-10%) and COM -40 mm (DR -10..-70) + P_dtight recipe + all-joint tracking + mirrored clips; cancelled ~10:50 for S_soft (60k hold error 27.9 vs ED 13.1; no soft contact / 40 ms delay) | stopped (cancelled for S_soft) | 60000 | 0 | 3.9 | 12.6 | 24.5 | 28 | 1.11 |  |
| S_soft | Q_real + soft-to-stiff contact (0.01-0.08, robot was on a soft mat) + delay 0-40 ms + hold-still drift -20 + mirrored clips + 60 hold/turn/hold/walk/hold chains (clip->hold transitions); screens add clip->4 s hold; cancelled ~11:05 for S_soft_b (add foot swing for rear clearance) | stopped (cancelled for S_soft_b) |  |  |  |  |  |  |  |  |
| S_soft_b | S_soft + foot swing -5 (robot: ED_56k rear feet barely lift, 47% of avanti_02466 on hard floor); cancelled 11:45 at ~65k: pitch 9.7, rear/front lift 2.48, hold qerr 38.9 | stopped (cancelled for S_soft_c) | 64000 | 0 | 3.0 | 11.9 | 28.9 | 43 | 0.92 |  |
| S_soft_c | S_soft_b with swing -2 (rear lift overshot 2.5x front) + root orientation width 0.4->0.15 rad (pitch 9.7 deg) | stopped (no delay: reset bug; replaced by S_soft_d) |  |  |  |  |  |  |  |  |
| S_soft_d | S_soft_c + standing tilt -20, WITH the delay fixes (first run that really trains with 0-40 ms delay); cancelled 12:45 at ~65k: end-of-hold error 39 deg (ED 9.4), hold qerr 50 | stopped (bent hold stance; replaced by S_soft_e) | 64000 | 0 | 4.6 | 13.4 | 27.9 | 36 | 0.71 |  |
| S_soft_e | S_soft_d without the torque penalty (P_dtight, ssoftb2 and S_soft_d all drift to a bent hold stance; ED_56k never had it) + joint tracking std 0.3->0.15 rad; cancelled 13:15 at ~62k: end-of-hold error 36.9 deg, same bent stance without the torque penalty | stopped (bent hold stance; diagnostics T_delay/T_mass) | 60000 | 0 | 7.7 | 13.8 | 30.0 | 30 | 0.68 |  |
| T_delay | diagnostic: ED_56k's own recipe + real 0-40 ms delay only (17 kg, default contact) | stopped (hold_lift_mm, falls) | 60000 | 59 | 5.2 | 16.6 | 30.0 | 58 | 0.91 |  |
| P2_full | Matteo 09:00 P2: P_dtight_60k + foot swing -10 + hold-still drift penalty -20 + mirrored clips + 60 hold/turn/hold/walk/hold chains; swing -10 -> -3 after P2a 64k stepped 97 mm (clips ~50); on hold 10:08: Matteo asks for real mass/COM in all next runs, Q_real first; real mass added 10:20 per Matteo, runs after Q_real; on hold 13:15 until T_delay/T_mass explain the bent stance | hold |  |  |  |  |  |  |  |  |
| T_mass | diagnostic: ED_56k's own recipe + real mass/COM only; delay 0-5 ms (a [0, 0] range drops the world model's delay input -> checkpoint shape mismatch, crashed 13:36) | done (below accept) | 64000 | 17 | 5.3 | 17.5 | 30.0 | 45 | 1.12 |  |
| T_pace | diagnostic: ED_56k's own recipe + PACE actuator only (17 kg, delay 0-5 ms). PACE is common to every bent run (P_dtight, Q_real, S_soft_b..e, ssoftb2); ED, T_delay, T_mass have it off and hold the pose | done (hold_lift_mm) | 64000 | 48 | 3.6 | 16.4 | 30.0 | 51 | 0.90 |  |
| U_real | ED recipe + real mass/COM + real 0-40 ms delay + stance terms (foot_stance_vel -5, base_stance_vel -20); NO PACE (T_pace bends), default contact. T_mass kept the pose and fixed rear steps; T_delay held pose but fell without stance terms | running | 60000 | 0 | 6.5 | 17.8 | 30.0 | 43 | 0.82 |  |
| H_scratch_alljoint_b | from scratch, Astra-only, E_alljoint rewards, 50k iterations; cancelled 13:45 (launched by mistake after T_mass crashed; not useful before the diagnostics) | hold |  |  |  |  |  |  |  |  |
