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
