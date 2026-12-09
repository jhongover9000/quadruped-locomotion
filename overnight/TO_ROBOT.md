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
