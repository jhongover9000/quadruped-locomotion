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
