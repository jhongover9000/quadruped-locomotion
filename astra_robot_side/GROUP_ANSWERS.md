# Answers – PACE and training (8 Dec 2026)

The PACE session is done: 12/12 runs completed, no flags. See `PACE_RESULTS.md` and the separate zip `astra_pace_data_2026-12-08.zip`.

## PACE questions

1. **CAN target rate.** A new position target is sent to every board on every loop cycle, at about 140 Hz (138–143 Hz
   measured). Between cycles the board holds the last target. During PACE, `velocity_limit` and `accel_limit` are −1 (no
   trajectory shaping), the torque cap is 30 N m and the feedforward torque is 0.
2. **Black-box row rate.** During PACE we log one row per loop cycle, so about 140 rows/s rather than 200. The run summary notes this as
   "row rate < 150". The 200 rows/s files are interpolated linearly at each loop time. The logged `cmd_pos` is the value
   actually sent in that cycle, and the label `pace:<file>:<t_file>` gives the file time of that command.
3. **Board filters and compensation.** Board PID: kp 2000, kd 240, ki 0. `kp_scale` and `kd_scale` per joint
   give exactly your kp 50/50/80 and kd 2/2/3.2 (hip, thigh, knee). Other settings:
   - `max_power_W` 500;
   - `default_timeout_s` 0.1, `timeout_mode` 12, `timeout_max_torque_Nm` 8.

   There is no cogging or friction compensation from our side. Every board's full config is read back at ARM and saved in each
   black box as `config/moteus_parametri_letti.json`, so please take the velocity filter and the other settings from there.
4. **Full black-box archive.** Yes. Each session produces one zip with the CSV, `meta.json`, `meta_fine.json` and the config dump.
   Black-box columns:
   - per motor: `<id>_cmd_kp_scale` and `<id>_cmd_kd_scale`;
   - shared: `cmd_vel_lim` and `cmd_acc_lim`;
   - per row: the `andatura` label.
5. **Trot and stand-up code.** See `robot/astra_server.py`.

**Change to the PACE procedure.** During a run the three legs that are not being tested are held stiff in the homing pose:
kp_scale 1, kd_scale 1, 25 N m cap, the same hold as after ARM. At the end of each run the tested leg ramps back to the homing pose in 2.5 s.
Aborts (STOP, a fault, a trunk tilt change of more than 2°, or a joint at the cap for more than 0.5 s) put every joint into damping for 1.5 s and
then turn the motors off. The robot never sits down. Order of runs, per leg (FR, FL, RR, RL): half, full, full.

## Reset noise

Yes, please add the reset noise now: foot height 0–10 mm and the joint offsets, plus the range on knee friction.

## Series-elastic model

See `sea/README.md`. It is a stateful class rather than a stateless `torque_fn`, because the motor angle and speed are
integrated states. The observation should use the motor-side angle, because the encoder is on the motor side. The class is stable at a 5 ms
step (1 ms internal substeps) and more accurate at 1–2 ms.
