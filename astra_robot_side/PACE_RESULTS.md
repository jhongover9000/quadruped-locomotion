# PACE on Astra – results (8 Dec 2026)

The robot was on a table with one leg hanging free over the edge. The three legs not under test were held stiff in the homing pose. The policy
gains were kp 50/50/80 and kd 2/2/3.2 (hip/thigh/knee). Order of runs, per leg: half, full, full.

## Data (the separate zip `astra_pace_data_2026-12-08.zip`)

| File | Contents |
|---|---|
| `blackbox_2026-12-08_14-48-10_run.zip` | FR: half, full, full |
| `blackbox_2026-12-08_14-52-46_run.zip` | FL, RR, RL: half, full, full each |

- Each run has about 3,990 rows over 30 s, roughly **132 rows/s**, below the target of 150. One row is logged per loop cycle.
- Each row carries the label `pace:<file>:<t_file>`, which gives the file time of the command sent in that cycle.
- Columns used:
  - per motor: `<id>_cmd_pos`, `<id>_pos`, `<id>_vel`, `<id>_torque`, `<id>_cmd_kp_scale`, `<id>_cmd_kd_scale`;
  - shared: `cmd_vel_lim` and `cmd_acc_lim`.
- Positions are output-side revolutions from the moteus. The encoder is on the motor side, so it is a single reading taken through the 10:1 reducer.
- Mapping: ID = 10·leg + joint. Legs: 1 = FR, 2 = FL, 3 = RL, 4 = RR. Joints: 1 = hip, 2 = thigh, 3 = knee.
- The config dump of every board is in `config/moteus_parametri_letti.json` inside each zip.
- Two earlier FR attempts were aborted by our own dry run (zero gains, the leg fell to the joint limits), and one FL attempt by a trunk-tilt
  abort (we forgot to move the robot). Ignore the rows labelled with those runs.
- After run 12 an index bug in our code put the joints into damping and turned the motors off. The data were already complete. The bug is fixed in
  `robot/astra_policy.py`.

## Quick look (our analysis, `pace_quicklook.py`)

The table gives gain |pos/cmd| / phase lag in degrees, fitted at the chirp's instantaneous frequency. These are full-set runs, averaged over the 4 legs.

| Joint | 0.5 Hz | 1 Hz | 2 Hz | 4 Hz | 6 Hz | 8 Hz |
|---|---|---|---|---|---|---|
| Hip | 0.92 / 14 | 0.92 / 21 | 0.91 / 38 | 0.78 / 74 | 0.54 / 107 | 0.41 / 123 |
| Thigh | 0.97 / 10 | 0.97 / 18 | 0.96 / 35 | 0.86 / 71 | 0.64 / 104 | 0.50 / 122 |
| Knee | 0.95 / 13 | 0.92 / 20 | 0.85 / 35 | 0.67 / 59 | 0.50 / 74 | 0.43 / 80 |

- **The legs are consistent.** The same joint type varies by about 0.02 in gain across the 4 legs, and the two full runs of each leg repeat almost
  exactly. One model per joint type is enough. The FR knee is slightly softer than the others (0.64 vs 0.67–0.69 at 4 Hz).
- **The joints are slow at the policy gains.** Bandwidth is about 4–5 Hz. Below 2 Hz the lag is roughly a constant **50 ms**, mostly kd/kp = 40 ms rather than CAN delay.
  At a trot frequency of about 2 Hz the joints lag about 35° in phase.
- **The knee and the hip/thigh behave differently.** The knee lag saturates near 80° at 8 Hz, while hip and thigh reach about 120°. The knee looks
  dominated by spring and damping, hip and thigh by inertia. This is consistent with our series-elastic model in `sea/`.
- **Losses depend on amplitude.** In the half set (about ±4°), hip and knee track only 0.81–0.89 even at 0.5 Hz, against 0.92–0.95 in the full set.
  Friction and backlash matter for small motions, so please randomize knee friction over a range rather than using a fixed value.
- **The hanging leg sags at the hip by about 1.5°**, with the sign depending on the side.
- **Torque peaks were at most 7.8 N m**, against a 30 N m cap. PACE does not exercise the torque, power or speed limits; our jump and landing
  black boxes cover those.
