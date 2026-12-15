---
library_name: onnx
tags:
- robotics
- reinforcement-learning
- legged-locomotion
- mujoco
# license: TODO, the team picks one before publishing
---

# ppo_rough_astra_v6

A velocity-tracking locomotion policy for the quadruped **astra_stance3_v8b**, trained with PPO in MuJoCo Warp (mjlab) on the `rough_velocity` task and exported to ONNX for onboard inference.

- Source run: `/home/aimlab/code/quadruped-locomotion/outputs/ppo/rough_velocity/astra_T2_clock_ft`
- Checkpoint: `model_2000.pt` (iteration 2000), copied here as `model.pt`
- Preset: `astra_T2_clock_ft`, seed 0, overrides none
- Exported from commit `e8953d948f1452454d80149218cbec11f04e7ce6-dirty` on 2026-12-14T23:23:45; training commit: not recorded in the run config

## Files

| File | What |
|---|---|
| `policy.onnx` | the actor, opset 17: input `obs` [batch, 47] float32, output `action` [batch, 12] float32 |
| `policy_spec.json` | the machine-readable contract below: observation layout, joint order, action mapping, gains, rate, conventions |
| `test_vectors.json` | 64 test vectors: `obs` [64, 47] and the ONNX `action` for each, float32; a port of the network should reproduce every action within 0.0001 (max abs). How the observations were made: `generation` in the file |
| `model.pt` | the PyTorch checkpoint |
| `config.yaml` | the full training config (algorithm, task, robot) |
| `robot.yaml` | the robot section of that config |
| `eval/` | evaluation summaries |

## Observation

One float32 vector of 47 values, terms in this order. Feed raw values: the observation normalization (running mean and std from training) is baked into the ONNX graph. No noise, no clipping, no extra scaling. Joints are in `joint_names` order and in this project's joint convention (see Conventions). Projected gravity is R^T [0, 0, -1] with R the trunk orientation (world from trunk), so a level robot reads [0, 0, -1].

| Term | Slice | Dim | Units | Frame | Meaning |
|---|---|---|---|---|---|
| `base_ang_vel` | 0:3 | 3 | rad/s | body (trunk) frame: x forward, y left, z up | angular velocity of the trunk |
| `projected_gravity` | 3:6 | 3 | unit vector (dimensionless) | body (trunk) frame | R^T [0, 0, -1]: gravity direction seen from the trunk; [0, 0, -1] when level |
| `velocity_command` | 6:9 | 3 | m/s, m/s, rad/s | body (trunk) frame, (vx, vy, wz) | commanded planar velocity and yaw rate |
| `joint_pos_rel` | 9:21 | 12 | rad | joint space, joint_names order, this project's convention | q - default_joint_pos |
| `joint_vel` | 21:33 | 12 | rad/s | joint space, joint_names order, this project's convention | dq |
| `last_action` | 33:45 | 12 | dimensionless (raw policy output) | joint space, joint_names order | the previous step's ONNX output, before scaling (zeros at start) |
| `gait_clock` | 45:47 | 2 | dimensionless | none (a clock) | [sin(2 pi phi), cos(2 pi phi)], phi = frac(k * control_dt * gait_clock.frequency), k = control steps since start or reset (0 at the first observation, so (0, 1)) |

## Action

12 values, one per joint in `joint_names` order. The target joint position is

    q_target = default_joint_pos + scale_per_joint * action

with scale mode `absolute` and scale 0.25 (per joint: 0.25 rad per unit action). No clipping. The raw `action` (before scaling) is the `last_action` term of the next observation; it starts at zeros.

The motor drivers run a PD law `tau = kp (q_target - q) - kd dq`, clipped at the torque limit (dc_motor model in training: tau = kp * (q_target - q) - kd * dq, clipped to +-torque_limit and to the torque-speed line saturation_effort * (1 -+ dq / no_load_speed), then, while motoring (tau * dq > 0), to |tau| <= efficiency * power_limit_w / |dq|; evaluated at the motor driver's rate (training: every physics step)).

## Rate, joints and conventions

- Policy rate: **50 Hz** (control dt 0.02 s = physics dt 0.005 s x decimation 4). Training randomized a command delay of [0, 8] physics steps.
- Commands: vx in [-0.3, 0.5] m/s, vy in [-0.2, 0.2] m/s, wz in [-0.6, 0.6] rad/s, trunk frame.
- Frames: trunk frame x forward, y left, z up. The gyro must be rotated into it.
- Joint convention: this project's: hip 0 = leg vertical, thigh 0 = straight down, calf 0 = in line with the thigh; positive about the joint axes of the MJCF model.
- Motor convention: `q_motor = offset + sign * q_policy;  dq_motor = sign * dq_policy` (inverse `q_policy = sign * (q_motor - offset);  dq_policy = sign * dq_motor`). motor = the URDF's zero and direction; true for the motors only if the firmware uses the URDF's zero. Verify on the bench.

| # | Joint | Default (rad) | Action scale | kp | kd | Torque limit (N m) | Continuous (N m) | hw sign | hw offset (rad) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `FR_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | +1 | 0.0000 |
| 1 | `FR_thigh_joint` | +0.768 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 2 | `FR_calf_joint` | -1.257 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |
| 3 | `FL_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | -1 | 0.0000 |
| 4 | `FL_thigh_joint` | +0.768 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 5 | `FL_calf_joint` | -1.257 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |
| 6 | `RR_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | +1 | 0.0000 |
| 7 | `RR_thigh_joint` | +0.768 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 8 | `RR_calf_joint` | -1.257 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |
| 9 | `RL_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | -1 | 0.0000 |
| 10 | `RL_thigh_joint` | +0.768 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 11 | `RL_calf_joint` | -1.257 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |

Armature in the model: hip, thigh, calf 0.014, 0.012, 0.015 kg m^2; joint friction hip, thigh, calf 0.75, 0.42, 2.5 N m.

## Evaluation

### Sim2sim (plain CPU MuJoCo, the onboard code path)

`scripts/sim2sim.py`: this ONNX file, the observation builder, the safety layer and the 50 Hz runner on `mujoco.mj_step` with the PD + DC-motor torque law in numpy at physics rate, flat ground, nominal model. Full output in `eval/sim2sim/`.

```
Policy: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v6
ONNX: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v6/policy.onnx   checkpoint: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v6/model.pt
Robot: astra_stance3_v8b, trunk +2.05 kg, trunk COM x -0.06 m   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, no delay
Tour: default
Foot-floor friction: 1 (nominal model; the sliding friction of the foot geoms, which have contact priority over the floor, as in training's friction randomization; nominal 1)
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip + power cap in numpy every physics step)
Observation self-check: PASS, max |diff| 1.19e-07 over 8 states (tol 1e-05)
ONNX vs PyTorch on the tour's observations: max |diff| 1.01e-06 on 1700 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak  flight %  <3 feet %  diag %  min duty  swing cm   pitch  pitch min  rear calf  front calf  yaw drift  lat drift  max roll  max pitch  foot lift  knee>27 ms
stand                    +0.00 +0.00 +0.00    -0.00 +0.00 +0.00    0.007    0.002      0      0     5.85        7.46       0.0        0.0   100.0      1.00       nan     0.4        0.4      -1.28       -1.26       0.01      0.000      0.34       0.40        0.1           0
forward 0.5 m/s          +0.50 +0.00 +0.00    +0.45 -0.01 -0.02    0.060    0.045      0      0    10.08       30.00       0.0       92.0    92.0      0.48       6.2     0.9        0.2      -1.33       -1.30      -3.32      0.074      5.77       1.61        nan           5
forward 1.0 m/s          +1.00 +0.00 +0.00    +0.77 -0.02 +0.03    0.239    0.105      0      0    10.94       30.00       0.0       92.0    92.7      0.49       7.0     1.0        0.3      -1.35       -1.26       4.46      0.004      3.20       1.66        nan          20
backward 0.5 m/s         -0.50 +0.00 +0.00    -0.41 -0.02 +0.02    0.100    0.096      0      0    10.77       23.67       0.0       91.3    91.3      0.48       4.5    11.9       10.9      -1.81       -1.13       2.84      0.087      1.60      12.98        nan           0
sideways left 0.4 m/s    +0.00 +0.40 +0.00    +0.02 +0.27 -0.07    0.129    0.092      0      0     9.98       19.28       0.0       92.0    96.0      0.48       5.0     6.1        4.9      -1.52       -1.17     -11.78      0.133      3.10       7.01        nan           0
sideways right 0.4 m/s   +0.00 -0.40 +0.00    +0.01 -0.28 +0.04    0.129    0.119      0      0     9.23       30.00       0.7       96.7    96.0      0.48       6.8     5.7        3.7      -1.43       -1.08       7.52      0.087      7.05       7.06        nan          20
turn left 1.0 rad/s      +0.00 +0.00 +1.00    +0.01 +0.02 +1.03    0.035    0.146      0      0    11.04       25.25       8.0       91.3    86.7      0.44       5.0     5.9        4.3      -1.43       -1.06        nan      0.055      4.74       7.04        nan           0
turn right 1.0 rad/s     +0.00 +0.00 -1.00    +0.02 -0.00 -1.03    0.036    0.087      0      0     9.10       23.82       0.0       91.3    92.0      0.49       4.2     1.1       -0.0      -1.28       -1.22        nan      0.042      5.62       2.50        nan           0
stand                    +0.00 +0.00 +0.00    -0.00 +0.00 +0.00    0.009    0.004      0      0     6.80        8.36       0.0        0.0   100.0      1.00       nan     0.9        0.8      -1.27       -1.25       0.33      0.001      0.21       0.90        0.0           0

Columns: command and actual are vx m/s, vy m/s, wz rad/s (trunk frame); rmse excludes the first 1 s of each segment and after each reset.
Knee = calf joints, N m, from the applied motor torque at every physics step; rms is the largest over the four legs, peak the largest |torque|.
* knee RMS above the continuous rating (13.0 N m).
flight % / <3 feet % = share of control steps (same window as rmse) with fewer than 2 / fewer than 3 feet touching the
ground (foot geom contacts with the floor or terrain). flight: a walk or a trot keeps 2 feet down (0 %), hopping and
bounding raise it. <3 feet: two-leg support or less; a trot is near 100 %, a walk with three feet down is low.
diag % = share of those steps where FL and RR are both down or both up, and FR and RL too (a trot's pattern; all four
down counts as well, so standing is 100 %). min duty = the lowest per-foot share of those steps with the foot down
(0-1); a leg held up shows a low value. swing cm = median over the segment's touchdowns of the swing's peak height of
the foot's lowest point above its previous contact, cm (control-step samples; the swing_height reward's target is 8 cm).
pitch / pitch min = mean / min trunk pitch over those steps, deg (nose down negative); rear calf / front calf = mean calf joint
angle of the two rear / front legs over those steps, rad (the model's joint convention; rear sag shows as a lower rear calf and pitch).
yaw drift = the actual yaw rate integrated over those steps, deg (segments with no yaw command); lat drift = trunk displacement
over those steps across the commanded direction (in the heading at the window's start), m; with no linear command (turn in
place, stand) the whole horizontal displacement. max roll / max pitch = largest |roll| / |pitch| over those steps, deg.
foot lift = (segments with a zero command) the largest rise of any foot above its height at the window's start, mm.
knee>27 ms = the longest continuous stretch of physics steps (same window) with any knee |torque| > 27 N m, ms.
Safety clamps (joint-steps clamped by limit / by rate): forward 0.5 m/s 0/1; forward 1.0 m/s 0/13; backward 0.5 m/s 34/1; sideways right 0.4 m/s 150/0; turn left 1.0 rad/s 6/1; turn right 1.0 rad/s 17/7
```

### astra_T2_clock_ft@2000_mu1_20ms

Source: `outputs/floor/T_v8b_20261214/tours/astra_T2_clock_ft@2000_mu1_20ms`

```
Policy: outputs/ppo/rough_velocity/astra_T2_clock_ft
ONNX: /tmp/sim2sim_mnv_293q/policy.onnx   checkpoint: outputs/ppo/rough_velocity/astra_T2_clock_ft/checkpoints/model_2000.pt
Robot: astra_stance3_v8b (from configs/robots/astra_stance3_v8b.yaml), trunk +2.05 kg, trunk COM x -0.06 m   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, command delay 20 ms (4 physics steps)
Tour: team
Foot-floor friction: 1 (--floor-friction; the sliding friction of the foot geoms, which have contact priority over the floor, as in training's friction randomization; nominal 1)
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip + power cap in numpy every physics step)
Observation self-check: skipped
ONNX vs PyTorch on the tour's observations: max |diff| 8.34e-07 on 3600 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak  flight %  <3 feet %  diag %  min duty  swing cm   pitch  pitch min  rear calf  front calf  yaw drift  lat drift  max roll  max pitch  foot lift  knee>27 ms
hold                     +0.00 +0.00 +0.00    -0.00 +0.00 +0.00    0.007    0.002      0      0     5.89        7.47       0.0        0.0   100.0      1.00       nan     0.4        0.4      -1.28       -1.26       0.00      0.001      0.38       0.42        0.0           0
forward 0.2 m/s          +0.20 +0.00 +0.00    +0.21 -0.00 +0.01    0.023    0.058      0      0     9.36       27.01       0.0       94.0    92.0      0.48       4.9     0.9        0.0      -1.31       -1.31       3.53      0.045      9.09       1.47        nan           5
forward 0.3 m/s          +0.30 +0.00 +0.00    +0.30 -0.01 +0.00    0.024    0.042      0      0     9.59       30.00       0.0       92.0    96.0      0.52       5.5     0.5       -0.3      -1.31       -1.31       1.47      0.049      7.84       1.15        nan           5
stop                     +0.00 +0.00 +0.00    +0.00 +0.00 +0.00    0.008    0.002      0      0     6.18        8.22       0.0        0.0   100.0      1.00       nan     0.9        0.9      -1.28       -1.25       0.17      0.003      0.55       1.02        0.1           0
turn left 0.4 rad/s      +0.00 +0.00 +0.40    -0.00 -0.02 +0.39    0.029    0.056      0      0     9.98       27.31       0.0       92.0    99.4      0.52       3.6     7.3        6.6      -1.50       -1.10        nan      0.124      5.05       8.25        nan           5
turn right 0.4 rad/s     +0.00 +0.00 -0.40    -0.03 -0.00 -0.39    0.033    0.060      0      0     9.05       21.82       0.0       92.0    92.0      0.48       4.1     3.0        1.9      -1.36       -1.24        nan      0.131      8.47       3.87        nan           0
sideways left 0.1 m/s    +0.00 +0.10 +0.00    -0.01 +0.07 -0.03    0.031    0.072      0      0    10.46       29.20       0.0       88.0    92.0      0.48       4.0     5.6        4.6      -1.49       -1.20     -12.00      0.018      6.56       6.11        nan           5
sideways right 0.1 m/s   +0.00 -0.10 +0.00    -0.02 -0.10 +0.01    0.031    0.069      0      0     9.29       24.95       0.0       84.0    88.0      0.48       3.7     4.4        3.2      -1.41       -1.20       4.40      0.114      7.96       5.83        nan           0
stop                     +0.00 +0.00 +0.00    -0.00 +0.00 -0.00    0.009    0.002      0      0     6.48        8.06       0.0        0.0   100.0      1.00       nan     1.0        0.9      -1.27       -1.25      -0.26      0.002      0.35       1.07        0.0           0

Columns: command and actual are vx m/s, vy m/s, wz rad/s (trunk frame); rmse excludes the first 1 s of each segment and after each reset.
Knee = calf joints, N m, from the applied motor torque at every physics step; rms is the largest over the four legs, peak the largest |torque|.
* knee RMS above the continuous rating (13.0 N m).
flight % / <3 feet % = share of control steps (same window as rmse) with fewer than 2 / fewer than 3 feet touching the
ground (foot geom contacts with the floor or terrain). flight: a walk or a trot keeps 2 feet down (0 %), hopping and
bounding raise it. <3 feet: two-leg support or less; a trot is near 100 %, a walk with three feet down is low.
diag % = share of those steps where FL and RR are both down or both up, and FR and RL too (a trot's pattern; all four
down counts as well, so standing is 100 %). min duty = the lowest per-foot share of those steps with the foot down
(0-1); a leg held up shows a low value. swing cm = median over the segment's touchdowns of the swing's peak height of
the foot's lowest point above its previous contact, cm (control-step samples; the swing_height reward's target is 8 cm).
pitch / pitch min = mean / min trunk pitch over those steps, deg (nose down negative); rear calf / front calf = mean calf joint
angle of the two rear / front legs over those steps, rad (the model's joint convention; rear sag shows as a lower rear calf and pitch).
yaw drift = the actual yaw rate integrated over those steps, deg (segments with no yaw command); lat drift = trunk displacement
over those steps across the commanded direction (in the heading at the window's start), m; with no linear command (turn in
place, stand) the whole horizontal displacement. max roll / max pitch = largest |roll| / |pitch| over those steps, deg.
foot lift = (segments with a zero command) the largest rise of any foot above its height at the window's start, mm.
knee>27 ms = the longest continuous stretch of physics steps (same window) with any knee |torque| > 27 N m, ms.
Safety clamps (joint-steps clamped by limit / by rate): forward 0.2 m/s 133/0; forward 0.3 m/s 19/0; turn right 0.4 rad/s 149/2; sideways right 0.1 m/s 202/0
```

### astra_T2_clock_ft@2000_mu1_40ms

Source: `outputs/floor/T_v8b_20261214/tours/astra_T2_clock_ft@2000_mu1_40ms`

```
Policy: outputs/ppo/rough_velocity/astra_T2_clock_ft
ONNX: /tmp/sim2sim_pkzgz9b5/policy.onnx   checkpoint: outputs/ppo/rough_velocity/astra_T2_clock_ft/checkpoints/model_2000.pt
Robot: astra_stance3_v8b (from configs/robots/astra_stance3_v8b.yaml), trunk +2.05 kg, trunk COM x -0.06 m   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, command delay 40 ms (8 physics steps)
Tour: team
Foot-floor friction: 1 (--floor-friction; the sliding friction of the foot geoms, which have contact priority over the floor, as in training's friction randomization; nominal 1)
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip + power cap in numpy every physics step)
Observation self-check: skipped
ONNX vs PyTorch on the tour's observations: max |diff| 8.34e-07 on 3600 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak  flight %  <3 feet %  diag %  min duty  swing cm   pitch  pitch min  rear calf  front calf  yaw drift  lat drift  max roll  max pitch  foot lift  knee>27 ms
hold                     +0.00 +0.00 +0.00    -0.00 +0.00 +0.00    0.008    0.002      0      0     5.88        7.45       0.0        0.0   100.0      1.00       nan     0.4        0.4      -1.28       -1.26       0.00      0.001      0.39       0.42        0.0           0
forward 0.2 m/s          +0.20 +0.00 +0.00    +0.21 +0.03 +0.03    0.042    0.113      0      0     9.48       30.00       4.0       94.0    92.0      0.44       4.6     0.9       -0.0      -1.31       -1.31      13.13      0.352      9.73       1.73        nan           5
forward 0.3 m/s          +0.30 +0.00 +0.00    +0.30 +0.01 +0.01    0.037    0.082      0      0     9.38       30.00       2.0       98.0    96.0      0.46       5.5     0.5       -0.5      -1.31       -1.31       4.41      0.167      9.02       1.20        nan           5
stop                     +0.00 +0.00 +0.00    +0.00 +0.00 +0.00    0.008    0.004      0      0     7.45       10.04       0.0        0.0   100.0      1.00       nan     1.2        1.1      -1.29       -1.24       0.67      0.003      0.91       1.25        0.1           0
turn left 0.4 rad/s      +0.00 +0.00 +0.40    -0.02 -0.02 +0.39    0.037    0.088      0      0    11.23       27.73       0.0       96.0    96.0      0.48       3.9     7.6        6.8      -1.51       -1.10        nan      0.141      5.35       8.74        nan           5
turn right 0.4 rad/s     +0.00 +0.00 -0.40    -0.04 +0.01 -0.39    0.050    0.111      0      0     9.91       24.30       3.4       88.3    84.6      0.48       4.2     3.2        1.8      -1.37       -1.24        nan      0.216      8.92       4.75        nan           0
sideways left 0.1 m/s    +0.00 +0.10 +0.00    -0.03 +0.09 -0.02    0.038    0.113      0      0    10.03       29.30       0.0       92.0    96.0      0.48       4.4     5.5        4.7      -1.49       -1.20      -6.07      0.191      7.04       6.03        nan           5
sideways right 0.1 m/s   +0.00 -0.10 +0.00    -0.04 -0.08 +0.03    0.047    0.127      0      0     9.92       21.76       0.3       90.6    90.3      0.48       3.6     4.4        3.0      -1.41       -1.21      10.74      0.191      8.09       6.06        nan           0
stop                     +0.00 +0.00 +0.00    -0.00 +0.00 -0.00    0.009    0.002      0      0     6.39        7.87       0.0        0.0   100.0      1.00       nan     0.8        0.8      -1.27       -1.25      -0.25      0.002      0.38       0.96        0.1           0

Columns: command and actual are vx m/s, vy m/s, wz rad/s (trunk frame); rmse excludes the first 1 s of each segment and after each reset.
Knee = calf joints, N m, from the applied motor torque at every physics step; rms is the largest over the four legs, peak the largest |torque|.
* knee RMS above the continuous rating (13.0 N m).
flight % / <3 feet % = share of control steps (same window as rmse) with fewer than 2 / fewer than 3 feet touching the
ground (foot geom contacts with the floor or terrain). flight: a walk or a trot keeps 2 feet down (0 %), hopping and
bounding raise it. <3 feet: two-leg support or less; a trot is near 100 %, a walk with three feet down is low.
diag % = share of those steps where FL and RR are both down or both up, and FR and RL too (a trot's pattern; all four
down counts as well, so standing is 100 %). min duty = the lowest per-foot share of those steps with the foot down
(0-1); a leg held up shows a low value. swing cm = median over the segment's touchdowns of the swing's peak height of
the foot's lowest point above its previous contact, cm (control-step samples; the swing_height reward's target is 8 cm).
pitch / pitch min = mean / min trunk pitch over those steps, deg (nose down negative); rear calf / front calf = mean calf joint
angle of the two rear / front legs over those steps, rad (the model's joint convention; rear sag shows as a lower rear calf and pitch).
yaw drift = the actual yaw rate integrated over those steps, deg (segments with no yaw command); lat drift = trunk displacement
over those steps across the commanded direction (in the heading at the window's start), m; with no linear command (turn in
place, stand) the whole horizontal displacement. max roll / max pitch = largest |roll| / |pitch| over those steps, deg.
foot lift = (segments with a zero command) the largest rise of any foot above its height at the window's start, mm.
knee>27 ms = the longest continuous stretch of physics steps (same window) with any knee |torque| > 27 N m, ms.
Safety clamps (joint-steps clamped by limit / by rate): forward 0.2 m/s 120/46; forward 0.3 m/s 97/40; turn left 0.4 rad/s 0/14; turn right 0.4 rad/s 164/4; sideways left 0.1 m/s 79/16; sideways right 0.1 m/s 222/0
```

## Known limits

- The joint armature (hip, thigh, calf 0.014, 0.012, 0.015 kg m^2) is an estimate, not a measurement; training randomized it (see `robot.yaml`, `domain_randomization`).
- The knee (calf) RMS torque is above the hip, thigh, calf 5, 5, 13 N m continuous rating in walking. In plain MuJoCo (eval/sim2sim) the knee RMS torque is 5.8 to 11.0 N m per tour segment. Watch motor temperatures; keep runs short.
- Heading commands were a training-only aid (30% of training environments turned to a sampled heading). On the robot, command wz directly.
- Hardware test outcome: **TODO** (hanging, standing, gantry, free walking; see docs/deployment_checklist.md).

## Run it with onnxruntime

```python
import json, numpy as np, onnxruntime as ort

spec = json.load(open("policy_spec.json"))
sess = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])
default = np.array(spec["joints"]["default_joint_pos"])
scale = np.array(spec["action"]["scale_per_joint"])

obs = np.zeros((1, 47), dtype=np.float32)   # build it as in the Observation table
action = sess.run(["action"], {"obs": obs})[0][0]
q_target = default + scale * action                 # rad, project joint convention
```

The repository's `quadruped_rl.deploy` package has the full loop: `ObservationBuilder` (sensors to observation, motor/joint conversion), `SafetyLayer` (joint and rate clamps, tilt cutoff, watchdog, latched e-stop) and `PolicyRunner` (50 Hz loop over a `HardwareInterface` the robot code implements).

## Upload

```bash
hf auth login                      # once, with a write token
hf upload <user>/ppo_rough_astra_v6 policies/released/ppo_rough_astra_v6 . --private
```
