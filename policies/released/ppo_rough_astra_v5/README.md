---
library_name: onnx
tags:
- robotics
- reinforcement-learning
- legged-locomotion
- mujoco
# license: TODO, the team picks one before publishing
---

# ppo_rough_astra_v5

A velocity-tracking locomotion policy for the quadruped **astra_stance3_v8b**, trained with PPO in MuJoCo Warp (mjlab) on the `rough_velocity` task and exported to ONNX for onboard inference.

- Source run: `/home/aimlab/code/quadruped-locomotion/outputs/ppo/rough_velocity/astra_T1_clock`
- Checkpoint: `model_1500.pt` (iteration 1500), copied here as `model.pt`
- Preset: `astra_T1_clock`, seed 0, overrides none
- Exported from commit `e8953d948f1452454d80149218cbec11f04e7ce6-dirty` on 2026-12-14T23:23:30; training commit: not recorded in the run config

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
Policy: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v5
ONNX: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v5/policy.onnx   checkpoint: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v5/model.pt
Robot: astra_stance3_v8b, trunk +2.05 kg, trunk COM x -0.06 m   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, no delay
Tour: default
Foot-floor friction: 1 (nominal model; the sliding friction of the foot geoms, which have contact priority over the floor, as in training's friction randomization; nominal 1)
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip + power cap in numpy every physics step)
Observation self-check: PASS, max |diff| 1.19e-07 over 8 states (tol 1e-05)
ONNX vs PyTorch on the tour's observations: max |diff| 1.19e-06 on 1700 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak  flight %  <3 feet %  diag %  min duty  swing cm   pitch  pitch min  rear calf  front calf  yaw drift  lat drift  max roll  max pitch  foot lift  knee>27 ms
stand                    +0.00 +0.00 +0.00    -0.00 +0.00 -0.00    0.005    0.004      0      0     5.72        7.35       0.0        0.0   100.0      1.00       nan     0.2        0.1      -1.24       -1.23      -0.30      0.001      0.39       0.18        0.1           0
forward 0.5 m/s          +0.50 +0.00 +0.00    +0.49 +0.00 -0.00    0.035    0.036      0      0    11.47       30.00       0.0       92.0    96.0      0.48       6.8    -0.0       -1.7      -1.40       -1.41      -0.14      0.013      8.28       1.71        nan           5
forward 1.0 m/s          +1.00 +0.00 +0.00    +0.78 -0.12 +0.04    0.258    0.091      0      0    12.18       30.00       4.0       86.0    80.0      0.48       7.8     3.0       -1.2      -1.42       -1.25       6.33      0.194      6.61       7.31        nan          25
backward 0.5 m/s         -0.50 +0.00 +0.00    -0.52 +0.02 +0.01    0.046    0.068      0      0    10.96       24.25       0.0       92.0    95.3      0.48       5.3     7.6        6.6      -1.73       -1.32       1.48      0.052      5.77       8.22        nan           0
sideways left 0.4 m/s    +0.00 +0.40 +0.00    +0.05 +0.33 +0.05    0.092    0.088      0      0    12.98       27.19       4.0       96.0    96.0      0.48       6.8     3.7        2.7      -1.59       -1.37       8.34      0.081      4.71       4.41        nan           5
sideways right 0.4 m/s   +0.00 -0.40 +0.00    -0.01 -0.29 -0.01    0.119    0.151      0      0     9.51       27.60       0.0       96.0    94.0      0.50       6.0     4.0        1.8      -1.45       -1.23      -1.74      0.033      9.01       6.18        nan           5
turn left 1.0 rad/s      +0.00 +0.00 +1.00    -0.01 +0.03 +0.99    0.045    0.113      0      0    10.95       28.38       0.0       84.0    88.0      0.44       4.8     5.7        4.2      -1.49       -1.21        nan      0.066      5.01       6.84        nan           5
turn right 1.0 rad/s     +0.00 +0.00 -1.00    +0.01 +0.02 -0.98    0.033    0.145      0      0    10.63       20.40       3.3       96.0    92.7      0.45       5.3     2.3        1.5      -1.38       -1.28        nan      0.052      6.39       3.21        nan           0
stand                    +0.00 +0.00 +0.00    -0.00 -0.00 -0.01    0.009    0.016      0      0     6.66        7.41       0.0        0.0   100.0      1.00       nan     0.9        0.8      -1.25       -1.24      -1.46      0.002      0.21       1.01        0.0           0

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
Safety clamps (joint-steps clamped by limit / by rate): forward 0.5 m/s 47/15; forward 1.0 m/s 65/12; backward 0.5 m/s 79/0; sideways left 0.4 m/s 21/6; sideways right 0.4 m/s 141/0; turn left 1.0 rad/s 1/1; turn right 1.0 rad/s 76/2
```

### astra_T1_clock@1500_mu1_20ms

Source: `outputs/floor/T_v8b_20261214/tours/astra_T1_clock@1500_mu1_20ms`

```
Policy: outputs/ppo/rough_velocity/astra_T1_clock
ONNX: /tmp/sim2sim_r3blj9ei/policy.onnx   checkpoint: outputs/ppo/rough_velocity/astra_T1_clock/checkpoints/model_1500.pt
Robot: astra_stance3_v8b (from configs/robots/astra_stance3_v8b.yaml), trunk +2.05 kg, trunk COM x -0.06 m   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, command delay 20 ms (4 physics steps)
Tour: team
Foot-floor friction: 1 (--floor-friction; the sliding friction of the foot geoms, which have contact priority over the floor, as in training's friction randomization; nominal 1)
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip + power cap in numpy every physics step)
Observation self-check: skipped
ONNX vs PyTorch on the tour's observations: max |diff| 7.15e-07 on 3600 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak  flight %  <3 feet %  diag %  min duty  swing cm   pitch  pitch min  rear calf  front calf  yaw drift  lat drift  max roll  max pitch  foot lift  knee>27 ms
hold                     +0.00 +0.00 +0.00    -0.00 +0.00 -0.00    0.005    0.004      0      0     5.79        7.45       0.0        0.0   100.0      1.00       nan     0.2        0.1      -1.24       -1.23      -0.39      0.001      0.40       0.19        0.1           0
forward 0.2 m/s          +0.20 +0.00 +0.00    +0.19 +0.01 -0.04    0.022    0.080      0      0    10.13       28.45       0.0       92.0    96.0      0.48       5.2    -2.5       -3.4      -1.31       -1.49     -15.78      0.088      9.73       3.44        nan           5
forward 0.3 m/s          +0.30 +0.00 +0.00    +0.29 +0.01 -0.04    0.029    0.064      0      0    10.54       30.00       0.0       96.0    96.3      0.48       6.7    -2.3       -3.4      -1.33       -1.49     -15.05      0.134      9.60       3.35        nan           5
stop                     +0.00 +0.00 +0.00    -0.00 +0.00 -0.00    0.007    0.006      0      0     6.61        7.38       0.0        0.0   100.0      1.00       nan     0.8        0.7      -1.25       -1.24      -1.07      0.002      0.18       0.82        0.1           0
turn left 0.4 rad/s      +0.00 +0.00 +0.40    -0.00 -0.03 +0.40    0.036    0.069      0      0    10.18       26.13       0.0       92.0    96.0      0.44       3.9     5.5        4.8      -1.55       -1.28        nan      0.166      5.41       6.52        nan           0
turn right 0.4 rad/s     +0.00 +0.00 -0.40    -0.03 +0.02 -0.38    0.045    0.089      0      0     9.50       23.13       0.0       87.7    91.1      0.48       4.6     1.1        0.1      -1.37       -1.35        nan      0.202     10.91       2.27        nan           0
sideways left 0.1 m/s    +0.00 +0.10 +0.00    -0.01 +0.12 +0.00    0.029    0.057      0      0    11.23       28.76       0.0       92.0    92.0      0.48       4.4     3.2        2.6      -1.51       -1.34       1.63      0.086      9.08       3.86        nan           5
sideways right 0.1 m/s   +0.00 -0.10 +0.00    -0.02 -0.09 +0.01    0.029    0.072      0      0     9.22       24.62       0.0       88.0    92.0      0.48       4.3     2.6        1.7      -1.43       -1.33       2.18      0.129     10.01       4.04        nan           0
stop                     +0.00 +0.00 +0.00    +0.00 +0.00 -0.00    0.009    0.006      0      0     6.79        8.87       0.0        0.0   100.0      1.00       nan     1.3        1.3      -1.25       -1.23      -0.39      0.002      0.56       1.38        0.1           0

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
Safety clamps (joint-steps clamped by limit / by rate): forward 0.2 m/s 254/0; forward 0.3 m/s 239/0; turn left 0.4 rad/s 64/0; turn right 0.4 rad/s 249/1; sideways left 0.1 m/s 105/0; sideways right 0.1 m/s 243/0
```

### astra_T1_clock@1500_mu1_40ms

Source: `outputs/floor/T_v8b_20261214/tours/astra_T1_clock@1500_mu1_40ms`

```
Policy: outputs/ppo/rough_velocity/astra_T1_clock
ONNX: /tmp/sim2sim_hprfsm1p/policy.onnx   checkpoint: outputs/ppo/rough_velocity/astra_T1_clock/checkpoints/model_1500.pt
Robot: astra_stance3_v8b (from configs/robots/astra_stance3_v8b.yaml), trunk +2.05 kg, trunk COM x -0.06 m   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, command delay 40 ms (8 physics steps)
Tour: team
Foot-floor friction: 1 (--floor-friction; the sliding friction of the foot geoms, which have contact priority over the floor, as in training's friction randomization; nominal 1)
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip + power cap in numpy every physics step)
Observation self-check: skipped
ONNX vs PyTorch on the tour's observations: max |diff| 9.54e-07 on 3600 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak  flight %  <3 feet %  diag %  min duty  swing cm   pitch  pitch min  rear calf  front calf  yaw drift  lat drift  max roll  max pitch  foot lift  knee>27 ms
hold                     +0.00 +0.00 +0.00    -0.00 +0.00 -0.00    0.005    0.004      0      0     5.79        7.47       0.0        0.0   100.0      1.00       nan     0.2        0.1      -1.24       -1.23      -0.40      0.001      0.40       0.19        0.1           0
forward 0.2 m/s          +0.20 +0.00 +0.00    +0.17 +0.03 -0.03    0.046    0.117      0      0    10.78       30.00       0.3       95.7    99.4      0.52       5.7    -2.8       -4.1      -1.31       -1.50     -11.28      0.098     10.07       4.06        nan           5
forward 0.3 m/s          +0.30 +0.00 +0.00    +0.28 +0.03 -0.05    0.049    0.114      0      0    10.68       30.00       0.3       95.7    99.1      0.52       6.9    -2.6       -4.1      -1.32       -1.49     -18.53      0.035      9.71       4.09        nan           5
stop                     +0.00 +0.00 +0.00    +0.00 +0.00 -0.00    0.007    0.004      0      0     6.94        7.70       0.0        0.0   100.0      1.00       nan     0.5        0.4      -1.26       -1.23      -0.43      0.003      0.50       0.49        0.1           0
turn left 0.4 rad/s      +0.00 +0.00 +0.40    -0.01 -0.01 +0.41    0.023    0.110      0      0    10.43       30.00       0.0       92.0    90.3      0.48       4.7     6.1        5.5      -1.57       -1.27        nan      0.059      6.66       6.98        nan           5
turn right 0.4 rad/s     +0.00 +0.00 -0.40    -0.06 +0.03 -0.38    0.070    0.114      0      0    10.13       26.57       0.3       94.6    93.4      0.44       4.4     0.8       -0.4      -1.37       -1.35        nan      0.325     11.10       2.50        nan           0
sideways left 0.1 m/s    +0.00 +0.10 +0.00    -0.01 +0.13 +0.01    0.041    0.094      0      0    10.95       30.00       1.7       90.0    86.3      0.48       4.0     3.1        2.3      -1.51       -1.34       3.40      0.120      9.20       4.03        nan           5
sideways right 0.1 m/s   +0.00 -0.10 +0.00    -0.02 -0.07 +0.00    0.038    0.104      0      0     9.04       29.13       0.0       82.3    90.0      0.52       3.8     2.4        1.5      -1.43       -1.33       1.36      0.114      9.87       4.14        nan           5
stop                     +0.00 +0.00 +0.00    +0.00 +0.00 -0.00    0.009    0.006      0      0     7.08        9.06       0.0        0.0   100.0      1.00       nan     1.1        1.1      -1.25       -1.23      -0.50      0.002      0.59       1.20        0.1           0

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
Safety clamps (joint-steps clamped by limit / by rate): forward 0.2 m/s 224/16; forward 0.3 m/s 225/32; turn left 0.4 rad/s 107/3; turn right 0.4 rad/s 237/0; sideways left 0.1 m/s 137/10; sideways right 0.1 m/s 239/0
```

## Known limits

- The joint armature (hip, thigh, calf 0.014, 0.012, 0.015 kg m^2) is an estimate, not a measurement; training randomized it (see `robot.yaml`, `domain_randomization`).
- The knee (calf) RMS torque is above the hip, thigh, calf 5, 5, 13 N m continuous rating in walking. In plain MuJoCo (eval/sim2sim) the knee RMS torque is 5.7 to 13.0 N m per tour segment. Watch motor temperatures; keep runs short.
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
hf upload <user>/ppo_rough_astra_v5 policies/released/ppo_rough_astra_v5 . --private
```
