---
library_name: onnx
tags:
- robotics
- reinforcement-learning
- legged-locomotion
- mujoco
license: apache-2.0
---

# ppo_rough_astra_v1

A velocity-tracking locomotion policy for the quadruped **astra_stance2**, trained with PPO in MuJoCo Warp (mjlab) on the `rough_velocity` task and exported to ONNX for onboard inference.

- Source run: `outputs/ppo/rough_velocity/astra_K_heading_s1` (in the training repository)
- Checkpoint: `model_1500.pt` (iteration 1500), copied here as `model.pt`
- Preset: `astra_K_heading`, seed 1, overrides none
- Exported from commit `9e7b69766a115fca2a40ab1c03cf3206e3a71a87-dirty` on 2026-12-02T19:34:33; training commit: not recorded in the run config

## Why this policy

Chosen on 2026-12-02 from phase A4: four single-change variants of the `astra_J_rough` baseline,
two seeds each at 1500 iterations, scored on held-out courses (ladders, graded gauntlet,
directional gauntlet) and a flat tour.

- `astra_K_heading` (heading commands for 70% of training envs) fixes a curriculum stall: mean
  terrain level 5.48 against the baseline's 1.78.
- It is the only preset where both seeds finish the directional course (16/16 each). Summed
  ladder levels are 26 and 28 (baseline at 1500: 26 and 17), with 9 and 7 falls on the graded
  gauntlet and a median furthest level of L5 of 5.
- Seed 1 is released: it has the higher ladder sum, the fewest graded falls and the lowest
  tour tracking error (0.218).
- The other variants (heavier torque penalty, taller stance, stand-still reward) did not bring
  knee torque under the rating, and each had a weak or collapsed seed.

The full course summaries are in `eval/`; the A4 tables compare it with every variant.

## Files

| File | What |
|---|---|
| `policy.onnx` | the actor, opset 17: input `obs` [batch, 45] float32, output `action` [batch, 12] float32 |
| `policy_spec.json` | the machine-readable contract below: observation layout, joint order, action mapping, gains, rate, conventions |
| `model.pt` | the PyTorch checkpoint |
| `config.yaml` | the full training config (algorithm, task, robot) |
| `robot.yaml` | the robot section of that config |
| `eval/` | evaluation summaries |

## Observation

One float32 vector of 45 values, terms in this order. Feed raw values: the observation normalization (running mean and std from training) is baked into the ONNX graph. No noise, no clipping, no extra scaling. Joints are in `joint_names` order and in this project's joint convention (see Conventions). Projected gravity is R^T [0, 0, -1] with R the trunk orientation (world from trunk), so a level robot reads [0, 0, -1].

| Term | Slice | Dim | Units | Frame | Meaning |
|---|---|---|---|---|---|
| `base_ang_vel` | 0:3 | 3 | rad/s | body (trunk) frame: x forward, y left, z up | angular velocity of the trunk |
| `projected_gravity` | 3:6 | 3 | unit vector (dimensionless) | body (trunk) frame | R^T [0, 0, -1]: gravity direction seen from the trunk; [0, 0, -1] when level |
| `velocity_command` | 6:9 | 3 | m/s, m/s, rad/s | body (trunk) frame, (vx, vy, wz) | commanded planar velocity and yaw rate |
| `joint_pos_rel` | 9:21 | 12 | rad | joint space, joint_names order, this project's convention | q - default_joint_pos |
| `joint_vel` | 21:33 | 12 | rad/s | joint space, joint_names order, this project's convention | dq |
| `last_action` | 33:45 | 12 | dimensionless (raw policy output) | joint space, joint_names order | the previous step's ONNX output, before scaling (zeros at start) |

## Action

12 values, one per joint in `joint_names` order. The target joint position is

    q_target = default_joint_pos + scale_per_joint * action

with scale mode `absolute` and scale 0.25 (per joint: 0.25 rad per unit action). No clipping. The raw `action` (before scaling) is the `last_action` term of the next observation; it starts at zeros.

The motor drivers run a PD law `tau = kp (q_target - q) - kd dq`, clipped at the torque limit (dc_motor model in training: tau = kp * (q_target - q) - kd * dq, clipped to +-torque_limit and to the torque-speed line saturation_effort * (1 -+ dq / no_load_speed); evaluated at the motor driver's rate (training: every physics step)).

## Rate, joints and conventions

- Policy rate: **50 Hz** (control dt 0.02 s = physics dt 0.005 s x decimation 4). Training randomized a command delay of [0, 1] control steps.
- Commands: vx in [-1.0, 1.0] m/s, vy in [-0.5, 0.5] m/s, wz in [-1.0, 1.0] rad/s, trunk frame.
- Frames: trunk frame x forward, y left, z up. The gyro must be rotated into it.
- Joint convention: this project's: hip 0 = leg vertical, thigh 0 = straight down, calf 0 = in line with the thigh; positive about the joint axes of the MJCF model.
- Motor convention: `q_motor = offset + sign * q_policy;  dq_motor = sign * dq_policy` (inverse `q_policy = sign * (q_motor - offset);  dq_policy = sign * dq_motor`). motor = the URDF's zero and direction; true for the motors only if the firmware uses the URDF's zero. Verify on the bench.

| # | Joint | Default (rad) | Action scale | kp | kd | Torque limit (N m) | Continuous (N m) | hw sign | hw offset (rad) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `FR_hip_joint` | +0.200 | 0.25 | 50 | 2 | 30 | 5 | +1 | 0.0000 |
| 1 | `FR_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 2 | `FR_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 5 | +1 | 3.1416 |
| 3 | `FL_hip_joint` | -0.200 | 0.25 | 50 | 2 | 30 | 5 | -1 | 0.0000 |
| 4 | `FL_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 5 | `FL_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 5 | +1 | 3.1416 |
| 6 | `RR_hip_joint` | +0.200 | 0.25 | 50 | 2 | 30 | 5 | +1 | 0.0000 |
| 7 | `RR_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 8 | `RR_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 5 | +1 | 3.1416 |
| 9 | `RL_hip_joint` | -0.200 | 0.25 | 50 | 2 | 30 | 5 | -1 | 0.0000 |
| 10 | `RL_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 11 | `RL_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 5 | +1 | 3.1416 |

Armature in the model: 0.015 kg m^2; joint friction hip, thigh, calf 0.2, 0.2, 2 N m.

## Evaluation

### Sim2sim (plain CPU MuJoCo, the onboard code path)

`scripts/sim2sim.py`: this ONNX file, the observation builder, the safety layer and the 50 Hz runner on `mujoco.mj_step` with the PD + DC-motor torque law in numpy at physics rate, flat ground, nominal model. Full output in `eval/sim2sim/`.

```
Policy: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v1
ONNX: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v1/policy.onnx   checkpoint: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v1/model.pt
Robot: astra_stance2   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, no delay
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip in numpy every physics step)
Observation self-check: PASS, max |diff| 1.19e-07 over 8 states (tol 1e-05)
ONNX vs PyTorch on the tour's observations: max |diff| 7.15e-07 on 1700 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak
stand                    +0.00 +0.00 +0.00    -0.01 -0.00 -0.02    0.009    0.019      0      0     7.24*       7.85
forward 0.5 m/s          +0.50 +0.00 +0.00    +0.49 +0.04 +0.00    0.066    0.043      0      0     8.46*      29.27
forward 1.0 m/s          +1.00 +0.00 +0.00    +1.01 +0.07 +0.00    0.089    0.075      0      0     9.80*      30.00
backward 0.5 m/s         -0.50 +0.00 +0.00    -0.43 +0.03 -0.03    0.117    0.070      0      0     6.90*      27.32
sideways left 0.4 m/s    +0.00 +0.40 +0.00    +0.00 +0.31 -0.01    0.102    0.051      0      0     7.00*      20.92
sideways right 0.4 m/s   +0.00 -0.40 +0.00    +0.04 -0.38 +0.00    0.059    0.037      0      0     7.94*      25.63
turn left 1.0 rad/s      +0.00 +0.00 +1.00    +0.00 +0.06 +0.98    0.072    0.067      0      0     7.03*      30.00
turn right 1.0 rad/s     +0.00 +0.00 -1.00    -0.01 +0.05 -0.99    0.067    0.086      0      0     7.00*      22.84
stand                    +0.00 +0.00 +0.00    -0.00 -0.01 -0.01    0.010    0.016      0      0     7.44*       8.10

Columns: command and actual are vx m/s, vy m/s, wz rad/s (trunk frame); rmse excludes the first 1 s of each segment and after each reset.
Knee = calf joints, N m, from the applied motor torque at every physics step; rms is the largest over the four legs, peak the largest |torque|.
* knee RMS above the continuous rating (5.0 N m).
Safety clamps (joint-steps clamped by limit / by rate): forward 1.0 m/s 10/51; backward 0.5 m/s 1/1; sideways right 0.4 m/s 9/0; turn left 1.0 rad/s 4/0; turn right 1.0 rad/s 10/0
```

### A4_ladders

Source: `outputs/courses/A4_ladders`

```
Course: ladders (ladders)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.
Ladders: slope, stairs, curb, friction, slippery_decline, rough, blocks, wave

Capability profile: median level (its value); an attempt's score is the highest level it fully exited
run                                         slope            stairs              curb          friction  slippery_decline             rough            blocks              wave
astra_J_rough_s0@model_1500            5 (25 deg)        5 (0.12 m)        3 (0.10 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        5 (0.12 m)        4 (0.09 m)
astra_J_rough_s1@model_1500            4 (20 deg)        1 (0.04 m)        1 (0.04 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        2 (0.06 m)        5 (0.11 m)
astra_J_rough_s0@model_3000            5 (25 deg)        5 (0.12 m)        5 (0.16 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        6 (0.15 m)        5 (0.11 m)
astra_K_heading_s0@model_1500          5 (25 deg)        4 (0.10 m)        3 (0.10 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        5 (0.12 m)        5 (0.11 m)
astra_K_heading_s1@model_1500          5 (25 deg)        4 (0.10 m)        4 (0.13 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        6 (0.15 m)        5 (0.11 m)
astra_L_torque_s0@model_1500           4 (20 deg)        3 (0.08 m)        2 (0.07 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        5 (0.12 m)        5 (0.11 m)
astra_L_torque_s1@model_1500           4 (20 deg)        4 (0.10 m)        3 (0.10 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        5 (0.12 m)        5 (0.11 m)
astra_M_tall_s0@model_1500             4 (20 deg)        4 (0.10 m)        4 (0.13 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        6 (0.15 m)        4 (0.09 m)
astra_M_tall_s1@model_1500             4 (20 deg)        3 (0.08 m)        3 (0.10 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        4 (0.10 m)        4 (0.09 m)
astra_N_stand_s0@model_1500            4 (20 deg)        2 (0.06 m)        2 (0.07 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        2 (0.06 m)        4 (0.09 m)
astra_N_stand_s1@model_1500                 0 (-)             0 (-)             0 (-)             0 (-)             0 (-)             0 (-)             0 (-)             0 (-)

Run: astra_J_rough_s0@model_1500
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      5/6     25 deg   4.0-5.0     0  100% 100% 100% 100% 69% 0%          L6 ramp up (fell 6, stuck 5)
stairs                 16      5/7     0.12 m   4.0-5.0     1  100% 100% 94% 81% 56% 6% 6%         L6 stairs up (stuck 3, fell 2)
curb                   16      3/6     0.10 m   3.0-4.0     0  100% 100% 100% 38% 6% 0%            L4 curb up (fell 9, stuck 1)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
rough                  16      4/6     0.08 m   4.0-5.0     1  100% 100% 100% 94% 31% 6%           L5 rough (fell 9)
blocks                 16      5/6     0.12 m   5.0-6.0     7  100% 100% 100% 100% 100% 44%        L6 blocks (fell 8, stuck 1)
wave                   16      4/5     0.09 m   3.0-4.0     3  100% 100% 94% 62% 19%               L4 wave (fell 3, stuck 2)

Run: astra_J_rough_s1@model_1500
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      4/6     20 deg   4.0-5.0     0  100% 100% 100% 100% 38% 0%          L5 ramp up (stuck 10)
stairs                 16      1/7     0.04 m   1.0-2.0     0  94% 50% 6% 0% 0% 0% 0%              L3 stairs up (fell 7)
curb                   16      1/6     0.04 m   1.0-2.0     0  100% 50% 0% 0% 0% 0%                L3 curb up (stuck 7, fell 1)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
rough                  16      4/6     0.08 m   3.8-4.0     0  100% 100% 94% 75% 19% 0%            L5 rough (fell 7, stuck 2)
blocks                 16      2/6     0.06 m   2.0-2.2     0  100% 81% 25% 0% 0% 0%               L3 blocks (stuck 9)
wave                   16      5/5     0.11 m   4.0-5.0    11  100% 100% 100% 88% 69%              L5 wave (stuck 1, fell 2)

... (2522 more lines in eval/A4_ladders/summary.txt)
```

### A4_gauntlet_graded

Source: `outputs/courses/A4_gauntlet_graded`

```
Course: gauntlet (gauntlet_graded)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.

Run: astra_J_rough_s0@model_1500
16 attempts; finished 0; median time - s; falls 11
furthest level reached: median L4 of L5 (per attempt: L3, L3, L3, L4, L4, L4, L4, L4, L4, L4, L4, L5, L5, L5, L5, L5)

section                mu  entered  done   rate  median s  speed    CoT  falls  t/o
start                1.00       16    16   100%       3.0   0.67   0.29      0    0
L1 low friction      0.80       16    16   100%       3.8   0.79   0.28      0    0
L1 ramp up           1.00       16    16   100%       4.2   0.72   0.27      0    0
L1 ramp top          1.00       16    16   100%       2.0   0.76   0.28      0    0
L1 ramp down         1.00       16    16   100%       3.4   0.88   0.30      0    0
L1 rough             1.00       16    16   100%       3.8   0.78   0.30      0    0
L1 stairs up         1.00       16    16   100%       1.5   0.83   0.39      0    0
L1 stairs landing    1.00       16    16   100%       1.9   0.79   0.29      0    0
L1 stairs down       1.00       16    16   100%       1.4   0.83   0.35      0    0
L1 blocks            1.00       16    16   100%       4.1   0.78   0.29      0    0
L1 curb up           1.00       16    16   100%       0.6   0.77   0.28      0    0
L1 curb top          1.00       16    16   100%       2.5   0.79   0.29      0    0
L1 curb down         1.00       16    16   100%       0.6   0.81   0.32      0    0
L1 wave              1.00       16    16   100%       3.8   0.80   0.32      0    0
L2 low friction      0.60       16    16   100%       3.8   0.79   0.27      0    0
L2 ramp up           1.00       16    16   100%       3.6   0.84   0.37      0    0
L2 ramp top          1.00       16    16   100%       1.9   0.80   0.30      0    0
L2 ramp down         1.00       16    16   100%       3.5   0.85   0.38      0    0
L2 rough             1.00       16    16   100%       3.9   0.77   0.36      0    0
L2 stairs up         1.00       16    16   100%       1.5   0.84   0.58      0    0
L2 stairs landing    1.00       16    16   100%       1.9   0.78   0.31      0    0
L2 stairs down       1.00       16    16   100%       1.5   0.77   0.48      0    0
L2 blocks            1.00       16    16   100%       4.3   0.75   0.36      0    0
L2 curb up           1.00       16    16   100%       0.7   0.73   0.29      0    0
L2 curb top          1.00       16    16   100%       2.6   0.78   0.29      0    0
L2 curb down         1.00       16    16   100%       0.6   0.80   0.40      0    0
L2 wave              1.00       16    16   100%       3.6   0.82   0.47      0    0
L3 low friction      0.45       16    16   100%       3.9   0.78   0.29      0    0
L3 ramp up           1.00       16    16   100%       3.6   0.83   0.52      0    0
L3 ramp top          1.00       16    16   100%       1.9   0.79   0.35      0    0
L3 ramp down         1.00       16    16   100%       3.7   0.82   0.44      0    0
L3 rough             1.00       16    16   100%       4.3   0.68   0.65      0    0
... (868 more lines in eval/A4_gauntlet_graded/summary.txt)
```

### A4_gauntlet_directions

Source: `outputs/courses/A4_gauntlet_directions`

```
Course: gauntlet (gauntlet_directions)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.

Run: astra_J_rough_s0@model_1500
16 attempts; finished 16; median time 156.2 s; falls 0

section                  mode  entered  done   rate  median s  speed  hdg deg  v rmse  wz rmse  settle s  falls  t/o
start                 forward       16    16   100%       3.0   0.67      0.4    0.24     0.06       0.0      0    0
left                     left       16    16   100%      12.0   0.33     21.0    0.12     0.07       1.6      0    0
right                   right       16    16   100%      14.2   0.28     51.1    0.09     0.07       3.2      0    0
backward             backward       16    16   100%      10.4   0.39     21.9    0.11     0.08       1.5      0    0
diagonal              diag_fl       16    16   100%      10.2   0.39     39.8    0.11     0.09       2.3      0    0
spin                     spin       16    16   100%       9.7   0.21     13.7    0.15     0.10       0.7      0    0
side up 10               left       16    16   100%      20.3   0.20     16.2    0.17     0.10       1.6      0    0
side top                 left       16    16   100%       4.5   0.33      0.6    0.08     0.05       0.0      0    0
side down 10            right       16    16   100%       9.8   0.41     62.1    0.17     0.13       3.2      0    0
fwd up 10             forward       16    16   100%       6.4   0.63     29.7    0.15     0.15       1.8      0    0
back down 10         backward       16    16   100%      10.4   0.38     63.1    0.19     0.14       3.4      0    0
diag rough            diag_fr       16    16   100%      13.4   0.37     35.2    0.16     0.12       2.5      0    0
side slippery            left       16    16   100%      12.9   0.31     35.8    0.10     0.09       2.4      0    0
back curb up         backward       16    16   100%       3.4   0.15     50.4    0.24     0.42       2.3      0    0
back curb top        backward       16    16   100%       4.5   0.45      1.2    0.10     0.05       0.0      0    0
back curb down       backward       16    16   100%       1.8   0.29      1.6    0.26     0.12       0.0      0    0
fwd stairs up         forward       16    16   100%       3.8   0.24    103.2    0.19     0.26       3.5      0    0
fwd stairs landing    forward       16    16   100%       2.1   0.68      4.6    0.21     0.08       0.1      0    0
fwd stairs down       forward       16    16   100%       1.1   0.78      1.8    0.12     0.15       0.0      0    0
finish                forward       16    16   100%       2.6   0.78      1.0    0.09     0.07       0.0      0    0
spin 'spin': completed 16/16; median spin time 6.4 s, median drift 0.17 m (spin start to spin end)

rate: completed / entered;  median s: time in the section of those that got through;  speed: mean forward m/s;  hdg deg: RMS error to the mode's body yaw (spins excluded);  v rmse / wz rmse: body-frame command tracking RMSE, m/s and rad/s;  settle s: mean time with heading error above 15 deg.
falls / t/o: attempts that ended in this section by a fall (or leaving the terrain) / by timeout or getting stuck. An attempt ends in the furthest section it had entered, so entered = done + falls + t/o.

Run: astra_J_rough_s1@model_1500
16 attempts; finished 0; median time - s; falls 0

section                  mode  entered  done   rate  median s  speed  hdg deg  v rmse  wz rmse  settle s  falls  t/o
start                 forward       16    16   100%       3.1   0.65      0.4    0.24     0.06       0.0      0    0
left                     left       16    16   100%      13.8   0.29     19.3    0.10     0.08       1.6      0    0
right                   right       16    16   100%      13.8   0.29     51.6    0.08     0.09       3.1      0    0
backward             backward       16    16   100%       9.8   0.41     23.1    0.11     0.09       1.5      0    0
... (304 more lines in eval/A4_gauntlet_directions/summary.txt)
```

### astra_K_heading_s1

Source: `outputs/courses/A4_tours/astra_K_heading_s1`

```
Run: outputs/ppo/rough_velocity/astra_K_heading_s1
Checkpoint: outputs/ppo/rough_velocity/astra_K_heading_s1/checkpoints/model_1500.pt
Task: rough_velocity   robot: astra_stance2   scenario: tour
16 robots x 32.0 s;  falls: 0 (0 robots fell at least once)

segment                                    command           actual (mean)  rmse xy  rmse wz  falls
stand                            +0.00 +0.00 +0.00       -0.01 -0.01 -0.02    0.023    0.033      0
walk forward 0.5 m/s             +0.50 +0.00 +0.00       +0.42 +0.02 -0.00    0.128    0.064      0
forward 1.0 m/s                  +1.00 +0.00 +0.00       +0.94 +0.03 +0.02    0.144    0.125      0
backward 0.5 m/s                 -0.50 +0.00 +0.00       -0.39 -0.01 -0.02    0.173    0.076      0
sideways left 0.4 m/s            +0.00 +0.40 +0.00       +0.02 +0.29 -0.01    0.155    0.079      0
sideways right 0.4 m/s           +0.00 -0.40 +0.00       +0.03 -0.30 +0.01    0.157    0.086      0
turn left 1.0 rad/s              +0.00 +0.00 +1.00       +0.01 +0.03 +0.93    0.104    0.118      0
turn right 1.0 rad/s             +0.00 +0.00 -1.00       +0.00 +0.01 -0.93    0.108    0.190      0
forward + turn                   +0.50 +0.00 +0.50       +0.44 +0.05 +0.47    0.119    0.087      0
stand                            +0.00 +0.00 +0.00       -0.02 -0.00 -0.02    0.052    0.046      0

Columns: command and actual are vx m/s, vy m/s, wz rad/s; rmse excludes the first 1 s of each segment and after each fall.

Joint torque, N m: RMS and peak |torque|, largest over the four legs (same steps as rmse)
segment                         hip rms  thigh rms   calf rms    hip peak  thigh peak   calf peak
stand                             2.02       4.98       7.64*        5.83        8.72       11.69
walk forward 0.5 m/s              3.04       3.65       9.20*       15.26       30.00       30.00
forward 1.0 m/s                   3.94       6.10*     11.85*       27.40       30.00       30.00
backward 0.5 m/s                  3.16       6.00*      7.63*       22.46       30.00       30.00
sideways left 0.4 m/s             3.10       5.68*      8.72*       18.04       27.75       30.00
sideways right 0.4 m/s            4.37       5.40*      8.94*       23.03       25.81       30.00
turn left 1.0 rad/s               4.48       5.96*      8.67*       18.24       24.33       30.00
turn right 1.0 rad/s              4.41       5.36*      8.26*       19.78       30.00       30.00
forward + turn                    4.06       4.70       9.13*       19.59       27.83       30.00
stand                             2.37       5.18*      7.48*        7.90       18.02       30.00
* RMS above the continuous torque rating (hip 5, thigh 5, calf 5 N m; robot config actuator.continuous_torque) on at least one leg.

Gait (same steps as rmse): swing foot clearance median / p90 mm, thigh and calf excursion p95-p5 rad, mean calf rad, trunk m, stride Hz, duty, power W
segment                       clear   p90  thigh   calf  calf q  trunk  stride  duty  power
stand                           320   320   0.03   0.03   -1.04  0.659    0.05  0.75      1
walk forward 0.5 m/s            150   576   0.34   0.28   -1.11  0.660    1.28  0.51     31
forward 1.0 m/s                 132   372   0.63   0.64   -1.27  0.531    1.94  0.46    150
backward 0.5 m/s                 48   151   0.59   0.26   -1.06  0.484    1.43  0.52     34
sideways left 0.4 m/s            28   277   0.19   0.22   -1.11  0.507    1.56  0.51     24
... (32 more lines in eval/astra_K_heading_s1/summary.txt)
```

## Known limits

- The joint armature (0.015 kg m^2) is an estimate, not a measurement; training randomized it (see `robot.yaml`, `domain_randomization`).
- **The knee (calf) RMS torque is above the 5 N m continuous rating, standing as well as walking.** In plain MuJoCo (eval/sim2sim) it is 6.9 to 9.8 N m RMS per tour segment (7.2 standing), and peaks reach the 30 N m clip. Reward shaping (phase A4) did not fix this, so it is a hardware question (motor thermal limits, gear ratio). Watch motor temperatures and keep runs short.
- Sim2sim covers flat ground only, with the nominal model, no randomization and no action delay.
- Not yet run on hardware.
- Heading commands were a training-only aid (70% of training environments turned to a sampled heading). On the robot, command wz directly.
- Hardware test outcome: **TODO** (hanging, standing, gantry, free walking; see docs/deployment_checklist.md).

## License

Apache-2.0, for the weights and every file here. The policy was trained with PPO in
simulation on velocity commands only; no motion-capture data went into it. (Policies trained
on the project's retargeted motion clips, AMP or DeepMimic, inherit those sources'
non-commercial terms and should be released as `cc-by-nc-4.0` instead.)

## Run it with onnxruntime

```python
import json, numpy as np, onnxruntime as ort

spec = json.load(open("policy_spec.json"))
sess = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])
default = np.array(spec["joints"]["default_joint_pos"])
scale = np.array(spec["action"]["scale_per_joint"])

obs = np.zeros((1, 45), dtype=np.float32)   # build it as in the Observation table
action = sess.run(["action"], {"obs": obs})[0][0]
q_target = default + scale * action                 # rad, project joint convention
```

The repository's `quadruped_rl.deploy` package has the full loop: `ObservationBuilder` (sensors to observation, motor/joint conversion), `SafetyLayer` (joint and rate clamps, tilt cutoff, watchdog, latched e-stop) and `PolicyRunner` (50 Hz loop over a `HardwareInterface` the robot code implements).

## Upload

```bash
hf auth login                      # once, with a write token
hf upload <user>/ppo_rough_astra_v1 policies/released/ppo_rough_astra_v1 . --private
```
