---
library_name: onnx
tags:
- robotics
- reinforcement-learning
- legged-locomotion
- mujoco
license: apache-2.0
---

# ppo_rough_astra_v2

A velocity-tracking locomotion policy for the quadruped **astra_stance2**, trained with PPO in MuJoCo Warp (mjlab) on the `rough_velocity` task and exported to ONNX for onboard inference.

- Source run: `/home/aimlab/code/quadruped-locomotion/outputs/ppo/rough_velocity/astra_K_heading_3000_s1`
- Checkpoint: `model_3000.pt` (iteration 3000), copied here as `model.pt`
- Preset: `astra_K_heading`, seed 1, overrides none
- Exported from commit `122e30ae157dc5973dc64037da4879a67e6755c8-dirty` on 2026-12-03T20:16:03; training commit: not recorded in the run config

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
Policy: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v2
ONNX: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v2/policy.onnx   checkpoint: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v2/model.pt
Robot: astra_stance2   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, no delay
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip in numpy every physics step)
Observation self-check: PASS, max |diff| 1.19e-07 over 8 states (tol 1e-05)
ONNX vs PyTorch on the tour's observations: max |diff| 9.54e-07 on 1700 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak
stand                    +0.00 +0.00 +0.00    -0.00 +0.00 -0.01    0.004    0.012      0      0     7.13*       7.49
forward 0.5 m/s          +0.50 +0.00 +0.00    +0.34 -0.03 -0.03    0.177    0.054      0      0     8.28*      30.00
forward 1.0 m/s          +1.00 +0.00 +0.00    +0.92 -0.01 -0.01    0.091    0.066      0      0     9.28*      30.00
backward 0.5 m/s         -0.50 +0.00 +0.00    -0.44 +0.00 -0.01    0.093    0.042      0      0     6.25*      22.46
sideways left 0.4 m/s    +0.00 +0.40 +0.00    +0.01 +0.32 -0.01    0.093    0.039      0      0     6.37*      17.97
sideways right 0.4 m/s   +0.00 -0.40 +0.00    +0.01 -0.35 -0.02    0.067    0.048      0      0     7.35*      26.90
turn left 1.0 rad/s      +0.00 +0.00 +1.00    -0.01 +0.03 +1.00    0.040    0.067      0      0     6.75*      24.53
turn right 1.0 rad/s     +0.00 +0.00 -1.00    -0.01 -0.01 -1.02    0.024    0.084      0      0     6.42*      16.09
stand                    +0.00 +0.00 +0.00    -0.00 +0.00 +0.01    0.003    0.008      0      0     6.77*       6.79

Columns: command and actual are vx m/s, vy m/s, wz rad/s (trunk frame); rmse excludes the first 1 s of each segment and after each reset.
Knee = calf joints, N m, from the applied motor torque at every physics step; rms is the largest over the four legs, peak the largest |torque|.
* knee RMS above the continuous rating (5.0 N m).
Safety clamps (joint-steps clamped by limit / by rate): forward 1.0 m/s 5/35; turn right 1.0 rad/s 11/0
```

### A6_ladders

Source: `outputs/courses/A6_ladders`

```
Course: ladders (ladders)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.
Ladders: slope, stairs, curb, friction, slippery_decline, rough, blocks, wave

Capability profile: median level (its value); an attempt's score is the highest level it fully exited
run                                   slope            stairs              curb          friction  slippery_decline             rough            blocks              wave
astra_K_heading_s1               5 (25 deg)        5 (0.12 m)        4 (0.13 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        6 (0.15 m)        5 (0.11 m)
astra_K_heading_3000_s1          5 (25 deg)        5 (0.12 m)        4 (0.13 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        6 (0.15 m)        5 (0.11 m)
astra_K_heading_s0               5 (25 deg)        4 (0.10 m)        3 (0.10 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        5 (0.12 m)        5 (0.11 m)
astra_K_heading_3000_s0          5 (25 deg)        5 (0.12 m)        4 (0.13 m)       7 (mu 0.12)       5 (mu 0.18)        4 (0.08 m)        6 (0.15 m)        5 (0.11 m)

Run: astra_K_heading_s1
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      5/6     25 deg   5.0-5.0     0  100% 100% 100% 100% 100% 0%         L6 ramp up (stuck 8, fell 7, out_of_bounds 1)
stairs                 16      5/7     0.12 m   4.0-5.0     0  100% 100% 100% 94% 62% 19% 0%       L6 stairs up (stuck 3, fell 4)
curb                   16      4/6     0.13 m   4.0-4.0     0  100% 100% 100% 100% 19% 0%          L5 curb up (fell 4, stuck 6)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
rough                  16      4/6     0.08 m   4.0-4.2     0  100% 100% 100% 88% 25% 6%           L5 rough (fell 9, stuck 1)
blocks                 16      6/6     0.15 m   5.0-6.0    10  100% 100% 100% 94% 94% 62%          L6 blocks (fell 2, stuck 2)
wave                   16      5/5     0.11 m   5.0-5.0    14  100% 100% 100% 100% 88%             L5 wave (fell 1, stuck 1)

Run: astra_K_heading_3000_s1
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      5/6     25 deg   5.0-5.0     0  100% 100% 100% 100% 100% 19%        L6 ramp up (stuck 13)
stairs                 16      5/7     0.12 m   5.0-6.0     0  100% 100% 100% 100% 88% 31% 0%      L6 stairs up (fell 2, stuck 4)
curb                   16      4/6     0.13 m   3.0-4.0     0  100% 100% 100% 69% 19% 0%           L5 curb up (stuck 2, fell 5)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
rough                  16      4/6     0.08 m   4.0-4.0     0  100% 100% 100% 88% 19% 0%           L5 rough (stuck 4, fell 6)
blocks                 16      6/6     0.15 m   6.0-6.0    15  100% 100% 100% 100% 100% 94%        L6 blocks (stuck 1)
wave                   16      5/5     0.11 m   5.0-5.0    16  100% 100% 100% 100% 100%            -

Run: astra_K_heading_s0
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      5/6     25 deg   4.0-5.2     2  100% 100% 100% 94% 62% 25%          L5 ramp up (stuck 5)
stairs                 16      4/7     0.10 m   4.0-5.0     0  100% 100% 94% 81% 38% 0% 0%         L5 stairs up (fell 4, stuck 1)
curb                   16      3/6     0.10 m   3.0-3.0     0  100% 100% 88% 6% 0% 0%              L4 curb up (fell 4, stuck 3)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
... (898 more lines in eval/A6_ladders/summary.txt)
```

### A6_gauntlet_directions

Source: `outputs/courses/A6_gauntlet_directions`

```
Course: gauntlet (gauntlet_directions)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.

Run: astra_K_heading_s1
16 attempts; finished 16; median time 160.7 s; falls 0

section                  mode  entered  done   rate  median s  speed  hdg deg  v rmse  wz rmse  settle s  falls  t/o
start                 forward       16    16   100%       3.0   0.68      0.5    0.23     0.07       0.0      0    0
left                     left       16    16   100%      15.7   0.25     18.2    0.13     0.07       1.6      0    0
right                   right       16    16   100%      14.3   0.28     50.6    0.08     0.08       3.1      0    0
backward             backward       16    16   100%      10.2   0.39     22.2    0.11     0.08       1.6      0    0
diagonal              diag_fl       16    16   100%      10.1   0.39     40.5    0.11     0.09       2.4      0    0
spin                     spin       16    16   100%       9.8   0.20     14.0    0.16     0.10       0.7      0    0
side up 10               left       16    16   100%      13.0   0.26     18.1    0.17     0.11       1.7      0    0
side top                 left       16    16   100%       5.5   0.27      0.6    0.09     0.05       0.0      0    0
side down 10            right       16    16   100%      11.5   0.35     57.1    0.12     0.10       3.2      0    0
fwd up 10             forward       16    16   100%       7.1   0.57     28.9    0.16     0.15       1.9      0    0
back down 10         backward       16    16   100%      10.1   0.39     63.3    0.17     0.13       3.3      0    0
diag rough            diag_fr       16    16   100%      13.9   0.36     34.3    0.15     0.12       2.5      0    0
side slippery            left       16    16   100%      17.1   0.21     29.9    0.15     0.10       2.4      0    0
back curb up         backward       16    16   100%       3.1   0.16     40.8    0.24     0.17       1.7      0    0
back curb top        backward       16    16   100%       4.4   0.45      0.8    0.08     0.05       0.0      0    0
back curb down       backward       16    16   100%       1.6   0.30      1.9    0.25     0.14       0.0      0    0
fwd stairs up         forward       16    16   100%       3.9   0.24    103.7    0.21     0.21       3.4      0    0
fwd stairs landing    forward       16    16   100%       2.1   0.71      3.6    0.18     0.09       0.1      0    0
fwd stairs down       forward       16    16   100%       1.1   0.80      1.7    0.13     0.13       0.0      0    0
finish                forward       16    16   100%       2.5   0.79      0.8    0.09     0.09       0.0      0    0
spin 'spin': completed 16/16; median spin time 6.5 s, median drift 0.15 m (spin start to spin end)

rate: completed / entered;  median s: time in the section of those that got through;  speed: mean forward m/s;  hdg deg: RMS error to the mode's body yaw (spins excluded);  v rmse / wz rmse: body-frame command tracking RMSE, m/s and rad/s;  settle s: mean time with heading error above 15 deg.
falls / t/o: attempts that ended in this section by a fall (or leaving the terrain) / by timeout or getting stuck. An attempt ends in the furthest section it had entered, so entered = done + falls + t/o.

Run: astra_K_heading_3000_s1
16 attempts; finished 16; median time 168.3 s; falls 0

section                  mode  entered  done   rate  median s  speed  hdg deg  v rmse  wz rmse  settle s  falls  t/o
start                 forward       16    16   100%       3.2   0.63      0.7    0.25     0.06       0.0      0    0
left                     left       16    16   100%      14.6   0.27     18.3    0.11     0.06       1.5      0    0
right                   right       16    16   100%      15.2   0.26     48.8    0.08     0.08       3.1      0    0
backward             backward       16    16   100%       9.9   0.40     22.9    0.10     0.08       1.6      0    0
... (101 more lines in eval/A6_gauntlet_directions/summary.txt)
```

## Known limits

- The joint armature (0.015 kg m^2) is an estimate, not a measurement; training randomized it (see `robot.yaml`, `domain_randomization`).
- The knee (calf) RMS torque is above the 5 N m continuous rating in walking. In plain MuJoCo (eval/sim2sim) the knee RMS torque is 6.2 to 9.3 N m per tour segment. Watch motor temperatures; keep runs short.
- Slow forward commands are undershot in plain MuJoCo: 0.5 m/s gives 0.34 m/s and 1.0 m/s gives 0.92 m/s (v1: 0.49 and 1.01). Other commands track like v1. v2 is the better terrain policy (ladders, fewer base contacts); for first flat-ground hardware tests at low speed, v1 tracks better.
- Heading commands were a training-only aid (70% of training environments turned to a sampled heading). On the robot, command wz directly.
- Hardware test outcome: **TODO** (hanging, standing, gantry, free walking; see docs/deployment_checklist.md).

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
hf upload <user>/ppo_rough_astra_v2 policies/released/ppo_rough_astra_v2 . --private
```
