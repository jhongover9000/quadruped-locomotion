---
library_name: onnx
tags:
- robotics
- reinforcement-learning
- legged-locomotion
- mujoco
# license: TODO, the team picks one before publishing
---

# ppo_rough_astra_v4

A velocity-tracking locomotion policy for the quadruped **astra_stance3**, trained with PPO in MuJoCo Warp (mjlab) on the `rough_velocity` task and exported to ONNX for onboard inference.

- Source run: `/home/aimlab/code/quadruped-locomotion/outputs/ppo/rough_velocity/astra_O4_trot`
- Checkpoint: `model_1500.pt` (iteration 1500), copied here as `model.pt`
- Preset: `astra_O4_trot`, seed 0, overrides none
- Exported from commit `e001887d3be9db0073f368aed623105609362655-dirty` on 2026-12-09T10:49:04; training commit: not recorded in the run config

## Files

| File | What |
|---|---|
| `policy.onnx` | the actor, opset 17: input `obs` [batch, 45] float32, output `action` [batch, 12] float32 |
| `policy_spec.json` | the machine-readable contract below: observation layout, joint order, action mapping, gains, rate, conventions |
| `test_vectors.json` | 64 test vectors: `obs` [64, 45] and the ONNX `action` for each, float32; a port of the network should reproduce every action within 0.0001 (max abs). How the observations were made: `generation` in the file |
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

The motor drivers run a PD law `tau = kp (q_target - q) - kd dq`, clipped at the torque limit (dc_motor model in training: tau = kp * (q_target - q) - kd * dq, clipped to +-torque_limit and to the torque-speed line saturation_effort * (1 -+ dq / no_load_speed), then, while motoring (tau * dq > 0), to |tau| <= efficiency * power_limit_w / |dq|; evaluated at the motor driver's rate (training: every physics step)).

## Rate, joints and conventions

- Policy rate: **50 Hz** (control dt 0.02 s = physics dt 0.005 s x decimation 4). Training randomized a command delay of [0, 1] control steps.
- Commands: vx in [-0.2, 0.3] m/s, vy in [-0.15, 0.15] m/s, wz in [-0.5, 0.5] rad/s, trunk frame.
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

Armature in the model: 0.015 kg m^2; joint friction hip, thigh, calf 0.5, 0.2, 2 N m.

## Evaluation

### O4_ladders

Source: `outputs/courses/O4_ladders`

```
Course: ladders (ladders)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.
Ladders: slope, stairs, curb, friction, slippery_decline, rough, blocks, wave

Capability profile: median level (its value); an attempt's score is the highest level it fully exited
run                          slope            stairs              curb          friction  slippery_decline             rough            blocks              wave
astra_O3_rigid          3 (15 deg)             0 (-)             0 (-)       7 (mu 0.12)       5 (mu 0.18)        2 (0.04 m)             0 (-)        2 (0.05 m)
astra_O4_trot                0 (-)        1 (0.04 m)        1 (0.04 m)       7 (mu 0.12)       5 (mu 0.18)        3 (0.06 m)        3 (0.08 m)        3 (0.07 m)

Run: astra_O3_rigid
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      3/6     15 deg   3.0-3.0     0  100% 100% 100% 0% 0% 0%             L4 ramp down (stuck 15)
stairs                 16      0/7          -   0.0-0.0     0  0% 0% 0% 0% 0% 0% 0%                L1 stairs up (stuck 15)
curb                   16      0/6          -   0.0-0.0     0  0% 0% 0% 0% 0% 0%                   L1 curb up (stuck 15)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
rough                  16      2/6     0.04 m   2.0-2.0     0  100% 81% 0% 0% 0% 0%                L3 rough (stuck 12)
blocks                 16      0/6          -   0.0-1.0     0  44% 0% 0% 0% 0% 0%                  L1 rest (stuck 9)
wave                   16      2/5     0.05 m   2.0-2.0     0  100% 100% 0% 0% 0%                  L3 wave (stuck 16)

Run: astra_O4_trot
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      0/6          -   0.0-0.0     0  0% 0% 0% 0% 0% 0%                   L1 ramp up (stuck 16)
stairs                 16      1/7     0.04 m   1.0-2.0     0  94% 50% 12% 0% 0% 0% 0%             L2 stairs up (stuck 6)
curb                   16      1/6     0.04 m   1.0-2.0     0  100% 31% 0% 0% 0% 0%                L2 rest (stuck 11)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
rough                  16      3/6     0.06 m   3.0-3.0     0  100% 100% 94% 6% 0% 0%              L4 rough (stuck 14)
blocks                 16      3/6     0.08 m   3.0-3.0     0  100% 100% 94% 6% 0% 0%              L4 blocks (stuck 14)
wave                   16      3/5     0.07 m   3.0-4.0     0  100% 100% 100% 31% 0%               L4 wave (stuck 11)

median: lower median of the scores (a level at least half the attempts completed) / top level; IQR: 25th-75th percentile of the scores; done: attempts that finished the whole ladder.

Per ladder and section

Run: astra_O3_rigid, ladder slope
16 attempts; finished 0; median time - s; falls 0
furthest level reached: median L4 of L6 (per attempt: L4, L4, L4, L4, L4, L4, L4, L4, L4, L4, L4, L4, L4, L4, L4, L4)

section                mu  entered  done   rate  median s  speed    CoT  falls  t/o
... (434 more lines in eval/O4_ladders/summary.txt)
```

### 20261208_165835_gauntlet

Source: `outputs/courses/20261208_165835_gauntlet`

```
Course: gauntlet (gauntlet)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.

Run: astra_O4_trot
16 attempts; finished 0; median time - s; falls 1

section                mu  entered  done   rate  median s  speed    CoT  falls  t/o
start                1.00       16    16   100%       7.8   0.26   0.41      0    0
low friction         0.35       16    16   100%      15.6   0.26   0.39      0    0
incline 10           1.00       16    16   100%      32.9   0.12   0.88      0    0
top 10               1.00       16    16   100%       6.9   0.22   0.47      0    0
decline 10           1.00       16    16   100%      11.2   0.36   0.45      0    0
rough                1.00       16    16   100%      19.6   0.25   0.61      0    0
stairs up            1.00       16    16   100%      13.6   0.11   1.12      0    0
stairs landing       1.00       16    16   100%       5.8   0.25   0.48      0    0
stairs down          1.00       16    16   100%       6.4   0.23   0.69      0    0
incline 20           1.00       16    15    94%      28.0   0.10   1.17      0    1
top 20               1.00       15    15   100%       6.8   0.22   0.53      0    0
decline 20           1.00       15    13    87%       9.4   0.34   0.76      0    2
blocks               1.00       13     9    69%      18.5   0.17   0.71      1    3
curb up              1.00        9     6    67%       4.1   0.08   1.04      0    3
curb top             1.00        6     6   100%       7.6   0.26   0.44      0    0
curb down            1.00        6     6   100%       1.9   0.27   0.65      0    0
approach 10          1.00        6     0     0%         -   0.12      -      0    6
slippery decline     0.40        0     0      -         -      -      -      0    0
wave                 1.00        0     0      -         -      -      -      0    0
finish               1.00        0     0      -         -      -      -      0    0

rate: completed / entered;  median s: time in the section of those that got through;  speed: mean forward m/s;  CoT: mechanical cost of transport.
falls / t/o: attempts that ended in this section by a fall (or leaving the terrain) / by timeout or getting stuck. An attempt ends in the furthest section it had entered, so entered = done + falls + t/o.

Comparison: completion rate / median seconds per section
section                astra_O4_trot
start                     100% / 7.8
low friction             100% / 15.6
incline 10               100% / 32.9
top 10                    100% / 6.9
decline 10               100% / 11.2
rough                    100% / 19.6
stairs up                100% / 13.6
... (13 more lines in eval/20261208_165835_gauntlet/summary.txt)
```

## Known limits

- The joint armature (0.015 kg m^2) is an estimate, not a measurement; training randomized it (see `robot.yaml`, `domain_randomization`).
- The knee (calf) RMS torque is above the hip, thigh, calf 5, 5, 13 N m continuous rating in walking. Watch motor temperatures; keep runs short.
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
hf upload <user>/ppo_rough_astra_v4 policies/released/ppo_rough_astra_v4 . --private
```
