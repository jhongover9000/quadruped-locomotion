---
library_name: onnx
tags:
- robotics
- reinforcement-learning
- legged-locomotion
- mujoco
# license: TODO, the team picks one before publishing
---

# ppo_rough_astra_v3

A velocity-tracking locomotion policy for the quadruped **astra_stance4**, trained with PPO in MuJoCo Warp (mjlab) on the `rough_velocity` task and exported to ONNX for onboard inference.

- Source run: `/home/aimlab/code/quadruped-locomotion/outputs/ppo/rough_velocity/astra_O5_tall`
- Checkpoint: `model_1500.pt` (iteration 1500), copied here as `model.pt`
- Preset: `astra_O5_tall`, seed 0, overrides none
- Exported from commit `e001887d3be9db0073f368aed623105609362655-dirty` on 2026-12-08T20:52:27; training commit: not recorded in the run config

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
- Commands: vx in [-0.3, 0.6] m/s, vy in [-0.25, 0.25] m/s, wz in [-0.8, 0.8] rad/s, trunk frame.
- Frames: trunk frame x forward, y left, z up. The gyro must be rotated into it.
- Joint convention: this project's: hip 0 = leg vertical, thigh 0 = straight down, calf 0 = in line with the thigh; positive about the joint axes of the MJCF model.
- Motor convention: `q_motor = offset + sign * q_policy;  dq_motor = sign * dq_policy` (inverse `q_policy = sign * (q_motor - offset);  dq_policy = sign * dq_motor`). motor = the URDF's zero and direction; true for the motors only if the firmware uses the URDF's zero. Verify on the bench.

| # | Joint | Default (rad) | Action scale | kp | kd | Torque limit (N m) | Continuous (N m) | hw sign | hw offset (rad) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `FR_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | +1 | 0.0000 |
| 1 | `FR_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 2 | `FR_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |
| 3 | `FL_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | -1 | 0.0000 |
| 4 | `FL_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 5 | `FL_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |
| 6 | `RR_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | +1 | 0.0000 |
| 7 | `RR_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 8 | `RR_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |
| 9 | `RL_hip_joint` | +0.000 | 0.25 | 50 | 2 | 30 | 5 | -1 | 0.0000 |
| 10 | `RL_thigh_joint` | +0.650 | 0.25 | 50 | 2 | 30 | 5 | -1 | 1.5708 |
| 11 | `RL_calf_joint` | -1.100 | 0.25 | 80 | 3.2 | 30 | 13 | +1 | 3.1416 |

Armature in the model: 0.015 kg m^2; joint friction hip, thigh, calf 0.5, 0.2, 2 N m.

## Evaluation

### Sim2sim (plain CPU MuJoCo, the onboard code path)

`scripts/sim2sim.py`: this ONNX file, the observation builder, the safety layer and the 50 Hz runner on `mujoco.mj_step` with the PD + DC-motor torque law in numpy at physics rate, flat ground, nominal model. Full output in `eval/sim2sim/`.

```
Policy: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v3
ONNX: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v3/policy.onnx   checkpoint: /home/aimlab/code/quadruped-locomotion/policies/released/ppo_rough_astra_v3/model.pt
Robot: astra_stance4   plain MuJoCo 3.11.0 (CPU mj_step), flat ground, nominal model, no randomization, no delay
Tour: default
Control 50 Hz, physics 0.005 s, actuator dc_motor (PD + torque-speed clip + power cap in numpy every physics step)
Observation self-check: PASS, max |diff| 1.19e-07 over 8 states (tol 1e-05)
ONNX vs PyTorch on the tour's observations: max |diff| 1.01e-06 on 1700 observations
Total falls: 0   safety trips: 0   control overruns: 0

segment                            command        actual (mean)  rmse xy  rmse wz  falls  trips  knee rms  knee peak  flight %  <3 feet %  diag %  min duty  swing cm
stand                    +0.00 +0.00 +0.00    +0.00 +0.00 -0.00    0.001    0.002      0      0     5.25        5.26       0.0        0.0   100.0      1.00       nan
forward 0.5 m/s          +0.50 +0.00 +0.00    +0.55 +0.01 +0.01    0.066    0.054      0      0    10.31       30.00       0.0       94.7    96.7      0.51       4.7
forward 1.0 m/s          +1.00 +0.00 +0.00    +1.08 +0.03 +0.17    0.114    0.183      0      0    12.16       30.00       0.7       95.3    94.7      0.48       8.5
backward 0.5 m/s         -0.50 +0.00 +0.00    -0.52 -0.05 -0.00    0.080    0.080      0      0     8.25       30.00       3.3       96.7    93.3      0.47       7.2
sideways left 0.4 m/s    +0.00 +0.40 +0.00    +0.01 +0.43 +0.04    0.041    0.085      0      0     8.84       30.00       0.0       98.7    98.7      0.48       5.8
sideways right 0.4 m/s   +0.00 -0.40 +0.00    +0.05 -0.45 +0.00    0.084    0.112      0      0     9.39       30.00       0.0       94.7    94.0      0.50       5.6
turn left 1.0 rad/s      +0.00 +0.00 +1.00    +0.00 -0.06 +1.15    0.068    0.231      0      0     9.31       30.00       0.0       96.7    95.3      0.41       5.3
turn right 1.0 rad/s     +0.00 +0.00 -1.00    +0.04 +0.07 -1.05    0.084    0.109      0      0     9.64       30.00       0.0       94.0    94.0      0.43       4.6
stand                    +0.00 +0.00 +0.00    +0.00 +0.00 +0.01    0.001    0.010      0      0     6.43        6.57       0.0        0.0   100.0      1.00       nan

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
Safety clamps (joint-steps clamped by limit / by rate): forward 0.5 m/s 15/1; forward 1.0 m/s 30/29; backward 0.5 m/s 6/3; sideways left 0.4 m/s 7/0; sideways right 0.4 m/s 3/0; turn left 1.0 rad/s 53/9; turn right 1.0 rad/s 34/2; stand 4/0
```

### O5_ladders

Source: `outputs/courses/O5_ladders`

```
Course: ladders (ladders)   seeds: [1000]   robots per seed: 16
Conditions: no domain randomization, no observation noise, deterministic actions, exact start poses; an attempt ends at its first fall.
Ladders: slope, stairs, curb, friction, slippery_decline, rough, blocks, wave

Capability profile: median level (its value); an attempt's score is the highest level it fully exited
run                         slope            stairs              curb          friction  slippery_decline             rough            blocks              wave
astra_O4_trot               0 (-)        2 (0.06 m)        1 (0.04 m)       7 (mu 0.12)       5 (mu 0.18)        3 (0.06 m)        3 (0.08 m)        4 (0.09 m)
astra_O5_tall          4 (20 deg)             0 (-)             0 (-)       7 (mu 0.12)       5 (mu 0.18)        3 (0.06 m)        1 (0.04 m)        4 (0.09 m)

Run: astra_O4_trot
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      0/6          -   0.0-0.0     0  0% 0% 0% 0% 0% 0%                   L1 ramp up (stuck 16)
stairs                 16      2/7     0.06 m   1.0-2.0     0  88% 69% 6% 0% 0% 0% 0%              L3 rest (stuck 8)
curb                   16      1/6     0.04 m   1.0-2.0     0  100% 44% 0% 0% 0% 0%                L2 rest (stuck 9)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    15  100% 94% 94% 94% 94%                L2 approach (stuck 1)
rough                  16      3/6     0.06 m   3.0-3.0     0  100% 100% 94% 0% 0% 0%              L4 rough (stuck 14, fell 1)
blocks                 16      3/6     0.08 m   3.0-3.0     0  100% 100% 100% 6% 0% 0%             L4 blocks (stuck 15)
wave                   16      4/5     0.09 m   3.0-4.0     0  100% 100% 100% 62% 0%               L5 wave (stuck 10)

Run: astra_O5_tall
ladder             robots   median      value       IQR  done  completing L1, L2, ...              most common end short of the finish
slope                  16      4/6     20 deg   4.0-4.0     0  100% 100% 100% 94% 12% 0%           L5 ramp up (stuck 5, fell 2)
stairs                 16      0/7          -   0.0-0.0     0  6% 0% 0% 0% 0% 0% 0%                L1 rest (stuck 15)
curb                   16      0/6          -   0.0-0.0     0  0% 0% 0% 0% 0% 0%                   L1 rest (stuck 16)
friction               16      7/7    mu 0.12   7.0-7.0    16  100% 100% 100% 100% 100% 100% 100%  -
slippery_decline       16      5/5    mu 0.18   5.0-5.0    16  100% 100% 100% 100% 100%            -
rough                  16      3/6     0.06 m   3.0-3.0     0  100% 100% 88% 12% 0% 0%             L4 rough (stuck 11, fell 1)
blocks                 16      1/6     0.04 m   1.0-1.0     0  81% 0% 0% 0% 0% 0%                  L2 rest (stuck 13)
wave                   16      4/5     0.09 m   4.0-4.0     0  100% 100% 100% 88% 0%               L5 wave (stuck 14)

median: lower median of the scores (a level at least half the attempts completed) / top level; IQR: 25th-75th percentile of the scores; done: attempts that finished the whole ladder.

Per ladder and section

Run: astra_O4_trot, ladder slope
16 attempts; finished 0; median time - s; falls 0
furthest level reached: median L1 of L6 (per attempt: L1, L1, L1, L1, L1, L1, L1, L1, L1, L1, L1, L1, L1, L1, L1, L1)

section                mu  entered  done   rate  median s  speed    CoT  falls  t/o
... (434 more lines in eval/O5_ladders/summary.txt)
```

## Known limits

- The joint armature (0.015 kg m^2) is an estimate, not a measurement; training randomized it (see `robot.yaml`, `domain_randomization`).
- The knee (calf) RMS torque is above the hip, thigh, calf 5, 5, 13 N m continuous rating in walking. In plain MuJoCo (eval/sim2sim) the knee RMS torque is 5.3 to 12.2 N m per tour segment. Watch motor temperatures; keep runs short.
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
hf upload <user>/ppo_rough_astra_v3 policies/released/ppo_rough_astra_v3 . --private
```
