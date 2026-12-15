# T1: trot clock and Raibert foot placement for PPO (12-13)

## Why

Every clock-free gait term so far has been met by the cheapest motion (`docs/reward_history.md`,
lesson 1). In R2b, swing height is met by rolling the hip out and back, so the leg sweeps
sideways in swing. In stance the hips tuck 10 to 16 deg inward, and standing feet end up
330 to 340 mm apart against the default 452 mm. No current term covers where a foot is
sideways. The `torques_rated` reference of 5 N m at the hip roll pays the policy to tuck:
holding the team pose alone takes about 4.8 N m there.

The course assistants suggested the Raibert heuristic. The user allowed a gait clock in PPO
on 12-13, which reverses decision 10. The goal is a policy that walks properly in
simulation. No hardware release is planned for now.

## What to build

### 1. Gait clock (one config block, one source of truth)

Config under `task:` (new key, read by builder, obs, rewards and export):

```yaml
gait_clock:
  frequency: 2.0          # Hz; period 0.5 s, as configs/algorithms/mpc.yaml
  duty: 0.5               # stance fraction
  offsets: {FR: 0.0, FL: 0.5, RR: 0.5, RL: 0.0}   # trot, as mpc_baseline/core.py TROT_OFFSETS
  kappa: 0.07             # smoothing of the desired contact (walk-these-ways)
```

- The phase is a pure function of the episode step counter, with no new buffer:
  `phi = frac(episode_length_buf * step_dt * frequency)`.
  - Leg phase: `p_i = frac(phi + offset_i)`. The leg is in stance when `p_i < duty`.
  - This is safe on reset and under `check_observations` (see mjlab's step order: rewards
    see the pre-reset step, observations the post-reset step; both read the same counter).
- Desired contact `C_i` is in [0, 1], smoothed with the normal CDF `Phi`, as walk-these-ways:
  `C = Phi(p/k)(1 - Phi((p - d)/k)) + Phi((p - 1)/k)(1 - Phi((p - 1 - d)/k))`, with `d` duty
  and `k` kappa.
  - **Standing envs:** `C_i = 1` for all feet. Standing means the command is below
    `reward_params.min_command`, tested on the command value as `rewards._standing` does,
    not on `is_standing_env`.
- Put the helpers (`gait_phase(env)`, `leg_phases(env)`, `desired_contact(env)`) in one
  module, for example `src/quadruped_rl/envs/gait_clock.py`. They are plain torch functions of
  (counter, dt, config), so the deploy side can reuse the formula. A numpy twin is fine.

### 2. Observation term `gait_clock`

- The term is `[sin(2 pi phi), cos(2 pi phi)]`, noise 0. It is listed last in the actor
  observation of the new preset only. The critic gets it too, through the actor terms.
  The actor goes from 45 to 47 terms.
- The term is a function of the counter only (no state), so recomputing it is harmless.
- When standing, the clock keeps running. The command tells the policy to stand, and
  `C_i = 1` rewards it for that.

### 3. Rewards (new functions in `envs/rewards.py`, each with a `params_for` entry in `envs/builder.py`)

All foot positions use the existing sensor-ordered foot geoms (`rewards._feet`).

- **`gait_contact_schedule`** (positive, weight +1.0, no ramp). This is walk-these-ways'
  two contact terms in positive form, which keeps clip_reward_at_zero alive at cold start.
  - Value: `mean_i [ C_i * exp(-|v_i|^2 / sigma_v) + (1 - C_i) * exp(-|F_i|^2 / sigma_F) ]`.
  - `v_i` is the world foot velocity in xy and z, from `geom_lin_vel_w`. `F_i` is the
    contact force norm from the contact sensor.
  - Params `sigma_v` 0.25 (m/s)^2 and `sigma_F` 100 N^2, in `reward_params`.
- **`raibert_footstep`** (penalty, weight -10.0, ramp
  `{start_steps: 0, end_steps: 4800, start_scale: 0.0}`).
  - Foot positions are taken in the yaw frame at the base:
    `quat_apply_inverse(yaw_quat(root_quat_w), foot_pos_w - root_pos_w)`, xy only.
  - Nominal footprint `p_nom_i` (xy): computed once from the model at the default joint pose,
    trunk level. Expect y about ±0.226 m and x about ±0.2625 m minus about 0.056 m. Assert
    in a test that |y| is 0.226 ± 0.005.
  - Desired foot velocity per leg from the command:
    `u_i = (vx - wz * y_nom_i, vy + wz * x_nom_i)`.
  - Phase shape: `s_i = |1 - 2 p_i| - 0.5`. It is +0.5 at touchdown and -0.5 at liftoff, so
    in stance the foot moves back relative to the body.
  - Target: `p_des_i = p_nom_i + s_i * u_i * T_st`, with `T_st = duty / frequency`.
  - Value: `sum_i |p_i - p_des_i|^2` (m^2), applied in every phase and when standing. When
    standing the target is the nominal footprint, which holds the 452 mm width.
- **`gait_swing_clearance`** (penalty, weight -30.0, ramp
  `{start_steps: 2400, end_steps: 12000, start_scale: 0.25}`, the same ramp as R2b's
  `swing_height`).
  - Value: `sum_i (h_i - h_target(p_i))^2 * (1 - C_i)`, using swing progress
    `q = (p_i - duty) / (1 - duty)` for `p_i >= duty`.
  - `h_target = h_swing * sin(pi * q)`, with `h_swing` 0.08 m (a param).
  - `h_i` is the foot's height above its last touchdown height. That is the ground reference
    `swing_height` already uses (`rewards.py:551`): terrain-agnostic, sphere radius removed.
    Reuse that code, don't copy it.

### 4. Preset `configs/experiments/astra_T1_clock.yaml`

`inherit: experiments/astra_R2b_scratch.yaml`. Same robot (`astra_stance3_v8b`), task,
cold-start ramps, clipped_stop and dead-start rule. 1500 iterations, seed 0, from scratch.
Changes:

- `task.gait_clock` as above. Actor observation: the 45 terms plus `gait_clock` last.
- Drop the clock-free gait terms (weight 0 or removed): `feet_air_time`, `gait_sync`,
  `air_time_variance`, `long_swing`, `swing_height`, and their ramps.
- Add `gait_contact_schedule`, `raibert_footstep` and `gait_swing_clearance`, with the
  weights, params and ramps above.
- `reward_params.torques_rated_ref: [100, 5, 13]`. This takes the hip roll out of
  `torques_rated`; thigh and knee stay as they are.
- Commands: vx [-0.3, 0.5], vy [-0.2, 0.2], wz [-0.6, 0.6]. That gives headroom over the
  team's 0.3 m/s, ±0.1 and ±0.4 test points. Everything else as R2b.
- A header comment in the house style: what changed and why, in a few lines, and the train
  command with run dir `outputs/ppo/rough_velocity/astra_T1_clock`.

### 5. CPU side (sim2sim, floor_compare, export), so the run can be judged

These paths hard-code the six obs terms (Explore, 12-13). Add `gait_clock` to each, with the
same formula and the config's frequency:

- `deploy/obs_builder.py`: `SUPPORTED_TERMS` and the `build()` values. The step counter `k`
  is owned by `deploy/policy_runner.py`: 0 on `reset`, +1 after each `step`. The obs at tick
  `k` uses `phi = frac(k * control_dt * frequency)`, the same as the GPU env after reset.
- `deploy/export.py`:
  - `OBS_TERMS` gets `gait_clock`.
  - The spec JSON records the `gait_clock` block, so the runtime and sim2sim read the
    frequency from the spec.
  - The test-vector sampler draws a random phase and writes its sin and cos, not zeros.
- `scripts/sim2sim.py`: reset the clock wherever `last_action` is reset (falls, course
  entries; lines about 214 and 649).
- `envs/backends/mujoco_cpu.py` `check_observations`: the clock term must match the GPU
  env's at counter 0.
- Policies with 45 terms must behave exactly as before. The existing tests that hard-code 45
  (`tests/test_deploy.py`) must still pass unchanged.

### 6. Gait metrics script `scripts/dev/gait_metrics.py`

It reads `rollout.npz` files written by the recorder (keys include `joint_pos`, `command`,
`foot_contact`, `fell`, `torques`; joint order FR, FL, RR, RL; hip indices [0, 3, 6, 9];
outward sign per leg `[-1, 1, -1, 1]`). For each file it prints one row:

- Hip roll outward angle: stance mean and swing p95 (deg) at forward commands 0.15 to 0.35
  m/s (|vy| < 0.02, |wz| < 0.05, alive).
- Zero-command samples (50 steps after the switch): hip outward mean per leg, and front
  feet spacing if foot positions are in the file (if not, say so; don't add recorder keys).
- Knee torque RMS (max over legs) when standing and in stance at 0.15 to 0.35 m/s.

The session scratchpad has a prototype: `/tmp/claude-1000/s/883988791646/scratchpad/splay.py`
and `t2.py`. Fold them in.

## Acceptance checks

WSL hazard: importing warp or mujoco_warp sometimes hangs. Run every python command under
`timeout -s KILL <s>`, one process at a time, and retry a hang once. Never run ps, pgrep or
pidof. Environment: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco`.

1. New tests in `tests/test_gait_clock.py` (CPU):
   - `C` is about 1 at p = 0.25 and about 0 at p = 0.75.
   - Diagonal legs share a phase.
   - Standing gives `C = 1`.
   - The phase at counter 0 is 0, and the obs is (0, 1).
   - At zero command the Raibert target equals the nominal footprint, |y| = 0.226 ± 0.005.
   - In stance at vx > 0 the target x decreases with p.
   - The deploy obs_builder and policy_runner clock matches the env formula for k = 0..60.
   - An export spec round trip with `gait_clock`; test vectors hold a non-zero clock.
2. `timeout -s KILL 900 python -m pytest -q tests/test_gait_clock.py tests/test_deploy.py tests/test_ppo.py tests/test_r_team.py tests/test_floor_compare.py`:
   all pass. Report the tail.
3. `timeout -s KILL 300 python scripts/train.py --list` shows `astra_T1_clock`. A resolved
   config print shows the actor obs dim 47 and the final reward set with weights.
4. GPU smoke: `timeout -s KILL 1200 python scripts/train.py --preset astra_T1_clock --num-envs 64 --max-iterations 2 --run-dir outputs/ppo/rough_velocity/smoke_T1`.
   - Check: no NaN, and the three new reward terms are logged with finite values.
   - Then run sim2sim's observation self-check on `smoke_T1`'s checkpoint, flat tour, a few
     seconds. The CPU obs must match the GPU obs, including the clock.
   - Then delete only `outputs/ppo/rough_velocity/smoke_T1`.
5. `timeout -s KILL 300 python scripts/dev/gait_metrics.py outputs/ppo/rough_velocity/astra_R2b_ext/recordings/model_3000_random/rollout.npz`.
   It prints the R2b row: standing hips 4 to 10 deg inward, swing p95 outward in the
   mid-teens or more.

## Out of scope

- Changing any existing preset, default, or the 45-term behaviour.
- The actuator net, hardware export or release.
- Launching the 1500-iteration run (the runner does that after review).
- Recorder changes.
- Touching `third_party/` or the team runtime.
- Do not commit; leave the changes in the working tree.

## Reply

Under 400 words:
- Files touched, with one line each.
- Any deviation from this spec, and why.
- The exact commands from the acceptance checks, with the last 3 to 5 lines of output each.
- Anything that looked wrong in existing code.
