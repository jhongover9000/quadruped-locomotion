# Phase O4: shaped trot, clock-free (12-08)

## Background

- O2 (`astra_O2_uniform`) walks with a fast, snappy diagonal gait. In plain MuJoCo it has
  brief flight phases (4-8% of forward steps with fewer than 2 feet down). At 0.15 m/s it
  holds FR up about 93% of the time.
- O3_nohop added `low_support` (fewer than **3** feet down, weight -0.5) and diverged:
  - `clip_reward_at_zero` clipped every step to 0 from about iteration 100, so the return
    is exactly 0.
  - The value and policy losses fell to about 0, and the entropy bonus drove action std
    from 1.0 to 48.
  - Episode length fell to about 340 and the terrain level to about 0.
  - Two causes: the 3-foot rule bans the trot, and an unramped penalty early in training
    pushed every step's total reward below 0.

O4 rewards a calm diagonal trot instead of banning two-leg support. It follows Isaac Lab's
Spot locomotion rewards (GaitReward, air-time variance). There is **no gait clock**: the
45-term actor observation and the ONNX interface do not change. The policy stays plain
PPO, for the comparison with SuperMimic.

## Revision 1 (12-08, before any training)

The user changed O4 after the first implementation was reviewed:

- **The O2_step limp.** On video, O2_step lifts FR high, then RL slightly, balances on
  FL+RR, holds that pose, slams FR down and limps on with FL+RR. feet_air_time paid
  (air time - target) at every touchdown with no cap, so the longer FR stayed up, the more
  its landing paid: the reward paid for the hold. `air_time_max_bonus: 0` already removes
  that payment. A new penalty, `long_swing` (section 7), also charges every step a foot
  stays up longer than 0.5 s, before it lands.
- **Low swing feet.** O2_step's other feet barely lift, so it catches on the edge where
  rough terrain meets the smooth section. Every policy since astra_O_hw scores 0 on the
  stairs ladder (K cleared 0.10-0.12 m). foot_clearance has been 0 since astra_H. O4 turns
  it back on: weight 0.5, target 0.08 m, for that edge and the 8 cm stairs.
- **Rigid base.** The preset now inherits `astra_O3_rigid` (robot astra_stance3_rigid, no
  ground-softness randomization), the best gauntlet policy. The gait is fixed first. The
  softness comes back later as a fine-tune.
- gait_sync was raised to 1.0 at review (section 5).
- The queue gains a gauntlet step for astra_O4_trot (section 6).

## Revision 2 (12-08, before any training)

- **Tiny steps.** On video, O3_rigid's gait is stable and does not limp, but the steps are
  tiny and the feet barely lift. It cannot clear the edge after the rough section or the
  8 cm stairs. In sim2sim (slow tour, rigid) its median swing peak is 0.5-3.3 cm.
- **foot_clearance gives too little push.** O3_rigid already earns +0.25 of a possible
  ~0.5 from foot_clearance (weight 0.5). The kernel `exp(-sum (h - H)^2 tanh(k|v|) / std)`
  saturates, and tanh ignores slow feet.
- **Replacement.** A new penalty, `swing_height` (section 9), scores each step's peak
  height at touchdown. O4 drops foot_clearance (back to O3_rigid's 0) and uses
  swing_height instead, ramped like the other penalties. Its weight is set from the
  estimate (section 9).
- **sim2sim.** A new column, `swing cm`: the median swing peak per touchdown. The queue's
  final table includes it.

## Changes

### 1. Reward term `gait_sync` (positive), in rewards.py

- Diagonal pairs are FL+RR and FR+RL. Name the feet in the feet_contact sensor's order;
  map them by name, not by index.
- For feet a and b, with clipped squared errors (`max_err` caps each squared error at
  `max_err**2`):
  - `sync(a,b) = exp(-(se(air_a, air_b) + se(contact_a, contact_b)) / std)`
  - `async(a,b) = exp(-(se(air_a, contact_b) + se(contact_a, air_b)) / std)`
- Use the sensor's *current* air time and current contact time. These are the durations
  of the ongoing swing or stance, the same quantities Isaac Lab's Spot GaitReward uses.
- reward = `sync(FL,RR) * sync(FR,RL) * async(FL,FR) * async(RR,RL) * async(FL,RL) * async(FR,RR)`.
  The async pairs follow Spot's choice of pairs across the two diagonals.
- The reward applies only while moving: the same rule as feet_air_time
  (`air_time_min_command`, falling back to `min_command`), else 0.
- Params, under `reward_params` in flat_velocity.yaml, commented: `gait_sync_std` 0.1 and
  `gait_sync_max_err` 0.2. Weight 0.0 by default.
- If the mjlab contact sensor does not expose current air and contact times, find out what
  it does expose (`last_air_time` and `compute_first_contact` exist). If needed, keep the
  times in a stateful class, the way `foot_clearance` keeps its state, reset on episode
  reset. Say which way you went.

### 2. Reward term `air_time_variance` (penalty), in rewards.py

- `var_over_feet(clip(air, max=v_max)) + var_over_feet(clip(contact, max=v_max))`.
- `air` is the larger of the last completed air time and the current air time, so a leg
  held up and never landing counts. Do the same for contact.
- Applies only while moving, by the same rule. Param `air_time_variance_max` 0.5 s.
  Weight 0.0 by default.

### 3. Log the reward clipping

- Find where `clip_reward_at_zero` is applied.
- Log the fraction of env steps per iteration whose total reward was clipped. It should
  appear in tfevents and in progress_all.csv if that file is written; give it a name like
  `Episode/clipped_fraction` or whatever matches the existing naming.
- A run stuck at return 0 should be visible from this one number.

### 4. sim2sim gait columns (scripts/sim2sim.py)

Add two columns after `<3 feet %`, and explain them in the legend:

- `diag %`: share of control steps where both diagonal pairs agree within each pair (FL
  and RR both down or both up, and FR and RL the same).
- `min duty`: the lowest per-foot share of steps in contact over the segment. A leg held
  up shows a low value.

### 5. Preset `configs/experiments/astra_O4_trot.yaml`

- `inherit: experiments/astra_O3_rigid.yaml` (revision 1, was astra_O2_uniform): rigid
  ground (robot astra_stance3_rigid, no foot_solref events), O2_uniform's rewards and
  1500 iterations.
- Header comment in the style of the O2 and O3 presets: why (cite this spec, O3's failure
  and the clock-free choice).
- Settings:
  - `reward_params.air_time_max_bonus: 0.0`, kept from O3.
  - `rewards.gait_sync: 1.0` (raised from 0.5 at review: 0.5 paid a perfect trot only ~0.28 per episode), not ramped. As a positive term it also keeps steps above
    the clip.
  - `rewards.air_time_variance: -1.0`
  - `reward_params.support_min_feet: 2`, `rewards.low_support: -1.0`: only flight costs.
  - `rewards.long_swing: -1.0` (revision 1), with `long_swing_max_air` 0.5 s from the task.
  - `rewards.swing_height` (revision 2; replaces revision 1's foot_clearance 0.5 with
    target 0.08), with `swing_height_target` 0.08 m from the task. foot_clearance stays at
    O3_rigid's 0.
  - `reward_ramps` for `air_time_variance`, `low_support`, `long_swing` and `swing_height`:
    `{start_steps: 2400, end_steps: 12000, start_scale: 0.25}`, the same as torque_rate.
    The ramp mechanism accepts any reward term name. gait_sync is not ramped.
- Report the expected per-episode size of each new term for the O2 policy, beside
  tracking (about 0.78) and feet_slip (about -0.38). If either new penalty could dominate,
  propose a weight but do not change it.

### 6. Queue `scripts/dev/queue_phaseO4.py`

Copy `queue_phaseO3.py`, name it `phaseO4`, and keep its structure and flags.

1. Tests.
2. Train `astra_O4_trot`, 1500 it., seed 0.
3. Ladders at 0.25 m/s into `outputs/courses/O4_ladders` for `astra_O2_uniform`,
   `astra_O3_rigid` and `astra_O4_trot` at model_1500. Skip any run whose model_1500.pt
   is missing, with a log line saying so. O3_rigid is being trained by hand right now.
4. sim2sim slow tours, rigid and uneven, for the same runs, into
   `outputs/debug/astra/O4_sim2sim`.
5. A final table per policy and ground: flight, <3 feet, diag % and min duty per moving
   segment, plus the ladder summary.

### 7. Reward term `long_swing` (penalty), in rewards.py (revision 1)

- `sum_feet clamp(current_air_time - max_air, min=0)`, only while moving (the same rule as
  feet_air_time and low_support).
- Param `reward_params.long_swing_max_air` 0.5 s. Weight 0.0 by default in
  flat_velocity.yaml.

### 8. Queue gauntlet step (revision 1)

- After the tours, the queue runs a gauntlet of astra_O4_trot at model_1500 into
  `outputs/courses/O4_gauntlet`.
- Settings match the user's earlier gauntlets (`outputs/courses/*_gauntlet/meta.json`):
  course gauntlet, default speed, seed 1000, 16 robots.
- `outputs/ppo/rough_velocity/astra_O3_rigid` is a symlink to the hand-trained run, so the
  ladders and tours include it.

### 9. Reward term `swing_height` (penalty), in rewards.py (revision 2)

- A stateful class in the style of `foot_clearance`.
- Per foot, it tracks the peak height of the foot's lowest point above its last contact
  height during the swing.
- At each touchdown (`compute_first_contact`), cost = `clamp(1 - peak / target, min=0)`,
  summed over the feet landing on that step. The cost is unitless.
- It applies only while moving (the air_time_min rule).
- The peak resets at touchdown, and the state resets at episode reset. The first
  touchdown after a reset has no reference height and costs nothing.
- Param `reward_params.swing_height_target` 0.08 m. Weight 0.0 by default.
- The O4 weight targets about -0.2 to -0.3 per step for O3_rigid at full weight, a quarter
  to a third of tracking. Estimate (CPU, 64 envs, 1000 steps, at weight -1): O3_rigid -0.118 per step
  (mean deficit 0.81 per touchdown), O2_step -0.091 (0.80). Chosen: **-2.0**.

## Tests

- `long_swing` (revision 1): feet under max_air give 0, one foot 0.8 s up gives 0.3, and
  a zero command gives 0. The preset test also covers the new inherit, long_swing and the
  ramps.
- `swing_height` (revision 2): a peak of 0.08 m costs 0, a peak of 0.02 m costs 0.75, a
  zero command costs 0, and the state resets. The preset test checks that O4 has no
  foot_clearance, and checks swing_height's weight, target and ramp.

- `gait_sync`:
  - A perfect trot pattern (diagonals in phase, pairs alternating) gives about 1.
  - All four feet in phase (pronk) gives about 0.
  - A pace (lateral pairs in phase) gives about 0.
  - A zero command gives 0.
- `air_time_variance`: equal times give 0. One foot with a long current air time gives
  more than 0.
- Clipped-fraction logging: a unit test on the function that computes it, if it can be
  tested without the simulator.
- The `astra_O4_trot` preset loads, with the weights, params and ramps above.
- The O2 and O3 presets' resolved rewards and events are unchanged.

## Acceptance checks

Environment: from the repo root,
`source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco`.

**The user is training on the GPU right now.** Use no GPU at all: prefix every python
command with `CUDA_VISIBLE_DEVICES="" nice -n 19 timeout <s>`. Do not train, do not run
any queue for real, and never run `wsl --shutdown` or kill processes you did not start.
WSL can wedge: if a command hangs, kill your own process and retry once. If it hangs again,
stop and report.

- `pytest -v -m "not sim" tests/test_gait_rewards.py tests/test_hw_retrain.py` and any new
  test files.
- The same with `-m "sim or not sim"`, CPU only, if it does not hang.
- `python -m py_compile` on every changed .py file.
- `python scripts/dev/queue_phaseO4.py --dry-run`.
- One sim2sim slow tour of `outputs/ppo/rough_velocity/astra_O2_uniform` at model_1500
  (`--no-check-obs`, CPU) into `/tmp/claude-1000/s/769128504329/scratchpad/o4_check`.
  Report the new columns for the moving segments. The FR held-up leg at 0.15 m/s should
  show as a low min duty.

## Out of scope

- No gait clock, and no change to the observation or action spaces.
- Do not change the O2 or O3 presets' behaviour. Do not change `clip_reward_at_zero`
  itself, only log it.
- Do not commit. Leave `hpc/00_setup.sh`, `scripts/dev/import_trial.py` and
  `scripts/dev/stall_test.sh` as they are (file-mode-only changes).

## Report (max ~50 lines)

- Files changed.
- Which sensor fields were used, or whether a stateful tracker was needed.
- Test commands with the tails of their output.
- The dry-run plan.
- The new tour columns for O2.
- The magnitude estimates.
- Any deviation from this spec.
