# O6: astra_O6_posture, and courses at the team's speed (12-08)

## Why

O5 (astra_O5_tall) finishes the gauntlet 15/16 at 0.5-0.7 m/s, but (user, video, 12-08) its
front legs are bent and its legs catch at the rough-to-stairs edge. Gauntlet recording
(outputs/courses/O5_gauntlet), flat start: trunk pitched ~7 deg nose-down (O4 -2, K +1.5),
shins 53 deg (front) / 47 deg (hind) from vertical (K 38 / 32, O4 32 / 24), front calf
-1.66 rad against a default -1.10: the knee sits ~20 cm ahead of the foot and reaches a riser
before the foot clears it. At 0.25 m/s (outputs/courses/O5_ladders) O5 gets stuck at the
first stairs, curb and blocks level (O4: levels 2, 1, 3) and lifts its feet 4.3 cm per step
(O4 7.4). Nothing discourages the posture: flat_orientation is -0.2 (~0.003 per step at
7 deg), knee_bend only penalizes a straight knee, feet_stumble is 0.

O6 = O5 plus a stance-only knee over-bend cost, a stronger tilt cost, the stumble cost, and
half of the training commands drawn from the team's slow range (user: train matched to the
slower speed, keep the higher maximum). Separately, every course defaults to the team's
requested speed (user, 12-08).

## Changes

1. **Reward `knee_overbend`** (src/quadruped_rl/envs/rewards.py, in NEEDS_SENSOR; builder
   wiring; flat_velocity.yaml default weight 0.0 and `reward_params.knee_max_bend: 1.35`):
   sum over feet in contact (`env.scene["feet_contact"].data.found > 0`) of
   `max(0, |q_calf| - max_bend)` for that leg's calf. Map calf joint to foot by leg name
   (FL/FR/RL/RR: `calf_joint_ids` + a name match on the joint names, `leg_index` on the
   sensor's foot names); never assume the two orders agree. Swing legs are never charged
   (high swings need a bent knee). Not gated by command (it applies standing too).
2. **Command mix** (src/quadruped_rl/envs/commands.py): new optional keys
   `commands.slow_fraction` (default 0: today's behaviour, same classes) and
   `commands.slow_ranges: {lin_vel_x, lin_vel_y, ang_vel_z}`. When slow_fraction > 0, at
   every resample each env independently, with probability slow_fraction, redraws its
   (vx, vy, wz) target uniformly from slow_ranges instead of the full ranges. Standing envs
   stay standing; heading envs keep their heading behaviour (their wz is still overwritten by
   the heading controller and clipped to the full ang_vel_z range). Implement it in the
   resample of a command class (subclass UniformVelocityCommand, or extend
   RampedVelocityCommand so ramp and mix work alone or together); read mjlab's
   UniformVelocityCommand._resample_command first so the standing/heading flags are kept.
   Validate: slow_fraction in [0, 1]; slow_ranges required when > 0, each a [low, high]
   inside the full range. Update the module docstring. Check that evaluation (`eval_task`
   in evaluation/rollout.py, mujoco_cpu backend) is unaffected: scripted commands write
   vel_command_b directly; if needed set slow_fraction 0 there like heading_fraction.
3. **Preset configs/experiments/astra_O6_posture.yaml**: inherit astra_O5_tall, plus
   - `rewards.knee_overbend: -0.5`, `reward_params.knee_max_bend: 1.35` (default 1.10 + 0.25;
     O5's front stance at -1.66 costs ~0.15 per step, ~10% of tracking; O4 and K pass)
   - `rewards.flat_orientation: -2.5` (Isaac Lab's flat-ground weight; O5 and J have -0.2)
   - `rewards.feet_stumble: -0.5` (stumble_force_ratio stays 2.0)
   - reward_ramps for knee_overbend and feet_stumble: {start_steps: 2400, end_steps: 12000,
     start_scale: 0.25} (as O4's penalties); flat_orientation not ramped
   - `commands.slow_fraction: 0.5`, `commands.slow_ranges: {lin_vel_x: [-0.2, 0.3],
     lin_vel_y: [-0.15, 0.15], ang_vel_z: [-0.5, 0.5]}` (O_hw's ranges, the team's R3)
   Full ranges stay O5's (vx -0.3..0.6, vy +-0.25, wz +-0.8). Header comment in the style of
   astra_O5_tall.yaml pointing to this spec, with the train command.
4. **Courses default to the team's speed** (configs/courses/*.yaml). The team (R3,
   assets/astra_policy_v1_hw_2026-12-06/RESULTS_AND_REQUESTS.md): good tracking at
   0.05-0.25 m/s forward, small lateral, 0.1-0.5 rad/s turning, a 0.3 m/s cap is fine.
   - gauntlet.yaml, gauntlet_graded.yaml, ladders.yaml: controller speed 0.25, vy_max 0.15,
     wz_max 0.5
   - gauntlet_directions.yaml: speed 0.25; mode_speeds backward 0.2, left/right 0.15,
     diagonals 0.2; vy_max 0.15; wz_max 0.5 (also the spin rate)
   - beacon.yaml: v_max 0.25, wz_max 0.5
   Each with a comment naming R3; --speed still overrides. Note in each file that results
   before 12-08 used 0.8 m/s (1.0 rad/s where so), so old summaries are not comparable
   without --speed 0.8. Fix any test that pinned the old defaults (change the expectation,
   don't weaken the test). If a course's lane following is unstable at these caps in tests,
   report it rather than changing gains.
5. **Queue scripts/dev/queue_phaseO6.py**, a copy of queue_phaseO5.py: PRESETS
   ["astra_O6_posture"]; outputs O6_ladders, O6_sim2sim, O6_gauntlet; ladders and sim2sim
   tours of astra_O6_posture only (O5's at 0.25 m/s already exist in
   outputs/courses/O5_ladders and outputs/debug/astra/O5_sim2sim: print those paths in the
   results section for comparison); the gauntlet runs astra_O5_tall AND astra_O6_posture at
   the new default speed (O5's existing gauntlet was at 0.8 m/s), plots of robots 0 and 3.
   Drop the explicit --speed 0.25 from the ladder command (the default now). Keep all of
   O5's machinery.
6. **Tests**: tests/test_hw_retrain.py: O6 preset (weights, knee_max_bend, ramps,
   commands incl. slow mix; everything else equals O5). tests/test_gait_rewards.py (or a new
   file): knee_overbend on a tiny fake env (contact mask x calf angles, leg-name mapping with
   shuffled orders). Command mix: unit test of the resample on CPU with a small env or a
   stub (fraction ~0.5 of envs inside slow ranges over many resamples, standing envs zero,
   slow_fraction 0 = unchanged); config validation errors.

## Acceptance

    conda activate mujoco
    cd /home/aimlab/code/quadruped-locomotion
    python -m pytest -q -m "sim or not sim" tests/test_hw_retrain.py tests/test_gait_rewards.py
    python -m pytest -q
    python scripts/dev/queue_phaseO6.py --dry-run

All pass; the dry run lists tests, train astra_O6_posture, O6 ladders, O6 sim2sim tours,
gauntlet of O5 + O6 without --speed.

## Out of scope

No training runs. No change to O4/O5 presets or astra_stance4, the observation, the action
scale, the course gains other than the speed caps above. Do not commit. Leave
hpc/00_setup.sh, scripts/dev/import_trial.py, scripts/dev/stall_test.sh alone.
