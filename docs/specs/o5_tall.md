# O5: astra_O5_tall (12-08)

## Why

O4 (astra_O4_trot) is the first O variant through rough and stairs on the gauntlet
(outputs/courses/20261208_165835_gauntlet), but J and K still beat it, and its calf hits the
30 N m limit in 28% of stance phases (J: 8%). Against J (config diff of
outputs/ppo/rough_velocity/astra_J_rough_s0 and astra_O4_trot):

1. Knee torque penalty ~7x weaker: torques_rated divides by the rated torque, and the calf's
   went 5 -> 13 N m (astra_stance3). At 30 N m J paid 0.54 per knee per step, O4 0.08.
2. Crouched: O4 walks at calf -1.34 rad (default -1.26), trunk ~0.42 m, band
   [0.4157, 0.4507]; J at calf -1.08, ~0.46 m, band [0.43, 0.47]. The knee-to-foot lever is
   ~13 cm for O4, ~9 cm for J: ~45% more knee torque to carry the weight.
3. Commands: O4 trains vx [-0.2, 0.3]; it walks 0.26 m/s on the gauntlet, J/K ~0.7. The user
   wants a faster maximum in training and slower commands at deployment (the team's 0.3 m/s
   cap is then a command limit, not the trained range).

O5 changes all three at once (user, 12-08): it tests the package, not each part.

## Changes

1. **New reward param `torques_rated_ref`** (configs/tasks/flat_velocity.yaml default `null`):
   per-joint reference torque for `torques_rated` only. null keeps today's behaviour
   (`rewards.rated_torque(robot)`: continuous_torque, else torque_limit). A list of 3 is
   [hip, thigh, calf], tiled over the legs in joint_names order; a list of 12 is per joint;
   anything else raises ValueError. `torque_rate` keeps `rated_torque(robot)` unchanged
   (its knee reference stays 13, as calibrated in O2). Wire it in
   src/quadruped_rl/envs/builder.py (the "torques_rated" lambda, line ~268); put the
   tiling/validation in a small helper in src/quadruped_rl/envs/rewards.py next to
   rated_torque, so it can be unit-tested without a sim.

2. **New robot configs/robots/astra_stance4.yaml**: `inherit: robots/astra_stance3_rigid.yaml`
   (rigid ground, as O4). Overrides `name: astra_stance4`,
   `default_joint_pos` hip 0.0, thigh 0.65, calf -1.10 on all four legs (stance2's thigh and
   calf, stance3's hip 0, so the feet stay ~452 mm apart laterally), and
   `base_height_nominal`. Compute the nominal with scripts/dev/stance_sweep.py
   (`Sweep.standing_height(q) + 0.0001`, as astra_stance3's header describes) and also
   with the analytic formula in astra_stance3's header (0.25 cos(thigh) + 0.25
   cos(thigh + calf) + 0.035 + 0.0001, ~0.4592). Report both; if they differ by more than
   2 mm, use the stance_sweep value and say so (note: astra_stance2's 0.4808 does not match
   that formula, so check which one the sim agrees with). Header comment: why (this spec),
   that the team's standing pose (stance3: thigh 0.7679, calf -1.2566) is 0.118 / 0.157 rad
   from this default, inside reset_joint_pos 0.3, and the feet move ~1.4 cm fore-aft, so
   the policy can take over from the team's pose without stepping; with zero command
   stand_still pulls it up to this pose. Check robot inheritance supports overriding
   `name`/`default_joint_pos`/`base_height_nominal` (robots/config.py); astra_stance3_rigid
   already inherits.

3. **New preset configs/experiments/astra_O5_tall.yaml**: `inherit:
   experiments/astra_O4_trot.yaml`, `robot: astra_stance4`, and
   - `algo_set.save_interval: 50` (O4's first attempt died at iteration 48 with nothing saved)
   - `task.reward_params.torques_rated_ref: [5, 5, 5]` (J's knee penalty)
   - `task.reward_params.base_height_band: [nominal - 0.02, nominal + 0.015]` (O_hw's rule;
     ~[0.439, 0.474] with nominal 0.459), rounded to 0.1 mm
   - `task.commands.lin_vel_x: [-0.3, 0.6]`, `lin_vel_y: [-0.25, 0.25]`,
     `ang_vel_z: [-0.8, 0.8]`
   Everything else is O4's (1500 iterations, gait terms, ramps, tracking_sigma 0.05,
   standing_fraction 0.2, ramp_lin_acc 0.4). Header comment in the style of
   astra_O4_trot.yaml, pointing to this spec, with the train command.

4. **Queue scripts/dev/queue_phaseO5.py**, a copy of scripts/dev/queue_phaseO4.py with:
   NAME phaseO5, PRESETS ["astra_O5_tall"], COMPARED ["astra_O4_trot"], outputs
   outputs/courses/O5_ladders, outputs/debug/astra/O5_sim2sim, outputs/courses/O5_gauntlet,
   train run dir outputs/ppo/rough_velocity/astra_O5_tall, ladders at 0.25 m/s (the
   deployment speed; O4 is re-laddered so both are in one table), gauntlet of astra_O5_tall
   only with the same GAUNTLET_ARGS (plots for robots 0 and 3). Docstring and step labels
   say O5. Keep all of O4's machinery (stall timeout, --continue-run, --status, --stop,
   --no-tests, --dry-run). Do not refactor the shared code.

5. **Tests** in tests/test_hw_retrain.py (follow the O3/O4 tests near line 534-600):
   - astra_O5_tall: robot name astra_stance4, default pose as above, no foot_solref
     randomizer, band = nominal + [-0.02, 0.015], commands as above, save_interval 50,
     torques_rated tau_ref == [5]*12 while torque_rate tau_ref still has 13 on the calves,
     gait terms and weights equal to O4's.
   - helper: null -> rated_torque; 3 values tiled to 12; 12 values kept; 5 values raise.
   Add the new preset to any "all presets build" list the file has.

## Acceptance

    conda activate mujoco
    cd /home/aimlab/code/quadruped-locomotion
    python -m pytest -q -m "sim or not sim" tests/test_hw_retrain.py tests/test_gait_rewards.py
    python -m pytest -q
    python scripts/dev/queue_phaseO5.py --dry-run

All pass; the dry run lists tests, train astra_O5_tall, O5 ladders (O4 + O5), sim2sim
tours, O5 gauntlet.

## Out of scope

No training runs. No changes to O4's preset, astra_stance3*, torque_rate, the 45-term
observation or the action scale. No checkpoint-on-interrupt change in train.py. Do not
commit. Leave hpc/00_setup.sh, scripts/dev/import_trial.py, scripts/dev/stall_test.sh alone.
