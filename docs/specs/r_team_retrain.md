# Phase R: retrain for the robot team's requests (12-09, deadline)

## Why

Hardware 12-09 (Matteo, robot side): v4 (O4 model_1500) holds still perfectly (pitch/roll ~0,
8.9 N m), but at 0.3 m/s forward it barely travels, turns ~30 deg left, sits back (rear knee
-91 deg, knees at the 30 N m cap). Our measured-robot sim predicted it. The O4 fine-tune on
astra_stance3_v8 (astra_O4_v8soft) was stopped at 2050 by the zero-reward stop. Its reward
breakdown (iterations 2001-2050 against O4's own 1451-1500) shows:
- joint_acc -1.91 vs -0.05 (37x), the largest cost by far;
- base_height_band -0.77 vs -0.14;
- long_swing -0.56 vs -0.07;
- feet_slip -0.49 vs -0.20;
- undesired_contacts -0.33 vs -0.01;
- clipped fraction 0.38 vs 0.12;
- gait_sync +0.09 vs +0.51.

The joint_acc blow-up is the PACE knee armature 0.001 in astra_stance3_v8. The team says it is an
artefact of their series-elastic knee that makes the sim knee nearly massless: use 0.015.
Their retrain requests (interface unchanged: 45 obs, same order, action = default + 0.25 a,
kp 50/50/80, kd 2/2/3.2, 50 Hz, stance3 pose):
- mass 19.05 kg (DR 18-20.5) and COM x -41 mm (DR -70..-10);
- delay 0-40 ms;
- knee armature 0.015, measured friction (hip ~0.7, thigh 0.2-0.45, knee 2-3, DR knee 1.5-3.5);
- a torque budget above ~22 N m (cap 30);
- slow-speed tracking that standing cannot win (sigma 0.05 or a minimum command ~0.1 m/s);
- penalise yaw drift at wz = 0;
- hard floor first plus some soft, foot friction 0.3-1.2;
- commands used: vx 0.1-0.3, vy +-0.1, wz +-0.4.

## Changes

1. **Robot configs/robots/astra_stance3_v8b.yaml**: inherit astra_stance3_v8 and change only:
   - actuator.armature [0.014, 0.012, 0.015] (team 12-09: knee 0.015, not PACE's 0.001);
   - domain_randomization.friction [0.3, 1.2];
   - added_base_mass [-1.05, 1.45], i.e. total 18-20.5 kg around 19.05.
   Check the COM DR already gives whole-body x -70..-10 mm: the trunk offset is +-0.066 on
   trunk mass 8.65 of 19.05; report the whole-body range and adjust if needed. Keep the
   delay [0, 8] substeps, the PACE frictionloss and damping, and the soft-ground draw.
   Header comment with the team's numbers and date.

2. **New reward pieces** (src/quadruped_rl/envs/rewards.py + builder.make_rewards params;
   all default off, so existing presets resolve unchanged):
   - `torque_budget`: sum over joints of square(relu(|tau| - budget)) / budget^2, with
     reward_params.torque_budget_nm (default 22). Uses actuator_force as torques_rated.
   - `reward_params.ang_tracking_sigma` (default null = tracking_sigma): the sigma used by
     track_ang_vel_z only. A small sigma makes yaw drift at wz = 0 and turn under-tracking
     cost. At sigma 0.05 a 0.065 rad/s drift still earns 92%.
   - commands: `commands.min_moving_speed` (default 0 = off). For non-standing envs whose
     resampled command has |v_xy| < min and |wz| < min: scale v_xy up to min in its
     direction (if v_xy = 0, use +x), so tiny "move" commands where standing wins no longer
     occur. Heading envs: apply to the linear part only. Applies at resample, before ramps.
     Read commands.py to put it in the right place (slow mix, ramps, standing envs).
   Unit tests for each.

3. **Presets** (header comments in the style of astra_O4_v8soft.yaml, pointing here):
   - `astra_R1_ft` (fine-tune): inherit astra_O4_v8soft, robot astra_stance3_v8b,
     rewards.torque_budget -0.5 (ramp as torques_rated's if one applies; on resume ramps
     are past their ends anyway), reward_params.ang_tracking_sigma 0.02,
     commands.min_moving_speed 0.1, commands.heading_fraction 0.3 (O4 0.7: more envs see a raw
     wz = 0 as the robot does), commands.ang_vel_z [-0.5, 0.5] kept. Keep clipped_stop
     {0.35, 50, 300}, max_iterations 1500 on top of O4 model_1500.
     Train command: `python scripts/train.py --algo ppo --preset astra_R1_ft --resume
     outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/model_1500.pt --run-dir
     outputs/ppo/rough_velocity/astra_R1_ft`
   - `astra_R2_scratch`: the same task and robot as R1, from scratch (inherit astra_R1_ft;
     max_iterations 1500; clipped_stop after 600: ramps make the share high early). Run dir
     outputs/ppo/rough_velocity/astra_R2_scratch.
   Check torque_budget's scale against the costs listed above: at |tau| 30 on one joint it gives
   (8/22)^2 = 0.13 x 0.5 = 0.066 per step. Report the resolved weights.

4. **Queue scripts/dev/queue_phaseR.py** (from queue_phaseO4v8.py, minus the O4 tours and
   minus gauntlets: they crash this WSL VM at the end of long rollouts): tests
   (test_r_team.py, test_o4_v8.py, test_o4_soft.py); train R1 (resume as above; unfinished:
   --continue-run; finished or stopped: skip); train R2. After each training, if
   scripts/floor_compare.py exists, run it on that run's checkpoints every 250 iterations plus
   its last, plus O4 model_1500, into outputs/floor/R1_<date> / R2_<date>. Use the team's
   acceptance tour if floor_compare has one (`--tour team`; check), at friction 1.0, delay 20
   and 40. Results section: OK/FAILED, stop rule fired or not, the floor_compare summary.md
   paths.

5. **Tests tests/test_r_team.py**: astra_stance3_v8b resolves (armature, friction, mass range,
   whole-body COM range); torque_budget values on a tiny tensor; ang_tracking_sigma used only
   by track_ang_vel_z; min_moving_speed on sampled commands (standing envs stay 0,
   small commands scaled to 0.1, larger untouched); R1 and R2 resolve with the listed weights
   and O4's other weights unchanged; queue dry run plans R1 then R2.

## Acceptance

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
    cd /home/aimlab/code/quadruped-locomotion
    python -m pytest -q -m "sim or not sim" tests/test_r_team.py
    python -m pytest -q        # under timeout -s KILL 1200
    python scripts/train.py --algo ppo --preset astra_R1_ft --resume outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/model_1500.pt --dry-run
    python scripts/train.py --algo ppo --preset astra_R2_scratch --dry-run
    python scripts/dev/queue_phaseR.py --dry-run
    # smoke: 3 iterations of the R1 resume at 4096 envs. Report steps/s (normal ~48k) and
    # the per-term Episode_Reward values printed or in TensorBoard; joint_acc should be
    # back near O4's -0.05 scale, not -2.
    python scripts/train.py --algo ppo --preset astra_R1_ft --resume outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/model_1500.pt --max-iterations 3 --run-dir /tmp/claude-1000/s/282212208643/scratchpad/r1_smoke

## Out of scope

No real training beyond the smoke. No change to existing presets or robot YAMLs. Do not commit.
Leave hpc/00_setup.sh, scripts/dev/import_trial.py, scripts/dev/stall_test.sh,
tests/test_courses.py (user edit) and policies/released/ alone. Another implementer is adding
scripts/floor_compare.py and sim2sim --floor-friction in parallel: do not edit those files.
