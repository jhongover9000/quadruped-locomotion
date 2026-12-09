# Phase P: stance ablation from J (12-09)

## Why

No O variant isolates the stance: O_hw changed the stance together with rewards (tracking
sigma, min_command, standing terms, band, a ~7x weaker knee penalty via continuous_torque
13), commands (0.3 m/s cap) and randomization, and O2-O6 inherit all of it. J
(astra_J_rough_s0) is still the smoothest walker. Phase P adds the team's requests back to
J in three steps, so if something breaks we know which group did it (user, 12-09):

- **P1 = J with only the default pose changed** to astra_stance4's (hip 0, thigh 0.65,
  calf -1.10; feet 452 mm apart, reachable from the team's pose). Same rewards, commands,
  terrain, curriculum, actuator and randomization as J's run.
- **P2 = P1 with the team's robot model and randomization**: astra_stance4 as it is
  (astra_stance3_rigid's actuator: frictionloss [0.5, 0.2, 2.0], power cap, no_load_speed
  26.4; randomization: knee friction 1.5-3.5, kp_scale 0.75-1.1, IMU bias, reset drop
  2-5 cm, reset_joint_pos 0.3, friction 0.3-1.0, ...; rigid ground). The knee penalty
  stays J's (torques_rated_ref [5, 5, 5]), so the 13 N m rating does not leak in.
- **P3 = P2 with the slow-speed and standing requests**: tracking_sigma 0.05,
  min_command 0.03, air_time_min_command 0.1 (keeps J's air-time gate at 0.1 m/s; O_hw
  without it held legs up at slow speed), stand_still -0.5, stand_feet_load 0.5,
  standing_fraction 0.2, and the slow command mix (slow_fraction 0.5, slow_ranges vx
  [-0.2, 0.3], vy [-0.15, 0.15], wz [-0.5, 0.5]) inside J's full ranges.

## Changes

1. **Robot configs/robots/astra_stance4_j.yaml** for P1: J's robot exactly as J's run saved
   it (the `robot:` section of outputs/ppo/rough_velocity/astra_J_rough_s0/config.yaml:
   actuator incl. continuous_torque [5, 5, 5], no power cap, no_load_speed 22.6,
   frictionloss [0.2, 0.2, 2]; domain_randomization incl. friction [0.3, 1.5], kp_scale
   [0.9, 1.1], motor_strength [0.9, 1.1], frictionloss_scale [1.0, 1.25], encoder_bias
   0.015, no reset_joint_pos / reset_drop_height / IMU bias / foot_solref), with
   default_joint_pos and base_height_nominal (0.4592) from astra_stance4. Today's
   astra_stance2.yaml has drifted from J's run (12-04 and later edits), so do not inherit
   it: write the file from J's saved config (inherit nothing, or inherit stance2 and
   override every drifted key, whichever is clearer; then verify field by field against
   J's saved robot section, only name / default_joint_pos / base_height_nominal may
   differ). Header comment: why, and that it is a diagnostic robot, not for deployment.
2. **Presets** configs/experiments/astra_P1_stance.yaml, astra_P2_robot.yaml,
   astra_P3_slow.yaml (P2 inherits P1, P3 inherits P2):
   - P1: inherit experiments/astra_J_rough.yaml; robot astra_stance4_j; 1500 iterations;
     save_interval 50; base_height_band shifted by the nominal difference
     (0.4592 - 0.4808 = -0.0216): [0.4084, 0.4484], so the legs bend as in J. **Resolve
     the preset and diff its task and algo sections against J's saved config.yaml**: J's
     run is from 11-26 and flat_velocity.yaml defaults have changed since (new terms are
     weight 0 by default, fine; any changed value of an existing key is not). Pin every
     drifted value back to J's in P1 with a comment, so P1's resolved task equals J's
     apart from the band (and new zero-weight terms). Report the drifted keys.
   - P2: robot astra_stance4; reward_params.torques_rated_ref [5, 5, 5]. Nothing else.
   - P3: the slow-speed and standing settings listed above. Nothing else.
   Header comments in the style of astra_O5_tall.yaml, pointing to this spec.
3. **Queue scripts/dev/queue_phaseP.py**, from queue_phaseO6.py: tests; train P1, P2, P3
   in order (each its own run dir outputs/ppo/rough_velocity/astra_P<n>_..., 1500 it.,
   stall timeout and continue-run as before); then, for whichever of P1-P3 have
   model_1500.pt:
   - gauntlet at --speed 0.8 of astra_J_rough_s0@model_1500.pt, P1, P2, P3 into
     outputs/courses/P_gauntlet_fast (J's speeds; the stance question), plots robots 0 3;
   - gauntlet at the default 0.25 m/s of P3 (and P2 for contrast) into
     outputs/courses/P_gauntlet_slow, plots robots 0 3;
   - sim2sim slow and default tours of J@1500, P1, P2, P3 on rigid ground into
     outputs/debug/astra/P_sim2sim/<run>@<ckpt>_<tour>.
   Results section: OK/FAILED, both gauntlet summary paths, a table of actual speed per
   tour segment. No ladders (the user checks gauntlet videos first).
   Check how the queue refers to an existing run dir with a non-preset name
   (astra_J_rough_s0) and its checkpoint.
4. **Tests** (tests/test_hw_retrain.py): astra_stance4_j equals J's saved robot section
   except name/pose/nominal (skip with a clear reason if the saved config is absent);
   P1 resolved task equals J's saved task except the band (and zero-weight terms);
   P2 = P1 + robot astra_stance4 + torques_rated_ref; P3 = P2 + the listed keys only.

## Acceptance

    conda activate mujoco
    cd /home/aimlab/code/quadruped-locomotion
    python -m pytest -q -m "sim or not sim" tests/test_hw_retrain.py
    python -m pytest -q
    python scripts/dev/queue_phaseP.py --dry-run

## Out of scope

No training. No changes to existing presets, robots or course YAMLs. Do not commit.
Leave hpc/00_setup.sh, scripts/dev/import_trial.py, scripts/dev/stall_test.sh and
policies/released/ppo_rough_astra_v3/ alone. The O6 changes in the working tree are
uncommitted; build on them, do not revert them.
