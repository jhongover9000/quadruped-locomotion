# O4 fine-tune on the measured robot and soft ground, and the zero-reward stop (12-09, rev 2)

## Why

O4 (astra_O4_trot, model_1500.pt; released as policies/released/ppo_rough_astra_v4) is the
policy proposed for the team's flat-floor tests. It was trained on the old robot model
(17.0 kg, COM ~-13 mm, delay 0-20 ms) on rigid ground. The robot team has since measured
the robot (read-only references; team branches are NOT merged, user 12-09):

- origin/supermimic-astra-pace `configs/robots/astra.yaml` ("Astra v8", docs/specs/astra_v8.md,
  docs/specs/astra_supermimic_pace_retrain.md): real mass 19.05 kg (2.05 kg added to the
  trunk), trunk COM shift -60 mm giving a whole-body COM ~-40 mm behind the hip centre
  (DR trunk COM x +-66 mm, mass +-1.905 kg); PACE actuator fit armature [0.014, 0.012, 0.001],
  frictionloss [0.75, 0.42, 2.5], viscous_damping [0.10, 0.14, 0.0] (held-out tracking RMS
  0.31/0.24/0.48 deg vs ~1.2 deg for the old values); kp_scale [0.85, 1.1], kd_scale
  [0.85, 1.15], armature_scale [0.7, 1.4]; foot friction [0.3, 2.5]; command delay 5-40 ms.
- origin/astra-robot-side `astra_robot_side/HW_TESTS_2026-12-09.md`, `PACE_RESULTS.md`,
  `overnight/TO_TRAINING.md`: turning on the mat the rear sagged (rear knees to -98 deg,
  pitch -12 deg) and stayed crouched; their sim reproduces it only with COM -40 mm and
  40 ms delay. Forward walking reached 47% of the reference with rear feet barely lifting.
  Requests: delay up to 30-40 ms, COM randomization centred at -40 mm, rear-foot clearance
  like the front, back to the hold pose within 2 s.

So the fine-tune trains O4 on the measured robot AND soft ground, and before that we check
how O4 itself does on the measured robot. O6 showed the risk of long runs (clipped fraction
0.22 -> 0.55 past ~2000 iterations, then collapse), so the fine-tune gets an automatic stop
on the zero-reward share (user, 12-09), usable by any run.

## Changes

0. **Measured-robot evaluation of O4** (no training): what sim2sim needs to evaluate a
   release on another robot model with delay. sim2sim already has `--robot-config YAML`
   (check what it overrides: it must apply mass, COM, actuator and joint values, keeping
   the policy's joint order and default pose) and `--foot-timeconst`. Add, if missing:
   `--action-delay-ms MS` (a fixed command delay in the plain-MuJoCo runner, applied at
   physics-step resolution, 5 ms) and a way to apply the trunk mass add and COM shift
   (either through the robot config of item 1 or flags `--trunk-mass-add KG
   --trunk-com-dx M`). Acceptance: sim2sim slow tour of v4 on the measured robot at delay
   0, 20, 40 ms, rigid and uneven soft ground, completes (report numbers; see the queue).

1. **Robot configs/robots/astra_stance3_v8.yaml**: inherit robots/astra_stance3.yaml (O4's
   default pose and the ground softness randomizers: foot timeconst 0.01-0.08 log-uniform,
   dampratio 0.8-2.0, foot_scale [1, 1]) and set, with a source comment per value
   (branch:path above):
   - actuator: armature [0.014, 0.012, 0.001], frictionloss [0.75, 0.42, 2.5],
     viscous_damping [0.10, 0.14, 0.0]; mass_nominal 19.05
   - the measured mass and COM: 2.05 kg added to the trunk with the trunk COM moved
     -60 mm in x, nominal (not randomized). Find how our model/DR can express it: e.g. a
     new robot key (`trunk_mass_add`, `trunk_com_dx`) applied when the model is built,
     shared by training and sim2sim. Do not just widen added_base_mass/base_com_offset
     around 0: the nominal must move. Check whole-body COM x at the default pose comes out
     ~-40 mm (report it).
   - domain_randomization: added_base_mass [-1.905, 1.905] (around the new nominal),
     base_com_offset x [-0.066, 0.066] (keep y, z as astra_stance3), friction [0.3, 2.5],
     kp_scale [0.85, 1.1], kd_scale [0.85, 1.15], armature_scale [0.7, 1.4], knee
     frictionloss range stays [1.5, 3.5] (hip/thigh ranges: check they contain 0.75 / 0.42,
     widen to [0.25, 1.25] / [0.0, 1.0] if not), command delay 0-40 ms.
   - Delay: our `action_delay_steps` is in control steps (20 ms). Prefer a physics-step
     delay of 0-8 substeps (5 ms resolution, as v8's action_delay_substeps) if it fits the
     env's action path in a small change; otherwise action_delay_steps [0, 2] (0/20/40 ms)
     and say so. Do not copy code from the team branches; reading them for reference is fine.

2. **Zero-reward stop** (PPO agent, src/quadruped_rl/algorithms/ppo/agent.py, and wherever
   Train/clipped_fraction is gathered; algo config keys, default off):
   ```yaml
   clipped_stop:            # null / absent: off (configs/algorithms/ppo.yaml default null)
     threshold: 0.35        # stop when the windowed mean of Train/clipped_fraction exceeds this
     window: 50             # iterations in the mean
     after: 300             # iterations of this run before the rule can fire (the ramps start high)
   ```
   When it fires: save a checkpoint at the current iteration, print one clear line
   (iteration, windowed mean, threshold), end training normally (exit 0), and write
   status.json with `"finished": true` and `"stopped": "clipped_fraction <mean> > <thr> at
   iteration <i>"` (keep the existing keys), so the job queue and `--continue-run` treat the
   run as done. Training curves are written as on a normal finish. If the run has no
   clipped_fraction (clip_reward_at_zero off), the rule is inert with a one-time warning.
   `after` counts from the start of this run (for --resume runs: from the resumed iteration).

3. **Check what `--resume` carries over** (scripts/train.py --resume, the PPO agent's load,
   the env's common_step_counter, reward ramps, terrain curriculum, adaptive LR, action
   std). Report each. The fine-tune must start with O4's reward weights at full strength:
   if the reward ramps (reward_ramps.*, incl. torques_rated's ramp, start_scale 0) restart
   from step 0 on a resumed run, the preset switches them off (find or add a supported way,
   e.g. `reward_ramps.<term>: null`). Terrain levels restarting low is acceptable (report).

4. **Preset configs/experiments/astra_O4_v8soft.yaml**: inherit astra_O4_trot; robot
   astra_stance3_v8; algo_set max_iterations 1500 (on top of the checkpoint), save_interval
   50, clipped_stop {threshold 0.35, window 50, after 300}; ramps off per item 3 if needed.
   Rewards unchanged (O4's swing_height already applies to all four feet). Header comment
   in the style of astra_O5_tall.yaml with the train command:
   `python scripts/train.py --algo ppo --preset astra_O4_v8soft --resume
   outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/model_1500.pt
   --run-dir outputs/ppo/rough_velocity/astra_O4_v8soft`

5. **Queue scripts/dev/queue_phaseO4v8.py**, from scripts/dev/queue_phaseO6.py:
   a. sim2sim slow tours of O4 model_1500 (or the v4 release) on the measured robot
      (astra_stance3_v8 nominal, no randomization) at delay 0 / 20 / 40 ms, rigid and
      uneven soft ground (--foot-timeconst 0.05 0.08 0.04 0.07) into
      outputs/debug/astra/O4v8_sim2sim/o4_1500_<delay>ms_<ground>. Runs before training
      (CPU only), so the user sees O4's measured-robot result first.
   b. tests, then train astra_O4_v8soft (resume as above; unfinished: --continue-run;
      finished or stopped: skip).
   c. for fine-tune checkpoints every 250 iterations that exist (1750 ... 3000, plus the
      stop checkpoint), the same tours at 20 and 40 ms on the measured robot, rigid and
      uneven soft; and a gauntlet at the course default (0.25 m/s), 16 robots, seed 1000,
      one course.py call per checkpoint into outputs/courses/O4v8_gauntlet_<ckpt>, plus O4
      model_1500 into outputs/courses/O4v8_gauntlet_o4_1500. If course.py cannot run a
      policy on a robot other than its training robot, gauntlets use each run's own robot
      (say so in the results).
   Results: OK/FAILED, whether/when the zero-reward stop fired, per checkpoint and delay:
   actual speed per tour segment, falls, min trunk pitch / rear knee angle if sim2sim
   reports them (the rear-sag signature: rear knees past -1.6 rad, pitch below -8 deg),
   and gauntlet sections done / falls / t-o. Run every python step one at a time.

6. **Tests** in a NEW file tests/test_o4_v8.py: the stop rule on a fake sequence of clipped
   fractions (fires after `after`, windowed mean, saves, status finished + stopped; inert
   when off or metric missing); astra_stance3_v8 resolves (actuator values, mass/COM nominal
   applied, DR ranges, softness on, delay range); the preset resolves (weights = O4's,
   ramps per item 3); status "stopped" makes the queue skip the run; sim2sim's new delay /
   mass options on a tiny CPU case.

## Acceptance

    conda activate mujoco
    cd /home/aimlab/code/quadruped-locomotion
    python -m pytest -q -m "sim or not sim" tests/test_o4_v8.py
    python -m pytest -q
    python scripts/train.py --algo ppo --preset astra_O4_v8soft --resume outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/model_1500.pt --dry-run
    python scripts/dev/queue_phaseO4v8.py --dry-run
    # smoke: a tiny resumed run that the stop rule ends
    python scripts/train.py --algo ppo --preset astra_O4_v8soft --resume outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/model_1500.pt --num-envs 64 --max-iterations 6 --algo-set clipped_stop.threshold=0.0 clipped_stop.after=2 clipped_stop.window=1 --run-dir /tmp/claude-1000/s/769128504329/scratchpad/o4v8_smoke
    # one measured-robot tour of v4 at 40 ms, rigid ground
    python scripts/sim2sim.py --release policies/released/ppo_rough_astra_v4 --robot-config configs/robots/astra_stance3_v8.yaml --action-delay-ms 40 --tour slow --out /tmp/claude-1000/s/769128504329/scratchpad/v4_v8_40ms

Run python commands ONE AT A TIME (this machine wedges with parallel python), each under a
timeout; never use ps/pgrep/pidof (they hang on stuck processes): read /proc/<pid>/stat.

## Out of scope

No real training. No change to O4's preset or the existing robots. No merges, and no code
copied from team branches. Do not commit. Leave hpc/00_setup.sh, scripts/dev/import_trial.py,
scripts/dev/stall_test.sh and policies/released/ alone. The working tree has uncommitted O6
and phase P changes: build on them, do not revert.
