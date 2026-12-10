# R2b: from-scratch phase R run that survives its cold start (12-09)

## Why

astra_R2_scratch (phase R, from scratch, docs/specs/r_team_retrain.md) died in its first ~25
iterations: Train/clipped_fraction reached 1.00 by iteration 10 and stayed there, return 0.000
from ~100, action std 1 -> 65, action_rate -339 by 600. The zero-reward stop could only fire
at 600 (`after: 600`). Its torque terms were not the cause (their ramps are at scale 0 until
~300). Against astra_O4_trot from scratch, which survived with 96 % clipped at iteration 10:
R2's base_height_band and feet_slip episode sums were about 2x O4's at iterations 10-50 (the
heavier corrected robot astra_stance3_v8b, and commands.min_moving_speed 0.1, so no standing
commands). With every step clipped to 0 by clip_reward_at_zero, PPO gets no signal.

| iteration | O4: ret / std / clip | R2: ret / std / clip |
|---|---|---|
| 10 | 0.059 / 1.01 / 0.96 | 0.030 / 1.07 / 1.00 |
| 50 | 1.469 / 0.82 / 0.73 | 0.006 / 1.64 / 1.00 |
| 100 | 7.780 / 0.52 / 0.33 | 0.000 / 2.55 / 1.00 |

## What to build

1. **Preset `astra_R2b_scratch`**: new file configs/experiments/astra_R2b_scratch.yaml,
   `inherit: experiments/astra_R2_scratch.yaml` (same task, robot, 1500 iterations). Add:
   - `reward_ramps.base_height_band` and `reward_ramps.feet_slip`:
     `{start_steps: 0, end_steps: 4800, start_scale: 0.0}` (24 env steps per iteration, so
     full weight at iteration 200). Under `task:` like astra_R1_ft.yaml's
     `reward_ramps.torque_budget`. Check in envs/builder.py `make_reward_ramps` that
     start_steps 0 works and that the scale is 0 at step 0 and 1 from 4800 on.
   - clipped_stop: keep `{threshold: 0.35, window: 50, after: 600}` and add the dead-start
     rule below with `dead_threshold: 0.98, dead_after: 100`.
   - A header comment in the style of astra_R2_scratch.yaml: what changed and why (two
     lines of the table above are enough), and the train command with run dir
     outputs/ppo/rough_velocity/astra_R2b_scratch.

2. **Dead-start rule in `ClippedStop`** (src/quadruped_rl/algorithms/ppo/agent.py): optional
   keys `dead_threshold` and `dead_after` (both absent: off, behavior unchanged). Fires when
   the window is full, `iteration - start >= dead_after`, and the window mean is
   `>= dead_threshold`. Reason string: `dead start: clipped_fraction <mean> >= <thr> at
   iteration <i>`. It ends training exactly like the existing rule (same save and status
   path; check how `stopped` reaches status.json and the queue's "stopped" skip). Update the
   docstring. Validate: dead_threshold in (0, 1], dead_after >= 0.

3. **Queue** (scripts/dev/queue_phaseR.py): add `("R2b", "astra_R2b_scratch",
   ROOT / "astra_R2b_scratch", ...)` to RUNS with the same settings as R2 (from scratch,
   1500 iterations, floor comparison of every 250th checkpoint plus its last and O4's
   model_1500, into outputs/floor/R2b_<date>). Add `--runs TAG [TAG ...]` (default: all) so
   `--runs R2b` plans only R2b's training and its floor comparison. Update the module
   docstring. Note: a queue process (pid 11207) may still be running the old file; do not
   stop it, and do not touch outputs/queue/*.

## Acceptance checks

Environment: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco`, from
/home/aimlab/code/quadruped-locomotion. WSL is flaky (random hangs, SIGBUS, segfaults): if
a command hangs or crashes with no Python error, retry it once before debugging. Inspect
processes through /proc/<pid>/stat under `timeout -s KILL`, never ps/pgrep.

1. Unit tests for the dead-start rule (new tests in tests/test_r_team.py or next to existing
   ClippedStop tests): fires at the first iteration allowed with an all-1.0 window; does
   not fire at 0.97; does not fire before dead_after; absent keys = old behavior; resumed
   start counts from the resumed iteration.
2. `python -m pytest -q tests/test_r_team.py tests/test_floor_compare.py` plus any test
   file that covers ClippedStop or the queue: all pass.
3. `python scripts/train.py --algo ppo --preset astra_R2b_scratch --dry-run`: resolves, shows
   both new ramps and the clipped_stop keys.
4. `python scripts/dev/queue_phaseR.py --runs R2b --dry-run`: plans only R2b's training
   and its floor comparison.
5. **Smoke run, the real test**: `python scripts/train.py --algo ppo --preset
   astra_R2b_scratch --max-iterations 60 --run-dir <scratch dir>`, with the scratch dir under
   /tmp/claude-1000/s/618055533684/scratchpad/. Pass: at iteration 50, return > 0.3,
   action_std < 1.2, Train/clipped_fraction < 0.95 (read progress.csv / progress_all.csv).
   Report iterations 1, 10, 25, 50, 60: return, action_std, clipped_fraction, and the
   base_height_band / feet_slip ramp scales.
   If it fails, try ONE variant: also ramp joint_acc, feet_impact and undesired_contacts the
   same way. Report both, and stop there; don't tune further.

## Out of scope

Reward weights, the torque terms and their ramps, the robot config, R1, sim2sim and
floor_compare (floor_compare.py and tests/test_floor_compare.py have uncommitted changes
from the main session: leave them alone), committing, and starting the real 1500-iteration
run.
