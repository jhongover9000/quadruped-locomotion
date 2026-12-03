# A4: PPO variants on Astra (spec, 2026-11-27)

Parent: `astra_J_rough` (3000 iterations, seeds 0 to 2 in
`outputs/ppo/rough_velocity/astra_J_rough_s{0,1,2}`). Each variant changes one thing, runs
1500 iterations (the A3c finding: training has converged by about 1500), and is compared
with J's own `model_1500.pt` checkpoints. Nothing in PPO depends on max_iterations, and the
torque ramp is in env steps, so a J checkpoint at 1500 is a fair baseline.

## Why these four

- **The curriculum stall is caused by the command sampling, not by terrain difficulty.**
  At the end of J, flat tiles sit at level 1.68, about the same as the overall mean of 1.85,
  and difficulty does not apply to flat tiles. A robot moves up only if it ends more than
  half a tile (4 m) from spawn. But each command holds a random wz in [-1, 1] rad/s, so the
  robot walks in arcs of about 1 m radius (0.6 m/s at 0.5 rad/s) and rarely gets 4 m away.
  The levels measure the commands, not the policy. The ladders show the same policies at
  about L5 (25 deg, 0.12 m stairs). Fix: heading commands, as in legged_gym. The robot
  turns to a sampled heading, then walks straight. A heavier or later torque penalty, or
  `clip_reward_at_zero: false`, would not touch this cause, so those are dropped from A4.
- **Knee torque.** J's tour: knee RMS 7.6 standing, 8.4 at 0.5 m/s, 10.0 at 1.0 m/s,
  against a 5 N m rating. Under zero actions, stance2 stands at 5.3. Three levers:
  - a heavier rated-torque penalty (L);
  - a taller height band: straighter legs carry the trunk with less knee moment (M);
  - holding the default pose when told to stand (N), since standing costs 2 N m more than
    the default pose.
  A lower top speed is dropped: the courses drive at 0.8 m/s, and it would not change the
  standing load.

## Presets (configs/experiments/)

All inherit `experiments/astra_J_rough.yaml` and set `algo_set: {max_iterations: 1500}`.

| Preset | Change |
|---|---|
| `astra_K_heading` | `commands.heading_fraction: 0.7` (new key, see below); the other 30% keep a random wz, so pure turning is still trained |
| `astra_L_torque` | `rewards.torques_rated: -0.03` (J: -0.015, same ramp) |
| `astra_M_tall` | `reward_params.base_height_band: [0.46, 0.50]` (J: [0.43, 0.47]) |
| `astra_N_stand` | `rewards.stand_still: -0.5` (new term, see below) |

## Code changes

1. `src/quadruped_rl/envs/commands.py`: new optional `commands` keys, defaults keep today's
   behaviour:
   - `heading_fraction` (default 0.0): if > 0, `heading_command=True`,
     `rel_heading_envs=heading_fraction`, `ranges.heading=(-pi, pi)`;
   - `heading_stiffness` (default 1.0): `heading_control_stiffness`.

   If 0, pass exactly what is passed today (`heading_command=False`, `rel_heading_envs=0.0`,
   no heading range). Document the keys in `configs/tasks/flat_velocity.yaml` with
   `heading_fraction: 0.0`.
2. **Evaluation must not use heading envs.** mjlab's `_update_command` overwrites wz for
   heading envs every step. That would fight the course controllers and the scripted
   tours. Find where evaluation already neutralises `standing_fraction` (or otherwise
   keeps the command term from overriding scripted commands): record.py, course.py,
   play.py, evaluate.py, rollout.py. Force `heading_fraction` to 0 in the same place. If
   standing_fraction is not neutralised there, report how the scripted commands survive
   it, and force heading off in the most central eval loader.
3. `src/quadruped_rl/envs/rewards.py`: new term
   `stand_still(env, command_name="twist", min_command=0.1)`. It returns
   `sum_j |q_j - q_default_j|`, times `(||cmd_xy|| < min_command) & (|cmd_wz| < min_command)`.
   Follow the style of the existing terms, add it to the module docstring table, and add
   `stand_still: 0.0` to `flat_velocity.yaml`'s rewards with a comment. No reward_params
   entry is needed (min_command stays at its default).
4. Four presets as in the table, each with a header comment in the style of
   `astra_J_rough.yaml`: what changes, why (one or two lines from above), and the train
   command.
5. `scripts/dev/queue_phaseA4.py` (first written as a .sh modelled on `scripts/dev/queue_phaseA.sh`; replaced 11-28 by the Python queue on `utils/jobqueue.py`) (same
   `step`/`finished` helpers, log in `outputs/queue/phaseA4_<stamp>.log`, a failed step
   does not stop the queue). Steps:
   - Train K, L, M, N in that order, seeds 0 then 1:
     `python scripts/train.py --algo ppo --preset <p> --seed <s> --run-dir outputs/ppo/rough_velocity/<p>_s<s>`.
     Continue with `--continue-run` if `config.yaml` exists and the run is not finished;
     skip it if finished. An optional argument limits the queue to some presets, e.g.
     `python scripts/dev/queue_phaseA4.py astra_K_heading astra_N_stand`.
   - Courses on J s0, J s1 and every finished variant run, all at `model_1500.pt`, into
     `outputs/courses/A4_<course>`: `ladders`, `gauntlet_graded` and `gauntlet_directions`.
     The gauntlet and the beacon are left out: J already scores 100% on both.
   - A flat-ground tour of each of those runs, for knee torque:
     `python scripts/record.py <run> --checkpoint model_1500.pt --task flat_velocity --no-video --out outputs/courses/A4_tours/<run name>`.
     Check first that a rough-trained run records on flat_velocity (the actor
     observations are the same). If it does not, report why and use the run's own task.
   - At the end: print the OK/FAILED lines, and the knee rows of each tour summary
     (`grep`/`sed` on the "Joint torque" table, as in the docs/gpu_tasks.md G3 snippet).

## Acceptance checks (CPU only: the GPU is busy, so prefix CUDA_VISIBLE_DEVICES=)

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
cd /home/aimlab/code/quadruped-locomotion
CUDA_VISIBLE_DEVICES= python -m pytest -q            # all pass (196 before this change)
for p in astra_K_heading astra_L_torque astra_M_tall astra_N_stand; do
  CUDA_VISIBLE_DEVICES= python scripts/train.py --algo ppo --preset $p --dry-run || echo FAIL $p
done
python scripts/dev/queue_phaseA4.py --dry-run
```

New unit tests (CPU, no simulation, unless an existing test pattern builds a tiny env
cheaply):
- `make_velocity_command` with and without `heading_fraction`: the fields as specified;
- `stand_still` on a fake env: zero when moving; the L1 deviation when standing (include
  the case of a command with only wz > min_command, which counts as moving);
- the eval override: a config with `heading_fraction: 0.7` comes out of the eval loader
  with heading off.

A short CPU smoke run, about 64 envs and 3 iterations, of `astra_K_heading` and
`astra_N_stand` (`--num-envs 64 --max-iterations 3 --run-dir outputs/debug/a4_smoke/<p>`).
In the K run, check that wz commands come from the heading controller for some envs: one
line of evidence. Delete outputs/debug/a4_smoke afterwards.

## Out of scope

- Launching the queue or any GPU job.
- Changing J, H or older presets, the curriculum rule, or the courses.
- scripts/sweep.py, and the smoothness sweep (a later A4 item).
- Committing.
