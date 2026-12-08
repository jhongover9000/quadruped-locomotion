# Phase O3: hopping ablation (12-08)

## Problem

Both O2 runs (`astra_O2_uniform`, `astra_O2_step`, 1500 it.) hop: while walking at
0.1-0.3 m/s they hold two legs off the ground and jump onto the other pair. The user saw
this on video, and it is worse than in `astra_O_hw`. There are two suspects:

1. **feet_air_time** (`src/quadruped_rl/envs/rewards.py:267`, weight 1.0 from
   `configs/tasks/flat_velocity.yaml`). It pays `air_time - target` at every touchdown with
   no upper limit. O2 lowered the target from 0.5 s to 0.25 s, so every swing longer than
   0.25 s now earns reward, and longer swings earn more.
2. **Ground softness**: random per episode in `configs/robots/astra_stance3.yaml`
   (`foot_solref_timeconst [0.01, 0.08]`, `foot_solref_dampratio [0.8, 2.0]`). The user
   suspects it.

Two runs, each changing one suspect from `astra_O2_uniform`:

- `astra_O3_rigid`: softness off, everything else as in O2_uniform.
- `astra_O3_nohop`: softness kept. feet_air_time capped at the target, plus a new
  low-support penalty (fewer than 3 feet down while moving).

Revision (12-08, after the first implementation): the first design penalised flight phases
(fewer than 2 feet down). sim2sim showed that the hop on video is mostly two-leg diagonal
support at a fast tempo, not flight: at 0.25 m/s O2_uniform stands on FL+RR alone 67% of the
time and is in flight only 5-8%. The term became `low_support` with a threshold
`support_min_feet`, and nohop uses 3 at weight -0.5 (below).

## Changes

### 1. Air-time cap (rewards.py, builder.py, flat_velocity.yaml)

- Add the reward param `air_time_max_bonus` to `configs/tasks/flat_velocity.yaml`, default
  `null`. Comment it.
- `feet_air_time` gains `max_bonus: float | None = None`. Per touchdown, the term becomes
  `clamp(air_time - target, max=max_bonus)` when `max_bonus` is set. `null` keeps today's
  behaviour bit for bit.
- Wire it through `builder.py` beside `air_time_min_command` (around line 240).

### 2. Low-support penalty (new reward term `low_support`)

- Returns 1.0 on each step where fewer than `support_min_feet` feet are in contact
  (`feet_contact` sensor, `data.found > 0`) while the robot is moving, else 0. Use the same
  "moving" rule and threshold as feet_air_time (`air_time_min_command`, falling back to
  `min_command`).
- `reward_params.support_min_feet`, default 2 in flat_velocity.yaml, commented, wired
  through builder.py. With 2 only flight phases pay (a walk or a trot always has at least
  2 feet down); with 3 two-leg support pays too, which pushes towards a walk with three feet
  down.
- Register it everywhere the other gait terms are registered (the sensor map near
  `rewards.py:378`, the docstring table at the top of rewards.py, and the builder).
- Default weight 0.0 in flat_velocity.yaml, with a comment.
- Logging: the term should be logged even at weight 0 if the reward manager allows that
  without side effects. That makes `astra_O3_rigid` and later runs report their flight
  fraction too. If it does not allow it, say so and do not hack around it.

### 3. Presets (configs/experiments/)

Give each preset a header comment in the style of `astra_O2_uniform.yaml`: what it changes
and why, citing this spec.

- `astra_O3_rigid.yaml`: `inherit: experiments/astra_O2_uniform.yaml`, `robot:
  astra_stance3_rigid`. 1500 iterations (inherited).
- `configs/robots/astra_stance3_rigid.yaml`: inherits `robots/astra_stance3.yaml` (the
  same way `astra_stance3_stepsoft.yaml` does) and turns foot-contact softness
  randomisation off, so the contact is the nominal rigid one. That is what sim2sim's
  `rigid` ground uses, and what the K and v1 policies trained on. Find in the code how
  `foot_solref_*` is read and which value disables it (e.g. `null`), and check that the
  robot then trains with the model's default solref. All other domain randomisation stays
  the same (friction, drop height, IMU bias, joint friction, pushes).
- `astra_O3_nohop.yaml`: `inherit: experiments/astra_O2_uniform.yaml` (robot stays
  `astra_stance3`, uniform softness).
  `reward_params.air_time_max_bonus: 0.0`, `reward_params.support_min_feet: 3` and
  `rewards.low_support: -0.5`. Why: the hop is two-leg diagonal support at a fast tempo
  (see the revision note above), so two-leg support is what gets penalised; -0.5 makes a
  walk with three feet down a preference, not a rule. In the report, estimate the
  per-episode size of `low_support` for O2_uniform's gait (its measured share of moving
  steps below 3 feet, x 0.63 moving share, x -0.5) next to the logged sizes of the other
  terms (tracking about 0.78, base_height_band about -0.6, feet_slip about -0.38, each a
  per-episode mean in progress_all.csv).

### 4. sim2sim gait column (scripts/sim2sim.py)

Add a per-segment `flight %` column to the tour summary table: the share of control steps
with fewer than 2 feet in ground contact (geom contacts between foot geoms and the floor
or terrain in plain MuJoCo). Explain it in the table's legend lines. Keep the existing
columns and their order so old summaries stay comparable. This gives a number for the
hopping the user sees by eye. After it, a `<3 feet %` column: the share of control steps
with fewer than 3 feet in ground contact (two-leg support or less). Both in the legend.

### 5. Queue `scripts/dev/queue_phaseO3.py`

Copy `scripts/dev/queue_phaseO2.py` and keep its structure: jobqueue, stall/retry,
--dry-run, --status, --stop, --stop-now, --no-tests. Name `phaseO3`.

1. Tests: as in O2, plus any new test file.
2. Train `astra_O3_nohop`, then `astra_O3_rigid` (1500 it., seed 0). The nohop run goes
   first because it is the one more likely to keep the foam-mat robustness.
3. Ladders at 0.25 m/s into `outputs/courses/O3_ladders`: `astra_O2_uniform@model_1500`,
   `astra_O3_nohop@model_1500`, `astra_O3_rigid@model_1500`.
4. sim2sim slow tours, rigid and uneven, into `outputs/debug/astra/O3_sim2sim`, for the
   same three policies. O2_uniform is rerun here so it gets the new flight % column.
5. At the end, echo the ladder summary and a compact table of flight % and <3 feet % per
   moving segment for each policy and ground.

## Tests

Add to `tests/test_gait_rewards.py`, or a new file if that fits better:

- feet_air_time with `max_bonus=0`: a touchdown after 0.6 s with target 0.25 gives 0.
  After 0.1 s it gives -0.15. With `max_bonus=None`, 0.6 s gives +0.35.
- low_support: with 2 feet down while moving, min_feet 3 gives 1 and min_feet 2 gives 0.
  1 foot or 0 feet while moving gives 1 for both. With a zero command both give 0.
- Both presets load and build their config; there is an existing pattern in
  `tests/test_hw_retrain.py`. O3_rigid has softness randomisation off. O3_nohop has the
  cap and the weight.

## Acceptance checks

Environment: from the repo root,
`source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco`.

WSL warning: GPU and sim runs here often wedge WSL (python stuck in D state). Do **not**
train and do not run the queue for real. Run every command under `timeout`. If a command
hangs, kill it and retry once. If it hangs again, stop and report.

- `timeout 900 python -m pytest -v -m "not sim" tests/test_gait_rewards.py tests/test_hw_retrain.py`
  and the new tests pass. Report the tail.
- `timeout 900 python -m pytest -v tests/test_gait_rewards.py tests/test_hw_retrain.py`
  (with sim tests), if it does not hang.
- `python scripts/dev/queue_phaseO3.py --dry-run` prints the plan.
- The flight % column: run `scripts/sim2sim.py` on
  `outputs/ppo/rough_velocity/astra_O2_uniform` at model_1500 with `--tour slow --no-check-obs`
  into the scratchpad (`/tmp/claude-1000/s/769128504329/scratchpad/o3_check`), CPU only.
  Report its moving-segment rows. On the hopping policy, flight % should be well above 0
  in the forward segments.
- `python -m py_compile` on every changed .py file.

## Out of scope

- Do not commit. The main session reviews `git diff` first.
- Do not change astra_O_hw, the O2 presets, or astra_stance3.yaml beyond what is needed.
  If O2's resolved config would change, stop and report.
- Leave the existing working-tree changes alone: `hpc/00_setup.sh`,
  `scripts/dev/import_trial.py` and `scripts/dev/stall_test.sh` have file-mode-only
  changes.
- No new gait terms beyond low_support. No other weight changes.

## Report (max ~50 lines)

- Files changed.
- Test commands with the tails of their output.
- The dry-run plan.
- The flight % rows from the check.
- The low_support weight estimate.
- How softness is turned off, and the evidence that the resulting contact is the nominal
  one.
- Any deviation from this spec.
