# A6 queue: K to 3000 iterations, the Go1 B1 checks, and courses (spec, 2026-12-02)

A4 picked `astra_K_heading` (heading commands) as the PPO base. The "1500 iterations is
enough" finding came from J, whose terrain curriculum was stalled, so A6 trains K to 3000
and compares 1500 with 3000 on the courses. The same unattended queue also runs the two
short Go1 learning checks of phase B1, which have never run on the GPU.

## Deliverable

`scripts/dev/queue_phaseA6.py`, modelled on `scripts/dev/queue_phaseA4.py` and built on
`src/quadruped_rl/utils/jobqueue.py`. It has the same interface: `--dry-run`, `--status`,
`--stop`, `--stop-now`, Ctrl-C handling, resume by rerunning, and the log in
`outputs/queue/phaseA6_<stamp>.log`. A failed step is logged and the queue moves on. It may
import helpers from `queue_phaseA4.py` (for example `finished`, `knee_rows`) rather than
copying them. Do not change `queue_phaseA4.py`'s behaviour.

## Steps, in this order

1. **Train K on to 3000**, seed 1 then seed 0, resuming from the A4 runs (decided 12-02, to
   halve GPU time on an unstable machine):
   `python scripts/train.py --algo ppo --preset astra_K_heading --seed <s> --resume outputs/ppo/rough_velocity/astra_K_heading_s<s>/checkpoints/model_1500.pt --max-iterations 1500 --run-dir outputs/ppo/rough_velocity/astra_K_heading_3000_s<s>`
   (`--max-iterations` with `--resume` is the number of extra iterations; checkpoints run
   model_1600 to model_3000.) Skip a run whose `model_3000.pt` exists. An unfinished run is
   continued with `--continue-run` (check that its saved config gives the 3000 end point),
   with A4's `--stall-timeout 900` and one retry on a stall or exit 75.
   The new runs have no `model_1500.pt` of their own; for course rows "at 1500" use the
   A4 run.
2. **B1 Go1 learning checks** (from `docs/my_tasks.md`):
   - `python scripts/train.py --algo amp --robot go1 --task flat_velocity --num-envs 1024 --max-iterations 300 --run-dir outputs/debug/p5/amp_learn`
   - `python scripts/train.py --algo deepmimic --robot go1 --num-envs 1024 --max-iterations 300 --run-dir outputs/debug/p5/deepmimic_learn`

   Same skip and continue logic if `--continue-run` works for these algorithms. Check
   `train.py` and the algorithms' `resume_checkpoint`; if it does not, rerun from scratch into
   the same directory after moving the old one aside to `<dir>.failed_<stamp>`, and say which
   you did. A `--no-b1` flag leaves both out.
3. **Courses** `ladders`, `gauntlet_directions`, then `gauntlet_graded` (the same order as A4,
   graded last), into `outputs/courses/A6_<course>`, with the same course.py options and
   retry as A4. Runs, in this order (skip any whose checkpoint does not exist):
   - `astra_K_heading_s1@model_1500.pt` (the current release, from A4)
   - `astra_K_heading_3000_s1@model_3000.pt`
   - `astra_K_heading_s0@model_1500.pt`
   - `astra_K_heading_3000_s0@model_3000.pt`

4. **Tours** of `astra_K_heading_3000_s{1,0}` at `model_3000.pt` into
   `outputs/courses/A6_tours/<run name>@model_3000`, on the run's own task as in A4.
5. **At the end:** the OK/FAILED lines, the knee rows of each tour (as A4), and for the two
   B1 runs the path of `training_curves.png`, or a note that it is missing.

## Acceptance checks (CPU only; do not launch the queue or any GPU job)

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
cd /home/aimlab/code/quadruped-locomotion
python scripts/dev/queue_phaseA6.py --dry-run          # the plan: steps, skip/continue decisions
python scripts/dev/queue_phaseA6.py --dry-run --no-b1
python scripts/dev/queue_phaseA4.py --dry-run          # unchanged behaviour
CUDA_VISIBLE_DEVICES= python scripts/train.py --algo amp --robot go1 --task flat_velocity --num-envs 1024 --max-iterations 300 --dry-run
CUDA_VISIBLE_DEVICES= python scripts/train.py --algo deepmimic --robot go1 --num-envs 1024 --max-iterations 300 --dry-run
CUDA_VISIBLE_DEVICES= python -m pytest -q tests -k "queue or jobqueue"   # if such tests exist; all pass
```

If a dry run of a B1 command fails, report the error. Do not fix AMP or DeepMimic code in
this task.

## Out of scope

Launching the queue; changing presets, course definitions, `train.py` or the algorithms;
committing.
