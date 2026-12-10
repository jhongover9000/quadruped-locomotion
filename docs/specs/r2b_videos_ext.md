# R2b: videos at 1500, then the extension to 3000 (12-10)

## Why

astra_R2b_scratch (docs/specs/r2b_cold_start.md) trains well, but its training curve has been
flat since about iteration 500. R1 ran the same task to 3000 with flat training and floor
results. Before more training, the user wants to see R2b move: a gauntlet with video, and
videos on its own rough terrain. Then the pipeline extends R2b from 1500 to 3000 overnight and
runs the same checks on model_3000. The phase R queue (scripts/dev/queue_phaseR.py, pid 26181,
queue name phaseR) is training R2b now (about iteration 1100 of 1500). The user will stop that
queue around 1400 or let it finish 1500. This new queue waits for it to exit, then takes over.

## What to build

New file **scripts/dev/queue_phaseR2b.py**, queue name `phaseR2b`. Build it from
queue_phaseR.py (same JobQueue, Step, train_step, STALL_S, --dry-run / --status / --stop /
--stop-now, results step). Import floor_step, read_status, last_checkpoint, floor_out, ROOT,
BASE and BASE_CKPT from queue_phaseR rather than copying them. No test step.

Constants: `R2B = ROOT / "astra_R2b_scratch"`, `EXT = ROOT / "astra_R2b_ext"`, preset
`astra_R2b_scratch` for both.

0. **Wait for phaseR.** Before the JobQueue starts (and not in --dry-run, where it only prints
   what it would wait for): if outputs/queue/phaseR_status.json says running and its pid is
   alive, poll every 30 s until that pid is gone. Check liveness through `/proc/<pid>/stat`
   only, never ps/pgrep/pidof (they hang on this WSL). Print one line when it starts waiting
   and one line when it stops. Check whether JobQueue refuses or warns when another queue or
   GPU process exists, and make sure the wait comes first.

The steps, in this order:

1. **train astra_R2b_scratch** to 1500: `train_step(q, label, R2B, ["--algo", "ppo",
   "--preset", "astra_R2b_scratch"], planned)` with `retry_codes = None`, as in phaseR.
   A finished run is skipped, an unfinished one continued (`--continue-run`), and a stopped
   one skipped.
2. **Terrain recordings of R2B@model_1500** (GPU, scripts/record.py, the run's own task, which
   is rough_velocity): (a) `--scenario tour --robots 0 3 --out R2B/recordings/model_1500_tour`,
   (b) `--scenario random --duration 30 --robots 0 --out R2B/recordings/model_1500_random`.
   Both use `--checkpoint model_1500.pt`. Skip them (SKIP line) if model_1500.pt does not
   exist, and skip a recording whose video.mp4 already exists (so a rerun resumes).
3. **floor_compare R2b**: `floor_step(q, "R2b", R2B, 0, 1500, planned)`. That gives model_250
   ... model_1500 plus the last checkpoint and O4's model_1500, into outputs/floor/R2b_<date>.
4. **Gauntlet with video of R2B@model_1500**: `scripts/course.py R2B --course gauntlet --seeds
   1000 --num-envs 16 --plots --video --robots 0 3 --checkpoint model_1500.pt --out
   outputs/courses/R2b_1500_gauntlet` (the O6 queue's GAUNTLET_ARGS plus --video; the course's
   default speed). Skip it if model_1500.pt is missing or the out dir's summary.txt exists.
   A video takes about 30 min to render. Read course.py and jobqueue to see whether the
   process prints anything while it renders. If it can be silent longer than the step's
   stall_s (STALL_S["course"] = 3600), or than course.py's --unit-stall (900 s, used only
   when isolated), raise the limit for this step (for example 3 h). Don't let a long render
   count as a stall.
5. **train astra_R2b_ext**: 1500 more iterations from R2B/checkpoints/model_1500.pt into EXT:
   `train_step(q, label, EXT, ["--algo", "ppo", "--preset", "astra_R2b_scratch", "--resume",
   str(R2B / "checkpoints/model_1500.pt"), "--max-iterations", "1500"], planned)`, with
   `retry_codes = None`. train.py records the absolute end (3000) in config.yaml, so a
   --continue-run retry goes to 3000. Check that train_step passes those args through on the
   fresh attempt. Skip it if model_1500.pt is missing or EXT was stopped. Steps 2-4 failing
   must NOT skip it: the extension runs whatever happened to the recordings.
6. **floor_compare R2b_ext**: EXT's model_1750 ... model_3000 plus its last checkpoint, plus
   O4's model_1500 **and R2B@model_1500**, so one summary compares 1500 with the extension.
   Add an optional `refs: list[str] | None = None` parameter to queue_phaseR.floor_step
   (extra `run@ckpt` policies put after O4's, only if their checkpoint file exists). The
   default must leave phaseR's behavior unchanged. The running phaseR process already loaded
   its copy, so editing the file is safe. Out: outputs/floor/R2b_ext_<date>.
7. **Terrain recordings of EXT@model_3000**: as in step 2, into EXT/recordings/model_3000_tour
   and model_3000_random, with the same skip rules.
8. **Gauntlet with video of EXT@model_3000**: as in step 4, into
   outputs/courses/R2b_3000_gauntlet.
9. **Results**: the OK/FAILED/STALLED/SKIP lines, each run's zero-reward stop (as phaseR
   prints it), the two floor summary.md paths, the two gauntlet summary.txt paths, and the
   video files found under the four recording dirs and the two gauntlet dirs.

Module docstring: the steps above, how to run it (`nohup python scripts/dev/queue_phaseR2b.py
> /dev/null 2>&1 &`, --dry-run, --status, --stop), the wait for phaseR, and how a rerun resumes.

## Acceptance checks

Environment: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco`, from
/home/aimlab/code/quadruped-locomotion. WSL is flaky: if a command hangs or crashes with no
Python error, retry it once. Inspect processes through /proc/<pid>/stat under
`timeout -s KILL`, never ps/pgrep. The GPU is busy with R2b training: run nothing on the GPU.

1. `python scripts/dev/queue_phaseR2b.py --dry-run`: it says it would wait for phaseR (pid
   26181, still running). It lists steps 1-9 with their full commands. Step 1 shows the
   R2b continue, or the skip if R2b has finished by then. Steps 2-8 are planned even though
   model_1500 / model_3000 don't exist yet. Use the same planned-run trick as floor_step:
   a step whose checkpoint will be made by a training step planned earlier counts as present.
   Paste its output (trimmed to the plan) in your report.
2. `python -m pytest -q tests/test_r_team.py tests/test_floor_compare.py tests/test_o4_soft.py`:
   all pass. That includes any test of floor_step / queue_phaseR. Add one small test for the
   new `refs` parameter: present checkpoints are added after O4's, missing ones are left out,
   and the default changes nothing.
3. `python scripts/dev/queue_phaseR.py --runs R2b --dry-run` still plans as before.
4. `python scripts/dev/queue_phaseR2b.py --status` works when the queue has never run.

Don't start the queue. The main session reviews the diff and launches it.

## Out of scope

queue_phaseR.py's behavior (only the optional refs parameter), the running phaseR queue (don't
stop or signal pid 26181; don't touch outputs/queue/phaseR*), train.py, course.py, record.py,
floor_compare.py (they have uncommitted changes: leave them), the preset, reward weights,
committing.
