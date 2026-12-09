# Floor comparison: several policies on the measured robot, one table (12-09)

## Why

The team's test floor is linoleum, grippier than expected. TPU feet on clean dry linoleum
are estimated at a sliding friction of ~0.8-1.2 (not measured), at or above the top of
O4/O5/O6's training range [0.3, 1.0]. The hardware candidate should be chosen on what the floor test
needs: tracking at 0.05-0.3 m/s, knee load against the 13 N m continuous rating, foot clearance,
no falls, no rear sag. It should not be chosen on gauntlet completion (stairs, ramps). sim2sim's
slow tour measures most of this on the plain-MuJoCo runner and already takes --robot-config
(the measured robot, astra_stance3_v8, keeping each policy's pose and joint order) and
--action-delay-ms. What is missing is a floor-friction setting, a few posture metrics, and one
command that runs N policies x conditions and writes one comparison.

## Changes

1. **scripts/sim2sim.py `--floor-friction MU`** (tour mode; refuse with --course): the
   effective sliding friction of the foot-floor contact. MuJoCo combines a contact pair's
   friction as the max of the two geoms' (unless priority/condim settings in our MJCF
   say otherwise: check), so setting only the floor is not enough when the foot geoms are
   higher. Set it so the foot-floor pair gets exactly MU, e.g. foot geoms and floor both MU,
   or geom priority. Use the same definition as training's `friction` randomization: read
   how domain_randomization.py applies it and say which geoms it changes. Report it in
   summary.txt's header. Also report, without a flag, the nominal effective friction
   sim2sim used so far.

2. **Posture metrics in sim2sim's tour table** (per segment, same window as rmse): mean and
   min trunk pitch (deg, nose down negative), and mean rear and front calf angle (rad), so
   the rear-sag signature (team: rear knees to -98 deg = -1.71 rad, pitch -12 deg) shows. Add
   the columns at the end; keep the existing columns and their order (other code parses
   them: check scripts/dev/queue_*.py speed tables and tests).

3. **scripts/floor_compare.py** (new):
   ```
   python scripts/floor_compare.py POLICY [POLICY ...] [--robot-config configs/robots/astra_stance3_v8.yaml]
       [--friction 0.6 1.0 1.5] [--delay-ms 20 40] [--tour slow] [--foot-timeconst ...]
       [--out outputs/floor/<time>] [--fresh]
   ```
   - POLICY: a run dir, `run_dir@model_N.pt` (a checkpoint), or a release folder
     (policies/released/...). The same run may appear several times with different checkpoints.
     Label each `run_name@N` or the release name; labels must be unique.
   - Defaults: robot-config astra_stance3_v8.yaml (measured robot), friction 0.6 1.0 1.5,
     delay 20 40, tour slow, rigid floor.
   - Runs one sim2sim tour per policy x friction x delay **as a subprocess, one at a time**.
     This machine's WSL VM sometimes corrupts memory, and a crash must cost one tour only:
     retry a failed tour once. Then mark it FAILED and continue. Use timeout 900 s per tour.
     Outputs go to <out>/tours/<label>_mu<f>_<d>ms/. A tour whose summary.txt exists is
     skipped unless --fresh (a rerun resumes).
   - Parses each summary.txt and writes:
     - <out>/results.csv: one row per policy x condition x segment, with all columns.
     - <out>/summary.md: the conditions; then per condition (friction x delay) one table, a
       row per policy: falls; actual vx at 0.15 and 0.25 commanded; actual vy at +-0.1;
       actual wz at +-0.3; worst knee RMS (flag > rating); knee peak; median swing cm over the
       forward segments; min pitch; mean rear calf angle in the forward segments. Then one
       overall table: per policy, falls over all conditions, mean |speed error| over the
       moving segments, worst knee RMS, min swing, min pitch.
       Mark the best value per column. Do not compute a single combined score.
   - Print the summary.md path at the end; exit 0 even if some tours FAILED (list them).

4. **Tests** (tests/test_floor_compare.py, CPU, fast): the policy-spec parsing (run, run@ckpt,
   release, duplicate labels refused); the friction override gives the requested effective
   pair friction in a compiled model (sim2sim's model builder, tiny check, no tour); the
   summary parser on a summary.txt fixture (copy one real summary from
   outputs/debug/astra/O4v8_sim2sim into tests/data/, add the new columns by hand or
   generate it in the test); skip/resume logic with a fake runner.

## Acceptance

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
    cd /home/aimlab/code/quadruped-locomotion
    python -m pytest -q tests/test_floor_compare.py
    python -m pytest -q        # full suite, under timeout -s KILL 1200
    # a real small comparison (2 policies x 1 condition):
    python scripts/floor_compare.py outputs/ppo/rough_velocity/astra_O4_trot@model_1500.pt \
        outputs/ppo/rough_velocity/astra_O4_v8soft@model_2050.pt --friction 1.0 --delay-ms 20 \
        --out /tmp/claude-1000/s/282212208643/scratchpad/floor_smoke

## Out of scope

No training. No change to course.py or the course YAMLs. Do not commit. Leave hpc/00_setup.sh,
scripts/dev/import_trial.py, scripts/dev/stall_test.sh, tests/test_courses.py (it has a user edit)
and policies/released/ alone.

## Addendum 12-09: the robot team's acceptance check

Matteo (robot side) gave acceptance criteria for the measured-robot sim (stiff floor, at 20 AND
40 ms), before export:
- zero command: |pitch|, |roll| < 2 deg, no foot lift;
- vx 0.2 -> >= 0.15 m/s; vx 0.3 -> >= 0.22 m/s; yaw drift < 10 deg over 8 s at wz = 0;
- wz +-0.4 -> >= 0.3 rad/s, lateral drift < 0.1 m;
- walking: |pitch| < 4 deg, knee RMS < 13 N m, knee > 27 N m at most 100 ms per segment;
- 0 falls.

Changes:
- a sim2sim tour `team`: 8 s segments of hold, vx 0.2, vx 0.3, stop, wz +-0.4, vy +-0.1, stop;
- per-segment yaw drift, lateral drift, max |roll| / |pitch|, hold foot lift, and the longest
  knee > 27 N m stretch;
- `floor_compare.py --accept team`: a PASS/FAIL table per policy and condition, with the
  measured values. Defaults: friction 1.0, delay 20 and 40, rigid. Overall PASS only if
  everything passes at both delays.
