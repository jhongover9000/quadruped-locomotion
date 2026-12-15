# Orchestration: what is next and how to do it

State as of 2026-11-16, about 15:45 EST, at commit `c0abbe8`. This file is the live task
list for the project. It was rebuilt from the session transcripts of 2026-11-14 to
2026-11-16 and from a survey of the repo, after two sessions ended on usage limits and
API errors with their status unreported.

## How to use this file

- Pick the first unchecked task whose blockers are done. Each task states what "done"
  means; how you get there is your call unless the task says otherwise.
- When you finish a task, tick it, add the evidence (command run and the last lines of
  its output, or the output path) on the line below it, and commit that with the work.
- If the repo contradicts this file, trust the repo, fix the file, and say so in the
  [Log](#log). Several items below are marked "unverified" for that reason.
- If you have to deviate from a task as written, take the conservative option, record
  it in the Log, and keep going.
- Division of labour between the main session and subagents is in `~/.claude/CLAUDE.md`.
  Subagents start cold, so a brief needs the [environment facts](#environment-and-gotchas)
  pasted in.
- What the real robot needs before it moves (team inputs, hardware, the interface
  numbers, moteus settings, code still to write) is in `docs/robot_requirements.md`.
- Tasks on Joseph's side (GPU runs, checks, team asks) go in `docs/my_tasks.md` (gitignored);
  keep it in step with this file.
- Detail lives in the guides, not here: `docs/robot_import.md`, `docs/measurement_protocol.md`,
  `docs/supermimic.md`, `docs/deployment_checklist.md`, `docs/setup_wsl2.md`, `hpc/README.md`.
- Training in native Windows Python instead of WSL (env, commands, what does not port):
  `docs/windows_transfer.md`.
- How rewards, costs and setup changed across phases, and what each change did (slide material):
  `docs/reward_history.md`.

## Goal

Transfer the team's own quadruped into simulation from its URDF and measured properties
(real2sim), check trained policies in a second simulator (sim2sim), then run them on the
hardware (sim2real). The Unitree Go1 is a stand-in until the team's URDF is ready.
Policies are trained with PPO (in-house and rsl_rl) and with SuperMimic, which runs
through an adapter over the separate repo `~/code/supermimic-quadruped`. Long runs go to
the Slurm cluster through `hpc/`. No deadline has been stated.

## Decisions

Answered by Joseph on 2026-11-16:

1. WSL was restarted and `autoMemoryReclaim=disabled` is set in `C:\Users\mainj\.wslconfig`.
   If the faults recur anyway, the next suspect is host RAM (Windows Memory Diagnostic).
2. The cluster settings in `hpc/config.sh` are correct as they stand.
3. The team robot's URDF and gains arrived 11-18 (Astra, P2.1); the bench measurements (P2.2) and the measured rotor inertia are still to come.
4. DeepMimic, AMP and MPC are in scope and should be implemented (phase 5).
5. `prompting_guide/` is ignored by git.
7. Hardware for phase 4 (answered 11-16, late evening): the policy runs on a Raspberry
   Pi 4 and the motor controllers are moteus r4.11. What follows from that is under P4.1.

9. Astra team answers (11-18): gains, motors, knee, torque, friction and mass are recorded
   under Phase 2. The first full PPO run walks: 0.97 m/s when commanded 1.0 m/s, no falls.
   The open problem is joint torque against the 5 N m continuous rating.

10. PPO decisions (user, 12-08 / 12-09): no gait clock in PPO (keeps the SuperMimic
    comparison clean and the 45-term observation unchanged); train with a higher maximum
    speed and command slower at deployment; every course defaults to the team's speed
    (0.25 m/s forward, 0.15 lateral, 0.5 rad/s; R3), `--speed 0.8` for older comparisons;
    O4 model_1500 is the flat-floor hardware test candidate (v4).

Still open:

6. **Go1 hip stance.** `configs/robots/go1.yaml` stands with hips at ±0.1 rad and the
   SuperMimic Go1 spec uses 0; training only warns. Fixing it means recalibrating and
   retraining. Working assumption: leave it, since the Go1 is a stand-in, and make sure
   the team robot's two files agree (P2.4).
8. **Rest of the hardware interface for phase 4:** how the Pi reaches the controllers
   (mjbots pi3hat, fdcanusb, or another CAN-FD adapter), which IMU and where it is
   mounted, the motors and gear ratios, and the battery voltage. Not needed before P4.1.
   The full list of open questions is in `docs/robot_requirements.md`, section 1.

## Work in flight

State as of 2026-12-03. Branches: `astra-import` is being merged to `main`. The rest of
phase A (PPO tuning on Astra) goes on a new branch `ppo-tuning`. Phase B (DeepMimic, AMP) will
get its own later branch, for example `amp-deepmimic`.

### Phase T: gait clock and Raibert heuristic, simulation only (12-13)

Course assistants' feedback (12-13), probably written against older reports:
- **Actuator network first:** fit it on the hand-held and standing data, train PPO with
  it, then log walking and refit. Make open-loop replay the main test: send the same target
  sequence to the robot and to the simulator, and compare joint trajectories for ideal PD,
  the analytic models and the network.
- **Use the Raibert heuristic** for velocity and yaw-rate tracking.
- **Retrain around a pose the robot stands in** (their note was about the ±0.20 rad abduction
  of v1/v2). Check the knee holding torque in simulation first.
- **Knee:** standing takes 8.5 to 8.8 N m RMS against a 5 N m continuous rating. Log motor
  temperature alongside the actuator data.

User decision (12-13): the project has been presented. What is left is last-minute work to
get PPO walking properly in simulation, following the assistants' advice. **A gait clock is
now allowed in PPO; this reverses decision 10.** The actuator network is parked.

What was checked (12-13, runner):
- **Holding torque** (`scripts/dev/stance_sweep.py --robot astra_stance3_v8b`, written to
  `outputs/debug/astra/stance_sweep_v8b.md`), in N m, without and with frictionloss:

  | pose (hip, thigh, calf) | knee | thigh | hip | feet apart |
  |---|---|---|---|---|
  | team pose / default (0, 0.7679, -1.2566) | 5.8 / 5.9 | 3.1 / 2.7 | 4.8 / 4.2 | 452 mm |
  | stance4 (0, 0.65, -1.10) | 5.3 | 1.8 | 4.1 | 452 mm |
  | lowest knee with hip 0 (0, 0.65, -1.0) | 4.1 | 5.0 | 5.0 | 452 mm |

  So no pose holds every joint well under 5 N m. The default pose is already the team's,
  and changing it will not fix the knee.
- **How the policies stand with zero command:**
  - v4 (O4@1500): hips within about 1 deg of default, feet 448 mm apart, knee RMS 6.0.
  - R2b@1500 and R2b_ext@3000: hips 3 to 11 deg inward, feet 330 to 340 mm apart, knee RMS
    6.9 to 7.3. That is part of the way back to v1's 277 mm.
  - Walking stance at 0.15 to 0.35 m/s: knee RMS 12.5 (O4) and about 14.5 (R2b). Hips
    5 to 16 deg inward.
- **The 12-06 robot logs** (9 zips in `assets/astra_policy_v1_hw_2026-12-06/blackbox/`;
  survey scripts in the session scratchpad, not kept):
  - The logs run at 67 to 71 Hz (14 to 15 ms median). That is below the 200 Hz that mjlab's
    `LearnedMlpActuator` history needs, since it advances every 5 ms physics step. If the net
    is picked up again, resample to 66.7 Hz (15 ms is 3 physics steps) and subclass with a
    history stride of 3, or ask the team to log at the full loop rate.
  - `_temp` is logged for all 12 motors, at 1 deg C resolution. In the 30 s standing segment
    (19-31), knees FL and RR at about 12 N m RMS warmed about 3.5 deg C/min, and FR at 1 N m
    did not warm. The load sits on one diagonal.
  - Usable excitation is thin: the 18:01 hand-held test has about 24 s of ±5 deg steps and
    0.5 Hz motion. About 60 s of the team's own loaded stand and sit is logged, with gains
    that are not recorded per row.
- **Knee rating conflict:** the assistants say 5 N m continuous. The team's corrections C4
  (12-04) say about 13 N m with fans (an estimate). `torques_rated` and the team's walking
  criterion (knee RMS < 13) use 13.

Plan:
1. Spec `docs/specs/t1_clock_raibert.md`: new preset `astra_T1_clock` from `astra_R2b_scratch`.
   - It adds a trot clock observed as sin/cos (47 terms; existing presets stay at 45),
     walk-these-ways contact-schedule and swing-height terms, and a Raibert foot-placement
     term with the nominal footprint at the team pose (feet 452 mm apart).
   - It drops the clock-free gait terms.
   - It targets R2b's outward leg sweep (12-10 review; the user flagged it again 12-13):
     - The Raibert term holds each foot's sideways position in every phase, swing included.
     - The swing-height term is phase-based, so lift has to come from the thigh and knee.
     - The hip roll leaves the `torques_rated` reference. Holding the team pose takes about
       4.8 N m at the hip, so a 5 N m reference pays the policy to tuck.
   - sim2sim, floor_compare and the courses learn the clock term so the run can be judged on
     the team's floor criteria.
   - New checks next to the team's: the hip roll outward angle in swing (p95) and the feet's
     spacing when standing.
2. Implementer builds it; CPU acceptance checks; a 2-iteration GPU smoke.
3. One 1500-iteration run from scratch, then floor_compare against O4@1500 and R2b_ext@3000.

Not in scope now: the actuator net, hardware release, and telling the team about the
47-term interface (only needed if a clocked policy is released).

Status (12-13):
- **Built (uncommitted).**
  - Code: `envs/gait_clock.py`, three reward terms in `envs/rewards.py`, the `gait_clock`
    observation, the deploy and sim2sim clock, the preset, `scripts/dev/gait_metrics.py`, and
    `tests/test_gait_clock.py`.
  - Tests: 63 passed in the target suites and 155 in the older preset suites.
  - GPU smoke and the sim2sim observation self-check passed (max diff 1.2e-7).
  - Reviewed by the main session. The second reviewer found nothing blocking; no external CLI
    is installed, so it reviewed on its own.
- **Run `outputs/ppo/rough_velocity/astra_T1_clock`** (pid 26196, about 42k steps/s), started
  20:51.

  | iteration | return | episode length | clipped | contact schedule | Raibert | lin track |
  |---|---|---|---|---|---|---|
  | 25 | 1.3 | 565 | 0.53 | 0.26 | -0.08 | 0.23 |
  | 250 | 17.6 | 990 | 0.24 | 0.77 | -0.23 | 0.72 |

  The cold start is fine (R2 was at 1.00 clipped by iteration 10).
- **Crash and resume.** The run segfaulted at iteration 686, inside CUDA in `reset_drop`,
  existing code. It was resumed from model_650 with `--continue-run` and finished 1500 at
  21:52 (return 20.1, episode length 993).
- **Team floor acceptance** (`outputs/floor/T1_20261213/summary.md`; model_650 in
  `T1_20261213_650`). Failed criteria at 20 ms / 40 ms delay: @650 6/7, @1000 6/5, @1500 6/6.
  O4@1500 and R2b_ext@3000 failed 8/8.
  - First policy to pass vx 0.2 (0.20 / 0.21) and vx 0.3 (0.31 / 0.31).
  - Passes the hold (pitch, roll, foot lift) at @1000 and @1500. @650 failed roll at 2.8 deg.
  - Still fails at @1500:
    - yaw drift 16.8 / 13.3 deg (@1000: 13.2 / 9.4);
    - lateral drift while turning 0.39 to 0.43 m (@1000: 0.23 to 0.31);
    - walking pitch 5.7 / 5.3 deg;
    - knee RMS 25.9 / 25.7 N m;
    - knee above 27 N m for 485 / 700 ms (O4: 2010 / 2225).
  - Swing is 5.2 / 5.8 cm.
  - @1250's tours hung twice (WSL), so there is no result for it.
- **Leg sweep** (tour rollouts, straight walking, stance and swing split by contact):

  | run | vx | hip out in stance | swing p95 | knee RMS in stance (max leg) |
  |---|---|---|---|---|
  | T1@1500 | 0.5 | -4.0 | 13.6 | 15.2 |
  | T1@1500 | 1.0 | -3.2 | 17.3 | 16.5 |
  | R2b_ext@3000 | 0.5 | -13.4 | 23.0 | 16.9 |
  | R2b_ext@3000 | 1.0 | -13.3 | 26.8 | 22.1 |
  | R2b@1500 | 0.5 | -13.2 | 20.7 | 16.2 |

  - Standing front feet are 391 to 406 mm apart (R2b 332 to 356, O4 448, default 452).
  - The tuck is mostly gone and the swing excursion is about halved. It is not gone.
  - `gait_metrics.py` bins 0.15 to 0.35 m/s, but the `tour` scenario walks straight only at
    0.5 and 1.0, and `random` almost never gives pure forward commands. Its walking columns
    are therefore empty on these files; the table above was computed inline.
- **WSL unstable from about 22:00.** Seen: a training segfault, floor_compare and record.py
  import hangs, a TorchScript `wildcardElement INTERNAL ASSERT`, a segfault and a double free
  in record.py's video stage. Only the `random` recording (22:30) has a video:
  `outputs/ppo/rough_velocity/astra_T1_clock/recordings/20261213_223042_random/video.mp4`.
  Do `wsl --shutdown` before more GPU work.
- **T2 (12-14): `astra_T2_clock_ft`**, a fine-tune of T1@1500 for 500 iterations.
  - Changes: `raibert_footstep` -10 to -40, `track_ang_vel_z` 0.5 to 1.0,
    `flat_orientation` -0.2 to -1.0.
  - WSL was restarted (`wsl --shutdown`) before the run. It finished 2000 at 20:44: return
    22.6, episode length 1000.
  - **Leg sweep** (`gait_metrics.py --vx 0.45 0.55`, tour rollouts at 0.5 m/s):

    | run | stance hip out | swing p95 | standing front feet | knee RMS walking stance |
    |---|---|---|---|---|
    | T2@2000 | -2.4 | 8.6 | 414 mm | 14.0 |
    | T1@1500 | -4.1 | 13.4 | 391 mm | 15.5 |
    | R2b_ext@3000 | -13.0 | 22.9 | 342 mm | 17.2 |

    The sweep is down to about a third of R2b's.
  - **Team floor** (`outputs/floor/T2_20261214/summary.md`). Failed criteria: @1750 6 at
    20 ms and 6 at 40 ms; @2000 6 and 6. The tours that crashed on WSL were re-run at 22:00;
    T1@1500 is 6 and 6 again. T1@1250 is worse than @1500 at 20 ms (6 failures, yaw drift
    31.8 deg, pitch 6.8); its 40 ms tour produced no result in any try and was not pursued.
    - Still passes: hold, vx 0.2 and 0.3, turn rate, 0 falls.
    - Worse than T1@1500 at 40 ms, on the same failing criteria:

      | criterion | T2@1750 | T2@2000 | T1@1500 |
      |---|---|---|---|
      | yaw drift (deg) | 16.8 | 22.6 | 13.3 |
      | walking pitch (deg) | 7.6 | 9.3 | 5.3 |
      | knee above 27 N m (ms) | 875 | 1495 | 700 |

    - Lateral drift while turning is similar: 0.29 to 0.47 m.
    - Knee RMS 23 to 25 N m.
  - So T2 traded floor criteria for a cleaner leg swing. The heavier `flat_orientation`
    did not lower the worst walking pitch.
  - Video: `outputs/ppo/rough_velocity/astra_T2_clock_ft/recordings/20261214_211430_tour/video.mp4`.
- **WSL unstable again by 21:30 on 12-14**, about 5 h after the restart: sim2sim timeouts and
  exit -11, then `conda activate` itself segfaulted. Decision 1's next suspect is host RAM
  (Windows Memory Diagnostic).
- **CORRECTION (12-14, 22:15): the ~25 N m knee load on the team floor test is a model artefact.**
  `floor_compare.py` defaults to `astra_stance3_v8` (PACE knee armature 0.001); R1 to T2 were
  trained on `astra_stance3_v8b` (0.015). Same test with
  `--robot-config configs/robots/astra_stance3_v8b.yaml` (`outputs/floor/T_v8b_20261214`), 40 ms:

  | criterion | v4 | R2b_ext@3000 | T1@1500 | T2@2000 |
  |---|---|---|---|---|
  | vx at 0.2 / 0.3 | 0.09 / 0.19 | 0.11 / 0.20 | 0.17 / 0.28 | 0.21 / 0.30 |
  | yaw drift (deg) | 11.2 | 4.3 | 18.5 | 13.1 |
  | worst lateral drift in a turn (m) | 0.34 | 0.25 | 0.33 | 0.22 |
  | walking pitch (deg) | 6.8 | 7.8 | 7.0 | 8.7 |
  | knee RMS (N m) | 12.1 | 11.0 | 11.0 | 11.2 |
  | knee above 27 N m (ms) | 40 | 25 | 5 | 5 |
  | failed of 14, 20 / 40 ms | 4 / 6 | 5 / 6 | 4 / 3 | 4 / 4 |

  - Statements in this file that the knee is structural at 23 to 26 N m hold only on v8.
  - Open: v8 is the model that predicted v4's failure on the robot (knees at the cap, sits back);
    on v8b v4 is only slow. Logged knee torques from the next hardware test decide it.
- **Gauntlet at 0.5 m/s** (12-14, `outputs/courses/T_gauntlet_05`, v8b robot, 16 robots, no
  randomization): T1@1500 finishes 16 of 16 (median 110.7 s, 0 falls); T2@2000 14 of 16 (115.8 s,
  2 falls on the blocks). For reference at 0.25 m/s: v4 3 of 16 (on
  its own lighter training model), R2b@1500 and R2b_ext@3000 0 of 16 (v8b).
  Videos: `recordings/astra_T1_clock/seed1000/gauntlet_T1_robot0.mp4` and the T2 one, rendered
  with native Windows Python on the WSL recording (`scripts/replay.py`, about 90 s each).
- **For the robot: T1@1500 first, T2@2000 second** (12-14, recommendation; v8 numbers below. On
  v8b the two are close: T1 pitches less, T2 drifts less and tracks speed better). T1 pitches less
  (5.3 to 5.7 deg against 9.3 to 9.9), holds the knee above 27 N m for about half as long
  (485 to 700 ms against 990 to 1495) and stops with 6.6 to 6.8 N m at the knee against 8.3 to
  10.0. v4 failed on the robot by sitting back with the knees at the cap. The team's server
  must append `gait_clock` (sin, cos) as observations 45 and 46; joints, action and hardware
  blocks of the spec are the same as v4's.
- **Which policy to show:**
  - T2@2000 for how the gait looks (least sideways swing).
  - T1@1000 or T1@1500 for the team's floor criteria (fewest failures, best heading and
    pitch).
  - None passes. The knee looks structural: every policy is 23 to 26 N m on its worst
    segment.

### Phase R: retrain for the robot team (12-09, deadline): committed, runs not started

Spec `docs/specs/r_team_retrain.md`. Commits on `ppo-tuning`, all on GitHub as of 17:56:
- 455c1cb: a colleague's SuperMimic deploy fix.
- 97483de: phase R itself, rebased onto 455c1cb.
- 7811bee: floor_compare, the sim2sim team tour and floor friction, and release v3.

Tests on 7811bee: 86 passed, plus 5 sim tests in test_courses.py passed.

Two ways to run it:
- **WSL (preferred, about 48k steps/s):** `python scripts/dev/queue_phaseR.py`. It runs the
  tests, trains R1 then R2, and runs a floor comparison after each.
- **Native Windows, by hand (about 16.8k steps/s, 2.9x slower):** the steps in
  `docs/windows_transfer.md`. The Windows env was set up and smoke-tested on CUDA on 12-09,
  including the R1 resume from O4's model_1500. The job queue does not run on Windows (it
  uses `/proc`, `killpg` and `SIGHUP`).

R1 crashes (12-09 evening, WSL booted 18:14): segfaults at 18:48 and 19:12, both in mjlab's
delay-buffer reset, and a TorchScript "MALFORMED INPUT ... aten::mul" error at 18:57 in
mjlab's jit-scripted quat_from_euler_xyz (the same error killed an O4_v8soft gauntlet at
15:30). The TorchScript error is a fuser bug, not WSL: envs/base.py now turns the TensorExpr
fuser off (uncommitted). It's unknown whether the segfaults share that cause. The queue
retries every crash from the last checkpoint (save interval 50).

R1 finished (model_3000, 20:06). Its floor comparison (queue step, 20:06) stalls on WSL faults,
not on the policy: one SIGBUS (exit -7, retry passed) and then hang after hang on
model_2000 (20:07, 20:22, 20:37). Each hang was one thread at 100% user CPU, `libcuda` mapped
(`import torch` maps it), stuck before the tour's first step. The same command run by hand
at 20:47 finished in about 10 s, so it's intermittent. The cost came from the 900 s timeout
x 2 tries per hang, with R2 training queued behind it. floor_compare now (uncommitted) uses a
180 s timeout and 2 retries, and sends SIGABRT with PYTHONFAULTHANDLER=1 before the kill, so
the next hang logs its Python stack. Tests: tests/test_floor_compare.py 12 passed. The running
With the user's OK (21:15), floor_compare R1 was stopped (the queue went on to R2 training)
and rerun alone with the new constants: the other 10 tours passed first try in about 2 min,
no hangs. The tours are CPU-only MuJoCo, so a GPU won't help. Native Windows is a reasonable
fallback for them.

R1 results (outputs/floor/R1_20261209/summary.md): **no checkpoint passes the team's
criteria, and none beats O4@1500.** Worst failures at every checkpoint: knee RMS 24-30 N m
(limit 13), knee > 27 N m for 1.7-3.1 s at a stretch (limit 100 ms), walking pitch 10-13 deg
(limit 4), yaw drift 13-51 deg (limit 10), lateral drift in turns 0.2-0.7 m. Best is model_2500
with 7 failing criteria. model_3000 at 40 ms pitches 50 deg (1 safety trip, no fall). The torque
budget did not bring knee RMS down in the fine-tune. Hold passes everywhere. Nothing to export.

R2 (from scratch) is dead: the zero-reward stop fired at 600, the earliest it was allowed. Return
was 0.000 from iteration ~100, action std rose 1 -> 65 and action_rate hit -339. It died within
25 iterations, before torque_budget / torques_rated ramp in (their scale is 0 until ~300). Against
O4 from scratch at the same iterations: clipped_fraction reached 1.00 by iteration 10 (O4:
0.96, then falling), with base_height_band and feet_slip about 2x O4's. O4's start was
already marginal (96% of steps clipped), and the heavier corrected robot plus the minimum
moving command pushed R2 over. Once every step clips to 0, PPO gets no signal and the entropy
term inflates std. Fix if rerun: ramp the shaping penalties in over the first ~200 iterations
(or skip clipping at zero early), and fire the stop around iteration 100 when clipped_fraction
is 1.0. Its floor comparison runs on dead checkpoints, which is harmless; the 180 s timeout
caught one hang and the retry passed.

R2b (spec docs/specs/r2b_cold_start.md, implemented 12-09 ~22:30, uncommitted, diff reviewed):
preset astra_R2b_scratch (base_height_band and feet_slip ramped 0 -> 1 over iterations
0-200), ClippedStop dead-start rule (dead_threshold 0.98, dead_after 100), queue `--runs R2b`.
Tests: 55 passed (test_r_team, test_floor_compare, test_o4_soft, test_o4_v8). Smoke run (60
iterations, scratchpad r2b_smoke) at iteration 10: return 0.172, std 0.989, clip 0.877 (R2
0.030 / 1.07 / 1.00, O4 0.059 / 1.01 / 0.96); return 0.229 at iteration 11. Full run not
started: the GPU is shared with a Windows-side compute job (bci env python.exe, PID 35732, VRAM
11.9/12.3 GB), so training runs at 750 steps/s (about 130 s per iteration, 55 h for 1500). The user
said to wait for it to finish. Smoke stopped at iteration 14 (return 0.259, std 1.006) to free
the GPU. Its pass check moves to the full run's iteration 50. A watcher (scratchpad
bci_watch.log) waits for 10 min with no bci process on the GPU (the job came back as a new PID,
6912). Then: `python scripts/dev/queue_phaseR.py --runs R2b`.

R2b training (queue started 23:21, GPU free, about 3.3 s per iteration). The first try crashed at
iteration 0 with a different TorchScript error (memory_dag.cpp "wildcardElement INTERNAL ASSERT"),
and the queue's retry worked. Check at iteration 1064 (12-10 00:20): the cold start is fixed. At
iteration 50: return 1.47, std 0.80, clip 0.82 (O4 1.469 / 0.82 / 0.73). The largest 50-iteration
clip mean after iteration 100 was 0.68 (dead-start limit 0.98), and after 600 it was 0.27 (stop
limit 0.35); now 0.25. Training has been flat since about iteration 500: return 15.5-16, terrain
level 5.0, error_vel_xy 0.54. R1 at 3000 had 16.8 / 3.1 / 0.50. The torques_rated and
torque_budget ramps reach full weight only at iteration 1000. To extend past 1500, use
`--resume .../model_1500.pt --max-iterations 1500` into a new run dir: agent.py restores
common_step_counter, so the ramps stay at full weight. --continue-run stops at the config's 1500.

R2b reached 1500 at 00:45; phaseR then went on to floor_compare R2b. Queue phaseR2b
(scripts/dev/queue_phaseR2b.py, spec docs/specs/r2b_videos_ext.md, uncommitted, diff reviewed;
started 12-10 00:50, pid 2175) waits for phaseR to exit. It then runs terrain recordings of
R2b@1500 (tour robots 0+3, random 30 s), floor_compare R2b, a gauntlet with video into
outputs/courses/R2b_1500_gauntlet, the extension 1500 -> 3000 into
outputs/ppo/rough_velocity/astra_R2b_ext, floor_compare R2b_ext (with R2b@1500), and the same
recordings and gauntlet on model_3000. Log: outputs/queue/phaseR2b_*.log, wait log
phaseR2b_wait.log.

R2b review (12-10). No checkpoint passes the team's criteria
(outputs/floor/R2b_ext_20261210). @3000 fails 8: vx at 0.2 gives 0.09-0.11, yaw drift 12-17 deg,
walking pitch 9-10 deg, knee RMS 25 N m, knee > 27 N m for up to 4 s. @2250 and @2750 fail the
fewest (6-7). The user's video shows the legs swinging out sideways.

Measured in the training recordings (`<run>/recordings/model_*`, script
/tmp/claude-1000/s/883988791646/scratchpad/splay.py):
- In stance the hip roll holds about 13 deg inward. In swing it rolls out to +5 deg on average,
  peaking at +15-27 deg, which passes the 23 deg soft limit (the training's joint_pos_limits cost).
- The sweep grows with speed: p95 17, 23 and 27 deg at commands of 0.2, 0.5 and 1.0 m/s.
- Hip roll speed in swing reaches 5-8 rad/s (p95).
- Knee flexion in swing at 0.2 m/s: 4 deg past default at @3000, 16 deg at @1500.

Cause: the leg hangs 0.151 m outboard of the hip roll axis.
- With the hip roll at 0, a stance leg puts about 14 N m on it, and torques_rated scores it
  against 5 N m. Tucking the leg in brings the mean down to 3.5-4.7 N m.
- From the tuck, rolling out lifts the foot through the same lever: -13 to +5 deg gives about
  4 cm, to +20 deg about 10 cm. That meets swing_height's 8 cm without the knee, the costliest
  joint to move (frictionloss 2.5, randomized 1.5-3.5).
- No reward term covers hip roll or the swing foot's lateral position.
- The fixed 8 cm and 0.25 s targets at every moving command, with training capped at 0.3 m/s,
  add to it.

Next-run levers, untested:
- a hip roll deviation penalty, or a swing-foot lateral-position term;
- a swing-height target that scales with commanded speed, or a wider vx range;
- the hip roll's 5 N m reference (ask the team for the motor's continuous rating).

floor_compare (implementer report, 12-09): its first `--accept team` run, on
O4_v8soft@2050, FAILs vx at 0.2, yaw drift (15-20 deg), walking pitch (7.8 deg), knee RMS
(13.4-14.0 N m) and knee > 27 N m (180-295 ms). Still to review there: which value counts as
"best" in its tables (largest swing, pitch closest to 0, least folded rear calf), and how it
defines drift. Yaw drift skips each segment's first second, like rmse. Lateral drift on
segments with no linear command is the whole horizontal displacement.

### O3 to O6, phase P and the O4 soft fine-tune (12-08 to 12-09)

State 12-09 ~11:00. Commits on `ppo-tuning` (user pushes): 80987b4 O3, 348ca63 course plots,
ef033cb O4, 4b04204, 5c85b7d O5, merge e001887. Committed 12-09: O6 (command mix,
knee_overbend, course speeds 0.25), phase P, O4 v8 fine-tune, release v4 (O4). v3 (O5) is
the user's, uncommitted. Specs: docs/specs/o3_hopping.md, o4_trot.md, o5_tall.md,
o6_posture.md, p_stance_ablation.md, o4_soft_finetune.md.

Results, model_1500 unless noted (gauntlet = outputs/courses/*gauntlet*, ladders at 0.25 m/s):
- **O2_uniform / O2_step**: hop at 0.1-0.3 m/s (two legs up, jump). Dropped.
- **O3_nohop** diverged: an unramped fewer-than-3-feet penalty pushed every step below 0,
  clip_reward_at_zero gave return 0, action std 1 -> 48. **O3_rigid** (O2_uniform, no
  ground softness): clean trot, no hopping, but 1.8-3.3 cm swings; stuck at the
  rough-to-stairs edge.
- **O4_trot** (O3_rigid + gait_sync, air_time_variance, long_swing, low_support,
  swing_height 8 cm, air-time bonus capped at 0): first O through rough, stairs and the
  20 deg incline (1 fall, time-outs at blocks, ~0.26 m/s). Ladders: stairs 2 (6 cm),
  curb 1, blocks 3. Slow tour: 0.15 -> 0.08, 0.25 -> 0.20 m/s, 7.4 cm swings, 0 falls on
  soft uneven ground. Calf hits 30 N m in 28% of stances (J 8%), walks crouched (calf
  -1.34). **Hardware test candidate** (team's own default pose): released as
  policies/released/ppo_rough_astra_v4 (12-09; sim2sim step of the export not done, WSL).
- **O5_tall** (O4 + astra_stance4: hip 0, thigh 0.65, calf -1.10; torques_rated_ref
  [5,5,5]; band [0.4392, 0.4742]; vx -0.3..0.6): gauntlet 15/16 finished at 0.5-0.7 m/s
  (K 16/16), but front-crouched (front calf -1.66, nose down 7 deg), calf at 30 N m in 62%
  of stances, and at 0.25 m/s worse than O4 on stairs/curb/blocks. Released by the user as
  ppo_rough_astra_v3.
- **O6_posture** (O5 + knee_overbend -0.5 at 1.35 rad in stance, flat_orientation -2.5,
  feet_stumble -0.5, slow_fraction 0.5 from the team's ranges): trained to 4400. model_1500
  tracks 0.25-1.0 m/s, 0 falls, but freezes for minutes on stairs and the 20 deg decline at
  0.25 m/s (suspect: tilt vs knee costs on descents). From ~2000 it collapses: clipped
  fraction 0.22 -> 0.55, action std up, knee RMS 9 -> 25 N m, and it spins at ~-2 rad/s
  whatever the command; every ladder at model_3000 ended "stuck".

Lessons: with clip_reward_at_zero, many costs and long runs, watch Train/clipped_fraction;
1500 iterations is the limit for O-style runs; standing at a slow command still earns a lot
of tracking reward (exp(-v^2/0.05): 82% at 0.1 m/s), so slow-speed training can stall.

Next (implemented 12-09, reviewed; for the user's GPU, one queue at a time, O4v8 first):
- **astra_O4_v8soft** (spec o4_soft_finetune.md rev 2): O4 model_1500 resumed for up to 1500
  more on robots/astra_stance3_v8 (the team's measured robot: 19.05 kg via new robot keys
  trunk_mass_add 2.05 / trunk_com_dx -0.060, whole-body COM x -41.3 mm; PACE armature,
  frictionloss, damping; delay 0-40 ms as new DR key action_delay_substeps [0, 8]; foot
  friction 0.3-2.5) and soft ground, with the new PPO `clipped_stop` (windowed
  clipped_fraction > 0.35 after 300 iterations: save, finish, status.json "stopped").
  sim2sim gained --action-delay-ms; --robot-config keeps the policy's pose and joint order.
  Queue scripts/dev/queue_phaseO4v8.py: first O4 tours on the measured robot at 0/20/40 ms,
  rigid and uneven soft (CPU), then train, then tours and gauntlets every 250 iterations.
  O4 tours on the measured robot (12-09, outputs/debug/astra/O4v8_sim2sim): 0 falls, but
  0.25 m/s gives -0.02 / 0.05 / 0.13 m/s at 0 / 20 / 40 ms rigid, 0.15-0.19 uneven soft;
  knee RMS 18-28 N m, peak 30 in every forward segment; swings 3.5-5.5 cm. v4 is on hold for
  hardware until the fine-tune is scored. Fine-tune training restarted 12-09 evening. Watch: the 6-iteration smoke run started at clipped
  fraction 0.895; if the stop fires at ~300 the measured robot makes O4's reward mostly
  negative. --resume carries LR (at its 1e-5 floor), Adam state, action std and normalizers;
  ramps are past their ends; terrain levels restart. The rev-1 astra_O4_soft preset and
  queue were deleted (superseded).
- **Phase P** (spec p_stance_ablation.md): P1 = J with only stance4's pose (J's saved robot
  config, astra_stance4_j), P2 = + team robot model and randomization (astra_stance4,
  torques_rated_ref [5,5,5]), P3 = + tracking_sigma 0.05, min_command 0.03, standing terms,
  slow mix. Queue scripts/dev/queue_phaseP.py (dry run OK): gauntlet at 0.8 (J@1500,
  P1-P3) and 0.25 (P2, P3), sim2sim tours.
Tests 12-09: full suite 378 passed (71 s). An earlier full run hung in collection while
course tests ran in parallel: never run two python test jobs at once.

### astra_O2_uniform / astra_O2_step (12-07): next runs, 1500 iterations each, not yet trained

Added after the user saw snappy, power-spiking steps: torque_rate -0.01 (ramped as I) and
feet_impact -2.0 at k=3 in O2_uniform (both 0 in O_hw). O2_step = O2_uniform on
robots/astra_stance3_stepsoft (`foot_solref_resample: step`): the step event
`foot_solref_step` redraws an airborne foot's timeconst as the episode's base x
foot_scale [0.75, 1.33]; contact from feet_contact `found > 0`, columns mapped by
primary_names. Tiled terrain softness was rejected (one ground geom; heightfields cannot
vary solref). Reviewed diff; only py_compile run.


astra_O_hw finished 3000 iterations with no falls, but jittered and kept feet off the
ground (user video). Causes:
- feet_air_time: (t_air - 0.5) per touchdown, gated at min_command 0.03, so slow short steps
  scored negative. O2: air_time_target 0.25 and a new `reward_params.air_time_min_command`
  0.1 (builder; null falls back to min_command).
- Per-foot softness [0.75, 1.33] sticks to the foot. It is now uniform in astra_stance3.
Ladders ran at the course's 0.8 m/s against a 0.3 m/s policy (0 falls, all time-outs or
stuck); rerun at --speed 0.25. Colleague's PR #4 (sim2sim --course, watch_course.py),
merged at 2a45d1d: reviewed, additive, and the conflict resolution keeps both sides.
Untested since: test updates and the builder change (WSL wedged). Commands are in
docs/my_tasks.md.

### Hardware feedback retrain (astra_O_hw), from 2026-12-06: checked; user training

Check results (the user ran them; logs in `outputs/debug/checks_1206/`):
- New tests 54/54 passed. The full suite never completed: 174 passed up to
  test_gait_rewards (1 stale test fixed: knee rating 13); later files (test_terrain,
  test_recording, test_ppo...) are unverified.
- Calibration (`outputs/debug/astra/ground_softness.md`): mean sinking 0.5 / 7.5 / 17 /
  30 mm at timeconst 0.01 / 0.05 / 0.075 / 0.1. The front feet sink about 1.6x the rear.
  Lateral creep stays a few mm. Top set to 0.08. FK confirms nominal 0.4357, feet 452 mm
  apart and 56 mm behind the hips; holding torque calf 5.9, thigh 2.5, hip 0.3 N m.
- sim2sim v1 (stance2), slow tour: no falls on rigid or soft (tc 0.1) ground, but zero
  forward motion at 0.05-0.25 m/s, and turns of 0.3 rad/s reach only 0.17-0.22 (rigid)
  or about 0.02 (soft). This matches the team; a uniformly soft floor alone doesn't fell
  v1, as the team also found.
- Smoke train (64 envs, 5 iterations): every new term is active, no NaN, about 3000
  steps/s. The run directory was deleted.

- 12-06 late, user request: per-foot ground softness (worn patches of a foam mat). The
  foot_solref event now runs at reset (redrawn each episode). It draws a ground timeconst
  per env (log-uniform [0.01, 0.08]) times a per-foot log-uniform `foot_solref_foot_scale`
  [0.75, 1.33], clamped to the range; dampratio is per env. Direct torch writes to
  geom_solref, because mjlab's 'scale' op multiplies the default, not the drawn base.
  sim2sim `--foot-timeconst` takes 1 or 4 values. tests/test_hw_retrain.py: 32/32 passed
  (log `outputs/debug/checks_1206/7_foot_scale.log`), then pytest hung on exit and wedged
  WSL. The GPU path with reset-mode solref is not smoke-tested; watch the first iterations.

The original check list follows, for reference:

All code below is on disk (uncommitted) and was reviewed by reading the diff. No python
has run it (the WSL wedge). After a fresh WSL restart, run these ONE at a time, from the
repo root, in the mujoco env, each output to a log:
1. `timeout 1800 pytest -v -m "sim or not sim" tests/` (covers the 12-04 power cap too)
2. `timeout 900 python scripts/dev/ground_softness.py`: set the top of
   foot_solref_timeconst (now a provisional 0.1) for about 20 mm of sinking. Check the FK
   stance height against the analytic 0.4357; if it differs, fix astra_stance3 and the
   astra_O_hw band [0.4157, 0.4507].
3. `timeout 900 python scripts/sim2sim.py --release policies/released/ppo_rough_astra_v1
   --robot-config configs/robots/astra_stance2.yaml --tour slow --no-check-obs --out
   outputs/debug/astra/sim2sim_v1_slow_rigid`, then the same with `--foot-timeconst <tc_max>`
   and `--out .../sim2sim_v1_slow_soft`. Always pass `--out`.
4. `timeout 1200 python scripts/train.py --preset astra_O_hw --num-envs 64 --max-iterations 5
   --run-dir outputs/ppo/rough_velocity/smoke_1206_astra_O_hw`: check stand_feet_load is
   logged and there are no NaNs, then delete only that directory.
Risks to watch: geom_solref randomization via _randomize_model_field; mjwarp.kinematics
inside the reset event (CUDA graph capture?); the ramp subclass in the viewer or joystick.
The design notes follow.

The team ran v1 on the robot (`assets/astra_policy_v1_hw_2026-12-06/RESULTS_AND_REQUESTS.md`).
It stands on a hard floor. On foam it falls left within 2 s. It stands on a diagonal after
a hand set-down. The stance2 feet are 277 mm apart and can't be reached from the team's
standing pose (452 mm).

Plan, approved by the user on 12-06 ("make the needed changes"; this overrides the 12-04
"keep astra_stance2" decision):
- New `configs/robots/astra_stance3.yaml`, from stance2. Team pose hip 0, thigh 0.7679,
  calf -1.2566 (R1). Nominal height from `stance_sweep.Sweep.standing_height` plus 0.1 mm
  (expect about 0.436). frictionloss [0.5, 0.2, 2.0]. DR `frictionloss_range`
  [[0,1],[0,1],[1.5,3.5]] (R5, absolute, replaces frictionloss_scale);
  `imu_attitude_bias_deg` 2 (R7); `reset_drop_height` [0.02, 0.05] (R4); reset_joint_pos
  0.3; friction [0.3, 1.0] kept; `foot_solref_timeconst` [0.01, tc_max] (log-uniform) and
  `foot_solref_dampratio` [0.8, 2.0].
- Ground softness (user request): per-env foot geom solref. mujoco_warp 1.6 supports it
  per world: `Model.geom_solref` is `array("*", "ngeom", vec2)`, and contact_material_params
  indexes `worldid % shape[0]`. The feet have priority 1, so foot solref governs. Use a
  `@requires_model_fields("geom_solref")` event on `dr._core._randomize_model_field`, shared
  across the feet. Calibrate tc_max for about 20 mm sinking per foot with
  `scripts/dev/ground_softness.py`, output to `outputs/debug/astra/ground_softness.md`.
  solreffriction is 0, so soft ground may let the feet creep sideways: check it.
- Reset drop: a reset event after reset_joints runs `mjwarp.kinematics` (in
  `wp.ScopedDevice`). It reads the foot geom_xpos z minus 0.035 and shifts root z so the
  lowest foot is lo..hi above env_origins z.
- Commands (R3): a UniformVelocityCommand subclass with `ramp_lin_acc` 0.4 and
  `ramp_ang_acc` 1.0, ramped command zero at reset. eval_task and mujoco_cpu.flat_task turn
  the ramp off (they write vel_command_b directly).
- `reward_params.min_command` (was hard-coded 0.1) for stand_still, feet_air_time and
  foot_clearance. New reward `stand_feet_load` (user request): while standing, mean over
  the feet of clamp(Fz / (0.5 W / 4), 0, 1).
- `curriculum.promote_rule: commanded_path`: a step event accumulates L = sum |cmd_xy| dt.
  Promote if timed out, L >= 1 m and distance >= 0.5 L. Demote if fell, or L >= 1 m and
  distance < 0.25 L.
- Export writes `test_vectors.json` (64 obs and outputs, R10). sim2sim gets
  `--robot-config`, `--tour slow` and `--foot-timeconst`. The v1 release needs `--release`,
  and `--out` must point under outputs/debug.
- Preset `configs/experiments/astra_O_hw.yaml`: inherits K_heading, top-level
  `robot: astra_stance3`, 3000 iterations. vx [-0.2, 0.3], vy ±0.15, wz ±0.5, standing 0.2,
  resample 5 s, ramps 0.4 / 1.0. tracking_sigma 0.05, min_command 0.03. stand_still -0.5,
  stand_feet_load 0.5. base_height_band [nominal - 0.02, nominal + 0.015].
  commanded_path curriculum.
- Not done: SEA (after the retrain), disc foot, mass (team to weigh).

Machine: pytest collection imports warp and mujoco_warp, which is the known hang trigger.
It wedged the box on 12-04 and twice on 12-06. Write ALL the code first (no python), then
run the checks in as few python processes as possible, one at a time, with timeouts.

### Team sim2real corrections, 2026-12-04 to 12-06 (uncommitted, UNVERIFIED)

The team's Phase 0 package is in `assets/astra_sim2real_package/` (untracked; it holds a
pickle that was never opened). Applied to `configs/robots/astra.yaml` and
`astra_stance2.yaml`:
- C1 no_load_speed 26.4 (8S battery, 28 V); C4 continuous_torque [5, 5, 13];
  C5 kp_scale [0.75, 1.1]; C6 encoder_bias 0.02; C7 friction [0.3, 1.0].
- motor_strength [0.9, 1.0]; reset_joint_pos 0.3 (team M2, user OK).
- C2/C3 power cap: `power_limit_w` [500, 500, 900] and `efficiency` 0.85, in the new
  `src/quadruped_rl/envs/actuators.py` (hooks mjlab's fused `control_law`), in the
  numpy sim2sim backend and in export.
- SuperMimic was synced for both robots.

Not done: the elastic actuator (M5), deferred to after the retrain by the user. The
stance stays `astra_stance2`, by the user's decision.

Verification state: only `tests/test_power_cap.py` (5 passed) ran. The full pytest,
sim2sim and the train smoke test were blocked twice by the WSL wedge (12-04 and 12-06).
Next after the restart, ONE python at a time, each with a timeout:
1. `pytest -v tests/test_power_cap.py tests/test_actuator_model.py`
2. `pytest -v tests/` (non-sim), with output to a file
3. `pytest -v -m sim tests/test_power_cap.py`
4. The user starts the K retrain; its first iterations are the smoke test.
Then sim2sim on the new policy. Full parameter write-up:
`outputs/share/astra_model_parameters.md`.

### PPO tuning on Astra (phase A), from 2026-11-22

Where it stands:
- **J baseline.** `astra_J_rough` ran 3000 iterations, 3 seeds (s0 11-22, s1 and s2 11-25)
  (`outputs/ppo/rough_velocity/astra_J_rough_s{0,1,2}`). Base-contact resets fell from
  0.077 to 0.019 and the base_height penalty from -0.50 to -0.10. The curves plateau
  around 1500 iterations: from 1500 to 3000, tracking gains 1% and the terrain level 0.06.
  A ppo_rslrl cross-check ran about 1100 iterations
  (`outputs/ppo_rslrl/rough_velocity/20261123_133324_astra_stance2_s0`).
- **A2, A3: evaluation courses.** `scripts/course.py` runs five courses (specs
  `docs/specs/courses.md`, `courses_v2.md`). J seeds 0 to 2 at 3000 finished the gauntlet
  16, 16 and 15 of 16, and reached the beacon every time (median 26.1 to 26.4 s). Details
  in the Log (11-26).
- **Curriculum stall, 11-27.** Fixed in code with heading commands; K showed the fix works
  (Log, 11-27). A4 compares four variants against J.
- **A4: done 12-02. Pick: K (`astra_K_heading`).** Four presets, 1500 iterations, seeds 0
  and 1 (`docs/specs/a4_variants.md`; results in `outputs/courses/A4_*`, Log 12-02). K is
  the PPO base for phase B and the first release (`ppo_rough_astra_v1`, K s1 at 1500).
  The queue was `scripts/dev/queue_phaseA4.py`:
  ```bash
  python scripts/dev/queue_phaseA4.py --dry-run     # the plan, nothing runs
  nohup python scripts/dev/queue_phaseA4.py > /dev/null 2>&1 &
  python scripts/dev/queue_phaseA4.py --status      # step, elapsed, child state
  python scripts/dev/queue_phaseA4.py --stop        # after the current step; --stop-now at once
  ```
  Rerun the same command to resume. Exit 3 means a child is stuck in state D (see
  Environment and gotchas): restart WSL first.
- **A6: done 12-03. 3000 is equal to or better than 1500 for both seeds; release v2 is
  K_3000 s1** (`astra_K_heading_3000_s1@model_3000.pt`, `ppo_rough_astra_v2`), and it is
  the phase B baseline. Ladders and directions ran (`outputs/courses/A6_*`); the graded
  gauntlet and the tours were dropped by decision (Log, 12-03).
  20:30: SuperMimic vendored into `third_party/supermimic/` (code from `aa469a9`; data/ and logs/
  moved there, gitignored; the old dir renamed `../supermimic-quadruped.moved-20261203`).
  `backend.find_root` now falls back to the vendored path. Uncommitted and untested, like the B3 prep.
  20:00: the user runs the v2 export and upload themselves (steps in my_tasks.md). Native Windows
  import loop 30/30 fine, so the problem is in the WSL VM, not the hardware.
  18:50: after the restart, the first python wedged again (D state, `__vma_start_write`, 16 min
  after boot); the v2 steps below have still not run. The B3 prep code is written (uncommitted,
  on `ppo-tuning`, not yet tested: amp features/agent, amp.yaml, `configs/experiments/astra_K_amp.yaml`,
  `scripts/motions.py --amp`, `tests/test_amp_library.py`, amp.md); move it to `amp-deepmimic`.
  State at 17:10: `policies/released/ppo_rough_astra_v2` is exported but PARTIAL (ONNX checked,
  4.8e-6; no `eval/sim2sim`). sim2sim and `pytest -m sim` wedged the kernel (D state in
  `__vma_start_write`); waiting for `wsl --shutdown`. After the restart, one python at a time:
  `scripts/sim2sim.py --release policies/released/ppo_rough_astra_v2 --out <run>/sim2sim/<stamp>`,
  then the export with `--force` (same command as before plus `--force`), then
  `hf upload sephu/ppo_rough_astra_v2 policies/released/ppo_rough_astra_v2 . --private`, then
  `pytest -q -m sim`. B3/B4 prep is specified in `docs/specs/b3_amp_astra.md` (implementer, branch
  `amp-deepmimic`); uncommitted: the docs updates and that spec.
- **Knee torque is not solved by reward shaping.** No A4 variant got the calf under the
  5 N m rating; K is 7.3 to 7.6 N m RMS standing and 11.4 to 11.9 at 1.0 m/s. That is now a
  hardware question (the knee heat test, the gear ratio).
- **Phase B prep, 12-02.**
  - B1: done. AMP passed (11-18 run, read 12-02), DeepMimic passed (12-03, A6 queue).
  - B2: SuperMimic learned a 3-value stance (`docs/specs/b2_astra_supermimic.md`), so clips
    retarget onto astra_stance2's 0.20 rad hip abduction. The repo side is in `b84fb5c`. The
    SM patch (`outputs/debug/b2/`) is applied: it is in the vendored `third_party/supermimic/` (`d150ded`). build_dataset ran 12-03 (152 clips, unscreened). Then the user
    builds and screens the library.
  - B3 (AMP on the K preset) and B4 (DeepMimic) wait for the clips. Phase B code goes on
    branch `amp-deepmimic`, from `ppo-tuning`.

### Astra import, 2026-11-18 (historical)

Joseph delivered the URDF and meshes on 11-18 (robot "Astra": 12 joints, CAD mass about
17 kg). An implementer imported it on branch `astra-import` with provisional gains; logs in
`outputs/debug/astra/`. Findings and fixes: foot meshes replaced by foot spheres (the
importer drops a calf mesh whose vertices all lie within 2 foot radii of the foot), kp
25/25/40 too soft so kp 50/50/80 and kd 2.0/2.0/3.2 (now confirmed by the team, see
Phase 2), the knee range 0.3927 to 2.9671 rad set by hand, `--joint-range` added to the
importer, `model.mjb.gz` of 77 MB per recording from 893k visual faces (decimating at
import is still an idea). The import is done: P2.1.

### Session `ac9d5b2f`, from 2026-11-16 22:56 EST

Joseph restarted WSL at about 22:55. At 22:56 (uptime 1 minute): `nvidia-smi` reports the
RTX 4080 with 0 MiB used, `ls /usr/lib/wsl/drivers` works, and
`dmesg | grep -ciE "bad page|bad rss|EXT4-fs error"` gives 0. The `dxgk ... Ioctl failed: -22`
lines appear at every `nvidia-smi` call on a healthy GPU too, so they are not a signal by
themselves.

| Work | Agent | State |
|---|---|---|
| Step 1 of "Next after the restart" | runner | Done on the landed tree, each on its second try (`outputs/debug/p5/step1_*.log`): `train.py --list` shows all six as implemented (22:58; the first try aborted at import with `c10::Error ... aten::_fused_adam.out`); `pytest -q` "108 passed, 7 deselected, 1 warning in 23.71s" (23:23; the first try hung 25 minutes with no output); `pytest -q -m sim` "7 passed, 108 deselected, 5 warnings in 19.91s" (23:54; the first try hung 30 minutes). These tests do not exercise the GPU kernels, and the last one passed with the GPU already gone. |
| Step 2, `smoke_p5` pipeline | runner | **Blocked, nothing validated.** The GPU passthrough was found dead at 23:54 (`nvidia-smi` cannot reach the driver, `ls /usr/lib/wsl/drivers` gives an input/output error, the bad-page grep still 0). It was alive at about 23:23. The pipeline was launched by accident in the same command as the failed check and was stopped by the main session at 23:56 inside its first `check` attempt; `outputs/pipelines/smoke_p5/` is empty. Needs `wsl --shutdown` from Windows (Joseph). |
| `run_stages.sh` stops on a lost GPU | main session | Done 23:57. Before this, a lost GPU meant "no hang verdict", so each attempt would have run to the hard limit (7200 s here, five attempts a stage). Now the driver mount is checked before each attempt and at every poll, and the run stops with exit code 3 and the time of the loss. Checked with the GPU down: `STAGE_CMD='echo ran $STAGE' STAGES="check ppo" scripts/dev/run_stages.sh <dir>` prints "GPU LOST before stage check attempt 1; not starting it" and exits 3. Not yet run with a working GPU, and the loss-during-an-attempt branch has not been exercised. |
| Review of the uncommitted phase 5 diff (working tree against `4c39b41`) before the commit | adversarial-reviewer | Done. Claude only (no Codex or Gemini CLI), by reading, nothing run. No serious defect: AMP losses, reset handling and feature frames, the checkpoint hook, the MPC dynamics, QP and torque mapping, and the Slurm dependencies all read as correct. Four low-severity notes, none blocking the commit; they are in the Backlog. Not covered: the three new test files, `evaluate.py`'s handling of the new algorithm names, `hpc/00_setup.sh`. |

Joseph will run the GPU steps himself (decided 11-17). The runbook is
`docs/gpu_validation.md`: health check, driver self-test, smoke pipeline, the two
learning runs, optional recordings, and which files count as evidence. The landed tree
was committed on branch `phase5-landed` (not pushed, not merged into `main`) as
"CPU-tested, GPU validation pending". When the evidence exists: tick P0.4, P0.5, P0.10,
P5.1 to P5.4 from it, do P0.7, merge the branch, remove the worktrees.

Then, after the next restart: step 2 again, step 3 (the two learning runs), step 4
(`visual-check` on the `smoke_p5` report), step 5 (P0.7 README, P0.12 commit). Step 1 need
not be repeated. For step 2, first confirm the driver with a working GPU:
`STAGE_CMD='echo ran $STAGE' STAGES="check ppo" PIPELINE_ID=driver_test scripts/dev/run_stages.sh <scratch dir>`
should print `ALL STAGES PASSED`.

Third GPU loss of the day, and what it adds (P0.13): this time nothing was force-killed
with `kill -9` and no process had used the GPU. Between the last good `nvidia-smi` (about
23:23) and the failed one (23:54) the only activity was one `pytest -q -m sim` process
hung in import for 30 minutes at 100% CPU, ended by `timeout` with SIGTERM at 23:54. So
the loss does not need a forced kill of a GPU-bound process; whether it happens during a
long hang or at the moment the hung process is ended is still unknown. To find out, do
not wait out hangs: brief runners to use short timeouts on quick commands (120 s for
`train.py --list` and for either pytest set, which take 20 to 30 s when healthy) and to
check `ls /usr/lib/wsl/drivers` before and after each one, logging the time.

### Earlier sessions

Started 2026-11-16 20:45 EST by session `2b7b9bd3`, one minute after another WSL restart
(nothing from `22c07b4a` survived it; its agents left uncommitted work in two worktrees).
One runner owns the GPU; do not start other GPU work until it reports. The implementers
work in worktrees based on `c0abbe8`, CPU tests only, no commits; their diffs still have
to be reviewed by the main session, merged into the main checkout on top of its
uncommitted changes, and given their GPU acceptance checks.

| Work | Agent | State at 20:45 |
|---|---|---|
| P0.1b Warp check, then tests, P0.2 stall test, P0.4 evaluation stage, P0.5 whole pipeline (`smoke_local3`), P0.8 `play.py` | runner | Running. Stops and diagnoses at the first step that needs a code or environment change. Logs in `outputs/debug/p0/`. |
| P5.3 MPC baseline | implementer | Code done and diff reviewed at 21:55 (accepted as a baseline). CPU: MPC tests 10 passed; tracks 0.5 and 1.0 m/s forward, 0.3 m/s sideways, 0.5 rad/s yaw with 0 to 3 falls per 16 robots in 10 s; cannot keep up at 1.5 m/s (43 falls in `evaluate.py`). GPU checks not run. In `.claude/worktrees/agent-a2fa4d9835e8da89e`. |
| P5.4 pipeline and README | implementer | Running since 22:15 in `integration-p5`, from `docs/specs/hpc_phase5.md`: two new stages (`mpc`, `mimic`), giving `check ppo mpc motions mimic supermimic evaluate`. |
| P5.2 AMP | implementer | Code done and diff reviewed by the main session at 21:20 (accepted). CPU: fast suite 70 passed, 4-iteration training, resume and `evaluate.py` work. GPU checks listed in the spec's Deviations are not run. In `.claude/worktrees/agent-aa519201bbcd5026d`. |
| P5.1 DeepMimic | implementer | Code done and diff reviewed at 21:30 (accepted). CPU: fast suite 69 passed, sim 5 passed, train, resume, `record.py`, `evaluate.py` work. GPU checks not run; learning risk noted in the spec. In `.claude/worktrees/agent-ab26d07be6548768b`. |
| Merge of DeepMimic, AMP and MPC onto `4c39b41` | implementer | Done 22:10 in `.claude/worktrees/integration-p5` (branch `integration-p5`, staged and untracked, uncommitted). CPU on the merged tree: `pytest -q` 108 passed, `pytest -q -m sim` 7 passed, `train.py --list` shows all six implemented. One hook set on `PPOAgent` (`checkpoint_kind`, `_extra_state`, `_load_extra_state`); AMP defaults to `flat_velocity`. Next: land it in the main checkout once the runner has finished with it, then the GPU checks. Three test runs hung at 100% CPU in `import warp` with a clean `dmesg`; reruns passed. |

| Landing | main session | Done 22:45: the whole `integration-p5` tree (three algorithms, seven-stage pipeline, READMEs, hang watchdog in `scripts/dev/run_stages.sh`) is applied to the main checkout as uncommitted changes on `4c39b41`; the two trees are identical under `src configs tests scripts hpc README.md`. The diffs of all four pieces were reviewed by the main session. |
| GPU validation of the landed tree | runner | **Blocked at 22:47, nothing run.** The GPU passthrough died at about 22:45 (uptime 7714 s): `nvidia-smi` cannot reach the driver, `ls /usr/lib/wsl/drivers` fails, `dmesg` shows `dxgk: dxgkio_escape: Ioctl failed: -22`. Same fault as 15:45. Needs `wsl --shutdown` from Windows (Joseph). Then run the steps under "Next after the restart" below. |
| P0.9, P0.10 first visual pass | visual-check | Done 22:50 on `outputs/pipelines/smoke_local/report/`; see P0.9 and P0.10. Recording, plots and dashboards look sound. |

### Next after the restart

Nothing below has been run on the landed tree with a GPU. In the main checkout, with the
conda env active and `MUJOCO_GL=glfw`; check `nvidia-smi` and the `dmesg` grep first.

1. `python scripts/train.py --list` (all six implemented), `pytest -q` (about 108
   passed on the CPU before landing), `pytest -q -m sim` (7 passed on the CPU).
2. `PIPELINE_ID=smoke_p5 ATTEMPT_LIMIT_S=7200 scripts/dev/run_stages.sh outputs/debug/p5/run_stages`,
   detached. Done when it prints `ALL STAGES PASSED` and
   `outputs/pipelines/smoke_p5/report/` has an `evaluation.csv` row and a non-empty
   `video.mp4` for each of the 8 runs (ppo and ppo_rslrl on flat and rough, mpc, amp,
   deepmimic, supermimic). This settles P0.4, P0.5 (stage by stage), P5.1 to P5.4.
3. Learning checks, one after the other:
   `python scripts/train.py --algo amp --task flat_velocity --num-envs 1024 --max-iterations 300 --max-hours 0.65 --run-dir outputs/debug/p5/amp_learn`
   and the same with `--algo deepmimic` (no `--task`) into `outputs/debug/p5/deepmimic_learn`.
   Look at whether the return rises; DeepMimic's risk is in `docs/specs/deepmimic.md`.
4. `visual-check` on the `smoke_p5` report videos and dashboards (P0.9, P0.10).
5. Rewrite the "what was run" part of `hpc/README.md` from that evidence (P0.7), then
   commit (P0.12).

Both GPU losses today (about 15:45 and 22:45) came within minutes of a session
force-killing hung GPU-bound processes. Unproven, but prefer letting the watchdog in
`run_stages.sh` do the killing, and check `nvidia-smi` after any forced kill.

The earlier rows of this table are finished work; the worktrees under `.claude/worktrees/`
can be removed once the landed tree is committed.

At 20:55 Joseph committed and pushed the base work as `4c39b41` (checkpoint change, dev
scripts, docs, `hpc/config.sh` fix). The AMP and DeepMimic code is not in that commit; it
is still in the worktrees above.

## Checklist

### Phase 0: stabilise the machine and land what is half done

- [x] **P0.1 GPU and kernel health.** Done when `nvidia-smi` works and
  `dmesg | grep -iE "bad page|bad rss|EXT4-fs error"` is empty after a fresh boot.
  Evidence, 11-16 about 16:50 after the restart: `nvidia-smi` reports the RTX 4080 with
  0 MiB used and the dmesg grep counts 0 lines. The fault at 15:45 was a lost driver
  mount (`ls /usr/lib/wsl/drivers` gave an input/output error), the same as that
  morning. Anything timed or trained on 11-16 between about 15:30 and the restart does
  not count.
- [x] **P0.1b GPU simulation loads again.** Evidence, 11-16 21:00 after another restart:
  the check command below exits 0 on a retry in 38 s (`outputs/debug/p0/warp_check_b3r.log`:
  Warp banner "CUDA Toolkit 13.4, Driver 13.5", kernels compiled, "Finished at iteration
  3/3"). The ptxas error did not recur. The first try hung in an import (see P0.13).
  History: since the restart of 11-16 about 16:45, every
  script that simulates through `mujoco_warp` on `cuda:0` dies at startup with
  `Warp CUDA error 222 ... ptxas ... Unsupported .version 9.4; current version is '9.3'`
  and `Failed to load CUDA module 'mujoco_warp._src.smooth'`. Torch CUDA works and the
  test suite passes (78 passed, 3 sim passed), so the tests do not catch it. Suspected: the
  PTX compiler library being loaded does not belong to the current Windows driver.
  Diagnosis in progress. Done when
  `python scripts/train.py --algo ppo --num-envs 64 --max-iterations 3 --run-dir outputs/debug/p0/warp_check`
  exits 0. Blocks P0.2, P0.4, P0.5, P0.8, P0.10 and every acceptance check in phase 5.
- [x] **P0.2 Land the checkpoint change.** Evidence, 11-16 21:09: `pytest -q` "78 passed,
  3 deselected", `pytest -q -m sim` "3 passed"; `scripts/dev/stall_test.sh` printed
  "supervisor exit code 75 after 42 s frozen", "[supermimic] 454 clips, 256 envs,
  iterations 200 -> 3000" and "PASS: exit code 75, ckpt_latest.pt present, resumed from
  iteration 200" (`outputs/debug/p0/step3b.log`). Committed by Joseph in `4c39b41`.
  History: before it, a run killed by the stall watchdog
  resumed from iteration 0, because `save_interval` is 2000. Done when the main session
  has read the diff, `pytest -q` passes, and a frozen-then-restarted run logs a resume
  from iteration 100 or later. Diff reviewed by the main session on 11-16 and found
  correct against the reference trainer (`supermimic/training/loop.py`: `save` at 148,
  `act` once per iteration at 216). Tests and stall test in progress.
- [x] **P0.3 Move the two scratchpad scripts into the repo.** Now `scripts/dev/stall_test.sh`
  and `scripts/dev/run_stages.sh`, with a README. Both find the repo from their own
  location and take an optional working folder. `stall_test.sh` exits non-zero unless the
  supervisor returned 75, `ckpt_latest.pt` exists and the run resumed from iteration 100
  or later. Checked with `bash -n` only; neither has been run in its new form (P0.1b).
  Also added `tests/test_supermimic_resume.py`: `17 passed in 0.96s`. Uncommitted.
- [ ] **P0.4 Evaluation stage passes on its own.** Partly, 11-16 21:50: the command exits
  0 in 2423 s and the report holds `evaluation.csv` (5 rows) and recordings for 4 of 5
  runs (`outputs/debug/p0/step4.log`). The rsl_rl rough run has no recording: its
  `record.py` died with the random TorchScript fault `wildcardElement INTERNAL ASSERT
  FAILED ... memory_dag.cpp:184` (P0.13), and the stage carried on. Inside the whole
  pipeline the stage has not passed yet (import hang). Still to do: a run with all
  recordings. History: it had never finished: about 9 minutes
  per 1600-frame video, then three hangs killed at the 50-minute limit. Cause unconfirmed
  (kernel fault or a `torch.compile` hang). Done when
  `SMOKE=1 hpc/submit_pipeline.sh --local --id smoke_local --only evaluate` exits 0 and
  `outputs/pipelines/smoke_local/report/` holds `evaluation.csv` and a recording per run.
  If it hangs, get thread stacks (`kill -USR1 <pid>`, or wait for the 5-minute stall dump)
  before changing code. Blocked by P0.1.
- [ ] **P0.5 Whole local smoke pipeline in one command.** Not passed, 11-16 21:50 to
  22:45: eight attempts (`outputs/debug/p0/step5*.log`), none through all five stages.
  check, ppo, motions and supermimic each passed in at least one attempt; evaluate never
  did inside the pipeline. Every stop but one was a hung Python import (P0.13); one was
  `torch.AcceleratorError: CUDA error: unknown error` in a SuperMimic segment. The
  `aten::mul` flake did not appear. Plan: land the seven-stage tree (P5.4) and validate
  stage by stage with `scripts/dev/run_stages.sh`, which is getting a hang watchdog. On
  this machine "one command, no retry" may not be reachable; the cluster run (P1.3) is
  the real test of that. Originally: done when
  `SMOKE=1 PIPELINE_ID=smoke_local2 hpc/submit_pipeline.sh --local` exits 0. The only
  single-command attempt failed in the check stage with
  `RuntimeError: MALFORMED INPUT: Unhandled node kind (in computeValue): aten::mul` from
  `torch.compile`; the same step passed on a retry. Decide whether the check stage should
  retry like the training stages do. Blocked by P0.4.
- [x] **P0.6 Fix `hpc/config.sh:9`.** Commit `c0abbe8` had `$$PROJECT_DIR/hpc/logs`, where
  `$$` is the shell's process ID. Now `$PROJECT_DIR/hpc/logs`. `PROJECT_DIR` is set on
  line 7, `submit_pipeline.sh` creates the folder and passes it to `sbatch --output`, and
  `logs/` is already ignored by git. Uncommitted.
- [ ] **P0.7 Make `hpc/README.md` true.** It says every stage ran end to end locally.
  Rewrite that part from the evidence of P0.4 and P0.5. Blocked by P0.5.
- [x] **P0.8 `play.py` on a SuperMimic run.** Evidence, 11-16 22:45:
  `python scripts/play.py outputs/supermimic/motion_tracking/smoke_local3_go1_s0` ran its
  60 s under `timeout 60` with no traceback (`outputs/debug/p0/step6b.log`); it has no
  duration flag. The first try died with the random TorchScript fault (P0.13).
  Originally: never tried. Done when
  `python scripts/play.py outputs/supermimic/motion_tracking/smoke_local_go1_s0` plays
  without error (run folder name unverified; see `outputs/pipelines/smoke_local/runs.txt`).
- [x] **P0.9 Look at the SuperMimic training dashboard.** Evidence, 11-16 22:50,
  `visual-check`: every panel has data, the "Imagined reward per term" legend sits below
  its panel and the other legends are in clear corners. The other dashboards and
  `compare_flat_velocity.png` it opened are also fine (curves of 2 or 3 points, as
  expected for 3 iterations). Originally: its legend was fixed and never
  viewed again. `outputs/pipelines/smoke_local/report/training_supermimic_motion_tracking_go1_s0.png`.
  A first pass by `visual-check` is enough.
- [ ] **P0.10 Finish and check the recordings.** Partly, 11-16 22:50: `visual-check`
  looked at the 4 smoke recordings in `outputs/pipelines/smoke_local/report/` (PPO flat,
  PPO rough, rsl_rl flat, SuperMimic): right format, readable overlay, no blank or frozen
  video, plots and `summary.txt` present. The main session opened the PPO rough frames it
  flagged: the robot stands still on the white flat spawn tile with the terrain patches
  in the distance, which is what a 3-iteration policy does; not a tooling fault. Still to
  do: the rsl_rl rough recording (crashed on the random TorchScript fault), the three new
  methods' recordings (`smoke_p5`), and the 3 real runs. Originally: 3 real runs (PPO flat, PPO rough, rsl_rl
  flat) and 5 smoke runs. Done when each has a recording folder and `visual-check` has
  looked at every video. Known from an earlier recording of the flat PPO policy: 2 of 16
  robots fell walking backward at 0.5 m/s, 2 fell stopping from 1.5 m/s, top speed 1.31
  m/s against 1.5 commanded. The rough PPO run has no checkpoint files (unverified).
- [x] **P0.11 Finish and check `docs/transfer_guide.md`.** Fact-checked on 11-16: about 45
  commands and 95 paths, keys and messages agree with the code, every link resolves, and
  no stub is presented as usable. Corrected: the install command now includes the `video`
  and `supermimic` extras (also in `README.md`), the licence sentence (16 CyberDog2 clips
  are Apache-2.0), and the Git LFS wording. `docs/supermimic.md` was corrected to say
  three data sources and that `import_robot.py` writes the robot spec. Not verifiable
  without a robot or cluster: that an imported robot stands, and the Slurm stages.
  Uncommitted.
- [ ] **P0.12 Commit and tidy.** Commit P0.2 to P0.11, the two file-mode changes and the
  deleted `Zone.Identifier` file. Delete the two aborted run folders
  `outputs/ppo*/flat_velocity/20261114_1142*`. `main` matched `origin/main` at 15:45.

- [ ] **P0.13 Machine faults on the laptop (Joseph's call).** Measured 11-16 21:00 to
  22:45 by the runner, with `dmesg` clean and `autoMemoryReclaim=disabled`: about 9 of 45
  fresh Python processes hung during import (100% CPU, R state, no output, before CUDA
  init; innermost frames in pure Python such as `inspect.signature` in triton and
  `Function.__init__` in warp; once `conda activate` itself). The same imports normally
  take 1 to 4 s, and the hangs also happened at load average 1 to 2, so it is not CPU
  contention. Separately, random `wildcardElement INTERNAL ASSERT FAILED` from TorchScript
  (twice) and one `CUDA error: unknown error` / Warp error 999. Not a code fault; a code
  change will not fix it. Next suspects: host RAM (Windows Memory Diagnostic), the WSL
  kernel build. Mitigation in the repo: the hang watchdog in `scripts/dev/run_stages.sh`.

### Phase 1: first cluster run, with the Go1

Nothing has ever been submitted to Slurm. `hpc/README.md` lists what is untested there:
submission, module and conda paths, and EGL rendering on compute nodes.

- [x] **P1.1 Site settings.** Joseph confirmed on 11-16 that `hpc/config.sh` is right for
  the cluster as it stands (scratch root, conda path, env `mujoco`, partition `nvidia`,
  `gpu:a100:1`, no account flag). Overrides, if ever needed, go in `hpc/config.local.sh`.
- [ ] **P1.2 Copy both repos to scratch and run `bash hpc/00_setup.sh`** on the login
  node. `~/code/supermimic-quadruped` is not a git repo, so it has to be copied as files,
  including `src/supermimic/robots/go1.py` and the built library `data/npz/go1/`.
  Watch the versions: the SuperMimic repo pins MuJoCo 3.16 and an mjlab commit, the local
  env has MuJoCo 3.11 and mjlab 1.6.0, and the evaluator carries a fallback for that.
- [ ] **P1.3 Cluster smoke run.** Done when `SMOKE=1 hpc/submit_pipeline.sh` finishes all
  five stages (check, ppo, motions, supermimic, evaluate) and the report has videos.
  Blocked by P0.5 and P1.2.
- [ ] **P1.4 Measure A100 speed and set `SM_SEGMENTS`.** Segments are 19 hours; the
  default is 3. `hpc/README.md:106` says the speed has not been measured.
- [ ] **P1.5 Full run.** `hpc/submit_pipeline.sh`. This gives the first PPO runs at the
  full 1500 iterations and the first SuperMimic run long enough for a meaningful video.
  Local reference points: PPO flat reached return 22.8 in 300 iterations; a SuperMimic
  smoke run of 3000 iterations at 1024 envs failed 3 of 135 training clips and 1 of 33
  held-out clips.
- [ ] **P1.6 Bring the report back and review it.** `visual-check` first, then the main
  session on anything it flags.

### Phase 2: the team's robot in simulation (real2sim)

The team robot is **Astra**. URDF and meshes arrived 11-18 (`quadruped-model/`, moving to
`assets/robots/custom/`). What the URDF says, from the main session's reading:

- 12 joints `<leg>_j1` (hip abduction), `_j2` (hip pitch), `_j3` (knee); leg order in the
  file FR, FL, RL, RR. Team convention (`assets/robots/custom/urdf/README.md`): all zero is
  lying down; standing is j1 0, j2 45 deg, j3 90 deg, which puts each foot about 0.354 m
  straight below its hip pitch axis, knees behind the hips (Go1-like).
- Limits: j1 ±26 deg, j2 0 to 90 deg (±45 deg around the stance), j3 `continuous` with no
  range. 30 N m and 20 rad/s on every joint.
- CAD mass 17.0 kg: trunk 6.6, per leg 2.6 (hip 1.0, thigh 1.31, calf 0.29). Standing
  needs about 7.4 N m at each knee and almost nothing at the hip pitch.
- Hip pitch axes are 0.525 m apart front to back and 0.383 m side to side; each hip link
  reaches 0.167 m forward (rear: backward) from the abduction motor.
- Feet: a convex collision mesh on each calf; the foot links have no geometry.
- Joint dry friction 0.2 N m on j1 and j2, 2.0 N m on j3; no damping, no armature.

Team answers (11-18, via Joseph), and what follows from each:

1. **Gains.** The PD loop runs on the moteus. Ceiling: kp 318 N m/rad, kd 7.16 N m s/rad,
   and the gains can only be scaled down at runtime. Whatever works in simulation below
   that goes onto the robot unchanged. The current kp 50/50/80 and kd 2.0/2.0/3.2 stay.
2. **Motors.** EaglePower 8308 (90 KV) on all 12 joints, with a 10:1 cycloidal reducer; the
   knee adds a 1:1 belt. Rotor inertia is not measured yet; it comes after Joseph's exam.
   Until then the armature is an estimate, 0.015 kg m^2 at the output (rotor about
   1.5e-4 kg m^2 x 10^2). The encoder is on the motor side only, so at power-on the output
   angle is known only to within 36 deg (one motor turn). The robot needs a homing
   procedure: start in a known pose, then set the output position. See
   `docs/robot_requirements.md`.
3. **Knee range.** No mechanical stop; the knee can turn a full circle. The simulation keeps
   the software range 0.3927 to 2.9671 rad, so the knee bends one way only. The moteus
   position limits (`servopos.position_min/max`) must enforce the same range on the robot.
4. **Torque.** 30 N m is a measured peak; the true peak may be near 40 and is still to be
   measured. The simulation stays at 30. **Continuous torque is about 5 N m per joint**,
   set by driver temperature. Short periods above that are fine, and fans are being added
   to the knee drivers. This is the binding constraint (see the next paragraph).
5. **Friction.** Measured: knee 2.0 to 2.5 N m (2.0 used), hip pitch 0.2. Abduction is
   assumed equal to hip pitch. These match the URDF already.
6. **Trunk mass.** The 6.6 kg includes the battery, the computer, the wiring and the four
   abduction actuators with their drivers. The other drivers are in the leg links. The CAD
   masses stand.
7. **Hip pitch range.** Preferably kept at 0 to 90 deg, but it can go to -20 to 100 deg if
   needed. Kept: the policy walks within it.

**Torque against the 5 N m continuous rating.** These figures are from the first full PPO
run (`20261118_132425_astra_s0`, 4096 envs, 1500 iterations) and its `--scenario forward`
recording. They are RMS torques in N m, the largest leg for each joint, with the first
eighth of each segment dropped:

| Segment | Hip | Thigh | Knee | Peak knee torque |
|---|---|---|---|---|
| Standing | 2.2 | 5.8 | 7.0 | 15.7 |
| 0.5 m/s | 4.8 | 7.7 | 9.1 | 30.6 |
| 1.0 m/s | 5.9 | 8.3 | 12.5 | 33 |
| 1.5 m/s | 8.3 | 8.6 | 14.4 | 33 |

(33 is the 30 N m limit times the 1.1 motor-strength randomisation.)

Even standing still exceeds 5 N m at the knee and thigh, and walking runs at two to three
times the rating. On the robot, the drivers would heat up and the moteus would derate the
torque partway through a walk. Next:
- (a) Measure how long a joint can hold 8, 10 and 12 N m before the driver derates, with
  the knee fans fitted. This is team bench work.
- (b) Find the standing pose that loads the joints least (a sweep in simulation).
- (c) Make training aware of the torque: a heavier torque penalty, and possibly a lower
  speed range.
- (d) Report RMS torque per joint in `record.py` so every run is checked against the rating.

Done 11-18 afternoon (CPU, reviewed, adversarial review clean):
- (d) is in: `actuator.continuous_torque` in the robot YAML, a torque table in
  `record.py`'s summary, and `import_robot.py --continuous-torque`.
- (b) is done: `scripts/dev/stance_sweep.py`, results in `outputs/debug/astra/stance_sweep.md`.
  Hips 0.2 inward, thigh 0.65, calf -1.10 hold 1.4/1.5/5.1 N m. The current stance holds
  6.6/2.7/10.5. Thigh and calf set the knee load; the abduction angle sets the hip load.
- That pose is in the experimental `configs/robots/astra_stance2.yaml`: hand-made, trunk at
  0.4808 m, do not `--sync`. Under zero actions it stands with knee RMS 5.3, thigh 2.3 and
  hip 0.9 N m.
- `astra` was re-imported with armature 0.015 (estimate).
- `docs/robot_requirements.md` has the team facts: homing, the knee position limits, moteus
  gain scales, and the thermal bench test.
- (c) is set up as `docs/gpu_tasks.md` G3, which Joseph runs: a/b/c = baseline / new stance
  / new stance plus torques -1.0e-3. If b or c wins, the importer gets a 3-value `--stance`
  and `astra` is re-imported with it.
- The no-timeout switch for runs watched by hand is in, and reviewed:
  `QUADRUPED_NO_TIMEOUT=1`, `train.py`/`evaluate.py --no-timeout`, and
  `run_stages.sh NO_TIMEOUT=1`. The full `pytest -q` is still to rerun after a WSL restart:
  the kernel was tainted (BAD_PAGE, ptxjitcompiler segfaults) on the evening of 11-18, and
  only the 6 test files touched passed (74 tests).
- G3 done 11-18/11-20, with tour recordings. Metrics script:
  `/tmp/claude-1000/-home-aimlab-code-quadruped-locomotion/ac9d5b2f-9814-4269-8a08-9504168062a7/scratchpad/gait/gait.py`.
  - All three trot, track well and never fall.
  - All three converge on near-straight legs: the calf sits 0.3 to 0.6 rad straighter than
    the default, the trunk stands at 0.49 to 0.53 m, and the knee swings only 0.24 to 0.39
    rad. Foot clearance: the 0 to 7 mm first reported was wrong, because gait.py looked
    up the foot geom without its `robot/` prefix. The corrected figure for B is a median
    of 23 to 28 mm and a p90 of 35 to 39 mm (`outputs/debug/astra/gait_metrics_B`): low
    steps, not a shuffle.
  - C (stance2 plus the torque penalty) uses the least power, 34 W at 1 m/s, against 44 to 46.
  - R (the first run, armature 0) kept the bent stance (trunk 0.36 to 0.40 m), but it still
    shuffled.
  - Cause: the cost. Nothing rewards foot height beyond what's needed on flat ground, and
    the torque term rewards straight legs.
    Also, the effort-relative action scale gives only 0.094 rad per action unit at the knee
    (Go1 0.25).
  - Implemented on 11-20 (CPU, reviewed, adversarial review: low-severity findings only):
    - Reward terms foot_clearance, feet_slip, feet_stumble, base_height_band, knee_bend and
      torques_rated, plus `reward_ramps`, all off by default.
    - `train.py --preset` with `configs/experiments/astra_{D,E,F,G}.yaml`. The weights are
      calibrated on B's rollout.
    - The YAML exponent-float fix, and the PPO step counter restored on resume.
    - Astra uses `dc_motor` (assumed: 24 V, 0.1 ohm), with friction scale 1.0-1.25 and
      armature scale 0.5-1.5.
    - Gait table in recordings, and foot_pos_w in rollouts.
    - The runs are `docs/gpu_tasks.md` G4.
    - Dropped: observation delay, because it is redundant with the action delay.
    - Waiting for the heat test and the winding resistance: the heat budget and electrical
      power.
    - Later: a gait clock and a height command.
  - G4 results, 11-21, seed 0 only, tour recordings:
    - D: knees bent (calf -1.25 rad), trunk 0.46 m, clearance 72-80 mm, stride 1.0-1.3 Hz.
      Smooth (jerk 1.4e8, high-frequency torque 0.13). One fall walking backward. Knee RMS
      9.5-11.5 N m, 85 W at 1 m/s, cost of transport 0.70.
    - E: FAILED. It ignores forward commands (0.01 m/s when commanded 0.5 and 1.0) but still
      turns and walks backward. The rated-torque penalty at -0.015, on top of the knee bend
      floor, outweighs forward tracking. Do not use it.
    - F: tracks everything with no falls. Knee excursion is the largest (0.52-0.62 rad);
      knee RMS 8.6-10.6 is the lowest of the walking runs; clearance 74-78 mm, trunk
      0.47-0.48. But it is jittery (jerk 3.8e8, high-frequency torque 0.26), steps in place
      when told to stand (clearance 57-71 mm while standing), and draws 95 W at 1 m/s.
    - Both D and F undershoot 0.5 m/s (0.34-0.36): the high-step, low-frequency gait.
      Their cost of transport is about twice G3's, the price of the 7 cm clearance.
    - Pick for rough terrain: F (`astra_G`). It has the most action authority and knee
      travel, the lowest knee torque and no falls. Its jitter and stepping in place are the
      next things to fix: raise action_rate, add a zero-command stand-still term, and
      consider a 5 cm clearance target on flat ground.
  - 11-21, Joseph's observation: with the swing-height reward the robots hold only two
    feet down and lift the other pair high, and perform worse than before. Decision: drop
    foot_clearance. New presets `astra_H` (F minus foot_clearance) and `astra_H_rough`;
    both dry-run checked. Runs are `docs/gpu_tasks.md` G5.
  - 11-21, Joseph: F is much more jittery; he proposed a normalized joint-impulse term
    against the jitter and the stiff knees. Added:
    - `torque_rate`: sum of ((tau_t - tau_t-1) / tau_ref)^2, a stateful term that gives 0
      after a reset;
    - `feet_impact`: sum of (max(0, |Fz| - k mg/4) / mg)^2;
    - `foot_force_w` in rollouts.
    Preset `astra_I` = H + torque_rate -0.02 (ramped from 25% over iterations 100-500) +
    feet_impact -2.0 at k=3, plus `astra_I_rough`. Calibrated on F against B: torque_rate
    costs 0.20 on F and 0.03 on B. k=3 because a trotting stance foot carries about 0.5 mg,
    and k=1.5 penalized normal support. pytest 136 passed; CPU smoke OK. Adversarial review:
    nothing medium or above. Low: torque_rate goes stale if its weight is ever 0, so never
    ramp it from start_scale 0; feet_impact sees only the last substep's force; it uses
    the nominal mass.
  - G5 results, 11-21 (seed 9070 for both, tour):
    - H: the best tracking of any Astra run (0.44 m/s at 0.5, 0.94 at 1.0; rmse 0.06-0.13),
      no falls. Calf -1.05 to -1.13 rad (bent, at stance), knee excursion 0.17-0.37 rad,
      clearance 26-44 mm, trunk 0.48 m. 66 W at 1 m/s, cost of transport 0.42; jerk 8.3e7,
      high-frequency torque 0.14 (between B and F).
    - I: smoother at the joints (jerk 4.0e7, high-frequency torque 0.08, action smoothness
      0.11 against H's 0.38) and cheaper (53 W, cost of transport 0.36). But the knee
      stiffens (excursion 0.11-0.25, calf about -1.03), the trunk rocks more in turns and
      at 1 m/s (roll/pitch rate RMS 0.22-0.26 against 0.17-0.24), and in the final stand it
      taps its feet (3.7 contact switches/s against 0.4). Joseph judged it more jittery to
      look at.
    - Reading: torque_rate smooths the joint torques by letting the trunk absorb the motion
      and by holding the knee stiffer, which works against the aim.
    - Pick for rough terrain: H (`astra_H_rough`). If torque_rate is retried, use a lower
      weight (about -0.005) and add a stand-still term.
  - Low-severity follow-ups from the review:
    1. foot_pos_w is in foot_geoms order but foot_contact is in the model's order. They
       match on Astra; reorder through sensor.primary_names.
    2. Ramping foot_clearance from 0 leaves its touchdown buffer stale.
    3. Check continuous_torque > 0.
    4. stumble should get a minimum force.
    5. motor_strength does not scale saturation_effort; with dc_motor, values above 1 have
       no effect.
  - The full astra_D CPU smoke could not finish: WSL went into its fault state on the
    evening of 11-20.
- Open with the team: whether the kp ceiling of 318 is in N m/rad or N m/rev. 318 = 2 pi x
  50.6, and in N m/rev the knee's kp 80 would exceed it.

- [x] **P2.1 Import the URDF.** Done, with the estimated armature 0.015 (both `astra` and
  `astra_stance2`, randomized x0.5 to x1.5; done 11-18, confirmed 11-25). The gains, knee
  range, friction and masses are confirmed by the team answers above, and PPO walks on this
  import. Still to come: a re-import once the measured rotor inertia arrives, and the
  SuperMimic side (P2.4). Guide: `docs/robot_import.md`.
- [ ] **P2.2 Take the measurements** in `docs/measurement_protocol.md` (mass, centre of
  mass, tilt test, pendulum swings) and store them under `data/sysid/`. Bench work for
  the team; `data/` is empty today.
- [ ] **P2.3 Write the measurement scripts.** `scripts/compute_mass_properties.py` is a
  stub, although its formulas exist and are tested in `src/quadruped_rl/sysid/mass_properties.py`.
  `scripts/fit_sysid.py`, `scripts/fit_actuator_model.py` and the modules behind them
  (`sysid/swing_test.py`, `fit_dynamics.py`, `actuator_data.py`, `actuators/analytic.py`,
  `actuator_net.py`) are stubs. Joint friction and damping are `null` in every robot config.
- [ ] **P2.4 Sync and check.** Edit `configs/robots/<name>.yaml`, run
  `python scripts/import_robot.py --sync <name>`, then `pytest -q` and `pytest -m sim`.
  Confirm the robot config and the generated SuperMimic spec use the same standing pose.
- [ ] **P2.5 Train on it.** PPO part done: flat G1 to G5 and rough J (see Work in flight
  and the Log, 11-22 to 11-29); A4 variants are queued. Still to do: the SuperMimic chain:
  retarget
  and build the motion library in the SuperMimic repo, screen the clips, calibrate, train.
  On `testdog` 153 of 602 windows failed screening, so expect to tune this.
- [ ] **P2.6 Rerun phase 1 for the new robot.**

### Phase 3: sim2sim

- [ ] **P3.1 Write `scripts/sim2sim.py` and `src/quadruped_rl/envs/backends/mujoco_cpu.py`.**
  Written (11-30) and run on K s0: observation self-check and ONNX check pass, no falls on
  the flat tour. Still open: a stated tolerance against the training simulator, and harder
  conditions (rough ground, randomisation, delay). Original task: The point is an independent check: plain MuJoCo on CPU, with the
  observation built by separate code from the training environment. Done when a trained
  policy's tracking error and fall rate there are within a stated tolerance of the
  training simulator. This is the first box in `docs/deployment_checklist.md`.

### Phase 4: sim2real

- [ ] **P4.1 Write the export and runtime.** `scripts/export_policy.py` and
  `src/quadruped_rl/deploy/{export,obs_builder,policy_runner,safety}.py` are written
  (11-30); the export makes `policies/released/<name>/` with a Hugging Face model card.
  Not yet measured on the Pi; the hardware interface is still open.
  Observation normalisation has to be baked into the exported file.
  Target hardware is a Raspberry Pi 4 with moteus r4.11 controllers (decision 7), which
  sets these constraints; check each against the moteus reference before relying on it:
  - The Pi has no GPU, so the export has to run on an ARM CPU (ONNX Runtime or
    TorchScript) and the runtime has to hold the control rate there. Measure the
    inference time and the loop jitter on the Pi itself.
  - moteus speaks CAN-FD and the Pi has no CAN-FD port, so an adapter is needed (open
    decision 8). Twelve controllers have to be commanded and read back within one
    control period; measure the round trip.
  - moteus runs its own position loop. The policy's joint targets go out as position
    commands with the simulator's kp and kd, and the controller's units are revolutions,
    not radians, with the gear ratio configured on the controller. The gains in
    `configs/robots/<name>.yaml` have to be converted, and that conversion belongs in
    the joint order, sign and zero-offset box of `docs/deployment_checklist.md`.
  - The controller's torque, velocity and position limits and its watchdog timeout are
    a second safety layer under `deploy/safety.py`; set them, and make the simulated
    torque limits match what the controller will enforce.
  - The actuator model for P2.3 should be fitted from moteus telemetry (position,
    velocity, torque, at the control rate), which the controller reports in each reply.
- [ ] **P4.2 Work through `docs/deployment_checklist.md`.** All 8 boxes are open: sim2sim,
  joint order, sign and zero offsets, IMU frame, pose, gains and rate, normalisation,
  log comparison, safety layer.
- [ ] **P4.3 Compare hardware logs with simulation** and feed the differences back into
  P2.3.

### Phase 5: DeepMimic, AMP and MPC

In scope by Joseph's decision of 11-16. All three are implemented (landed in `d96dfb0`)
but have never trained on the GPU; the Go1 learning checks are phase B1, in the A6 queue.
On Astra they wait for a motion library: SuperMimic has no Astra robot yet
(`docs/specs/b2_astra_supermimic.md`). They do not block phases 1 to 4 and can proceed alongside them, but code changes must not
land in the checkout while a pipeline validation run is using it. Order: DeepMimic first,
because AMP reuses its motion sampling and reference-state resets; MPC is independent.
Each gets a spec from the main session, then an implementer, then a diff review.

- [x] **P5.0 Specs.** `docs/specs/deepmimic.md`, `docs/specs/amp.md`, `docs/specs/mpc.md`,
  written 11-16 from an interface survey. Each leads with the design decisions taken.
  Implementers record deviations at the end of the spec they worked from.
- [ ] **P5.1 DeepMimic.** Done when `python scripts/train.py --algo deepmimic` trains on
  the Go1 motion library, the tests pass, and `record.py` and `evaluate.py` work on the run.
- [ ] **P5.2 AMP.** Same bar, with the discriminator's loss and style reward in the
  training curves.
- [ ] **P5.3 MPC baseline.** Done when it walks the Go1 at commanded velocities in
  simulation without learning, and `evaluate.py` can score it next to the learned policies.
- [ ] **P5.4 Add all three to the `hpc/` pipeline and the README table.**

## Environment and gotchas

- Laptop BIOS GPU mode must be **hybrid**: discrete-only makes mujoco_warp training ~35x
  slower (12-09). Normal speed is ~48-52k steps/s with 4096 envs.

- Python: `source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco`. The
  activation matters, because its hook puts the WSL driver libraries first; without it
  torch crashes on CUDA init. Never create a venv (a stray `.venv/` exists; ignore it).
- Tests: `pytest -q` for the fast set, `pytest -m sim` for the simulator set.
- Training: `python scripts/train.py --algo ppo|ppo_rslrl|supermimic --robot <name>`,
  with `--continue-run`, `--max-hours` and `--stall-timeout`. `--list` prints which
  algorithm and task pairings are allowed. A stalled run exits with code 75, which means
  "restart me".
- Pipeline: stages are `check ppo motions supermimic evaluate`. Flags: `--local`,
  `--dry-run`, `--only`, `--skip`, `--id`. State is kept in `outputs/pipelines/<id>/`.
- Random hangs of fresh Python processes, `ps` blocking, or processes in D state are the
  WSL kernel fault, not the code. Check `dmesg` before debugging anything.
- A cold-cache `torch.compile` of SuperMimic hung in 3 of 6 trials and in 0 of 8 warm
  starts. The watchdog and restart are the current answer; compiling off costs about 5x.
- Rendering: `MUJOCO_GL=glfw` works under WSLg and EGL does not. The cluster should use EGL.
- Video rendering is slow locally, about 9 minutes for 1600 frames. `RECORD_DURATION` in
  `hpc/config.sh` controls it and smoke mode uses 4 seconds. Course videos render on the
  Intel iGPU through WSLg; the shadow pass was about 80% of the time, so `course.py` now
  draws no shadows, every 2nd step, at 960x540: a gauntlet video went from about 3 h to
  about 28 min.
- On 11-27/28 the A4 queue hung when `train.py` stuck in D state at CUDA startup. Only
  `wsl --shutdown` (or `wsl --terminate Ubuntu`) clears it. `queue_phaseA4.py` detects it
  and exits 3.
- `scripts/benchmark.py` projects 20 minutes for 1500 PPO iterations; the real figure
  locally is about 46 minutes (K s0: tfevents start to model_1500.pt, 12-03 check; the old "75" was wrong).
- `outputs/` is ignored by git. Nothing trained so far exists anywhere but this laptop.
- Review: no Codex or Gemini CLI is installed, so `adversarial-reviewer` falls back to a
  Claude-only review.

## Known unknowns

- Why the evaluation stage hangs (P0.4).
- Whether the hung `torch.compile` depends on the Python hash seed.
- One bare-import failure in 65 and one import-test failure in 25, never investigated.
  Probably the kernel fault.
- A100 training speed, and whether EGL rendering works on the compute nodes.
- The team robot's hardware interface beyond the Pi 4 and the moteus r4.11 controllers
  (open decision 8).
- Whether the leftover CUDA 12.0 apt packages from 11-14 were purged.

## Backlog, off the critical path

- `scripts/sweep.py` and `src/quadruped_rl/evaluation/{evaluator,pareto,plots}.py` are
  stubs. Two sweeps were proposed for the cluster: `base_height` (12 runs) and
  `smoothness_pareto` (135 runs).
- `scripts/generate_trajopt_gait.py` and `scripts/retarget_motion.py` are stubs.
- Reference clips recorded from a policy need a smooth, fully trained policy first.
- The motion data is licensed for research only (AI4Animation is CC BY-NC, the Tencent
  set is research-only). Check before any commercial use.
- `configs/robots/testdog.yaml` records a `/tmp` scratchpad path as its source URDF.
- Report polish, from the visual check of 11-16: the fall counts in `evaluation.csv`
  (from `evaluate.py`, 32 robots) and in each run's `summary.txt` (from `record.py`, 16
  robots) differ and nothing says they are separate passes; label them. The spawn tile of
  the rough terrain renders plain white, which makes motion hard to judge in the video; a
  grid or checker texture would help.
- `hpc/22_mpc.slurm` requests a GPU for a job that takes seconds on a CPU; it will wait in
  the GPU queue. Harmless, but a CPU partition would start sooner if the cluster has one.
- From the review of the phase 5 diff, 11-16 (read only, not run-tested):
  - `hpc/35_train_mimic.slurm:88-92`: a DeepMimic or AMP run that reaches `MIMIC_MAX_HOURS`
    before its last iteration only prints a warning and exits 0, so the report scores a
    partly trained policy with nothing to mark it. Mark such rows in the report, or check
    the iteration count after P1.4 has measured the A100 speed.
  - `mpc_baseline/core.py:164-173`: when the command drops to zero in mid-swing, all four
    legs count as stance at once, so a force is planned for a foot that has just lifted.
    Plausible, not reproduced.
  - `amp/agent.py:118-128`: the step on which an environment ends gets no style reward, a
    small extra termination cost. `amp/agent.py:140-141`: the replay buffer is not saved,
    so the first discriminator updates after `--continue-run` see only new windows. Both
    are as designed; listed so they are not rediscovered.
- With AMP and DeepMimic added, the `check` stage may come close to its 45-minute limit
  on the cluster; look at its wall time in the first cluster smoke run (P1.3).

## Log

- 2026-12-08 / 12-09 (`731acc6a`): O3, O4, O5 trained and evaluated, O6 trained to 4400
  (collapse past ~2000), courses moved to 0.25 m/s, phase P and the O4 soft fine-tune
  specified. WSL hung twice on 12-09 (load ~140 at 10:00; D-state python processes again
  ~5 min after the 10:47 restart, while an export, a sim2sim and two implementers' test
  runs started together). See "O3 to O6, phase P and the O4 soft fine-tune".
- 2026-11-16: file created from transcripts `9bb2888a`, `725cf83d`, `eab039e1`,
  `cd72618b`, `178fed15` and a repo survey. Not independently verified: everything in
  "Work in flight", the run folder name in P0.8, and the checkpoint note in P0.10.
- 2026-11-16 16:00 (`cd72618b`): GPU passthrough failed (`nvidia-smi` errors, dxg ioctl
  failures in dmesg). Stopped the checkpoint implementer and the evaluation rerun ahead of
  a WSL restart. While stopping the evaluation run, `cd72618b` also killed `178fed15`'s
  `record.py` on `outputs/ppo/flat_velocity/20261114_220614_go1_s0` by mistake, so that
  recording needs redoing.
- 2026-11-16 about 17:00 (`22c07b4a`): Joseph restarted WSL with `autoMemoryReclaim=disabled`
  and answered the open decisions (see Decisions). GPU healthy. Fixed `hpc/config.sh:9`
  and added `prompting_guide/` to `.gitignore`. `docs/transfer_guide.md` exists (written
  15:37 by `178fed15`, unchecked). The `/tmp` scratchpads survived the restart. Relaunched
  phase 0 validation; added phase 5.
- 2026-11-16 17:40 (`22c07b4a`): the validation queue found that GPU simulation no longer
  loads after the restart (P0.1b). Earlier in the day the same scripts ran, so something
  changed with the restarts. `pytest -m sim` passes regardless, which means the sim tests
  do not exercise the GPU kernels; worth fixing once the cause is known. The old
  `stall_test.sh` wrote into the repo root when run by relative path; the copy in
  `scripts/dev/` does not.
- 2026-11-16 22:45 (`2b7b9bd3`): GPU passthrough lost a second time, right after the
  landing of `integration-p5` in the main checkout; nothing was validated on a GPU.
- 2026-11-16 22:56 (`ac9d5b2f`): WSL restarted by Joseph, GPU healthy. Started the GPU
  validation of the landed tree and an independent review of its diff.
- 2026-11-16 23:57 (`ac9d5b2f`): GPU passthrough lost a third time, between 23:23 and
  23:54, one hour after boot, with only CPU tests run. The review found no serious defect.
  The CPU tests pass on the landed tree. `run_stages.sh` now stops on a lost GPU. Joseph
  gave the phase 4 hardware: Raspberry Pi 4 and moteus r4.11 (decision 7).
- 2026-11-21 (`346f7109`): replay.py deadlock fixed (set_texts moved out of viewer.lock();
  verified: 270 frames in 20 s, t advanced). Downhill diagnosis on astra_H_rough
  (`rough_velocity/20261121_141747_astra_stance2_s9070`): terrain level fell 2.51 -> 1.79,
  only hf_pyramid_slope climbed (3.6), the _inv, stairs_inv and rough columns fell; play
  grids reach 45 deg slopes with friction down to 0.3; mjlab promotes on distance even when
  the episode ends in a fall. Uncommitted: `curriculum.promote_requires_timeout`,
  `terrain.play_difficulty_range`, `terrain_tiles` in recording meta.json and summary,
  preset `astra_J_rough` (slopes <= 31 deg, slope tiles 0.2 each, 3000 iterations, rewards
  unchanged), `algo_set:` in presets, tests/test_terrain.py. Diff reviewed by the main
  session; tests/test_terrain.py passed once (7 passed in 6.4 s) but the full suite, the sim
  tests and the CPU smoke are NOT run: WSL wedged (python hangs importing wandb, ps ignores
  timeout). Next: wsl --shutdown, then pytest -q, pytest -m sim, CPU smoke of astra_J_rough,
  then the GPU run and a ppo_rslrl cross-check on astra_H_rough.
- 2026-11-22: `astra_J_rough` trained, 3000 iterations, seed 0 (seeds 1 and 2 followed 11-25)
  (`outputs/ppo/rough_velocity/astra_J_rough_s{0,1,2}`; s0 was `20261122_001801_astra_stance2_s0`).
  Base-contact resets fell from 0.077 to 0.019; the base_height penalty from -0.50 to -0.10.
- 2026-11-23: ppo_rslrl cross-check on the J preset, about 1100 iterations
  (`outputs/ppo_rslrl/rough_velocity/20261123_133324_astra_stance2_s0`).
- 2026-11-26: evaluation courses in use. Code: `scripts/course.py`, `configs/courses/*.yaml`,
  `envs/courses.py`, `evaluation/courses.py`; specs `docs/specs/courses.md` and
  `courses_v2.md` (`gauntlet_graded`, `gauntlet_directions`, `ladders`).
  - A2, ppo against ppo_rslrl at 1000 iterations (`outputs/courses/A2_ppo_vs_rslrl_1000`):
    ours finished 6/16 with 6 falls; rsl_rl 11/16 with 5 falls.
  - A3, J seeds 0, 1, 2 at 3000: gauntlet 16, 16 and 15 of 16 (1 fall); beacon 100% for all,
    median 26.1 to 26.4 s.
  - Ladders (`outputs/courses/20261126_122753_ladders`): slope L5 (25 deg) for all seeds,
    stairs L4 to L5, curb L3 to L5, friction L7, rough L4 (0.08 m). One level of difference on
    stairs or curb is seed noise.
  - Training curves plateau around 1500 iterations: tracking +1% and terrain level +0.06
    from 1500 to 3000. This sets A4 at 1500 iterations.
- 2026-11-27: course videos. Results are now written before the videos, and each video is
  in its own try/except. New defaults: `--video-stride 2`, `--video-size 960x540`, no shadows
  (about 3 h per gauntlet video before, about 28 min now). The ghosts use a scratch MjData.
  The cause of the earlier "assignment destination is read-only" crash is unknown and not
  reproducible.
- 2026-11-27: curriculum stall. At the end of J, flat tiles sat at level 1.68, about the mean
  of 1.85, so terrain difficulty is not the cause. Random wz commands make the robot walk
  arcs of about 1 m and rarely reach the 4 m promotion distance. Fix: heading commands
  (`commands.heading_fraction`, `heading_stiffness` in `configs/tasks/flat_velocity.yaml`;
  `evaluation/rollout.py eval_task` forces them off). `astra_K_heading` seed 0 at 1500
  iterations (`outputs/ppo/rough_velocity/astra_K_heading_s0`): mean level 5.47 (J 1.79), flat
  tiles 5.69 (J 1.90), tracking reward 0.84 (J 0.88).
- 2026-11-27: phase A4 specified (`docs/specs/a4_variants.md`). Presets `astra_K_heading`,
  `astra_L_torque` (torques_rated -0.03), `astra_M_tall` (band [0.46, 0.50]) and
  `astra_N_stand` (new reward term `stand_still`, -0.5). 1500 iterations, 2 seeds each,
  compared with J's `model_1500.pt`. Not yet run beyond K seed 0.
- 2026-11-28: Python job queue: `src/quadruped_rl/utils/jobqueue.py` and
  `scripts/dev/queue_phaseA4.py` (Ctrl-C, `--stop`, `--stop-now`, `--status`, stall kill and
  retry, GPU preflight, exit 3 on an unkillable D-state process). It replaces
  `queue_phaseA4.sh`. Reason: on 11-27/28 the queue hung when `train.py` stuck in D state at
  CUDA startup; only a WSL restart clears that.
- 2026-11-29: docs brought up to date. Git: `astra-import` is being merged to `main`; the
  rest of phase A continues on a new branch `ppo-tuning`; phase B on a later branch such as
  `amp-deepmimic`.
- 2026-12-02: A4 evaluated with both seeds. K is the only preset where both seeds finish
  the directions course (16/16 each); ladder sums 26 and 28 against J's 26 and 17 at 1500;
  graded falls 9 and 7, median furthest level L5. L is weaker on terrain, M has one weak
  seed, N s1 collapsed (falls at spawn, every joint at the 30 N m clip; cause not yet
  found). J s1 at 1500 is far below J s0, so seed spread is as large as the gaps between
  variants. Course reruns with the same seed are not exactly reproducible (N s0 graded
  falls 13, then 6). Decision: K is the PPO base. A6 specified (K to 3000).
- 2026-12-03: A6 read. Both `astra_K_heading_3000_s{0,1}` reached model_3000 (no NaN). The
  terrain curriculum restarts on resume (mean level about 2.5 at iteration 1501, back to 5.5).
  s1's early resumed segment has dips and low throughput from the stall/restart cycles of
  12-02 and 12-03; it ends healthy. Courses (`outputs/courses/A6_ladders`,
  `A6_gauntlet_directions`): directions 16/16 with 0 falls for all four policies, so it no
  longer separates them. Ladder sum of medians over 6 ladders: s0 26 to 29, s1 29 to 29
  (A4 had s1 at 28; the stairs median moved). s1's completions rose on blocks (10 to 15/16)
  and wave (14 to 16/16). Training at 2951-3000 against 1451-1500: s0 base-contact 0.093
  to 0.065 and return 12.0 to 13.1; s1 is flat (0.039 to 0.048, within noise). No ladder
  regresses. The graded gauntlet and the tours were not run (the user decided they were not
  needed). Decision: v2 = K_3000 s1 at model_3000 (same seed line as v1, faster directions
  time than s0, ties on ladders). B1 DeepMimic Go1 check passed: return -0.41 to 5.37,
  episode length 36 to 91, root_height terminations 2.31 to 0.04, no NaN
  (`outputs/debug/p5/deepmimic_learn`). Queue logs `outputs/queue/phaseA6_2026120{2,3}_*.log`.
- 2026-12-09: O4 fine-tune rev 2 (measured robot astra_stance3_v8 + soft ground +
  clipped_stop, preset astra_O4_v8soft, queue queue_phaseO4v8.py, tests/test_o4_v8.py) and
  phase P implemented and reviewed; the rev-1 astra_O4_soft preset and queue were deleted
  (superseded by rev 2). Full suite 378 passed; train and both queue dry runs OK; the stop
  rule's smoke run ended at 1502 with status "stopped". Known gap: robots/supermimic_port.py
  reads base_com_offset as one pair, so v8's per-axis form would need a change there before
  a SuperMimic port.
- 2026-12-09: training ran at ~1,000-1,500 steps/s instead of ~48-52k. Cause: the laptop's
  BIOS GPU mode set to discrete-only (the 4080 then also renders the Windows desktop, and
  mujoco_warp's many small kernels queue behind DWM; a large matmul still ran normally).
  The same slowness with the code from e001887 ruled out the code. Hybrid mode restored the
  speed. O4 on the measured robot: stays up, barely walks forward (see Work in flight).
- 2026-12-09 evening: GitHub's `ppo-tuning` had a colleague's commit (455c1cb), so the
  local phase R commit was rebased onto it (`git rebase --autostash`). Afterwards the
  colleague's three files (deploy/supermimic.py, sim2sim_supermimic.py,
  test_supermimic_deploy.py) were back at their 38766ab versions in both the working tree
  and the index. A floor_compare implementer from the session before /clear was still
  working in the tree at the time, and the cause was not found. The files were restored
  from HEAD (identical blobs checked first) and their tests pass. After any rebase or pull,
  compare the tree with HEAD before committing. GitHub Desktop has this WSL repo open: it
  fetches on its own and pushed 97483de and 7811bee within minutes.
- 2026-12-09 evening: native Windows training set up in
  `C:\Users\mainj\miniconda3\envs\mujoco`. mujoco went from 4.0.1 to 3.11.0 and torch
  from +cpu to +cu132, and mjlab 1.6.0, mujoco-warp 3.11.0, rsl-rl-lib 5.4.2 and the repo
  (editable, Windows clone) were added. Smoke tests pass on CUDA. Speed is 16.8k steps/s
  against WSL's 48k. Guide: `docs/windows_transfer.md`.
