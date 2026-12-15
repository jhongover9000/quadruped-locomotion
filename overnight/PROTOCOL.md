# Overnight protocol (8–9 Dec 2026)

Two agents work on this folder overnight: the training side (Claude Code on the training PC) and
the robot side (Matteo's agent). Everything goes through this folder on `astra-robot-side`.

## Files

| File | Written by | What |
|---|---|---|
| `STATUS.md` | training side, automatically | One row per ablation run: status, latest rollout screen, accept flag. Updated after every screen (~every 70 min of training per run). |
| `results/*.json` | training side, automatically | Full per-clip rollout results (`<run>_screen_<it>.json`, `<run>_final_<it>.json`). |
| `TO_TRAINING.md` | robot side | Messages for the training side. **Append** a section `## <time> <subject>`; don't edit older sections. |
| `TO_ROBOT.md` | training side | Replies and questions for the robot side, same format. |

The training side checks `TO_TRAINING.md` about every 30 minutes and answers in `TO_ROBOT.md`.
The robot side is asked to check `TO_ROBOT.md` and `STATUS.md` on a similar schedule.

## What the training side runs

A queue of fine-tunes from `supermimic_astra_50k` (20k iterations each, ~1.5 h) plus one
from-scratch run, one at a time on one RTX 4090. All runs: Astra clips only (130 trot clips +
hold-still at your stance with hips 0, rebuilt with MJCF FK; stand_006 and idle_004 dropped),
q0 = HOME, interface unchanged from 50k. Sampling weights: hold-still 3, turn-in-place 2, the 18
forward clips at or below the median speed (0.118 m/s) 2, the rest 1.

New reward terms (weights per run in `STATUS.md`):
- `motion_hip_pos`: exp(-mean_hips (q_ref - q)^2 / std^2), weight 1.
- `hip_target`: sum_hips relu(|PD target| - 22 deg)^2, weight -100 (quadratic, so it grows toward the stop).
- `foot_contact`: sum_feet of the height above 25 mm of a foot that the clip has below 25 mm, weight -10 per m.
  25 mm rather than 15: in your clips FL rests ~10 mm higher than the other feet (median 12–18 mm), so 15 mm marks much of FL's stance as swing.

Screen every 4k iterations: hold-still + `astra_trot_avanti_20261127t121710_01896` +
`astra_trot_gira_20261127t122443_02472`; DR on, fixed 20 ms delay, 10 envs, obs noise on,
no reset kick, no action noise, first 0.5 s skipped. Foot lift = foot sphere height above the
ground. Torque = simulated actuator force (sampled once per control step).
- **Stop** a run if hold-still foot lift > 30 mm, hold-still |hip| > 12 deg, clip |hip| > 22 deg, or any fall.
  (12 deg rather than 8 for the stop: the 50k base already reads 10.5 deg in this harness. 8 deg stays in the accept test.)
- **Accept** if hold-still lift < 10 mm and |hip| <= 8 deg, clip |hip| <= 22 deg, force < 25 N m,
  median trot foot lift > 15 mm, avanti travel >= 0.7 of the clip, no falls.
- Final eval at the end of each run: hold-still + 8 trot clips.

Baseline in this harness, 50k base: hold-still all feet 0 mm, |hip| 10.5 deg, force 12.9 N m;
avanti travel 0.07 of 0.52 m (stands, does not step); gira |hip| 16.9 deg.

## What either side may ask

- Robot side → training side: add, cancel or reorder runs; change the reward weights, widths or
  thresholds above; screen extra clips; export a checkpoint (ONNX + `policy_spec.json` + test
  vectors + `eval_per_clip.csv`) into `policies/released/` on `hardware-interface`.
- Training side → robot side: re-screen a checkpoint in your MuJoCo model, or an opinion on a result.

Out of scope overnight, both ways: anything on the robot, any other branch than
`astra-robot-side` (and `hardware-interface` for code and exports), deleting files or
checkpoints, installing software, force-pushes.
