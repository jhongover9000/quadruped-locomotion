# Astra v6 handoff

2026-12-09 · Luca Macesanu · branch `supermimic-astra-pace`. This follows
`astra_supermimic_pace_retrain.md` (the plan) and `astra_step_check.md` (how to run the checks).

**Correction (9 Dec, afternoon).** The first version of this doc said that v6 fails hold-still above 10 ms of
delay and that the knee hits the 30 N·m cap. Both came from a simulator bug at the start of each episode, not
from the policy. The bug is fixed in `68b2a92` and the checks were re-run with 32 seeds; the numbers below are
the new ones. The stand/move split proposed earlier is no longer needed for hold-still.

## Summary

v6 at iteration 20k is the candidate for the robot. In simulation, with randomization and 5–25 ms command delay:

- It walks all 131 clips without a fall.
- Foot lift is 31 mm, trunk travel 0.96–0.97 of the clip, turn 0.99–1.01 of the clip, and hips at most 12°.
- It holds still: 1.3–2.6 mm foot lift from a clean start at 10–20 ms delay. After a random start it takes
  one recovery step, then stands at about 3 mm.
- Torque stays at or below 25 N·m once the robot has settled. In the first 0.5 s of the 9 clips that start
  mid-motion, it can reach the 30 N·m cap.

The policy is on Hugging Face: `lair-nyu/astra-supermimic-v6-20k`. It is private; ask Luca for access. It
contains the ONNX, `policy_spec.json`, test vectors, the clips, the simulation checks, the checkpoint, and a
README. Its README and `eval/` files were updated with the post-fix checks below (9 Dec).

An interactive viewer shows the policy on 10 clips under three conditions, with the robot's meshes and the
reference as a ghost. It is a claude.ai artifact; ask Luca for the link.

## The start-of-episode bug

`Entity.reset` sets the joint position targets to 0 rad. Right after the reset, the scene writes the targets
once more, and that write fills the command delay queue. So with a lag of n physics steps, each episode's first
commands were "all joints at 0 rad", which means straight legs.

- **Effect:** a leg kick of up to about 100 mm and a 30 N·m spike in the first 0.3 s.
- **Why the checks failed:** the step check takes the maximum over the clip, so it counted the kick as
  stamping (hold-still 82 mm at 20 ms) and as a torque peak.
- **Fix:** the motion command now sets the targets to the pose it writes (`commands.py`). On the robot, the
  queue holds the stand pose, as it now does in simulation.
- **Step check:** it now also reports foot lift, peak torque, and the share of steps above 25 N·m from 0.5 s
  onward, so the response to the start is kept apart.
- **Training:** v6, v7 and the standing-only run trained with the kick at every episode start (v2–v5 had no
  delay, so no kick). It is a 0.3 s disturbance per 10 s episode, and v6 handles it, but v7 and the
  standing-only run were re-run with the fix (below).

## What changed since the plan

| Run | Change | Result |
|---|---|---|
| v2 | The plan's setup | Steps, but hips at 20–26° and static probe 6–9° (hip splay) |
| v4 | Hip splay fix from `HIP_SPLAY_REVIEW.md`: joint and hip tracking, hip-target penalty beyond 22°, foot-contact term; torque–speed limit every physics step; kp, kd and armature scales | Hips ≈ 10°, hold-still hips < 2° |
| v5 | Delay range 5–25 ms (from the 7 Dec black boxes) | Same as v4: see the next row |
| — | **Bug:** the motion command's robot reset put the per-episode delay back to 0, so v2–v5 never trained with delay. Fixed in `97816b4`. | Kamil's earlier SuperMimic runs probably had the same bug, if they used delay through the same command |
| v6 | First run with real delay (5–25 ms), otherwise v5 | The candidate (results below) |
| — | **Bug:** the delay queue started each episode at 0 rad (above). Fixed in `68b2a92`. | Hold-still and torque checks re-run |

## v6 results (iteration 20k, after the fix)

All 131 clips. Randomized columns use 32 seeds per clip, with randomization, observation noise and reset noise
on (the robot side's protocol).

| Check | Clean | Randomized, 10 ms | Randomized, 15 ms | Randomized, 20 ms | Pass mark |
|---|---|---|---|---|---|
| Trot survival | 1.000 | 1.000 | 1.000 | 1.000 | — |
| Foot lift, median clip (reference 55 mm) | 25.8 mm | 31.5 mm | 31.3 mm | 31.0 mm | > 15 mm |
| Travel / clip | 1.00 | 0.96 | 0.96 | 0.97 | > 0.5 |
| Turn / clip | 0.98 | 0.99 | 1.00 | 1.01 | reported |
| Max \|hip\| | 10.5° | 12.0° | 11.8° | 12.0° | ≤ 22° |
| Hold-still, clean start (no reset noise) | 5.1 mm | 2.6 mm | 1.5 mm | 1.3 mm | < 10 mm |
| Hold-still, random start, whole clip | — | 15.7 mm | 16.7 mm | 16.0 mm | < 10 mm |
| Hold-still, random start, from 0.5 s onward | — | 3.1 mm | 2.7 mm | 2.8 mm | < 10 mm |
| Static hip probe, clean start | 1.37° | 1.57° | — | 1.57° | < 2° |

Notes on the table:

- **Before the fix**, hold-still from a clean start read 9.8 mm at 10 ms, 38 mm at 15 ms and 82 mm at 20 ms.
- **Random start:** the reset noise includes joint offsets of ±0.1 rad and trunk speeds up to 0.35 m/s. The
  robot takes one recovery step in the first 0.5 s, then stands still. Starting from the robot's stand mode is
  close to a clean start.
- **Static probe:** it reads 2.6–2.9° with reset noise, because it is then taken on a perturbed first frame.
  From a clean start it reads at most 1.57°, a pass.

The 50k checkpoint has not been re-checked after the fix. 20k remains the pick.

## Torque

| | Clean | Randomized, 10 ms | Randomized, 15 ms | Randomized, 20 ms |
|---|---|---|---|---|
| Peak, from 0.5 s onward | 20.0 N·m | 25.7 N·m | 25.2 N·m | 26.2 N·m |
| Clips whose worst seed exceeds 25 N·m, from 0.5 s onward | 0 / 130 | 2 / 130 | 1 / 130 | 3 / 130 |
| Steps above 25 N·m, from 0.5 s onward | 0 | under 0.005% | under 0.005% | under 0.005% |

- **Once settled:** torque is within the plan's "knee torque ≤ 20–25 N m" pass mark, with rare excursions to
  about 26 N·m. The earlier finding of knee spikes at the 30 N·m cap in 0.1% of steps was the start-up kick.
- **The first 0.5 s:** 9 of 130 clips reach 26–30 N·m there, even without randomization. These clips start
  mid-motion: their first frame has joint speeds of 1.5–2.9 rad/s, while the median clip starts at 0.07 rad/s.
  In simulation, the robot is placed in that moving state.
- **On the robot:** each clip starts from standing, so this case does not arise as such. However, the policy
  then has to catch up with a clip that is already moving. **Suggestion:** for the first hardware tests, pick
  clips whose first frame is near rest (list below), or let the robot side blend in over about 1 s.

## Starting a clip on the robot

The trot clips do not start exactly at the hold-still pose. The largest joint difference at the first frame has
a median of 0.12 rad (7°) and a maximum of 0.25 rad (14°); the last frame is about the same.

v6 can stand on its own: it plays the hold-still clip between trot clips. A clip can therefore start either
way:

1. **From v6's hold-still**, by switching the goal from the hold-still clip to the trot clip.
2. **From stand mode**, by moving to the clip's first-frame pose over about 1 s before v6 takes over.

At a controller switch, fill the history buffer with the current reading, as at start-up (`policy_spec.json`:
"every step of the history is the first reading, last_action 0").

## Re-runs with the fix (9 Dec, in progress)

| Run | What | Command |
|---|---|---|
| `astra_v7fix_s0` | v6, plus a knee-torque penalty above 25 N·m (`supermimic.torque_penalty`), plus hold-still sampled 50× more often (`manifest_v7.csv`: the same manifest with weight 50 on `synthetic_hold_still`) | `python scripts/train.py --algo supermimic --robot astra --num-envs 4096 --max-iterations 50000 --run-dir outputs/supermimic/motion_tracking/astra_v7fix_s0 --set motions.manifest=<abs path>/manifest_v7.csv` |
| `astra_standfix_s0` | Standing only: the hold-still clip, with full randomization and 5–25 ms delay (and the torque penalty) | `... --max-iterations 20000 --run-dir outputs/supermimic/motion_tracking/astra_standfix_s0 --set "motions.clips=[synthetic_hold_still]"` |

- **Superseded runs:** `astra_v7_s0` and `astra_stand_s0` trained with the start-up kick. They are kept only
  for comparison.
- **Compiler fix:** the first attempts at both runs died with "CUDA error: illegal memory access" after
  400–3000 iterations. The new analytic torque function was inside the compiled imagination step, so it is now
  excluded from `torch.compile` (`d17c952`).
- **Note:** `--set` keys are relative to the task config (`motions.clips`, not `task.motions.clips`).

With v6 now passing hold-still and the torque checks, v7 is an improvement attempt, not a requirement. If it
does not beat v6 on the step check, v6 at 20k stays the candidate.

## Suggested first hardware clips

These follow the plan's order: hold-still, then turn in place, forward, sideways. Prefer clips whose first
frame is near rest (largest joint speed under 0.5 rad/s). `eval_per_clip_*.csv` and the clips' `joint_vel[0]`
show which these are.

- Turn in place: `astra_trot_gira_*`
- Forward: `astra_trot_avanti_*`
- Sideways: `astra_trot_destra_*` and `astra_trot_sinistra_*`

Each runs with v6 from standing, in shadow mode, then at 25%, 50% and 100%.
