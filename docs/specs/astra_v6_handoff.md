# Astra v6 handoff and the stand / move split

2026-12-09 · Luca Macesanu · branch `supermimic-astra-pace`. This follows
`astra_supermimic_pace_retrain.md` (the plan) and `astra_step_check.md` (how to run the checks).

## Summary

v6 at iteration 20k is the candidate for the robot.

- It walks all 131 clips under randomization, with 5–25 ms command delay, without a fall.
- Foot lift is 30–56 mm, trunk travel 0.95 of the clip, turn 1.0 of the clip, and hips at most 12°.
- It holds still under randomization up to 10 ms of delay. Beyond that the feet stamp.

We propose to split the two jobs:

- **Standing:** the robot's own stand mode, or a standing-only policy (training now).
- **Moving:** v6, which takes over once a clip starts.

The policy is on Hugging Face: `lair-nyu/astra-supermimic-v6-20k`. It is private; ask Luca for access. It
contains the ONNX, `policy_spec.json`, test vectors, the clips, the simulation checks, the checkpoint, and a
README.

## What changed since the plan

| Run | Change | Result |
|---|---|---|
| v2 | The plan's setup | Steps, but hips at 20–26° and static probe 6–9° (hip splay) |
| v4 | Hip splay fix from `HIP_SPLAY_REVIEW.md`: joint and hip tracking, hip-target penalty beyond 22°, foot-contact term; torque–speed limit every physics step; kp, kd and armature scales | Hips ≈ 10°, hold-still hips < 2°; stamps in hold-still under delay |
| v5 | Delay range 5–25 ms (from the 7 Dec black boxes) | Same as v4: see the next row |
| — | **Bug:** the motion command's robot reset put the per-episode delay back to 0, so v2–v5 never trained with delay. Fixed in `97816b4`. | Kamil's earlier SuperMimic runs probably had the same bug, if they used delay through the same command |
| v6 | First run with real delay (5–25 ms), otherwise v5 | The candidate (results below) |

## v6 results (iteration 20k)

| Check | Clean | Randomized, 10 ms | Randomized, 20 ms | Pass mark |
|---|---|---|---|---|
| Trot survival | 1.000 | 1.000 | 1.000 | — |
| Foot lift (reference 55 mm) | 25.8 mm | 29.5 mm | 56.0 mm | > 15 mm |
| Travel / clip | 1.00 | 0.95 | 0.96 | > 0.5 |
| Max \|hip\| | 10.5° | 11.9° | 12.0° | ≤ 22° |
| Hold-still foot lift (start on the clip) | 5.1 mm | 9.8 mm | 81.7 mm | < 10 mm |
| Peak torque | 30 N·m | 30 N·m | 30 N·m | < 25 N·m |

The 50k checkpoint is about equal. It fails hold-still at 10 ms (11.6 mm), so 20k is the pick.

## Proposal: separate standing from moving

**Why:** standing and walking pull against each other under delay. With a 20 ms lag, the policy's
corrections arrive late, and it rocks into small steps. In walking that is harmless; in hold-still it fails the
check.

The robot side already runs a stand mode, and the 7 Dec sessions started from it. The split needs two parts:

1. **Stand:** the robot's stand mode at the start, between clips and at the end. Alternatively, the
   standing-only SuperMimic policy, if it passes hold-still at 20 ms.
2. **Move:** v6 is started at the first frame of a trot clip from standing, and handed back to stand mode at the
   clip's end.
   - v6 has 10 frames of goal lookahead, so it sees the clip begin.
   - The trot clips do not start exactly at the hold-still pose. The largest joint difference at the first
     frame has a median of 0.12 rad (7°) and a maximum of 0.25 rad (14°). The last frame is about the same.
   - So stand mode should first move to the clip's first-frame pose, about 1 s, before v6 takes over.
   - In simulation, every clip starts on its first frame, which is the case checked.

**Acceptance change:** under this split, the hold-still pass mark (< 10 mm at 20 ms) applies to whichever
controller does the standing, not to v6. v6 is judged on the trot clips with the hardware pass marks in the
plan.

**Hand-off:** at the switch, the history buffer should be filled with the current reading, as at start-up
(`policy_spec.json`: "every step of the history is the first reading, last_action 0").

## Torque

| Joint | Peak under randomization | Share of steps above 25 N·m |
|---|---|---|
| Hip, thigh | ≤ 23 N·m | 0 |
| Knee | 30 N·m (the cap) | about 0.1% |

The knee peaks are brief: about 0.1% of randomized steps. **Question for the robot side:** are brief knee
peaks at the 30 N·m cap acceptable, given the plan's "knee torque ≤ 20–25 N m" pass mark and the safety rule
(sit if above 27 N·m for 0.5 s)? The peaks are far shorter than 0.5 s, so they would not trigger the sit rule.

## Runs in progress (9 Dec)

| Run | What | Command |
|---|---|---|
| `astra_v7_s0` | v6, plus a knee-torque penalty above 25 N·m (`supermimic.torque_penalty`), plus hold-still sampled 50× more often (`manifest_v7.csv`: the same manifest with weight 50 on `synthetic_hold_still`) | `python scripts/train.py --algo supermimic --robot astra --num-envs 4096 --max-iterations 50000 --run-dir outputs/supermimic/motion_tracking/astra_v7_s0 --set motions.manifest=<abs path>/manifest_v7.csv` |
| `astra_stand_s0` | Standing only: the hold-still clip, with full randomization and 5–25 ms delay (and the torque penalty) | `... --max-iterations 20000 --run-dir outputs/supermimic/motion_tracking/astra_stand_s0 --set "motions.clips=[synthetic_hold_still]"` |

The first attempts at both runs died with "CUDA error: illegal memory access" after 400–3000 iterations. The new
analytic torque function was inside the compiled imagination step, so it is now excluded from `torch.compile`.
v7 continued from iteration 3100 without errors.

Note: `--set` keys are relative to the task config (`motions.clips`, not `task.motions.clips`).

## Suggested first hardware clips

These follow the plan's order: hold-still in stand mode, then turn in place, forward, sideways.

- Turn in place: `astra_trot_gira_*`
- Forward: `astra_trot_avanti_*`
- Sideways: `astra_trot_destra_*` and `astra_trot_sinistra_*`

Each runs with v6 from standing, in shadow mode, then at 25%, 50% and 100%.
