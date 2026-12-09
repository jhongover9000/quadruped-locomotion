# Astra step check and static hip probe

How to run the simulation checks of `docs/specs/astra_supermimic_pace_retrain.md` on any Astra
SuperMimic checkpoint: the step check (do the feet lift and does the trunk travel), the hold-still
check, the per-clip table, and the robot side's static hip probe.

## Setup

```bash
git clone https://github.com/jhongover9000/quadruped-locomotion.git
cd quadruped-locomotion
git checkout supermimic-astra-pace
conda activate astra-sm        # python 3.12, torch 2.11 + CUDA, mjlab 1.6.0, mujoco-warp 3.11
```

The clip library is not in git. Put the 130 trot clips (`astra_trot_*.npz`, from `astra-robot-side`)
and the corrected `synthetic_hold_still.npz` in `third_party/supermimic/data/npz/astra/`. The
corrected hold-still has hips 0, thigh 0.680 rad, calf −1.240 rad, trunk 0.442 m, 500 frames at
50 fps, and every body placed by forward kinematics of the Astra model. A file whose leg bodies
are all at the origin is the old one: do not use it.

The robot spec must match the checkpoint: run `python scripts/import_robot.py --sync astra` after
any change to `configs/robots/astra.yaml`.

## Run

```bash
# clean: no randomization, no noise, 1 environment per clip (about 30 s on one GPU)
python scripts/astra_step_check.py outputs/supermimic/motion_tracking/astra_v2_s0/ckpt_0014000.pt

# robot-side protocol: randomization and observation noise on, 20 ms delay, 10 seeds per clip
python scripts/astra_step_check.py <ckpt> --dr --delay-substeps 4 --seeds 10

# a subset of clips (regex on the file name)
python scripts/astra_step_check.py <ckpt> --pattern "astra_trot_gira.*|synthetic_hold_still.npz"
```

`--clean-start` (with `--dr`) turns the reset noise off, so every episode starts exactly on the clip:
use it to separate the policy's response to the physics randomization and delay from its recovery
from a perturbed start.

Options: `--npz-dir` (clip folder), `--out` (output folder; default next to the checkpoint),
`--device`. `--delay-substeps` pins the command lag in 5 ms physics steps and needs `--dr`.

Outputs, next to the checkpoint (suffix `_dr` with `--dr`):

- `step_check_<ckpt>.txt`: the summary printed on screen;
- `eval_per_clip_<ckpt>.csv`: one row per clip.

Since 9 Dec (`68b2a92`), the summary and the per-clip table also give foot lift, peak torque, and the share of
steps above 25 N·m from 0.5 s onward (`*_after_0p5s*` columns). The first 0.5 s is the response to the start:
reset noise, or a clip whose first frame is mid-motion. Results from before `68b2a92` with delay include a
start-up leg kick from a simulator bug (see `astra_v6_handoff.md`) and should be re-run.

## What it measures

Every clip is played from its first frame until it ends or the episode terminates (the training
terminations: trunk height and tilt against the reference).

| Column | Meaning |
| --- | --- |
| `survival` | fraction of seeds that reached the end of the clip |
| `foot_lift_mm` | per foot, the highest point of the foot sphere's bottom above the ground; mean over the four feet; median over seeds |
| `ref_foot_lift_mm` | the same on the reference clip, by forward kinematics of its root pose and joint angles |
| `disp_m`, `ref_disp_m` | horizontal trunk travel from start to end, robot (median over seeds) and clip over the same number of frames |
| `yaw_deg`, `ref_yaw_deg` | heading change, robot and clip |
| `max_hip_<leg>_deg` | largest \|hip angle\| over the clip, worst seed |
| `peak_torque_nm` | largest actuator torque, sampled at the last physics step of each 20 ms control step, worst seed |
| `peak_speed_rad_s` | largest joint speed, worst seed |

Summary lines and pass marks:

| Check | Pass |
| --- | --- |
| Step check (trot clips) | median foot lift > 15 mm and median travel ratio > 0.5 on clips that move more than 0.1 m |
| Turn ratio | reported (clips turning more than 20°) |
| Trot clips | max \|hip\| ≤ 22°, peak torque < 25 N m (reported, robot-side acceptance) |
| Hold-still | survives, foot lift < 10 mm, max \|hip\| < 8° |
| Static probe | \|hip action\| < 2° on every leg |

**Static probe:** the environment is reset onto the first frame of the hold-still clip, which places
the robot exactly at the hold pose with zero velocities, fills the observation history with that
state and zero previous actions, and gives the hold-still goal. The probe is the policy's first
action on the hips, times the action scale (0.15 rad), in degrees. With `--dr` the observation noise
is on for the probe as well; use the clean run for the probe.

## Known limits

- Peak torque is sampled once per control step, so short peaks inside the 20 ms are missed.
- Foot lift is the foot sphere's height above flat ground: it includes any foot bounce or slip.
- The chained test (hold → turn → forward → sideways) and the push test are not in this script yet.

## First result (8 Dec, `astra_v2_s0`, 14k iterations, clean)

```
trot clips: survival 1.000
  foot lift: robot 17.2 mm, reference 55.2 mm
  trunk travel / clip travel (n=115): median 0.99
  turn / clip turn (n=39): median 0.61
  max |hip| 26.5 deg (<= 22), peak torque 30.0 N m (< 25)
STEP CHECK: PASS
hold-still: survival 1.00, foot lift 5.2 mm, max |hip| 25.4 deg: FAIL
STATIC PROBE |hip action| deg FR 7.08 FL 5.99 RR 7.30 RL 6.10: FAIL (< 2)
```

The feet lift and the trunk travels, but the hips splay (median max |hip| 20° on trot clips whose
reference hips stay within ±1.5°). The tracking reward barely sees a hip angle: the body-position
term has a 0.15 m width and the joint-limit penalty starts only at ±22°.
