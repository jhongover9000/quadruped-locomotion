# Astra SuperMimic retrain: training plan

2026-12-08 · Luca Macesanu · branch `supermimic-astra-pace` · updated the same evening after the robot side's
review (`astra_robot_side/RETRAIN_CHECKLIST_FOR_LUCA.md` on `astra-robot-side`)

## Summary

We train a new SuperMimic motion-tracking policy for Astra **from scratch**, on Astra's own trot
clips only, with the actuator model identified by PACE on 8 Dec 2026. The goal is a policy that
really steps on the robot: the current `supermimic_astra_50k` stands well but marches in place.

| Decision | Choice | Reason |
| --- | --- | --- |
| Starting point | From scratch, no prior checkpoint | The earlier job had a hip flexion issue, and it trained on dog clips that push the hips to the hard stop |
| Motion data | Astra clips only: 130 trot clips (the robot's IK trot, confirmed as the reference gait) + corrected hold-still | Dog motion capture does not fit Astra's hip range |
| Actuator model | Rigid PD with PACE-fitted armature, damping and friction per joint type | 2.5–4.5× lower tracking error than the current model on held-out hardware runs |
| Deploy interface | Unchanged from 50k | The robot-side server runs it without changes |
| Machine | Lab workstation, RTX PRO 6000 (96 GB) | Smoke test: 11 iterations/s with 1024 environments |

Code: branch `supermimic-astra-pace` (= `ppo-tuning` + `pace-sysid`). Environment: conda `astra-sm`
(torch 2.11 + CUDA 12.8, mjlab 1.6.0).

## What we know from hardware

**supermimic_astra_50k on the robot (7 Dec, robot side):**

- Hold-still passed 30 s at 100 %: roll +0.4°, pitch +1.1°, peak torque 7 / 4 / 12 N m (hip / thigh / knee).
- `stand_006` passed; inference on the Pi: median 7.6 ms, p99 15 ms.
- In simulation on Astra's trot clips it stands but does not step: feet lift ≤ 3 mm, a forward clip moves
  0.01 m instead of 0.51 m, a turn reaches 53° instead of 102°.
- The hip splay seen later came from the 75k/100k fine-tunes, not from 50k: the old hold-still clip had the
  measured standing hip offsets (−1.8 / −4.4 / +1.2 / +3.6°) while the trot clips keep the hips at about 0
  (robot side, `ANSWERS_75K.md`). Fixed by the corrected hold-still below.

**PACE actuator identification (8 Dec):** 12 runs, one leg hanging over a table edge, chirp 0.1–8 Hz
at the policy gains (kp 50/50/80, kd 2/2/3.2). Fitted on one full run per leg
(`scripts/fit_pace.py`), scored on the 8 runs not used in the fit (`scripts/eval_pace.py`,
`scripts/eval_sea.py`):

| Model (mean joint RMS error on held-out runs) | Hip | Thigh | Knee |
| --- | --- | --- | --- |
| PACE fit (used for training) | 0.31° | 0.24° | 0.48° |
| Robot side's series-elastic model, drop-test values, PACE friction | 0.56° | 0.42° | 0.63° |
| Previous simulator model | 0.78° | 1.22° | 1.32° |

- The four legs agree: one value per joint type is enough.
- The knee is friction-dominated (2.3–3.0 N m) with stick-slip: on slow small swings it stops about
  2.5° short of the target. Static friction above sliding friction is not in any model; it sets the
  knee's 0.5° floor.
- Delay between the logged command and the motion is about 0 (fit: −3.4 ms, i.e. the log stamp is a
  few ms late). The policy-to-command delay (inference ~8 ms) is not seen by PACE and must be
  randomized separately.
- Fit results: `pace_fit_2026-12-08_wide/` (outside the repo, next to it).

## Robot model in simulation

Generated SuperMimic spec: `third_party/supermimic/src/supermimic/robots/astra.py`, from
`configs/robots/astra.yaml` via `python scripts/import_robot.py --sync astra`. Do not edit the
generated file.

| Item | Value | Status |
| --- | --- | --- |
| PD gains | kp 50 / 50 / 80 N m/rad, kd 2 / 2 / 3.2 N m s/rad | in place |
| Torque cap | 30 N m | in place |
| Armature | 0.014 / 0.012 / 0.001 kg m² (PACE) | in place |
| Joint friction | 0.75 / 0.42 / 2.5 N m (PACE) | in place |
| Viscous damping | 0.1 / 0.14 / 0 N m s/rad (PACE) | in place |
| Action delay | 0–20 ms (0–4 physics steps) per episode, a world-model input | **added** (`supermimic.action_delay_substeps`) |
| Knee friction range | 1.5–3.5 N m per knee and episode, a world-model input | **added** (`supermimic.joint_friction`) |
| Compliance under load | kp ×0.85–1.1, kd ×0.85–1.15, armature ×0.7–1.4 per episode, not observed | **added** (`supermimic.kp_scale`, `kd_scale`, `armature_scale`) |
| Torque–speed line | 250 · (1 − \|ω\| / 26.4) N m, 8S battery | **added** for v3 (`supermimic.torque_speed`): the force range of each position actuator follows ω at every physics step |
| Power limit | 0.85 · 500 / 500 / 900 W while motoring (τ·ω > 0) | **added** for v3 (same) |
| Ground friction | 0.3–2.5 | **changed** from 0.3–1.0 |
| Encoder bias | ±0.02 rad per joint | in place |
| Observation noise | SuperMimic paper Table A.1 | in place |
| Reset noise | trunk 0–10 mm above the reference (feet start up to 10 mm high); joint offsets ±0.1 rad | **added** (`supermimic.reset_root_z`) |
| Hip range | joint-limit penalty from ±22°; MJCF range ±26° matches the hard stop | **added** (`supermimic.soft_joint_limit_factor: 0.846`) |
| Start state | episodes start on reference frames; the hold-still clip starts at the real stance | default `init_state` (HOME) unchanged |
| Mass | measured value | **waiting**: robot side is weighing the robot (model: 17 kg, with mass randomization) |

The delay and the four knee frictions widen the world model's randomization input from 16 to 21,
which is fine when training from scratch. The policy's inputs do not change.

## Motion data

Library: `third_party/supermimic/data/npz/astra/` (gitignored; built from the robot side's branch
`astra-robot-side` and its release `astra-data-2026-12-08`).

| Type | Clips | Seconds |
| --- | --- | --- |
| avanti (forward) | 35 | 168 |
| curva (forward with turning) | 33 | 219 |
| gira (turn in place) | 30 | 125 |
| indietro (backward) | 14 | 56 |
| destra / sinistra (sideways) | 13 / 4 | 50 / 16 |
| diagonale | 1 | 4 |
| synthetic_hold_still (corrected) | 1 | 10 |

- The trot clips are the real robot running the robot side's IK trot generator, recorded at 50 fps from
  its encoders and IMU; trunk x/y from leg odometry. Hips stay within ±10°, joint speed ≤ 4 rad/s.
- Manifest: `python scripts/astra_clip_manifest.py third_party/supermimic/data/npz/astra --index <indice_clip.json>`.
  Every 10th clip of each type is `holdout` (11 clips), the rest `train` (120).
- Weight 2 for turn-in-place clips and forward clips slower than the forward median (49 clips); weight 1 for the rest.
- Hold-still, corrected: hips 0, thigh 0.680 rad, calf −1.240 rad, trunk 0.442 m, zero velocities, 10 s at
  50 fps, every body placed by forward kinematics of the Astra model. The earlier files (ours and the one on
  `hardware-interface`) had every leg body at the origin; the first full run went NaN at about 900
  iterations with it, and the runs with the corrected file did not.
- Excluded: all dog motion capture, including `stand_006` (a Labrador clip).
- Known limits: sideways distances ±30 %; stance feet slip 13 mm median (series elasticity, soft feet).

## Training setup

**Network** (SuperMimic default, unchanged; SiLU MLPs):

| Part | Shape | Runs on the robot |
| --- | --- | --- |
| Goal encoder | goal 340 (10 future frames × 34) → 2048 → 1024 → 512 → 256 → latent 32 | yes |
| Decoder | latent 32 + obs history 420 (10 steps × 42) → 2048 → 1024 → 512 → 256 → 12 actions | yes |
| World model | state 37 + action 12 + randomization 21 → 2048 × 3 → 36 | no |
| Critic | 398 → 256 → 128 → 1 | no |

Action → target: q0 + action × scale (0.15 rad hip/thigh, 0.094 rad knee), 50 Hz control, 5 ms physics step.

**Steps** (1–3 done):

1. State scales calibrated on the Astra library (`supermimic:` in `configs/robots/astra.yaml`).
2. Items above added and re-synced; smoke tests pass (xi 21, no NaN).
3. Full run, 4096 environments, 50k iterations:

```bash
conda activate astra-sm
cd quadruped-locomotion
python scripts/train.py --algo supermimic --robot astra --seed 0 \
    --num-envs 4096 --max-iterations 50000 \
    --run-dir outputs/supermimic/motion_tracking/astra_v3_s0
# after an interruption:
python scripts/train.py --continue-run outputs/supermimic/motion_tracking/astra_v3_s0
```

**Runs (8 Dec):**

| Run | Setup | Status |
| --- | --- | --- |
| `astra_pace_scratch_s0` | PACE actuator, no delay or knee friction, old hold-still | NaN at ~900 iterations; discarded |
| `astra_pace_dr_s0` | + delay, knee friction, ground 0.3–2.5 | stopped early to add the checklist items |
| `astra_v2_s0`, `astra_v2_s1` | everything in the table except the torque–speed and power limits | running |
| `astra_v3_*` | v2 + torque–speed and power limits | next |

**Compute:** at 4096 environments one run uses 14.4 GB; two runs share the GPU at 3.7 it/s each
(about 3.75 h for 50k iterations). More environments would only slow each run: the GPU is at ~93 %.
The torque–speed limit costs some simulation time (1024-env smoke test: 2.9 it/s with two runs alongside).

## Checks during training and simulation evaluation

**While training** (`python scripts/plot_training.py <run>`):

- World-model 8-step error falls well below 0.1 (smoke test: 0.005 by 3000 iterations).
- Imagined survival to the 32-step horizon approaches 1.
- Episode length grows. Training return is not a stepping signal: standing alone scores about 0.7.

**Step check at 20–30k iterations:** on the trot clips in simulation, the feet lift more than
15–20 mm and the trunk travels as in the clip. If not, stop and revisit the data and rewards rather
than training longer.

**Static probe** (robot side): a perfect stand at the hold pose, zero velocities, hold-still goal must give
|hip action| < 2° on every leg. If either check fails, stop and tell the robot side.

**Simulation evaluation before hardware** (`python scripts/evaluate.py <run>`): randomization on,
20 ms action delay, 10 seeds.

- Per clip (all trot clips, hold-still): survival; joint RMSE; trunk height error; final displacement
  and yaw against the clip; peak torque and speed per joint; hip range; maximum foot lift.
- Flags: hips beyond ±22°, torque above 25 N m.
- Three tests run the way the robot is run:
  1. start from the standing pose and hold still for 10 s;
  2. chain: hold 3 s → turn in place → hold 3 s → forward → hold 3 s → sideways → hold;
  3. hold still with two 0.3 m/s pushes, one lateral and one forward.
- Regression: hold-still at least as good as 50k.
- The robot side re-runs the same clips in its own model; no hardware try unless the feet really lift
  and the trunk travels.

## Deliverables, hardware tests and later stages

**Deliverables to the robot side:**

1. Actor-only ONNX, `policy_spec.json`, 64 test vectors (`obs_hist`, `goal`, `action`), and the clip
   `.npz` files exactly as used.
2. A note on any interface change (obs/goal layout, scales, q0, action scale, gains, effort limit, dt);
   the target is none.
3. Training summary: iterations, `num_envs`, GPU hours, clip list with weights, every sim-to-real item
   with on/off and range, actuator values.
4. Suggested first hardware clips, in order (robot side's plan: turn in place, forward, sideways).

**On the robot** (robot side runs it; same mode as on 7 Dec: standing start, shadow, 25 %, 50 %, 100 %):

1. hold-still → 2. turn in place → 3. forward → 4. sideways → 5. chained sequence; each only after the
   previous passes.
- Pass: finishes standing; tilt under 10°; knee torque ≤ 20–25 N m; hips within ±22°; feet really lift.
- Safety on the robot: 30 N m cap; sit if a joint stays above 27 N m for 0.5 s, tilt exceeds 20°, or
  the network is late 3 times in a row; hip targets clamped at ±22°; STOP from the phone.

**Later stages, once imitation walks on hardware:**

1. Style + velocity command: the clips as an AMP-style prior (`configs/experiments/astra_K_amp.yaml`),
   commands forward 0–0.25 m/s, sideways 0–0.15 m/s, turn 0–0.5 rad/s.
2. Speed and robustness: 0.25 → 0.3 → 0.4 m/s, each after hardware validation; pushes, soft ground,
   uneven load.
3. Every stage: hardware black boxes → refit the actuator model (PACE) → retrain.

## Open items

| Item | Owner |
| --- | --- |
| Robot mass after weighing | robot side (Matteo) |
| Check the model against the 7 Dec trot black boxes (release `astra-data-2026-12-08`) | Luca |
| Step check and static probe on v2 at 20–30k; start v3 | done: v6 20k is the candidate, see `astra_v6_handoff.md` |
| Clip start on the robot (from v6 hold-still or stand mode) and start-of-clip torque | robot side to decide (`astra_v6_handoff.md`) |
| Static friction (stick-slip) on the knee, not modeled | later |
