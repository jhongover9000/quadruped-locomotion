# Astra – SuperMimic retrain request (Astra data only)

Dec 8, 2026 · Matteo · live version: https://claude.ai/artifact/SeEK1UaQVJqdBo7u18kwRR

## Summary

We ask for a new SuperMimic training run on **Astra data only**: our own trot clips, standing and hold-still, with no dog clips. The robot model must match what we measured on hardware. The aim is a policy that really steps on Astra. Then, in a second fine-tune, we want our clips to become a style prior for a faster, smoother gait driven by velocity commands.

Everything below comes from tests already run on the real robot: hold-still at 100 % on 7 Dec, and PACE actuator identification on 8 Dec (12 of 12 runs). The code is in this folder (`astra_robot_side/`). The PACE data are in the separate zip `astra_pace_data_2026-12-08.zip`.

## What we tested and learned

| Test | Date | Result | What it means for training |
| --- | --- | --- | --- |
| `supermimic_astra_50k` hold-still on hardware, shadow then 25/50/100 % | 7 Dec | Passed 30 s at 100 %; roll +0.4°, pitch +1.1°; peak torque 7 / 4 / 12 N m (hip/thigh/knee); came back to our stand twice | The deploy interface and gains work on the robot; standing is solved |
| `stand_006` on hardware | 7 Dec | Passed | Same |
| Inference timing on the Pi | 7 Dec | Median 7.6 ms, p99 15 ms; 8 late steps, never consecutive | The same network size is fine |
| Sim screening of 50k on our 130 trot clips | 7 Dec | Stands but **does not step**: feet lift ≤ 3 mm | The 50k network has not learned Astra stepping |
| Sim screening: idle_004, star_walk, zig_walk (also 3× slower) | 7 Dec | Hips reach +19°, up to the J1 hard stop | Dog clips do not fit Astra's hip range |
| PACE actuator identification, one leg free on a table | 8 Dec | 12 of 12 runs, no flags; ~132 rows/s; peak 7.8 N m; trunk moved ≤ 0.3° | See the PACE findings below |

**PACE findings** (policy gains kp 50/50/80, kd 2/2/3.2):

- **The 4 legs behave the same:** gain spread ~0.02 per joint type, so one model per joint type is enough.
- **Bandwidth is about 4–5 Hz.** Below 2 Hz the lag is a nearly constant ~50 ms, most of it from kd/kp = 40 ms. At a trot of about 2 Hz the joints lag ~35° in phase.
- **The knee is spring- and damper-dominated:** its lag saturates near 80° at 8 Hz. **Hip and thigh are inertia-dominated:** about 120° at 8 Hz.
- **Losses depend on amplitude:** at ±4° the hip and knee track only 0.81–0.89 even at 0.5 Hz, against 0.92–0.95 at full amplitude. Friction and backlash matter for small motions.
- **The hanging leg sags about 1.5° at the hip.**

Full table and script: `PACE_RESULTS.md` and `pace_quicklook.py`.

## What to train

**Data: Astra clips only.**

- Our 130 trot clips from `astra_trot_clips_2026-12-07.zip`: forward, sideways, turn in place, curves.
- `stand_006` and hold-still (standing in our pose: hip 0°, thigh 44°, knee −72°, trunk about 0.43 m).
- **No dog clips.** They push the hips beyond Astra's range.
- Please weight turn-in-place and slow forward clips up. Those are the first ones we will run on hardware.

**Starting point: proposal, to decide together.**

- **Our proposal: fine-tune from the latest checkpoint.** That is the 100k from the fine-tune running now, or `ckpt_0075000` if it is not ready.
  - It already stands well on hardware and has a general motion decoder.
  - It costs a fraction of the GPU hours.
  - It works only if the interface stays as in 50k (see below). The changes are clips, actuator model, reset noise and mass, which a fine-tune can absorb.
- **Step check at 20–30k iterations.** In sim with our actuator model, the feet must lift by more than 15–20 mm and the trunk must travel as in the clip. If not, the checkpoint is stuck in "stand, don't step", and we restart from scratch on Astra data only.
- **From scratch is required only if the interface changes.** For example, stage 2 with the v1 observation and velocity commands: the network inputs change, so the checkpoint cannot be reused as it is.
- **Open question for you:** do you agree, or do you expect a from-scratch run on Astra-only data to step more reliably? Please tell us which you choose and why.

**Interface:** keep it exactly as in `supermimic_astra_50k`, so our server runs it without changes:

- same observation and goal layout, history length, action scale, q0 and dt;
- the same PD gains: kp 50/50/80, kd 2/2/3.2;
- an effort limit of 30 N m;
- actor-only ONNX that runs on numpy in our server.

If anything must change, list it explicitly.

## Robot model and sim-to-real requirements

The biggest gap we see is the actuators. On the real robot the joints are slower and softer than an ideal position actuator.

| Item | What we ask | Where the numbers are |
| --- | --- | --- |
| Actuator dynamics | Fit inertia, damping, friction and delay per joint type from the PACE data, or use our `AstraSEA` series-elastic model | `astra_pace_data_2026-12-08.zip`; `sea/` |
| Observation | Joint angle and velocity from the motor side (the encoder is before the elasticity) | `sea/README.md` |
| Action delay | Randomize 0–20 ms on top of the PD lag | PACE: ~50 ms total below 2 Hz |
| Torque–speed | 250 · (1 − \|w\| / 26.4) N m, 8S battery (not 24 V) | `sea/` |
| Power limit | 0.85 · 500 / 500 / 900 W (hip/thigh/knee) while motoring | `sea/` |
| Torque cap | 30 N m | |
| Knee friction | A range of 1.5–3.5 N m, not a fixed value | measured on 6 Dec; PACE confirms amplitude-dependent losses |
| Reset noise | Foot height 0–10 mm, plus joint offsets | your proposal: yes, please |
| Start state | Start from our standing pose; uneven load between the feet at start | |
| Ground | Soft ground and foot friction 0.3–2.5, as you already have | |
| Mass | The real mass, after we weigh the robot | coming soon |
| Hip range | Penalize targets beyond ±22°; the hard stop is ±26° | our server clamps at ±22° |

## Deliverables and sim evaluation before hardware

**Deliverables:**

1. **Deploy files:**
   - the actor ONNX, `policy_spec.json` and 64 test vectors (`obs_hist`, `goal`, `action`);
   - the clip `.npz` files exactly as used in training.
2. **A note on every change** to the interface: obs/goal layout, scales, q0, action scale, gains, effort limit, dt.
3. **Training summary:**
   - starting checkpoint, iterations, `num_envs`, GPU hours;
   - the clip list with sampling weights;
   - every sim-to-real item above, marked on/off with its range;
   - the actuator model used and its fitted values per joint type.
4. **Your suggested first hardware clips, in order.** Our plan: turn in place, then forward, then sideways.

**Sim evaluation:** DR on, a 20 ms action delay, 10 seeds.

- **Per clip** (all of ours, plus `stand_006` and hold-still):
  - survival;
  - joint RMSE, trunk height error, final displacement and yaw against the clip;
  - peak torque and velocity per joint, hip range, maximum foot lift in mm;
  - a flag if the hips go beyond ±22° or the torque goes above 25 N m.
- **Three tests the way we run it on the robot:**
  1. start from our standing pose and hold still for 10 s;
  2. chaining: hold 3 s → turn in place → hold 3 s → forward → hold 3 s → sideways → hold;
  3. hold-still with two 0.3 m/s pushes, one lateral and one forward.
- **Regression:** hold-still and `stand_006` at least as good as 50k.

We re-run the same clips in our own model before the robot. If the feet do not really lift and the trunk does not travel, we do not try it on hardware.

## Hardware test, next stages and hard limits

**On the robot** we use the same mode as on 7 Dec. It starts standing in our pose, then runs in shadow, then at 25 %, 50 % and 100 %.

- **Safety:**
  - a 30 N m cap;
  - the robot sits if a joint stays above 27 N m for 0.5 s, if the tilt exceeds 20°, or if the network is late 3 times in a row;
  - hip targets are clamped to ±22°;
  - STOP from the phone.
- **Order** (each step only if the previous one passed):
  1. hold-still and `stand_006`;
  2. turn in place;
  3. forward;
  4. sideways;
  5. the chained sequence.
- **A step passes when:**
  - it finishes standing;
  - tilt stays under 10°;
  - knee torque stays at most 20–25 N m;
  - the hips stay inside ±22°;
  - the feet really lift.

We send the black boxes after each session.

**Next stages, once imitation walks on hardware:**

1. **Style + command.** A new fine-tune from the walking network:
   - our clips become a style prior with an AMP-style discriminator (you have `astra_K_amp.yaml`), plus a velocity-command reward;
   - commands change while walking: forward 0–0.25 m/s, sideways 0–0.15 m/s, turn 0–0.5 rad/s;
   - smoothness and energy terms, with free step timing;
   - the same observation as v1 if possible, so our GUI joystick drives it.
2. **Speed and robustness.**
   - Command range 0.25 → 0.3 → 0.4 m/s, each step only after hardware validation.
   - Pushes, soft ground and uneven load, with recovery steps.
   - New fast clips from our IK trot generator in sim.
3. **The loop for every stage:** we run it on the robot and send black boxes, then you refit the actuator model and retrain.

We want it to be visible that this is a policy and not our trajectory: curves and speed changes while walking, a recovery step after a push, and a step rhythm that changes with speed.

| Hard limit | Value | Note |
| --- | --- | --- |
| Hip (J1) range | ±26° hard stop | clamped at ±22° |
| Torque | 30 N m | our trot already uses 20–25 N m at the knee |
| Joint speed | 26.4 rad/s no-load (8S) | |
| Power | 500 / 500 / 900 W | hip / thigh / knee |
| Knee friction | 1.5–3.5 N m | |

Going faster than these limits needs mechanical changes, not more training.
