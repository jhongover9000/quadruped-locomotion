# Astra – sim-to-real corrections (Phase 0)

Dec 4, 2026 · Matteo

## How to apply

Apply the corrections below to the `quadruped-locomotion` repository, branch `testdog-training` (checked at commit `b6ec898`, 2 Dec 2026). Every item has an ID, the exact change and the evidence behind it. `configs/astra.yaml` in this package already contains all of them, marked `[C1]`..`[C7]`, `[M5]`.

1. Edit `configs/robots/astra.yaml` as in **Config corrections** (C1–C7), or copy `configs/astra.yaml` from this package.
2. Run `python scripts/import_robot.py --sync astra` so the SuperMimic side follows.
3. Make the code changes in **Model and training changes** (M1–M4) and add the elastic actuator model (M5). Items marked *team decision* need a human OK first.
4. Retrain or fine-tune. Then send the robot side the new `astra.yaml` and the policy file itself: `policies/released/astra/supermimic_motion_tracking.pt` in the repository is a 134-byte Git LFS pointer, not the model.

The evidence comes from Phase 0: 199 real black-box sessions (12 Nov–2 Dec 2026) replayed in the repository's own MJCF (`assets/robots/astra/mjcf/astra.xml`). Nothing here needed the robot to move.

## Config corrections (`configs/robots/astra.yaml`)

`joint_names`, `hardware.sign`, `hardware.offset`, `kp`, `kd` and `torque_limit` were verified on real data and stay as they are.

| ID | Key | Now | Change to | Why |
| --- | --- | --- | --- | --- |
| C1 | `actuator.params.no_load_speed` | 22.6 rad/s | 26.4 rad/s | The battery is 8S, not 24 V: 30–32.6 V at rest, 28.4 V lowest logged. 28 V × 90 KV / 10 = 26.4 rad/s at the joint. Also fix the comment that says 24 V. |
| C2 | `actuator.power_limit_w` (new key) | none | [500, 500, 900] W | The moteus boards run with `servo.max_power_W` 500 on hip and thigh, 900 on knee. At 20 rad/s and 30 Nm a thigh would need 600 W. Needs M1. |
| C3 | `actuator.efficiency` (new key) | none | 0.85 | Electrical to mechanical, used by the power cap in M1. Estimate. |
| C4 | `actuator.continuous_torque` | [5, 5, 5] | [5, 5, 13] | Knee about 13 Nm continuous with the cooling fans fitted on 23 Nov (estimate). Hip and thigh not measured: keep 5. |
| C5 | `domain_randomization.kp_scale` | [0.9, 1.1] | [0.75, 1.1] | In 52 real drops the knees deflect about 25% more than an ideal PD at the same gains. Rigid model only: with the elastic model (M5) keep [0.9, 1.1]. |
| C6 | `domain_randomization.encoder_bias` | 0.015 rad | 0.02 rad | Zeros were set with a spirit level, about 1°. Standing feet differ in height by 6 mm. |
| C7 | `domain_randomization.friction` | [0.3, 1.5] | [0.3, 1.0] | TPU feet on indoor floors; fitted mean 0.63. An earlier real count (20 Nov) travelled 146 mm of 268 mm commanded: low friction matters, high friction does not. |

The gains already map correctly: kp 50/50/80 and kd 2/2/3.2 Nm·s/rad are what the robot sends as kp_scale 0.157/0.157/0.251 and kd_scale 0.279/0.279/0.447 (our units). The PD law itself checks out on the robot (B1).

`torque_limit` stays at 30 Nm because the robot will send `maximum_torque` = 30 with every policy command. Without that cap the moteus reached 37–56 Nm in impacts. `mass_nominal` and `added_base_mass` stay until the robot is weighed.

## Model and training changes

**M1. Power cap in the `dc_motor` actuator** (`src/quadruped_rl/actuators/analytic.py`). After the torque-speed line, when torque and joint velocity have the same sign, clip the torque to the power limit:

    |tau| <= min( tau_line(w),  efficiency * power_limit_w / |w| )

Braking (torque against velocity) keeps the full `torque_limit`. With these numbers the knee is power-limited above about 26 rad/s at 30 Nm, the hip and thigh above about 14 rad/s.

**M2. Start pose and hand-over** (*team decision*). The robot powers up seated with the knees at 0 rad in URDF angles, outside the model's knee range [0.3927, 2.9671]. So a policy never starts from seated. The robot stands up with its own code, then ramps over 2 s to `default_joint_pos` (0, 0.785, −1.571), then hands over. Our usual standing pose (400 mm, body 60 mm forward) is (0, 0.785, −1.27) in your convention. Please randomize the initial joint angles by ±0.3 rad around the default so the hand-over is inside the training distribution.

**M3. Observations, robot side (no change needed in training).** The robot will build them like this:

- `base_ang_vel`: pi3hat gyro, already in the body frame (x forward, y left, z up), converted from deg/s to rad/s.
- `projected_gravity`: from the pi3hat attitude estimate. The pi3hat acceleration has gravity removed, so it cannot be used directly. The attitude lags the gyro by at most 10 ms.
- `joint_pos_rel` and `joint_vel`: from the motor encoders through our calibration, then your `sign`/`offset`. Order FR, FL, RR, RL = moteus 11–13, 21–23, 41–43, 31–33.
- Rate: policy at 50 Hz. The robot's own loop runs every ~7 ms and resends the last target, so `action_delay_steps` [0, 1] covers it.

**M4. Foot shape (optional).** The model uses a sphere of radius 35 mm; the real foot is a TPU disc of Ø70 × 24 mm on a lateral axis. Swapping it for a cylinder changed nothing measurable in the trot replays, so it is low priority.

**M5. Series-elastic actuator** – see the next section and `model/series_elastic_actuator.py`.

## Phase 0 results (conventions and first replays)

| Check | Real data used | Result | Verdict |
| --- | --- | --- | --- |
| A1 Joint convention chain | Standing at 400 mm, 2 Dec | Feet 61 mm behind the hips (60 mm commanded), trunk 397 mm above the feet (400 commanded), foot heights within 6 mm | Pass |
| A2 Signs under motion | Show routine, 2 sessions: roll ±25°, pitch −19/+19°, hips ±26° | Feet stay in one plane within 23 mm (95th percentile). One hip sign flipped: 128–136 mm. IMU roll or pitch flipped: 240–320 mm | Pass |
| A3 IMU | Same sessions | Gyro against the attitude derivative: correlation 0.95, slope 0.91–0.92, lag at most 10 ms, signs correct | Pass |
| B1 PD law | Standing, still, 2 Dec | Effective kp on hip and knee 297–339 Nm/rad, nominal 318 (2000 Nm/rev) | Pass |
| B2 Drops | 52 drops from 3–14 cm, legs held, kp 2000 or 1000 Nm/rev, kd 45–80 (25 Nov) | Knee peak torque 29 Nm in sim (capped at 30) against 39 real; uncapped 38 against 38. Knee deflection 4.4° against 5.5°, body compression 6 against 13 mm | Partial |
| B3 Trot replay | Trots with the same commands and the real feedforward | Joint angles 0.9° RMS apart; the rigid model rolls about twice as much as the robot | Partial |

## Elastic actuator model (M5, fitted from data)

A spring, a damper and a little backlash between each motor and its joint bring the model from 46% to 26% mean error, measured on 26 drops and 127 trots from sessions never used in the fit. The fitted knee stiffness, 249 Nm/rad (0.23°/Nm), matches an independent backlash test on the robot: 0.12–0.28°/Nm.

**Model.** The moteus PD acts on the motor angle th_m, which is what the encoder measures. The joint q receives torque only through the spring:

    tau_m = clip( kp (q_target - th_m) - kd w_m + tau_ff,  +/- tau_max )
    d     = th_m - q
    e     = sign(d) * max(|d| - b/2, 0)
    tau_s = k e + c (w_m - qd)        (damping only while |d| > b/2)
    Jm dw_m/dt = tau_m - tau_s ;   tau_s -> joint

**Fitted values** (CMA-ES on 26 drops and 30 trots from 32 sessions; checked on the other 26 drops and 127 trots from 32 other sessions):

| Parameter | J1 hip | J2 thigh | J3 knee | Suggested randomization |
| --- | --- | --- | --- | --- |
| Spring k (Nm/rad) | 107 | 429 | 249 | ×0.7–1.3 |
| Damper c (Nm·s/rad) | 3.25 | 0.10 | 0.15 | 0.1–4 |
| Backlash b, total (deg) | 1.4 | 1.4 | 1.4 | 0–2 |
| Rotor inertia Jm (kg·m²) | 0.039 | 0.013 | 0.037 | ×0.6–1.5 |
| Joint friction (Nm) | 0.0 | 0.2 | 0.77 | ×1–1.25 |

The hip spring (107 Nm/rad) is much softer than the others; it is what brings the trot roll in line. Treat it as the least certain value until the bench test confirms it.

Foot contact (TPU): stiffness 89 kN/m, damping 1270 N·s/m, friction 0.63, i.e. `solref="-89050 -1269"` on the four foot geoms; randomize the stiffness ×0.5–2.

Three requirements:

- **Physics step 2 ms or less.** At the current 5 ms it goes unstable. 0.25, 1 and 2 ms all give the same result.
- **Observation:** `joint_pos` and `joint_vel` must be the motor state (th_m, w_m), because that is what the encoders measure. The link angle q is not observable on the robot.
- **Rotor inertia** moves out of the joint `armature` (0.015) into Jm.

### Validation: three model versions against the robot

Mean absolute error per drop or trot, on data never used in the fit: 26 drops and 127 trots from 32 test sessions (split by session). Per-sample errors are capped at 200%.

| Measure | As is | Simple corrections (C5, C7, cap) | Corrections + elastic model |
| --- | --- | --- | --- |
| Drops: knee peak torque | 18% | 11% | 10% |
| Drops: thigh peak torque | 13% | 14% | 9% |
| Drops: knee deflection | 25% | 25% | 12% |
| Drops: body compression | 51% | 46% | 36% |
| Trot: knee peak torque | 14% | 13% | 14% |
| Trot: pitch oscillation | 37% | 30% | 22% |
| Trot: roll oscillation | 126% | 100% | 29% |
| Trot: knee torque trace | 81% | 74% | 79% |
| **Mean error** | **46%** | **39%** | **26%** |
| **Closeness to the robot** | **54%** | **61%** | **74%** |

Joint angles stay within 0.8–1.0° RMS in all three. The remaining gaps are body compression in drops and the knee torque trace in the trot; the second is limited by the robot logs, which do not record the feedforward torque sent with each command. C1, C2 and C4 (speed, power, continuous torque) cannot be tested on these logs, which never reach those limits; they matter for jumps.

## Data caveats and open measurements

For anyone using the black-box archive (`astra_blackbox_all_part1–3.zip`):

- **Leg numbering:** moteus legs are 1 = FR, 2 = FL, 3 = RL, 4 = RR. The first archive README said 3 = RR, 4 = RL; that was wrong and is fixed in the re-sent zips.
- **Front hip zeros before 27 Nov:** the robot was rebuilt on 27 Nov. In older sessions the calibration file puts FR_j1 17.6° and FL_j1 23° off. Fix: in the seated power-on pose j1 and j3 are at 0, so subtract the median j1/j3 of the first read-only rows of each session (`tools/bb.py` does this).
- **Not logged:** the feedforward torque and velocity sent with each command (only target position and max torque are). Phase 0 rebuilt the feedforward from measured torque.
- **Distance:** "advanced N cm" in the event log is the robot's plan, not a measurement.
- **Rate:** about 70 rows per second; impact peaks are under-sampled.

Still unmeasured (Phase 1, on the robot):

- [ ] Total mass and centre of mass (scales under each foot)
- [ ] Rotor inertia and joint friction (swing tests, motors off)
- [ ] Hip and knee stiffness at the bench (foot against a stop, torque steps) – confirms M5
- [ ] Step and chirp response at the policy gains (delay, bandwidth)
- [ ] Torque–speed curve and power cutoff at 30 V
- [ ] Real trot distance with a tape measure
- [ ] Foot friction on the test floor (tilted board)
