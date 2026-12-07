# Astra – policy v1 on the real robot (6 Dec)

Dec 6, 2026 · Matteo

Policy v1 (ppo_rough_astra_v1) now runs on Astra inside our server and **stands at 100% for 30 s on a hard floor**, absorbing small pushes; on a soft foam mattress it falls to the left within 2 s.

(Copy of the shared doc "Astra – policy v1 on the real robot (6 Dec)".)

## Results

The whole chain from your release to the motors is verified on the real robot, and v1 stands on a hard floor at full authority.

- **Runtime.** v1 runs inside our robot server (`astra_policy.py`), 50 Hz, as a numpy MLP built from the ONNX weights. At load it re-checks itself against 64 onnxruntime test vectors (max diff 1.4e-6). Inference on the Pi 4 takes 0.3–0.8 ms; the 150 Hz control loop stays at 6 ms median, 11 ms p99.
- **Conventions cross-checked against your code (hardware-interface b04d661).**
  - Motor → joint: identical to your driver; round trip exact.
  - Joint → motor: matches our server's independent calibration chain within 0.004°.
  - Projected gravity: ours equals R^T[0,0,-1] on 2000 random attitudes, and so does yours after the world_gravity +1 fix.
  - Observation: identical to your ObservationBuilder.
  - Gains: kp/kd on the moteus equal the spec (kp_scale 0.157/0.251, kd_scale 0.052/0.084, config kd 240).
- **On the robot.**
  - Read-only check: seated pose reads thigh +85°, knee −180°, gravity (0, 0, −1). Hip, thigh and gravity directions confirmed by tilting the robot with the legs hanging; the knee direction is confirmed by a 2 Dec standing log (thigh 44°, knee −72°).
  - Hand-held automatic test: all 12 joints move +5° in the expected direction with no cross-talk; a ±5° all-joint wiggle tracks within 3.9°.
  - Ground test, hard floor: shadow 20 s, then 25%, 50%, and 100% for 30 s with zero command. The body stays within roll −1.4…−0.3° and pitch +0.3…+1.1°. Two small pushes were absorbed without stepping.
- **Safety in place.** Tilt over 20° on the ground (30° hand-held) makes the robot sit; STOP from the phone does the same. The server accepts only policy commands, STOP, kill and disarm while the policy runs, and a velocity command expires after 0.5 s.

## Test log (6 Dec, local time EST)

See README.md, "Sessions".

## Findings

### 1. Knee friction is real: 2–3 N m, as in your URDF (2.0), not the 0.77 of our Phase 0 fit

In the 18:01 test each joint is held at +5° and again after returning. Gravity pushes the same way in both holds and friction opposes the motion, so friction = (T_up − T_down)/2 and load = (T_up + T_down)/2 (motor-reported torque, N m).

| Friction (N m) | FR | FL | RR | RL |
| --- | --- | --- | --- | --- |
| hip | 0.2 | 0.6 | 1.1 | 0.8 |
| thigh | 0.1 | 0.3 | 0.5 | 0.0 |
| knee | 3.0 | 2.1 | 2.0 | 2.2 |

On the knee the same position needs about +4.8 N m going up and −1.1 N m coming back; with kp 80 N m/rad the joint stops up to 3.4° short of the target. Hips and thighs are 0–1 N m; an earlier 1.8 N m hip value was the leg's weight, not friction. Our Phase 0 package (4 Dec) said 0.77 N m on the knee: the fit had pushed part of the friction into the elastic and damping terms. **Keep your 2.0 N m knee friction.**

### 2. The policy stance cannot be reached with the feet on the ground

With the default joint pose the feet are **277 mm** apart laterally; our standing pose has them at **452 mm** (forward kinematics of your MJCF). From standing, the hips would have to pull each foot 87 mm inward. The feet do not slide on our floors, so the abduction joints would squeeze against each other up to the torque cap. We therefore start every ground test hand-held: the legs go to the policy pose in the air (2.5 s ramp), then the robot is set down. At the end it is lifted again, the legs fold in the air, and it is set down seated. A STOP on the ground sits down keeping the hips fixed.

### 3. Hard floor: stable. Foam mattress: falls left within 2 s

On the hard floor the policy at 100% stayed within 1.4° for 30 s. On a compliant foam mattress, in both tries, the body was already tilted left at 50% (−1.6° and −3.3°) with the load on one diagonal; at 100% it leaned further left and the left knees rose to the cap (20 N m, then 25–30 N m). In our model a uniformly compliant floor (up to 17 mm sinking per foot) does not make v1 fall, so the likely cause is the uneven start on soft ground rather than softness alone.

### 4. Uneven load after a hand set-down

Even on the hard floor the weight sits on the FL–RR diagonal: knees FL 11.7 and RR 12.2 N m against FR 1.1 and RL 4.6 at 100%. The policy holds it, but it never redistributes the load or re-centres the feet with zero command.

### 5. Torque use

Standing still needs about 5 N m per knee in both poses (static: 4.7 N m at 42 N per foot). Peaks of 15–30 N m only appear when the robot starts to fall or steps. Our own trot peaked at 23–24 N m on the knee today.

### 6. A 115 ms server stall at the end of the hard-floor run (fixed)

One second after the 100% phase ended, a single Python garbage-collection pass blocked the process for 106 ms; the moteus watchdog (about 100 ms) stopped the motors and the server's safe sit took over while the robot was being lifted. Only one such event appears in today's 40 black boxes. Our server now turns automatic garbage collection off while armed and collects fully when disarmed.

## Requests for the retrain

The next policy needs a wider stance, should work on both rigid and soft ground, and should walk slowly first.

1. **A wider stance (required).** The v1 stance is unstable on our robot: feet 277 mm apart laterally, hips at ±11.5° inward. Our standing pose has the feet at 452 mm with the hips at 0, and from there the J1 abduction joints carry almost no load. The feet have friction and do not slide, so the narrow pose cannot be reached from standing without squeezing the J1s. Please train a default pose close to ours: hip 0, thigh about 44°, knee about −72° in your convention (body about 0.40 m). Use our standing pose as the initial pose of the policy: we stand the robot up with our own routine and then hand over to the policy, so no stand-up behaviour is needed, and no lifting by hand.
2. **Rigid floor and soft mattress.** Either one policy that adapts to both (ground stiffness randomized from rigid to several mm of sinking per foot, foot friction 0.6–1.0), or two separate policies, one per ground. With two, tell us which is which in the spec.
3. **A slow policy first.** Today the most we tested was standing still. Our own gait tops out around 0.2 m/s, while v1 in our model only starts to move forward at about 0.4 m/s commanded (0.04 m/s at 0.3). We need good tracking in **0.05–0.25 m/s** forward, small lateral speeds and **0.1–0.5 rad/s** turning, plus a clean stop. A speed cap of 0.3 m/s is fine for the next release. Our server ramps the command at 0.4 m/s²; please train with ramped commands too.
4. **Start and load.** Training episodes should also begin by setting the robot down from 2–5 cm, with randomized foot placement and an uneven initial load on the four feet. With zero command the policy should return the feet towards the default stance instead of standing on a diagonal.
5. **Joint friction.** Knee 2.0 N m nominal, randomized 1.5–3.5 N m; hip and thigh 0–1 N m. Do not use the 0.77 N m knee value from our Phase 0 package. With kp 80 N m/rad the knee can stop up to 3° short; a stiffer knee (randomized kp) or training with this friction should remove the lag.
6. **Torque cap 30 N m** at all joints, as in training; standing should stay near 5 N m per knee.
7. **Push recovery** with stepping, and an IMU attitude bias of ±2°.
8. **Joint limits as on the robot:** J1 ±26°, J2 0–90° (URDF of 18 Nov); the knee is free to turn.
9. **Still valid from Phase 0:** the series-elastic actuator model, the motor-side encoder reading, the 0–20 ms control delay and the disc foot.
10. **Same interface.** Keep the 45-term observation, the action scale and the spec format, and ship the ONNX with its test vectors: our server checks the network against them at start-up. Tell us before any change.
11. **Robot mass:** we will weigh the robot and send the number; the model assumes 17 kg.

## Answers to your questions

**Black-box columns for gains and trajectory limits.** They are not logged per row; select rows with the `andatura` column instead.

- `andatura` = `policy:attiva:<alpha>` marks rows with the policy gains: kp_scale 0.157 (hip, thigh) and 0.251 (knee) on kp 2000 N m/rev; kd_scale 0.052 / 0.084 on the boards' kd 240 N m s/rev, i.e. 50/50/80 N m/rad and 2/2/3.2 N m s/rad. They also have no trajectory limits.
- The torque cap of each row is in `<id>_cmd_coppia_max`; the target actually sent is `<id>_cmd_pos` (output revolutions).
- Rows of the policy ramps (`rampa`, `guadagni`) are not labelled; after `esci_alfa` the label repeats the last policy step for up to ~15 s (exit ramps and the set-down wait), so cut each session at the events in the session list.
- During the hand-held automatic test the label is `policy:attiva:0.00` but the target sent is the test target (`cmd_pos`), not the policy output: the policy runs in shadow.
- We can add explicit kp_scale, kd_scale, velocity_limit and accel_limit columns in the next server version.

**Hung-robot random-target session.** We cannot hang the robot: it can only be held by hand or stand on the floor. The closest data today is the 18:01 hand-held test: step responses at the policy gains for every joint, 10 N m cap. We can add a hand-held random-target routine (about 30 s of smooth random targets within ±10° of the policy pose, policy gains, no trajectory limits) for the next test session; tell us the target spectrum you want.

**Trajectory limits on policy commands.** Yes: every policy command, including the ramps and the hand-held test, is sent with velocity_limit = −1 and accel_limit = −1, feedforward 0, velocity 0.

**servo.max_velocity on moteus 11.** Not intentional: it is a leftover, and we will set it back to 500 like the other eleven. Do not add a hip velocity cap to the simulator.

**Board gain check at connect.** Not blocking for us. We run v1 through our own server, which reads every board's configuration at start-up and refuses to start the policy unless kp = 2000 N m/rev on all twelve and the effective kd_scale ≤ kp_scale (the moteus clamps kd_scale to kp_scale). Your `run_robot.py` is not used on the robot; add the check there whenever convenient.
