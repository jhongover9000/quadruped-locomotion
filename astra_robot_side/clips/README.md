# Astra's own trot clips for SuperMimic (7 Dec 2026)

130 clips, 638 s of motion in total. They are recorded from the real robot while it ran our IK trot controller. Each clip is a single trot and starts and ends standing still, with 0.6 s of standing at each end. The format is the one in your `policy_spec.json` → `npz_format`: 50 fps, joint order FR, FL, RR, RL, and 13 bodies in your MJCF order (`trunk`, then hip/thigh/calf for each leg). No video or mocap was used; every field comes from the robot's own sensors and your MJCF.

## How each field was built

| Field | Source |
|---|---|
| `joint_pos` | moteus output-side encoders → URDF/MJCF angles, using our joint calibration (zeros from 27 Nov, directions from 12 Nov). This is the same chain as `policy/joint_calibration.json` in the 6 Dec package. |
| `joint_vel` | time derivative of `joint_pos` at 50 fps, with a 3-frame moving average |
| trunk orientation | pi3hat IMU attitude: body roll = roll − 180, body pitch = −pitch, body yaw = −yaw. Yaw is set to 0 at frame 0. |
| trunk angular velocity | pi3hat gyro (already in the body frame), rotated to world |
| trunk height | your MJCF forward kinematics with the lowest foot sphere (r = 35 mm) touching z = 0. This is the same convention as your clips: on stand_006, zig_walk_s17 and synthetic_hold_still our FK reproduces your `body_pos_w[:,0,2]` to < 0.1 mm. |
| trunk x, y | leg odometry: feet within 8 mm of the lowest foot are treated as stance, and stance feet are held fixed in the world |
| trunk linear velocity | derivative of the trunk position, with a 5-frame moving average |
| other 12 bodies | MuJoCo forward kinematics of your MJCF: `xpos`, `xquat`, and `mj_objectVelocity` (world frame) |

Raw black-box rows arrive every 7–15 ms; they are linearly interpolated to the 20 ms grid.

## Which trots were kept

Selection rules:
- only sessions after the 27 Nov re-zeroing;
- the server's end-of-trot joint error must be ≤ 4°;
- no emergency, fall, STOP, loop stall or command-rejection event inside the window;
- no gaps > 60 ms in the rows.

25 trots were rejected; the reasons are in `indice_clip.json` → `scartati`.

| Type | Clips | Seconds | Median mean speed |
|---|---|---|---|
| avanti (forward) | 35 | 168 | 0.12 m/s |
| curva (forward with turning) | 33 | 219 | 0.11 m/s |
| gira (turn in place) | 30 | 125 | median turn 43° |
| indietro (backward) | 14 | 56 | 0.06 m/s |
| destra / sinistra (sideways) | 13 / 4 | 50 / 16 | 0.08 / 0.03 m/s |
| diagonale | 1 | 4 | – |

Mean speeds include the standing ends. While trotting, forward speed is about 0.15–0.2 m/s.

Ranges over all clips:
- trunk height 0.44–0.49 m (median 0.46);
- hips −9…+10°;
- joint speed ≤ 4 rad/s;
- on average 2.1 feet in stance;
- median start pose: hip 0, thigh 41°, knee −65°.

Server-measured torques on these runs: knee up to 20–25 N m, hip up to 12–20 N m.

## Checks against the robot's own numbers

At the end of every trot the server logs a summary ("Trotto finito: …"). Comparing it with the clip:
- **Distance (forward/backward):** odometry minus server, median +0.05 m; 90 % of clips are within 0.14 m.
- **Sideways distance:** odometry overestimates it by 0.1–0.15 m. The server number is derived from the command, so treat lateral distances as ±30 %.
- **Yaw:** clip yaw versus the IMU yaw in the server summary differs by a median of 1°; 90 % are within 4.5°.
- **Stance-foot slip:** median 13 mm, max 61 mm. This is the drift of a stance foot in the world over one stance. It reflects the mismatch between the rigid model and the real robot (series elasticity, compliant TPU feet).

## Current supermimic_astra_50k on these clips (our sim)

The policy was started at frame 0 of the clip. Our model is your MJCF plus our series-elastic actuator, measured friction, 8S/power limits and a 20 ms delay; we also ran your rigid model.

| Clip | Clip motion | Policy result (ours / rigid) | Peak torque hip/thigh/knee | Hips |
|---|---|---|---|---|
| forward, 4.5 s | 0.51 m | stands, moves 0.01 / 0.04 m | 10/16/23 N m | ±8° |
| sideways right, 4.5 s | 0.47 m | stands, moves 0.03 / 0.05 m | 7/9/24 | ±7° |
| turn in place, 5.7 s | +102° | stands, turns +53° / +97° | 13/10/25 | ±10° |
| forward curve, 11 s | 1.40 m, +35° | stands, moves 0.12 / 0.34 m | 11/14/23 | ±9° |
| backward, 4.1 s | 0.29 m | stands, moves 0.11 / 0.10 m | 6/13/30 (knee saturates) | ±8° |

It stays up and torques are moderate, but it marches in place instead of translating. It has never seen these motions, so a retrain or fine-tune with these clips is needed. This is proposal A in our message.

## Files

- `clips/*.npz`: one per trot. The name is `astra_trot_<type>_<black box date/time>_<id>`.
- `indice_clip.json`: per clip, the type, duration, distance, yaw, height range, speeds, slip, hip range, start pose, source black box and Pi time, and the server's start and end lines. It also lists the rejected trots with their reasons.
- `estrai_clip.py`: the extraction script, for reference. It needs our black-box reader (`bb_policy.py`, in the 6 Dec package) and your MJCF.
