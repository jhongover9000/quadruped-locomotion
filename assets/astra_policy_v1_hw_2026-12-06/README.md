# Astra – policy v1 hardware tests, 6 Dec 2026

The black boxes and reading tools for the first runs of `ppo_rough_astra_v1` on the real robot.
The written summary (results, findings, requests for the retrain, answers to your questions) is the doc
"Astra – policy v1 on the real robot (6 Dec)", shared alongside this zip; a copy is RESULTS_AND_REQUESTS.md.

Headline: v1 **stands at 100% for 30 s on a hard floor** (roll within −1.4…−0.3°, two small pushes absorbed);
on a soft foam mattress it **falls to the left within 2 s** of reaching 100%.

## Contents

```
README.md                       this file
bb_policy.py                    loader: one black box -> numpy arrays in the policy's conventions (numpy only)
policy/policy_spec_v1.json      your release spec (unchanged)
policy/joint_calibration.json   motor -> URDF calibration used on the robot (same as your hardware-interface)
blackbox/*.zip                  the black boxes listed below
policy_verifica/*.csv           read-only check of 17:24 (disarmed, legs moved by hand)
```

## Sessions (local time EST; newest first)

| Time | Black box | What | Outcome |
| --- | --- | --- | --- |
| 19:33 | `19-31-56_run` (+`19-34-28_run`) | Step 3, **hard floor**, 30 N m cap | stood 30 s at 100%; then a 115 ms server stall (Python GC) at the start of the lift phase -> moteus timeout -> safe sit. `19-34-28` continues with our own trot (not policy) |
| 19:24 | `19-23-47_run` (+`19-25-56_run`) | Step 3, foam mattress, 30 N m | fell left 2 s after 100%; auto-sit at 21° tilt |
| 19:13 | `19-09-42_run` | Step 3, foam mattress, 20 N m | leaned left at 100%, RL knee at the 20 N m cap, recovery steps, caught by hand; then set down by hand and stood still |
| 19:12 | `19-13-29_run` | Step 3 start | refused: robot held at 40° tilt when the start came |
| 18:01 | `18-01-07_run` | hand-held automatic test, 10 N m | passed 12/12 (friction from up/down holds) |
| 17:56 | `17-56-27_run` | same, 3° threshold | stopped at FL hip +2.8° |
| 17:39 | `17-39-34_run` | same, 3° threshold | stopped at FR knee +2.4° |
| 17:24 | `policy_verifica/verifica_2026-12-06_17-24-25.csv` | read-only check | as expected |

A black box zip holds the recording plus the seconds before it started, so one session can appear in two zips.
Cut a session with its events (`events_*.csv`, `tipo = evento`), e.g. with `python bb_policy.py <zip>`.

### Step 3 sequence (what the robot does, and the event text that marks it)

1. `Sequenza step 3 …` – the button press; 10 s for the operator to lift the robot.
2. `Policy v1: robot appeso, rampa di 2.5 s …` – in the air: legs ramp to the policy default pose with stiff gains.
3. `Policy: nella sua posa, passo ai suoi guadagni` – 1 s blend to the policy gains.
4. `Policy: attiva in ombra` + `Sequenza: … APPOGGIALO …` – 10 s to set the robot down (policy in shadow, alpha 0).
5. `Sequenza 2/5: cursore 0%` – shadow 20 s on the ground. `3/5` 25% 15 s, `4/5` 50% 15 s, `5/5` 100% 20 s (19:13) or 30 s (19:24, 19:33).
6. `Sequenza finita: SOLLEVALO …` – alpha back to 0, 10 s to lift; if the knees are unloaded (< 2.5 N m) the legs fold in the air, otherwise it sits on the ground with the hips fixed.
7. `Accucciamento: …` – a safe sit (end of sequence, STOP, tilt limit, missing reading…). `A riposo, in sola lettura` – disarmed.

Alpha is the authority of the policy: target sent = default_pose + alpha · (policy target − default_pose),
alpha ramps at 0.5 per second between the steps.

### Hand-held automatic test (17:39, 17:56, 18:01)

10 s after the press the legs go to the policy pose in the air (10 N m cap, policy gains), then for each joint in
policy order: +5° in 0.6 s, hold 0.4 s, back in 0.6 s, hold 0.4 s; then all joints ±5° (0.5 Hz, 4 s); then the legs
return to the seated pose (17:39 and 17:56 ran an older version without the second hold). Events `Prova <joint>: mosso … gradi` give the measured motion; at 18:01 also
`Attrito <joint>: … Nm (carico … Nm)` = friction / load from the two holds. The policy runs in shadow (alpha 0):
the target sent is the test target, not the policy output.

## Columns (control_*.csv, ~70–150 rows/s, 5 s pieces: concatenate in order)

- `t_pi` – Pi monotonic clock, s. `t_mac` – wall clock of the GUI computer. `fase` – server phase
  (`lettura` = read-only, `armato` = armed, `accuccia` = sitting down safely).
- `durata_ciclo_ms`, `periodo_ms` – control loop timing.
- Per motor `<id>_…`, ids **FR 11,12,13 · FL 21,22,23 · RL 31,32,33 · RR 41,42,43** (leg 3 = rear left, leg 4 = rear right;
  joint 1 = hip abduction, 2 = thigh, 3 = knee):
  - `_cmd` command type, `_cmd_pos` target (output revolutions), `_cmd_coppia_max` torque cap (N m)
  - `_mode`, `_fault` moteus mode / fault (10 = position, 11 = timeout, 0 = stopped)
  - `_pos` (output revolutions), `_vel` (rev/s), `_torque` (N m, output side), `_q_A`, `_voltage`, `_temp`, `_power`
  - `_enc_pos`, `_enc_vel`, `_enc_valid` – the auxiliary encoder
- `imu_roll`, `imu_pitch`, `imu_yaw` – pi3hat attitude, degrees, **z-down world**: body roll = roll − 180 (wrapped),
  body pitch = −pitch. `imu_gx/gy/gz` – body angular rate, deg/s, x forward, y left, z up. `imu_ax/ay/az` – accel.
- Policy columns (filled only while the policy mode runs):
  - `utente_cmd` – `vx;vy;wz` command in the observation
  - `andatura` – `policy:<phase>:<alpha>`; `attiva` = policy gains and no trajectory limits. The label is
    written at each policy step, so during the exit ramps and the set-down wait (up to ~15 s after `esci_alfa`)
    it repeats the last step: cut sessions at the events
  - `fase_gambe` – the 12 raw ONNX actions
  - `piedi_target` – the 45 observations exactly as fed to the network
  - `piedi_calcolati` – the 12 policy joint targets default + 0.25·action (clipped to the joint limits and to 0.35 rad
    per step), before the alpha blend
- `sys_*.csv` – once per second: battery, temperatures, loop stats. `events_*.csv` – text events (Italian), see above.
- `config/moteus_parametri_letti.json` – every board's configuration read at start-up.

## Conventions (verified today on the robot)

```
q_urdf   = sign_cal * 2*pi * pos_rev + offset_cal         (policy/joint_calibration.json)
q_policy = sign_spec * (q_urdf - offset_spec)             (policy_spec_v1.json, "hardware")
tau_policy = sign_cal * sign_spec * torque_motor
```

`bb_policy.py` applies this; on the 19:33 session the joint angles it computes from the motor columns equal the
angles inside the logged observation (median difference 0, max 0.005 rad: the observation is refreshed every 20 ms).

Gains while `andatura` starts with `policy:attiva`: kp 50/50/80 N m/rad, kd 2/2/3.2 N m s/rad (kp_scale 0.157/0.251
on kp 2000 N m/rev; kd_scale 0.052/0.084 on the boards' kd 240 N m s/rev), velocity_limit = accel_limit = −1.

## Quick start

```
python bb_policy.py blackbox/blackbox_2026-12-06_19-31-56_run.zip      # summary + events
```
```python
import bb_policy as B
d = B.load("blackbox/blackbox_2026-12-06_19-31-56_run.zip", only_policy=True)
d["t"], d["alpha"], d["obs"], d["action"], d["q"], d["dq"], d["tau"], d["q_target"], d["roll_deg"], d["pitch_deg"]
```
