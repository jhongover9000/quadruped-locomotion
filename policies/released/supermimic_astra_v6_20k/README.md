---
tags:
- robotics
- quadruped
- motion-tracking
- onnx
library_name: onnx
---

# Astra SuperMimic motion-tracking policy: v6, iteration 20k

A motion-tracking controller for the Astra quadruped. It follows a reference clip (the IK trot clips, or the
hold-still clip). It was trained from scratch with SuperMimic, a world model plus a policy trained through it,
on Astra clips only. The actuator values come from the PACE fit. The training and export code is on branch
`supermimic-astra-pace` of `quadruped-locomotion`, trained at commit `97816b4`; exported at `3ee06bd`. The simulation checks below were run at `68b2a92`, after a fix to the simulator's episode start (see "Simulation results").

**Status: a sim-validated candidate, not yet run on the robot.** Under randomization with 5–25 ms command
delay, it walks all 131 clips without a fall, holds still (1–3 mm foot lift), and keeps torque at or below about
26 N·m once settled. See "Known limits".

**Updated 9 Dec, afternoon.** The first version of this README said that the policy fails hold-still above 10 ms
of delay and that the knee hits the 30 N·m cap. Both came from a simulator bug, not the policy: the delay queue
started each episode with "all joints at 0 rad", which kicked the legs in the first 0.3 s. That is fixed, the
checks were re-run with 32 seeds, and the numbers below are the new ones. The model files are unchanged.

## Files

| File | What it is |
|---|---|
| `policy.onnx` | The actor. Input `obs` [batch, 760] float32, output `action` [batch, 12]. Deterministic. Input scales are inside the graph, so feed raw values. Opset 17, 7.1 M parameters. |
| `policy_spec.json` | The contract for the robot code: observation layout (history 420 + goal 340), joint order and default pose, action mapping, PD gains, timing, training randomization, motor sign and offset. |
| `test_vectors.json` | 64 observations and the actions the policy gives for them. Check the robot-side ONNX runtime against these, to within 1e-4. |
| `eval/test_vectors.npz` | The same 64 vectors in the robot side's format: `obs_hist` [64, 420], `goal` [64, 340], `action` [64, 12]. |
| `export_check.json` | Export checks: ONNX vs PyTorch max \|diff\| 5e-6 on 512 samples; inference 0.27 ms mean on the training PC (1 thread, batch 1). |
| `clips/` | The 131 reference clips the policy was trained and evaluated on (130 IK trot clips and `synthetic_hold_still.npz`), with `manifest.csv` (train / holdout groups and weights). |
| `eval/` | Simulation checks (below): summary `.txt` files and one-row-per-clip `.csv` tables. |
| `checkpoint/ckpt_0020000.pt` | The full training checkpoint, for re-evaluation (`scripts/astra_step_check.py`) or re-export (`scripts/export_supermimic.py`). Load it with `torch.load(weights_only=True)`. `train_config.yaml` is the run's configuration. |

## Using it

The full deployment path (export, checks, release, robot side) is `docs/deploy_supermimic_astra.md` on branch `supermimic-astra-pace`.


```
action   = onnx(obs)                                   # obs layout: policy_spec.json "observation"
q_target = default_joint_pos + scale_per_joint * action  # scale 0.15 hip/thigh, 0.09375 calf (rad)
tau      = kp (q_target - q) - kd dq                    # kp 50/50/80, kd 2/2/3.2, |tau| <= 30 N m
```

- The policy runs at 50 Hz. The raw `action` goes back into the next observation's history.
- At start, every history step is filled with the first reading, and last_action is 0.
- The goal holds the next 10 reference frames of the current clip. After the clip's last frame, the last frame
  repeats.
- Joint conventions and the motor-side sign and offset are in `policy_spec.json` "joints" and "hardware".

## Training

- **Run:** `astra_v6_s0`, seed 0, 4096 environments, MuJoCo Warp via mjlab 1.6.0. This is the 20k checkpoint
  of a 50k-iteration run.
- **Clips:** 120 train clips; 11 trot clips are held out for evaluation.
- **Actuator:** PACE fit. It has frictionloss of 0.75 (hip), 0.42 (thigh) and 2.5 (knee) N·m, and armature of
  0.014, 0.012 and 0.001 kg·m².
- **Torque–speed limit:** applied every physics step, as |τ| ≤ min(30, 250(1 − |ω|/26.4), P/|ω| while
  motoring). P is 425 W for the hip and thigh and 765 W for the knee.
- **Randomization:** drawn per episode.
  - Seen by the world model: foot friction 0.3–2.5, encoder bias ±0.02 rad, trunk COM ±35 mm, knee
    frictionloss 1.5–3.5 N·m, and command delay of 1–5 physics steps (5–25 ms).
  - Not seen by the world model: kp ×0.85–1.1, kd ×0.85–1.15, armature ×0.7–1.4, start height +0–10 mm.
  - Also: action noise (std 0.1), observation noise, and reset noise.
- **Reward:**
  - Body-pose tracking, plus joint tracking (weight 0.5) and tight hip tracking (weight 1.0).
  - A penalty on hip targets beyond 22° (the stop is at 26°), following the robot side's `HIP_SPLAY_REVIEW.md`.
  - A foot-contact penalty when a foot is above 15 mm where the clip has it in stance.

The delay range was chosen from the 7 Dec black boxes. Inference had a median of 7.6 ms with slow cycles up to
19 ms, and the motor loop ran every ~7 ms (p99 16 ms). A command therefore lands about 12 ms after the state it
answers, and up to about 30 ms. Runs before v6 had a bug that reset the delay to 0 every episode. v6 is the
first run that actually trained with delay.

## Simulation results

Checks from `scripts/astra_step_check.py` at `68b2a92`. They play every clip from its first frame. The pass
marks are the ones agreed with the robot side. Randomized columns use 32 seeds per clip, with randomization,
observation noise and reset noise on.

| Check | Clean | Randomized, 10 ms | Randomized, 15 ms | Randomized, 20 ms | Pass mark |
|---|---|---|---|---|---|
| Trot survival (131 clips) | 1.000 | 1.000 | 1.000 | 1.000 | — |
| Foot lift, median clip (reference 55.2 mm) | 25.8 mm | 31.5 mm | 31.3 mm | 31.0 mm | > 15 mm |
| Trunk travel / clip travel | 1.00 | 0.96 | 0.96 | 0.97 | > 0.5 |
| Turn / clip turn | 0.98 | 0.99 | 1.00 | 1.01 | reported |
| Max \|hip\| | 10.5° | 12.0° | 11.8° | 12.0° | ≤ 22° |
| Hold-still, clean start (no reset noise) | 5.1 mm | 2.6 mm | 1.5 mm | 1.3 mm | < 10 mm |
| Hold-still, random start, whole clip | — | 15.7 mm | 16.7 mm | 16.0 mm | < 10 mm |
| Hold-still, random start, from 0.5 s onward | — | 3.1 mm | 2.7 mm | 2.8 mm | < 10 mm |
| Peak torque, from 0.5 s onward | 20.0 N·m | 25.7 N·m | 25.2 N·m | 26.2 N·m | < 25 N·m |
| Clips over 25 N·m in their worst seed, from 0.5 s onward | 0 / 130 | 2 / 130 | 1 / 130 | 3 / 130 | — |
| Static hip probe, clean start | 1.37° | 1.57° | 1.57° | 1.57° | < 2° |

- **Random start:** the reset noise includes joint offsets of ±0.1 rad and trunk speeds up to 0.35 m/s. The
  robot takes one recovery step in the first 0.5 s, then stands still.
- **Torque steps:** steps above 25 N·m from 0.5 s onward are under 0.005% in every randomized condition.
- **Before the fix,** hold-still from a clean start read 9.8 mm at 10 ms, 38 mm at 15 ms and 82 mm at 20 ms.

Files in `eval/`:

- `step_check_*` and `eval_per_clip_*`: all clips. `dr_<n>ms` is with reset noise on; `dr_clean_start_<n>ms`
  is with it off.
- `hold_still_dr_clean_start_*`: the hold-still clip alone, 32 seeds.
- The `*_after_0p5s*` columns leave out the first 0.5 s.

## Known limits

1. **Start of a clip.** 9 of 130 trot clips start mid-motion (joint speeds of 1.5–2.9 rad/s at the first frame,
   while the median clip starts at 0.07 rad/s). In simulation, the robot is placed in that moving state and
   reaches 26–30 N·m in the first 0.5 s, even without randomization. On the robot a clip starts from standing,
   so prefer clips whose first frame is near rest for the first tests, or blend in over about 1 s.
2. **Starting pose.** The trot clips start up to 14° (median 7°) away from the hold-still pose in their largest
   joint. Start a clip either from this policy's own hold-still, by switching the goal, or from stand mode after
   moving to the clip's first-frame pose.
3. **Foot lift is below the reference:** 26 mm without randomization and 31 mm with it, against 55 mm.
4. **Mass and center of mass.** This policy trained on the 17 kg model with a centered center of mass. The robot
   weighs 19.05 kg, with its center of mass about 40 mm behind the middle (measured 9 Dec). On the robot,
   `ED_56k` (same model mass) sagged on the rear knees after about 2 s of turn in place. Expect the same here
   until a run with the measured mass is available.
5. **Export spec note:** `policy_spec.json` reads the gain, armature and torque–speed ranges from
   `configs/robots/astra.yaml` at export time (`training.domain_randomization.robot_yaml`). They were the
   same for this run. Earlier exports wrote `action_delay_steps_in_training: [0, 0]`, which was wrong for v6;
   this spec gives [0.25, 1.25] control steps (5–25 ms).

## Alternative checkpoint

The same run's final checkpoint (50k) is about equal on walking (turn 0.98). It has not been re-checked after
the fix. It is available on request.
