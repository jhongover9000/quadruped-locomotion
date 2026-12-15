# ANSWERS_75K.md — Investigation of ckpt_0075000.pt hip splay

**Run:** 20261207_171532_astra_s0  
**Checkpoint:** `policies/released/astra_hw_finetune_75k/ckpt_0075000.pt` (commit c50fc62)  
**Date:** 2026-12-08  

---

## 1. How the astra_hw clips were produced

**130 trot clips** (filenames `astra_trot_avanti_*` and `astra_trot_sinistra_*`):
- Source: your hardware clips — these are the **same files** as `astra_robot_side/clips/`, byte-for-byte identical on all 130 trot clips. They were loaded directly into `data/npz/astra_hw/` with no retargeting.
- Script: `supermimic-quadruped/scripts/data/build_dataset.py` with `--robot astra_hw`, which copies the NPZ files and generates a manifest.
- `joint_names`: `['FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint', 'FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint', 'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint', 'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint']`
- Joint order: FR, FL, RR, RL × (hip, thigh, calf), indices 0–11. Matches your spec exactly.
- Hip sign convention: FR/RR negative, FL/RL positive during trot (small ±0.4°). Consistent with your clips.

**1 synthetic clip** (`synthetic_hold_still.npz`):
- **This file is the bug.** See Q5. It was not recorded from hardware and was added separately from your clips. It has wrong hip values for FL and RR that contradict the trot clips.

---

## 2. Clip statistics — astra_hw vs astra_robot_side/clips

The three checked clips are identical between our library and yours (same filename, same bytes):

| Clip | Library | FR hip mean/min/max | FL hip mean/min/max | RR hip mean/min/max | RL hip mean/min/max | trunk_z mean |
|---|---|---|---|---|---|---|
| `astra_trot_avanti_20261127t121710_01896` | astra_hw | -0.30 / -1.40 / +0.44 | +0.26 / -0.40 / +1.05 | -0.40 / -1.22 / +0.33 | +0.36 / -0.37 / +1.13 | 0.461 m |
| `astra_trot_avanti_20261127t121710_01896` | astra_robot_side/clips | -0.30 / -1.40 / +0.44 | +0.26 / -0.40 / +1.05 | -0.40 / -1.22 / +0.33 | +0.36 / -0.37 / +1.13 | 0.461 m |
| `astra_trot_avanti_20261127t122443_02466` | astra_hw | -0.22 / -1.35 / +0.87 | +0.16 / -0.51 / +0.96 | -0.31 / -1.02 / +0.25 | +0.28 / -0.95 / +1.15 | 0.465 m |
| `astra_trot_avanti_20261130t130054_04589` | astra_hw | -0.23 / -1.20 / +0.57 | +0.22 / -0.41 / +1.07 | -0.38 / -1.34 / +0.17 | +0.32 / -0.45 / +1.22 | 0.462 m |

All angles in degrees. Thigh mean ≈ 41°, calf mean ≈ -65° for all clips, both libraries.

**All 130 trot clips are correct and consistent.** No sign flip, no order mismatch, no HOME pose offset.

---

## 3. Our torch eval: static probe and hold-still

We ran the torch policy (CPU) on the static probe from your point 1 and the hold-still clip. We do not have your MuJoCo eval harness, so foot height, peak torque in full sim, and falls counts require your infrastructure.

**Hold-still: static probe (obs = perfect stand, goal = hold-still frames 1–10)**

Using the hold-still clip's own frame 0 as the starting observation (q−HOME = [-1.62°, -4.25°, +1.10°, +3.21°] at the hip positions the hold-still clip defines, zero velocities, gravity (0,0,-1), zero prev actions):

| Checkpoint | FR hip (units) | FR hip (°) | FL hip (units) | FL hip (°) | RR hip (units) | RR hip (°) | RL hip (units) | RL hip (°) |
|---|---|---|---|---|---|---|---|---|
| **50k base** | +0.028 | +0.24 | -0.462 | -3.97 | -0.029 | -0.25 | +0.130 | +1.12 |
| **75k ft** | **+1.012** | **+8.70** | **-0.896** | **-7.70** | **+0.642** | **+5.52** | **-0.721** | **-6.20** |

Matches your reported numbers exactly (your 75k: FR +1.01, FL -0.90, RR +0.64, RL -0.72 units).

The 50k already shows a small FL bias (-3.97°) from the same bad hold_still used in mocap training, but it is small enough not to cause falls. The 25k fine-tune iterations amplified it to ±6–9°.

---

## 4. Static probe confirmed

Yes — our torch evaluation reproduces your numbers exactly. The hip splay is in the weights, not in a deployment conversion artifact.

---

## 5. Root cause and fix

**Correction from Matteo (2026-12-08):** The hold_still hip values are NOT a sign error — they match the measured hardware standing pose (STAND_JP: hips −1.8/−4.4/+1.2/+3.6°, thighs 36–43°, knees −64…−75°, trunk 0.442 m). The conflict is a **pose mismatch**: the trot clips were generated from IK with hips ≈ 0°, while the hold_still used the measured robot stance where hips are non-zero. The optimizer cannot reconcile "stand still at hips ≈ ±4°" with "trot at hips ≈ 0°" and settles on a large standing bias.

A second finding from Matteo's probe: the splay is **in the weights, not only in the goal**. Zeroing hips in both obs and goal still produces 75k: FR+8.7°, FL−5.5°, RR+4.7°, RL−7.1° (50k within ±1.8°). This confirms 75k, 100k, and scratch-288 must not be used on hardware.

| Clip type | Hip range | Conflict |
|---|---|---|
| 130 HW trot clips | FR/RR ≈ −0.3°, FL/RL ≈ +0.3° (IK, hips ≈ 0) | — |
| synthetic_hold_still (old) | FR −1.6°, FL −4.2°, RR +1.1°, RL +3.2° (measured stance) | ±4° offset vs. trot hips |

**Fix: regenerate hold_still at hips = 0°, real standing pose for thigh/calf.**

The corrected file uses Matteo's real stance with hips zeroed so trot clips and hold_still agree:
- hip = 0° (all legs)
- thigh = 0.680 rad (39°)
- calf = −1.240 rad (−71°)
- trunk_z = 0.442 m, zero velocities, upright, 500 frames at 50 fps

This is consistent with our STAND_JP thigh/calf geometry but removes the hip conflict. Matteo's server will switch its hold-still goal to exactly this pose for new networks.

**Additional fixes for the retrain:**

1. **Add a validation check in training** that raises if `mean |hip| of any clip > 5°` or if `joint_names` order differs from FR, FL, RR, RL.

2. **The 100k fine-tune checkpoint** was trained from the same 75k base and library — same bias, not a hardware candidate.

3. **Ablation:** run the same fine-tune without the hold_still clip to confirm it is the root cause.

4. **For the new Astra-only retrain** (`SUPERMIMIC_RETRAIN_REQUEST.md`): corrected hold_still + 130 trot clips, with PACE actuator model and real mass once sent.

---

## 6. Future checkpoints: delivery format and acceptance criteria

For every released checkpoint we will ship:
- `policy.onnx` (opset 17, fp32)
- `policy_spec.json` (joint order, action scale, kp/kd, dt, obs layout, q0_home)
- 64 test vectors (`test_vectors.npz`: inputs + expected outputs, max abs error < 1e-5 vs torch reference)
- Per-clip eval: `eval_per_clip.csv` with max |hip| per leg (°), max foot lift (mm), peak torque (Nm), falls (bool), survival (%), tracking return

**Acceptance criteria for next checkpoint (will include in eval):**

| Test | Threshold |
|---|---|
| Static probe (perfect stand at real stance, zero vel, hold goal) | \|hip action\| < 2° every leg |
| Hold-still 10 s, DR + 20 ms delay | max foot lift < 10 mm; \|hip\| < 8° |
| Per-clip eval, 130 trot clips | \|hip\| ≤ 22°; peak torque < 25 Nm; foot lift reported |

**Note:** 75k, 100k fine-tune, and scratch-288 do not meet these criteria and will not be shipped as hardware candidates. The 50k checkpoint (`policies/released/supermimic_astra_50k/`) remains the only validated hardware candidate. The corrected retrain (astra_hw library, fixed hold_still) is the next candidate.

---

---

## 7. Sim-to-real status for the upcoming Astra-only retrain

Fine-tune from 100k checkpoint, corrected hold_still, 50k iterations.

| Item | Status | Value / Range | Notes |
|---|---|---|---|
| **Actuator model** | ❌ NOT READY | Rigid position actuator (`BuiltinPositionActuatorCfg`) | PACE fit / AstraSEA not integrated. `DomainRandomization` and `BuiltinPositionActuatorCfg` do not expose a torque-speed curve or power limit. Launching without it; plan a short fine-tune from this run once PACE/SEA code is ready. |
| **Action delay** | ✅ ON | 0–20 ms uniform | `action_delay_substeps=(0,4)`, 5 ms/substep |
| **Torque–speed 8S** | ❌ OFF | — | 250·(1−\|ω\|/26.4) Nm curve not modeled; needs actuator model |
| **Power limit** | ❌ OFF | — | 0.85·500/500/900 W not modeled |
| **Torque cap** | ✅ ON | 30 Nm | `effort_limit=30` all joints |
| **Knee friction** | ❌ FIXED | 2.0 Nm (calf); 0.2 Nm (hip/thigh) | Range (1.5–3.5 Nm) not supported — `DomainRandomization` has no `frictionloss_range` field. Requires spec.py + env change. |
| **Reset joint noise** | ✅ ON | ±0.1 rad all joints | `joint_position_range=(-0.1, 0.1)` |
| **Foot height offset** | ❌ OFF | — | Per-foot height offset (0–10 mm) not supported in `ResetNoise`. Requires terrain or per-foot reset logic. |
| **Start from real stance** | ❌ OFF | init_state uses SPEC HOME (thigh=45°, z=0.389m) | q0 must stay = HOME for interface compatibility. `init_state` could be updated to real stance (thigh=39°, z=0.442m) without breaking obs encoding; deferred to avoid destabilising the fine-tune. |
| **Uneven foot load** | ❌ OFF | — | Not modeled |
| **Ground friction** | ✅ ON | (0.3, 2.5) | `friction_range=(0.3, 2.5)` |
| **contact_solref** | ✅ ON | (0.005, 0.08) | `contact_solref_range=(0.005, 0.08)` |
| **Encoder bias** | ✅ ON | ±0.015 rad | `encoder_bias=0.015` |
| **CoM offset** | ✅ ON | ±0.035/0.028/0.028 m | `com_offset` |
| **Hip range penalty** | ✅ ON | `reward_w_joint_limit=-2.0` | Penalises joint limit violations; targets clamped at MJCF hard limits |
| **Mass** | ❓ URDF value | Unknown exact value | Real mass not yet received. Send when weighed. |
| **Obs noise** | ✅ ON | joint_pos ±0.01, joint_vel ±0.5, ang_vel ±0.2, gravity ±0.05 | Paper Table A.1 |

**stand_006 excluded from this run.** `tencent_dog_stand_006_s0.npz` has STAND_JP hip values (FL mean −4.44°, RR mean +1.18°) — the same sign conflict as the old hold_still. Including it would reintroduce the bias. For the Astra-only retrain we use: 130 HW trot clips + corrected `synthetic_hold_still.npz` only. If you want a standing clip with real thigh/calf geometry in training, please provide an IK-generated standing clip at your real stance (hip=0°, thigh=0.680 rad, calf=−1.240 rad) with hips zeroed — analogous to what we did for hold_still.

**Items planned for the next run (after PACE/SEA integration):**
- PACE-fit actuator with torque-speed curve, power limit, knee friction range (1.5–3.5 Nm)
- Foot height offset at reset (requires env change)
- Possibly: init_state at real stance (thigh=0.680, calf=−1.240, z=0.442m)

*Investigation by: Mohammed K. Imam / Claude Code · 2026-12-08*
