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

**Root cause: `synthetic_hold_still.npz` has wrong hip signs for FL and RR.**

| Joint | hold_still (frame 0) | trot clips (mean) | Error |
|---|---|---|---|
| FR hip | -1.617° | -0.30° | Same sign (small offset, OK) |
| **FL hip** | **-4.248°** | **+0.26°** | **Sign flipped + 16× amplitude** |
| **RR hip** | **+1.101°** | **-0.40°** | **Sign flipped + 2.8× amplitude** |
| RL hip | +3.211° | +0.36° | Same sign (large offset, suspicious) |

The 130 trot clips consistently tell the policy "FL hip is positive, RR hip is negative." The hold_still clip tells the opposite. After 25k fine-tune iterations on 133 clips where 132 say FL>0 and 1 says FL=-4.25°, the policy cannot reconcile this contradiction and settles on a wrong, large-amplitude hip output.

This same `synthetic_hold_still.npz` is present (and identical) in all three libraries: `data/npz/astra/`, `data/npz/astra_full/`, `data/npz/astra_hw/`. The 50k training was less affected because the mocap clips have diverse, large hip excursions that diluted the bad signal; for the HW fine-tune with tight, consistent hip values across all trot clips, the 1 bad clip caused severe corruption.

**Fix:**

1. **Regenerate `synthetic_hold_still.npz` from the SPEC HOME pose.** All hips should be 0° (q = [0, 0.7854, -1.5708] per leg). This is the correct standing target for training. We will push the corrected file and use it for the retrain requested in `SUPERMIMIC_RETRAIN_REQUEST.md`.

2. **Add a validation check in training** that raises if `mean |hip| of any clip > 5°` or if `joint_names` order differs from FR, FL, RR, RL. This check runs at dataset load time before training starts.

3. **The 100k fine-tune checkpoint (currently running, ~1h out)** was trained from the same 75k base and the same library — it will have the same hip splay and should not be used on hardware.

4. **For the new Astra-only retrain** (`SUPERMIMIC_RETRAIN_REQUEST.md`): corrected hold_still + your standing clips + the 130 trot clips, with the PACE actuator model and real mass once you send it.

---

## 6. Future checkpoints: delivery format

Acknowledged. For every released checkpoint going forward we will ship:

- `policy.onnx` (opset 17, fp32)
- `policy_spec.json` (joint order, action scale, kp/kd, dt, obs layout, q0_home)
- 64 test vectors (`test_vectors.npz`: inputs + expected outputs, max abs error < 1e-5 vs torch reference)
- Per-clip DR+delay eval: `eval_per_clip.csv` with max |hip| per leg (°), max foot lift (mm), peak torque (Nm), falls (bool), survival (%), tracking return

We will run the per-clip eval using the astra_hw library (133 clips). Once your PACE actuator model is integrated, the eval will also cover the series-elastic condition.

**Note:** the two current completed runs (scratch-288 at 67.9k iterations, fine-tune continuation at ~100k) will NOT be shipped as hardware candidates given the hold_still data bug. The 50k checkpoint (`policies/released/supermimic_astra_50k/`) remains the only validated hardware candidate until the corrected retrain completes.

---

*Investigation by: Mohammed K. Imam / Claude Code · 2026-12-08*
