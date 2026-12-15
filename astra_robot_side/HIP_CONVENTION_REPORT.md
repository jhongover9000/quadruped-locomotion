# Hip splay — second investigation report

**Date:** 2026-12-08  
**Run:** fine-tune from ckpt_0050000 (Dec 1), astra_hw library, corrected hold_still  
**Step check at:** it 71200 / 100000  

---

## 1. Step check result: FAIL

We ran two static probes at it 71200 (21k iterations into the fine-tune from the 50k base):

**Probe A — standard hold-still** (obs = real stance, hips=0; goal = hold-still frames 1–10):

| Leg | Action (units) | Action (deg) |
|---|---|---|
| FR | +0.630 | **+5.41°** |
| FL | −0.392 | **−3.37°** |
| RR | +0.770 | **+6.62°** |
| RL | −0.217 | **−1.86°** |
| **max \|hip\|** | | **6.62° — FAIL** |

**Probe B — zeroed hips in both obs and goal** (Matteo's test):

Identical result: FR +5.41°, FL −3.37°, RR +6.62°, RL −1.86°. The network output is **completely independent of the input** for the hip dimensions. The bias is structural in the weights.

---

## 2. The hold_still fix did not help

For comparison:

| Checkpoint | FR | FL | RR | RL | max \|hip\| | Notes |
|---|---|---|---|---|---|---|
| 50k base (zeroed probe) | +0.59° | **−2.08°** | −0.23° | +0.20° | 2.08° | Borderline — already slightly biased |
| This run, it 71200 | +5.41° | −3.37° | +6.62° | −1.86° | **6.62°** | Worse in same direction |
| 75k (old fine-tune) | +8.70° | −7.70° | +5.52° | −6.20° | 8.70° | Same direction, larger amplitude |

The corrected hold_still (hips=0) made no difference. The fine-tuning on the **130 HW trot clips** is driving the splay, not the hold-still clip.

---

## 3. The critical observation

The HW trot clips have:

| Leg | HW clip mean hip |
|---|---|
| FR | **−0.30°** (negative) |
| FL | **+0.26°** (positive) |
| RR | **−0.40°** (negative) |
| RL | **+0.36°** (positive) |

After fine-tuning, the policy outputs:

| Leg | Policy output |
|---|---|
| FR | **+5.41°** (positive — OPPOSITE to clip) |
| FL | **−3.37°** (negative — OPPOSITE to clip) |
| RR | **+6.62°** (positive — OPPOSITE to clip) |
| RL | **−1.86°** (negative — OPPOSITE to clip) |

**Every fine-tuned hip output has the wrong sign relative to the HW clip convention.** This is not an outlier or noise — it is systematic and consistent across all four legs. More iterations make it worse.

---

## 4. Hypothesis: hip sign convention mismatch

The only consistent explanation is that the hip joint angle convention in the HW clips **does not match** the MJCF simulation's convention for some or all hip joints.

If your deploy server applies a sign correction to hip joints (e.g. `hardware_hip_cmd = −policy_hip_output` for right legs, or any per-joint sign flip) before sending to the motors, then the recorded sensor values would be in hardware encoder frame. Training on these clips would teach the policy to output the **inverse** of what it needs to output in MJCF sim.

Concretely: if the MJCF defines FR_hip positive = outward (abduction), but the hardware encoder defines FR_hip positive = inward (adduction), then:
- Hardware records FR_hip = −0.30° during trot (slightly inward, adducted)
- In MJCF frame this same position is +0.30° (outward)
- Policy trained on hardware value learns to target −0.30°
- But PD controller in MJCF sim moves joint in the wrong direction

The 50k checkpoint escaped this because it was trained only on **retargeted mocap clips** (which are in MJCF frame, not hardware frame) and the hip values were large and diverse enough to prevent lock-in.

---

## 5. Questions — need your answers before retraining

1. **Does your deploy server apply any sign flip on hip joints?** For example, does it do `cmd[hip] = −action[hip]` for any leg or joint before sending to the hardware?

2. **Were the HW clips recorded in hardware encoder convention or MJCF frame?** Specifically: did you transform the joint angles from motor encoders to MJCF convention (e.g. via your URDF/MJCF joint axis directions) before saving the NPZ, or did you save the raw encoder values?

3. **Can you check: is FR_hip positive in your hardware the same direction as FR_hip positive in the MJCF?** A quick way: command FR_hip = +0.1 rad from your server and check whether the MJCF simulation and the real robot move the leg in the same direction.

4. **Mirror check**: your clips have FR_hip mean = −0.30° and FL_hip mean = +0.26° during trot. These have opposite signs. In the MJCF, the mirror map flips hip sign (MIRROR_JOINT_SIGN = −1 for hips). Do your hardware clips follow the same convention?

---

## 6. Recommended next step

**Stop the current fine-tune** (it is making the splay worse with every iteration).

Once you confirm the convention: if the HW clips are in hardware frame with an inverted hip sign for some joints, we need to apply the sign correction to all 130 NPZ files and the hold_still before retraining. This is a one-line fix once we know which joints are flipped.

Training is paused. Waiting for your answer on the convention question.

---

*Mohammed K. Imam / Claude Code · 2026-12-08*
