# ssoftb: Kamil-style fine-tune of P_dtight 60k, and three simulator fixes (9 Dec 2026)

Checkpoints (ONNX, spec, test vectors, eval, training checkpoint): **https://huggingface.co/lair-nyu/Astra_policies**
(`supermimic_astra_ssoftb-step*`, `supermimic_astra_ssoftb2-step*`).

Run on the lab Linux box (RTX PRO 6000 Blackwell, torch 2.11, conda env `astra-sm`), the way Kamil ran his
overnight runs: the vendored SuperMimic trainer (`sm-train`) directly, his clip pipeline, his override file.

## Three fixes ported from `supermimic-astra-pace`

Kamil's code (this branch) had three simulator bugs that Luca had already fixed on `supermimic-astra-pace`:

| Commit there | File | Bug | Effect here |
|---|---|---|---|
| `d17c952` | `envs/mdp/rewards.py` | `analytic_actuator_torque` inside the compiled imagination step | "CUDA error: illegal memory access" on the RTX PRO 6000 a few dozen iterations in. Now `@torch.compiler.disable`. |
| `97816b4` | `envs/mdp/commands.py` | The motion command's `robot.reset()` resets the actuators' delay buffers, which zeroed the lag that `events.action_delay` had just drawn | **No run on this branch has ever trained or been evaluated with a command delay.** Every "20 ms delay" screen, including the release READMEs', ran at 0 ms. The world model's delay input was always 0. |
| `68b2a92` | `envs/mdp/commands.py` | `robot.reset()` also zeroed the joint position targets, and these filled the delay queue | Once the delay works, each episode starts by commanding all joints to 0 rad (straight legs): a kick and a 30 N m spike; on hold-still at 40 ms, 6/10 episodes ended in the first 0.5 s. The queue now starts at the reset pose. |

The other SuperMimic commits on `supermimic-astra-pace` are Luca's own reward and config choices and are not ported.

## The ssoftb run

* Start: P_dtight 60k (`Sparterr/Astra_policies`, `supermimic_astra_P_dtight-step60000`), converted with
  `scripts/convert_windows_ckpt.py` (the HF checkpoints pickle `WindowsPath`, which Linux cannot load).
* Clips: Kamil's pipeline into `data/npz/astra_hw` (gitignored): `scripts/data/astra_hw_manifest.py` (130 Astra
  trot clips + Kamil's committed `synthetic_hold_still`), then `mirror_astra_clips.py` (130 mirrors, all checks
  pass) and `chain_astra_clips.py` (60 chains) → `manifest_astra_p2.csv`, 321 clips (299 train, 22 holdout).
* Overrides: `configs/ssoftb_overrides.json`: PACE actuator, real mass/COM, soft contact 0.01–0.08, delay
  0–40 ms, hip std 0.1, hip target −300, foot contact −30, foot stance speed −5, trunk stance speed −20,
  foot swing −5, torque headroom −0.05 above 22 N m.
* 60000 → 70000 iterations, 4096 envs, checkpoints every 4000, 23 min alone on the GPU (7.7 it/s).

**It trained before the delay fixes, so it saw no delay**, although its overrides ask for 0–40 ms.
Retrain it on this branch to get the run its overrides describe.

```bash
cd third_party/supermimic
SM_SPEC_OVERRIDES="$(cat configs/ssoftb_overrides.json)" PYTHONPATH=src python -m supermimic.scripts.train \
  --run-name ssoftb --robot astra --seed 0 --tf32 \
  --data.npz-dir data/npz/astra_hw --data.manifest data/npz/astra_hw/manifest_astra_p2.csv --data.group train,hard \
  --env.num-envs 4096 --schedule.total-iterations 70000 --schedule.checkpoint-interval 4000 \
  --resume <P_dtight 60k, converted>
```

`PYTHONPATH=src` matters when the environment has another checkout's `quadruped_rl` installed editable.
The trainer writes no numbered checkpoint at the final iteration; copy `ckpt_latest.pt` to `ckpt_0070000.pt`.

## Results (`scripts/eval_ssoftb_screens.sh`, all fixes in, JSON in `ssoftb_eval/`)

`eval_rollout.py`, 10 envs per clip, DR and observation noise on, PACE actuator and real mass for both policies.
Each cell is ssoftb 70k / P_dtight 60k.

| | Stiff, 20 ms (12 clips) | Soft ground 0.005–0.08, 20 ms (8 clips) | Stiff, 40 ms (9 clips) |
|---|---|---|---|
| Falls | 0 / 0 | **0 / 3 of 80** | 0 / 0 |
| Peak force, N m | 29.1 / 27.8 | 30.0 / 30.0 | 30.0 / 29.5 |
| Longest > 27 N m | 40 / 20 ms | 100 / 120 ms | 80 / 100 ms |
| Max \|hip\| | 11.4 / 11.9° | 12.5 / 13.7° | 13.9 / 14.2° |
| Max trunk pitch | **9.7 / 4.7°** | 10.3 / 33.7° | 9.8 / 5.3° |
| Hold-still pitch | **7.8 / 3.4°** | 9.0 / 20.0° | 7.7 / 2.9° |
| Joint error at the end of the 4 s hold | 32–34 / 38–39° | 34–35 / 38–39° | – |

* ssoftb holds on soft ground where P_dtight falls, but stands about 8° pitched even on a stiff floor.
  The hold-still reference is level (0°), so the lean is learned: trunk orientation is only tracked through
  `exp(-err²/0.4²)` terms (std 0.4 rad ≈ 23°), so 8° costs about 11 % of a 0.5-weight term.
* Neither returns to the hold pose after a clip (robot side's mark: every joint within 5°, |pitch| < 3°).
* Neither meets the < 25 N m peak / 0 ms > 27 N m accept limits once the delay is real. Kamil's
  release numbers were measured without delay.

## ssoftb2: real delay and a standing-pitch penalty

`configs/ssoftb2_overrides.json` = ssoftb + `reward_w_base_stance_tilt: -20` (new term: per rad of trunk tilt off the
clip's, only on frames where the clip stands still; 8° costs 43 % of the best step reward there) +
`reward_std_root_ori: 0.15` (was 0.4 rad). Same start (P_dtight 60k), clips and length (to 70k), and the first run
on this branch that trained with the 0–40 ms delay. Pass mark (`scripts/check_static_pitch.py`): |pitch| < 3° standing
and at the end of each clip → hold, no falls.

Each cell is ssoftb2 70k / ssoftb 70k / P_dtight 60k (same screens as above).

| | Stiff, 20 ms | Soft ground, 20 ms | Stiff, 40 ms |
|---|---|---|---|
| Falls | 0 / 0 / 0 | 0 / 0 / 3 of 80 | 0 / 0 / 0 |
| Hold-still max \|pitch\| (mean, + = nose down) | **1.4 (+0.2)** / 7.8 / 3.4° | 3.0 (+0.5) / 9.0 / 20.0° | **1.2 (+0.2)** / 7.7 / 2.9° |
| Pitch at the end of each hold | **0.1–0.2** / 7.2–8.0 / 1.5–1.7° | **0.3–0.4** / 7.6–8.1 / 1.9–2.8° | – |
| Joint error at the end of each hold | **58–60** / 32–34 / 38–39° | **55–56** / 34–35 / 38–39° | – |
| Peak force / longest > 27 N m | 28.4 N m, 60 ms / 29.1, 40 / 27.8, 20 | 30.0, 80 / 30.0, 100 / 30.0, 120 | 28.1, 40 / 30.0, 80 / 29.5, 100 |
| Travel, avanti_01896 (clip 0.52 m) | 0.42 / 0.51 / 0.59 m | 0.28 / 0.45 / 0.57 m | 0.46 / 0.52 / 0.63 m |

Pitch check: every check passes except soft-ground hold-still, at 3.0° (on the limit).

**The trunk is level, but the legs are not in the hold pose.** Standing 9 s on hold-still (stiff, 20 ms, mean of 10 envs):

| | Trunk height (clip 44.1 cm) | Pitch | Knee (calf) error, FR / FL / RR / RL (+ = straighter) |
|---|---|---|---|
| ssoftb2 70k | **48.6 cm** | +0.1° | +24 / +33 / **+57** / +21° |
| ssoftb 70k | 45.9 cm | +6.5° | −4 / −2 / +35 / +21° |
| P_dtight 60k | 45.1 cm | +1.7° | +2 / +18 / +39 / +12° |

ssoftb2 trades the forward lean for straightened knees, standing 4.5 cm tall with the rear-right knee close to
straight. All three already straighten the rear knees somewhat; the penalty made it the way to stay level.
It also travels less on the trot clips (0.42 of 0.52 m, 0.28 on soft ground). **Not for hardware.**

Next: hold the leg pose as well as the trunk on standing frames: a static-gated joint-position term (same gate),
or a tighter `reward_std_joint_pos` there, plus a trunk-height term, keeping `base_stance_tilt`. The pass mark
should then also check the joints (robot side: every joint within 5° of the hold pose).

## edpose: S_soft_d from ED_56k + standing joint-pose and trunk-height terms

ssoftb2 showed that the tilt penalty alone buys a level trunk with straightened knees, and the robot side found it inherits
P_dtight's stance. edpose starts from **ED_56k** (the robot side's best hold) with Kamil's S_soft_d recipe
(= ssoftb2 with foot swing −2) plus two terms on standing frames only (same gate as the tilt term):
`reward_w_base_stance_pose −10` (per rad of mean joint error vs the clip) and `reward_w_base_stance_height −30`
(per m of trunk height error). `configs/edpose_overrides.json`; ED_56k → 72k, 4096 envs, real 0–40 ms delay.
So edpose vs S_soft_d is an A/B of the two terms.

Standing 9 s on hold-still (stiff, 20 ms, 10 envs, `ssoftb_eval/posture_edpose.txt`):

| | Trunk height (clip 44.1 cm) | Pitch | Worst joint error |
|---|---|---|---|
| **edpose 72k** | **43.8 cm** | **+0.0°** | **5°** (every joint within ±5°) |
| ED_56k | 42.9 cm | +2.9° | 10° (FL knee) |
| ssoftb2 70k | 48.3 cm | +0.2° | 56° (RR knee) |

Screens (each cell edpose 72k / ssoftb2 70k / P_dtight 60k):

| | Stiff, 20 ms | Soft ground, 20 ms | Stiff, 40 ms |
|---|---|---|---|
| Falls | 0 / 0 / 0 | 0 / 0 / 3 of 80 | 0 / 0 / 0 |
| End-of-hold joint error (accept ≤ 10°) | **8** / 58–60 / 38–39° | **8–11** / 55–56 / 38–39° | – |
| End-of-hold pitch | 0.1–0.2 / 0.1–0.2 / 1.5–1.7° | 0.3–0.4 / 0.3–0.4 / 1.9–2.8° | – |
| Hold-still max \|pitch\| | 1.1 / 1.4 / 3.4° | 2.8 / 3.0 / 20.0° | 1.1 / 1.2 / 2.9° |
| avanti_02466 travel (accept ≥ 0.8) | 0.77 / 0.83 / 1.08 | 0.69 / 0.72 / 0.90 | 0.87 / 0.97 / 1.15 |
| Rear / front foot lift (accept ≥ 0.8) | **2.3** / 0.9 / 1.3 | 1.5 / 1.6 / 2.7 | 2.3 / 1.0 / 1.1 |
| Peak force, longest > 27 N m | 30.0, 60 ms / 28.4, 60 / 27.8, 20 | 30.0, 200 / 30.0, 80 / 30.0, 120 | 29.8, 60 / 28.1, 40 / 29.5, 100 |
| Max \|hip\| | 11.5 / 12.2 / 11.9° | **20.4** / 12.4 / 13.7° | 12.5 / 16.2 / 14.2° |

`check_static_pitch.py` (now also end-of-hold joint error ≤ 10°): edpose passes everything on the stiff floor at
20 and 40 ms; on soft ground one check fails (curva → hold ends 10.5° off). The strict "all joints ±5° within 2 s"
recovery is met in 0–10 % of runs (ED_56k does not meet it either).

**The stance is fixed: hold pose as good as ED_56k's, level trunk, right height.** Open: rear feet lift 2.3× the
front (the overshoot that stopped S_soft_b, here with swing −2), avanti_02466 travel just under 0.8, 30 N m peaks
(no checkpoint meets < 25 N m with real delay), and |hip| up to 20° on soft ground. Candidate for the robot side's
screen; not yet cleared for hardware.
