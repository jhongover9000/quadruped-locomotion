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
