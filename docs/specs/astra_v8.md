# Astra SuperMimic v8 (started 2026-12-09)

Why: the robot side's review of v6 at 20k and their hardware tests (`overnight/TO_LUCA.md` 10:30,
`overnight/TO_TRAINING.md` 10:26 and the 10:31 correction, `astra_robot_side/HW_TESTS_2026-12-09.md` on
`astra-robot-side`):
- v6 does not keep the hold-still pose: rear knees about 40° straighter than the goal, in their model and in ours.
- The robot weighs 19.05 kg, with its whole-body center of mass about 40 mm behind the hip centre. Training used
  17.0 kg with -13 mm.
- `ED_56k` sags at the rear after a turn clip ends and stays crouched until lifted by hand. Their calibrated
  model reproduces this with the center of mass at -40 mm and 40 ms of command delay.

`astra_v7fix_s0` and `astra_standfix_s0` were stopped (17 kg, same loose hold).

## Changes from v6/v7

| | v6 / v7 | v8 |
|---|---|---|
| Mass | 17.0 kg | 19.05 kg: 2.05 kg added to the trunk, inertia scaled; DR ±1.905 kg point mass |
| Whole-body COM x | -13 mm, DR ±35 mm | -40 mm (trunk COM shifted -60 mm); DR trunk ±66 mm = whole body -10…-70 mm |
| Command delay | 5–25 ms | 5–40 ms (`action_delay_substeps` 1–8) |
| Joint tracking reward | weight 0.5, width 0.3 rad | weight 1.0, width 0.15 rad |
| Torque penalty threshold | 25 N·m | 22 N·m |
| Clips | 130 + hold-still (weight 50) | + 130 left-right mirrors + 60 chains hold→turn→hold→walk→hold (train); 12 chains from held-out clips (holdout) |

Config: `configs/robots/astra.yaml` (`supermimic.real_mass`, `action_delay_substeps`, `torque_penalty`,
`reward`), synced into `third_party/supermimic/src/supermimic/robots/astra.py` by
`python scripts/import_robot.py --sync astra`. The mass and COM are built into the model, so every evaluation
(step check, exporter checks, sim2sim through `robots/astra.py`) now uses 19.05 kg.

## Rebuilding the clips (not in git)

```bash
cd third_party/supermimic; N=data/npz/astra
python scripts/data/mirror_astra_clips.py --dir $N --manifest manifest.csv --out-manifest manifest_v8_mirror.csv
python scripts/data/chain_astra_clips.py --dir $N --manifest manifest_v8_mirror.csv --out-manifest manifest_v8_chain_train.csv --n 60 --source-group train
python scripts/data/chain_astra_clips.py --dir $N --manifest manifest_v8_chain_train.csv --out-manifest manifest_v8.csv --n 12 --seed 1 --source-group holdout --out-group holdout --prefix evalchain_
# then set synthetic_hold_still's weight to 50 in manifest_v8.csv (as in manifest_v7.csv)
```

Both scripts come from `hardware-interface`. They were adapted to our 4-column manifest and gained
`--source-group/--out-group/--prefix`.

## Runs

```bash
python scripts/train.py --algo supermimic --robot astra --seed {0,1} --num-envs 4096 --max-iterations 50000 \
    --run-dir outputs/supermimic/motion_tracking/astra_v8_s{0,1} --set motions.manifest=<abs>/manifest_v8.csv
```

3.2 it/s each with both on the GPU.

## Step check additions (`scripts/astra_step_check.py`)

- Thigh and knee error against the clip, after 0.5 s.
- Pose over the last second on hold-still: thigh and knee ≤ 10°.
- Chains: back at the hold pose over the last second, thigh and knee ≤ 5°, |pitch| < 3°.
- On turn and forward clips: rear-knee peak ≤ 27 N·m, its p99 ≤ 22 N·m, |pitch| ≤ 6°.

v6 at 20k, now at 19.05 kg, 20 ms, 8 seeds (`astra_v6_s0/stepcheck_realmass`):

| Check | Result |
|---|---|
| Hold-still pose, last 1 s | thigh 17.9°, knee 41.5° (FAIL) |
| Chains, last 1 s | knee median 40.3° (FAIL) |
| Rear knee and pitch | 20.9 N·m peak, 15.6 p99, pitch ≤ 4.5° (PASS) |

Screen v8 at 20, 30 and 40 ms delay.
