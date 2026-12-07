# Astra sim-to-real package (4 Dec 2026)

From the robot side, for the RL team. Everything here was checked against real data from the robot
(199 black-box sessions, 12 Nov – 2 Dec 2026), replayed in your MJCF (`assets/robots/astra/mjcf/astra.xml`).

## In one table: how close the simulator is to the robot

Held-out data (26 drops, 127 trots from sessions never used for fitting). Closeness = 100% − mean error.

| Model version | Mean error | Closeness |
| --- | --- | --- |
| Your current model, as is | 46% | 54% |
| With the config corrections (C1–C7) | 39% | 61% |
| With the corrections + elastic actuator model (M5) | 26% | 74% |

Biggest single gain: trot roll oscillation error 126% → 29%. Joint angles agree within 0.8–1.0° in all versions.

## Contents

| Path | What |
| --- | --- |
| `corrections.md` | All corrections with values, reasons and the validation (start here; written for an agent to apply) |
| `configs/astra.yaml` | Your `configs/robots/astra.yaml` with every correction applied, lines marked `[C1]`..`[C7]`, `[M5]` |
| `model/series_elastic_actuator.py` | Reference implementation of the elastic actuator (numpy; port to torch for mjlab) |
| `model/fitted_params.json` | Fitted parameters and how they were fitted |
| `validation/validation_summary.csv` | Per-measure errors of the three model versions |
| `validation/eval_final.json` | Same, with sample counts |
| `calibration/joint_calibration.json` | Motor-to-URDF joint calibration (`q_urdf = sign * 2*pi*pos + offset`) |
| `tools/` | Scripts used for Phase 0 (replay, fit, evaluation); see `tools/README.md` |

Black-box data: `astra_blackbox_all_part1-3.zip` (sent separately, ~790 MB, README inside).

## What you need to do

1. Copy `configs/astra.yaml` over `configs/robots/astra.yaml`, run `python scripts/import_robot.py --sync astra`.
2. Add the power cap to the `dc_motor` actuator (M1).
3. Add the series-elastic actuator (M5) with physics step <= 2 ms, observing the motor angle.
   Until then, the config corrections alone already help (61% instead of 54%).
4. Decide the start pose / hand-over (M2) with us.
5. Send us the real policy file (the `.pt` in the repository is a Git LFS pointer).
