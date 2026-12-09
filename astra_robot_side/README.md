# Astra – robot-side code (8 Dec 2026)

This is the code that runs on Astra's Raspberry Pi 4 (pi3hat, 12 moteus r4.11 boards, 10:1 cycloidal reducers), plus the
series-elastic actuator model for training. It is meant for the `hardware-interface` branch.

| Path | What it is |
|---|---|
| `robot/astra_server.py` | The control server: CAN loop, ARM and homing, stand-up, trot, sit-down, safety, black box, websocket API. |
| `robot/astra_policy.py` | Policy mode: v1 sequences, the SuperMimic runner and the PACE session. |
| `robot/astra_mimic.py` | The SuperMimic numpy actor: decoder-only per step, latent precomputed per frame, run in a worker thread. |
| `robot/astra_pace.py` | Loads and checks the PACE chirp files, and builds the per-run summary. |
| `robot/astra_gui.py` | Desktop GUI (PyQt). The Policy tab is in English. |
| `robot/bb_mimic.py` | Black-box analysis for the mimic runs. |
| `sea/` | `AstraSEA`, the torch series-elastic actuator, with its README and test. |
| `GROUP_ANSWERS.md` | Answers to your PACE questions. |
| `clips/` | our 130 trot clips (forward, sideways, turn in place, curves) used for SuperMimic training |

Nothing here contains credentials.

## PACE results (8 Dec)
- `PACE_RESULTS.md`: summary of the 12 runs and a first look at the frequency response.
- the separate zip `astra_pace_data_2026-12-08.zip`: the two black boxes.
- `pace_quicklook.py`: the script used for the summary.

`robot/astra_policy.py` includes a one-line fix for an index error at the end of the session. That fix is not yet deployed on the robot.
