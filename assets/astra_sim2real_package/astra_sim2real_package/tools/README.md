# Phase 0 tools (replay of real black-box logs in the RL repository's MJCF)

Python 3.11+, `mujoco`, `numpy`, `pandas`, `cma`, `pyyaml`.

Setup:
- Unzip the session zips of `astra_blackbox_all_part1-3.zip` into one folder and set
  `ASTRA_BLACKBOX_DIR` to it (default `./blackbox_sessions`).
- Set `ASTRA_RL_REPO` to your clone of `quadruped-locomotion` (the MJCF is read from it).

| File | What it does |
| --- | --- |
| `bb.py` | Loads a session zip; joint angles in your convention (`q_sim`), per-session zero fix, IMU in the trunk frame |
| `their.py` | Loads `assets/robots/astra/mjcf/astra.xml` with a floor; optional disc foot |
| `phaseA.py` | Convention and IMU checks on the Show routine |
| `drops.py` | Extracts the drop tests (passive profiles A-D) and replays them with the rigid model |
| `sea.py`, `sea_drop.py` | Series-elastic actuator and drop replay with it |
| `trot.py` | Replays a trot with the robot's own commands and feedforward (rigid or elastic) |
| `trot_index.py`, `trot_set.py` | Lists all trots; de-duplicates; train/test split by session |
| `fit2.py` | CMA-ES fit of the elastic model on train drops + 30 train trots |
| `eval_final.py` | Held-out evaluation of the three model versions |
| `realdrops.pkl`, `trot_index.json` | Pre-extracted drop data and trot list (so fitting does not re-scan the archive) |
| `fit2_result.json` | Fitted parameters |

Column names inside the logs are Italian (see the archive README for a glossary).
