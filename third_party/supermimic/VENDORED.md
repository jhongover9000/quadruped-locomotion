# Vendored: SuperMimic for quadrupeds

**Origin.** The GitHub zip of
[supermimic-quadruped](https://github.com/Houserz/supermimic-quadruped) (MIT, `LICENSE`);
its own upstream lineage (SuperMimic-Reproduced, the Rover X1 models, the motion sources)
is in `THIRD_PARTY_NOTICES.md`.

**History before it moved here.** It lived as a separate local git repository,
`supermimic-quadruped`, next to this one, with two commits:

- `8e1c952`: the zip as found on 2026-12-02;
- `aa469a9`: Astra (`astra_stance2`): 3-value stance `[hip, thigh, calf]` in quadmotion,
  retargeting around the standing feet.

This directory is `git archive aa469a9` of that repository (2026-12-03). The old checkout,
with its `.git`, was kept on the original workstation as
`~/code/supermimic-quadruped.moved-20261203`.

**Maintenance.** We maintain it here now: modify it in place and commit the changes with
this repository. There is no upstream to sync with. The adapter that trains it through
`scripts/train.py` is `src/quadruped_rl/algorithms/supermimic/` (see `docs/supermimic.md`);
it finds this directory by default (`backend.find_root`; `$SUPERMIMIC_ROOT` or
`backend.root` override it).

**Running its scripts and tests** (conda env `mujoco`, not its `uv` setup):

```bash
cd third_party/supermimic
PYTHONPATH=src python scripts/data/build_dataset.py --robot go1
PYTHONPATH=src python -m pytest -q tests/test_quadmotion_robot.py
```

The parent repository's pytest and ruff skip `third_party/`; this directory keeps its own
`pyproject.toml` settings.

**Local only, gitignored:** `data/` (raw captures and built `npz/` libraries; the motion
data is CC BY-NC / research-only and must never be committed), `logs/` (its training runs)
and `out/`.
