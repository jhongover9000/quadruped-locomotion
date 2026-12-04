# B3/B4 prep: AMP and DeepMimic on Astra, ready before the clips land (spec, 2026-12-03)

Phase A is done: the PPO baseline is `ppo_rough_astra_v2` (K_3000 s1 at 3000). B3 trains
AMP on Astra with the K preset (rough_velocity, heading commands, J terrain and rewards) and
compares it with v2 on the courses. B4 trains DeepMimic on Astra, scored on clip tracking.
Both wait for the astra_stance2 clip library (B2, built by the user in SuperMimic). This spec
covers the code that can be written and tested now, without real clips, so B3 can start the
day the library exists.

Branch: create `amp-deepmimic` from `ppo-tuning` (after the v2 release commit). Work there.

## What the code survey found (12-03)

- Presets are algorithm-agnostic: `--algo amp --preset astra_K_heading` already gives AMP on
  rough_velocity for astra_stance2 with K's full reward set, through `scripts/train.py:175-199`.
- Nothing in AMP, DeepMimic or the SuperMimic backend is Go1-specific. Joints and the root
  body come from the robot YAML; the root is looked up by name (`trunk` for Astra).
- **The one real problem:** AMP's base-height feature is the root height minus the env
  origin height (`src/quadruped_rl/algorithms/amp/features.py`, `env_features`). The clips
  are recorded on flat ground, so on slopes, stairs and blocks the feature is wrong by the
  terrain height, and the discriminator would punish the policy for climbing.
- `scripts/motions.py --check N` checks shapes, quaternions, finiteness and joint order, but
  not what AMP needs: fps equal to the control rate (50 Hz), the root body present in
  `body_names`, and manifest `category` values in `amp.motions.categories`. A library that
  passes `--check` can still make AMP raise "No style clips".
- DeepMimic needs `--task motion_tracking`; with `--preset astra_K_heading` it fails
  `check_compatible`, and even with the task given only `robot` and `max_iterations` of the
  preset would apply. So B4 does not use the K preset.

## Deliverables

1. **Base-height feature mode.** A config key `amp.base_height` with values:
   - `origin`: today's behaviour (default, so Go1 runs and the B1 check are unchanged);
   - `none`: the feature is left out of both `clip_features` and `env_features`, and the
     discriminator input shrinks by one per frame.

   The PPO reward already keeps the base height in a band (the D rewards' `base_height`
   term), so the style prior does not need it on terrain. Do not implement a terrain-height
   variant; if one is easy (a height query already available on the env), say so in the
   report, with the file:line, and do not build it.
   Make sure the feature dimension used to build the discriminator comes from the actual
   feature tensor (or the same mode switch), not a hard-coded `2 J + 10`. A checkpoint saved
   with one mode must fail loudly, not silently, when loaded with the other.
2. **Preset `configs/experiments/astra_K_amp.yaml`:** inherits `experiments/astra_K_heading.yaml`,
   sets `algo: amp`, `amp.base_height: none`, `max_iterations: 3000` (K went on improving to
   3000). Header comment in the style of the other presets: what it is and the command
   `python scripts/train.py --preset astra_K_amp`. Leave the task and style weights at the
   amp.yaml defaults (0.5 / 0.5). Check how `algo_set` reaches the `amp:` block and use the
   same mechanism the other presets use.
3. **AMP readiness in `scripts/motions.py`.** A flag `--amp` (with `--robot`) that loads the
   library through the same code path AMP uses (`style_clips` in
   `src/quadruped_rl/algorithms/amp/agent.py` and its filters, not a copy of them) and prints:
   clips per manifest group and category, how many clips AMP would keep, total kept seconds,
   any clip whose fps differs from the control rate, whether the root body is in
   `body_names`, and the feature dimension for each `base_height` mode. Exit 1 if AMP would
   keep zero clips or any kept clip fails a check. If `style_clips` needs an env or a full
   config, factor the clip selection into a function both use.
4. **Tests** (CPU, in `tests/`, not marked `sim` unless they build an env): build a tiny
   synthetic astra_stance2 library in `tmp_path` (2 to 3 clips of 1 s at 50 Hz with the
   joint order of `configs/robots/astra_stance2.yaml`, `trunk` in `body_names`, a
   manifest with `name, keep, group, category`), then check: the selection keeps the right
   clips; `clip_features` has dimension 2 J + 10 with `origin` and 2 J + 9 with `none`; a clip at
   25 Hz and a library with no matching category are both reported by `motions.py --amp`
   with exit code 1. Use `SUPERMIMIC_ROOT` or the config's `dir` to point at the tmp library;
   never write into `data/` or the SuperMimic repo.
5. **Docs.** In `docs/specs/amp.md`, a short "Astra / rough terrain" section: the
   base-height issue, the new key, the preset, and the readiness check. Fix the
   `configs/algorithms/amp.yaml` comment on line 5 to point at the new key.

## Acceptance checks (CPU only; do not launch training or any GPU job)

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
cd /home/aimlab/code/quadruped-locomotion
CUDA_VISIBLE_DEVICES= python -m pytest -q tests                  # all pass (was ~110)
CUDA_VISIBLE_DEVICES= python -m pytest -q -m sim tests           # all pass
CUDA_VISIBLE_DEVICES= python scripts/train.py --preset astra_K_amp --dry-run
CUDA_VISIBLE_DEVICES= python scripts/train.py --algo amp --robot go1 --task flat_velocity --num-envs 1024 --max-iterations 300 --dry-run   # unchanged
CUDA_VISIBLE_DEVICES= python scripts/motions.py --robot go1 --amp            # real Go1 library: exit 0, ~428 clips
CUDA_VISIBLE_DEVICES= python scripts/motions.py --robot astra_stance2 --amp  # no library yet: a clear "not found" message, exit 1, no traceback
```

Run python one process at a time (this machine hangs with two). If a test hangs at 100% CPU
in `import warp` for 10 minutes, kill it and retry once.

## For the user later (not part of this task)

- B3: after B2, `python scripts/motions.py --robot astra_stance2 --amp`, then
  `python scripts/train.py --preset astra_K_amp --seed 1`, then the courses (ladders,
  gauntlet_directions) against `ppo_rough_astra_v2`.
- B4: `python scripts/train.py --algo deepmimic --robot astra_stance2 --task motion_tracking`
  (default 2000 iterations; DeepMimic has run on the Go1 GPU only for 300, so watch for
  negative early returns and see `docs/specs/deepmimic.md` on `init_noise_std`).

## Out of scope

Training, changing reward terms or the K/J presets, DeepMimic code, the SuperMimic repo,
a terrain-height feature, committing.
