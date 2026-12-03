# B2a: Astra on the SuperMimic side (spec, 2026-12-02, investigation stage)

Phase B (AMP, DeepMimic) on Astra needs a motion library of Astra clips, which is built in
the SuperMimic repo (`/home/aimlab/code/supermimic-quadruped`, "SM" below). SM has no Astra
robot yet: `scripts/import_robot.py --sync` has never run for Astra, and
`configs/algorithms/{deepmimic,supermimic}.yaml` `backend.robot_specs` list only go1 and
testdog.

The robot every PPO run since 11-21 trains with, including the chosen K preset, is
`configs/robots/astra_stance2.yaml`. It is a hand-made copy of `astra.yaml` with a
different standing pose: hip abduction 0.20 rad inward, thigh 0.65, calf -1.10. Its header
says "Do not run --sync on it" and plans a 3-value `--stance` for the importer. Today the
importer's `--stance` takes (thigh, calf) with the hip at 0, and the SM retarget config's
`stance` is also (thigh, calf) (`src/quadruped_rl/robots/supermimic_port.py:88`). So it is
not yet known whether SM's retargeting can represent a hip-abducted standing pose at all.

## This stage: investigate and propose, writing nothing to SM

Answer these with file:line evidence:

1. Why must `--sync` not run on `astra_stance2`? What would it write into SM, and which
   part would be wrong (the stance, the name, the registry, the assets)? Run it against a
   scratch copy of SM if that is the cleanest way to find out: `cp -a` SM into the
   scratchpad and pass `--supermimic-root`. Never run it against the real SM.
2. Where SM retargeting uses the standing pose (retarget config `stance`, the spec's
   default pose, `nominal_root_height`, the check at `supermimic_port.py:391`), can a nonzero
   hip abduction be represented? If not, what is the smallest change: in SM, in
   `supermimic_port.py`, or both?
3. How do AMP and DeepMimic in this repo use the clips' joint angles? Does a library
   retargeted with the hip at 0 conflict with a policy whose default hip is 0.20 (for
   example AMP's discriminator features, or DeepMimic's pose reward)? How big is the effect:
   is it one constant offset per hip joint?
4. Is `tests/test_quadmotion_robot.py` in SM parametrised over registered robots, so it
   would cover Astra once registered? Which python environment does SM use? Check whether
   the `mujoco` conda env can import `supermimic`.

Then propose a plan for the implementation stage, at most 25 lines. It should get to: an
SM spec and retarget config for a robot whose standing pose and model match
`astra_stance2.yaml`, `robot_specs` entries mapping it, and the SM robot test passing. Give
the files to change, the order, and the risks. Hard constraint: no numeric value in
`configs/robots/astra_stance2.yaml` and nothing in `assets/robots/astra/` may change,
because the K policies were trained with them.

## Out of scope

Writing to the real SM repo, changing the robot configs or assets, building the dataset,
committing.

---

# B2b: implementation stage (2026-12-02)

What the investigation found (summary): `--sync astra_stance2` today drops the 0.20 rad hip,
fails the stance-height check at `supermimic_port.py:390` (0.459 m against 0.4808 m), and
leaves a wrong retarget yaml and assets behind. It uses flat_velocity's effort_relative action
scale instead of K's absolute 0.25. It never maps the robot in `deepmimic.yaml`. SM retargeting
places the feet under the thigh joints (hip 0) and cannot represent an abducted stance. A
hip-0 library would make AMP's style reward pull the hips back to 0, undoing the low-torque
stance.

Decision: keep the SM robot name `astra_stance2` (it matches K's robot and `data/npz/{robot}`).
Teach SM a 3-value stance, and fix the port.

## Where to work

- SM is not under git. **Never write to `/home/aimlab/code/supermimic-quadruped`.** Work in a
  fresh copy: `cp -a` it to `<scratchpad>/sm_work`, but leave out `data/raw` and `data/npz`
  if they are large (check with `du` first; tests may need `data/npz/go1` or `testdog`, so copy
  what the tests read). Keep a pristine copy at `<scratchpad>/sm_orig` (same exclusions) for
  the diff.
- This repo: branch `ppo-tuning`, no commit.

## SM changes (in sm_work)

1. `src/quadmotion/robot.py`: `stance` accepts `[thigh, calf]` (hip 0, as today) or
   `[hip, thigh, calf]`. The hip value is given for the right legs and mirrored per leg,
   using the same sign convention as SM's spec `HOME`. Verify the convention numerically
   against `configs/robots/astra_stance2.yaml` `default_joint_pos`, leg by leg.
   `nominal_root_height` uses forward kinematics with the hip. Add `stance_feet()`: the four
   standing foot positions relative to the root. Keep `stance` as (thigh, calf) for existing
   callers if that is the least invasive (e.g. a separate `stance_hip` field); choose and say why.
2. `src/quadmotion/dog.py` (~249) and `cyberdog.py` (~93): take the lateral base of the foot
   targets from `stance_feet()` instead of the thigh position, so a retargeted rest pose
   reproduces the abducted stance.
3. `tests/test_quadmotion_robot.py` (~147-149): set the full stance per leg, so the layout
   test holds for a 3-value stance. Add a test that, for a hip-0 robot (go1, testdog, rover),
   `nominal_root_height` and the retarget targets are unchanged from the old formula.
4. `docs/PORTING.md` (~31): document the 3-value form.

## This repo's changes

5. `src/quadruped_rl/robots/supermimic_port.py`:
   - `retarget_yaml` writes 3 values when the hip is nonzero.
   - On any failure after writing (including the :390 PortError), remove everything this
     call wrote: the retarget yaml and the asset dir.
   - `sync` also inserts the robot into `configs/algorithms/deepmimic.yaml` `backend.robot_specs`,
     like `supermimic.yaml`.
   - The action scale comes from a given task config instead of always flat_velocity.
6. `scripts/import_robot.py --sync NAME`: a `--preset PRESET` option whose resolved task
   config supplies the action settings. For astra_stance2, `--preset astra_K_heading` must give
   absolute 0.25 for all joints.
7. `configs/robots/astra_stance2.yaml`: header comments only (replace "Do not run --sync on
   it" with the sync command and the reason). **No numeric value may change, and nothing in
   `assets/robots/astra/` either.**
8. Tests for 5 and 6 (CPU, no simulation): retarget_yaml with a nonzero hip; cleanup after a
   failure; the deepmimic.yaml insertion (on a temp copy of the config); and the action scale
   from a preset.

## Run and check (one python process at a time, each under `timeout 600`, CPU only)

9. `python scripts/import_robot.py --sync astra_stance2 --preset astra_K_heading --supermimic-root <scratchpad>/sm_work`.
   It writes this repo's `supermimic.yaml` and `deepmimic.yaml` (expected, tracked).
10. Check that `robot_spec_differences` (supermimic backend) between astra_stance2 and the
    generated spec is empty, and that the standing foot positions from SM's stance match
    MuJoCo forward kinematics of `astra_stance2.yaml`'s default pose within 1 mm per foot.
11. In sm_work, with the mujoco env and `PYTHONPATH=src`:
    `python -m pytest -q tests/test_quadmotion_robot.py tests/test_go1_spec.py` (and any other
    quadmotion test that is quick on CPU). If a failure comes from mujoco 3.11 against SM's 3.16
    pin rather than from these changes, show that it fails on sm_orig too.
12. This repo: `python -m pytest -q` (the full suite) and
    `python scripts/train.py --algo deepmimic --robot astra_stance2 --dry-run` (the robot_specs
    lookup must resolve; a missing-clips error at dry-run is acceptable, so report it).
13. Deliverables: `<scratchpad>/sm_astra.patch` (`diff -ruN sm_orig sm_work`, minus caches),
    a list of new SM files, and the commands to apply it to the real SM. The user applies it,
    or Claude does after approval, with a backup tarball first.

## Out of scope

Writing to the real SM; building the dataset (the user's step, in SM); changing any robot
number or asset; committing.
