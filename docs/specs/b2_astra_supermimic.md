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
