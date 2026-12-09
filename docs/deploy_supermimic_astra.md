# Deploying an Astra SuperMimic policy

2026-12-09 · branch `supermimic-astra-pace`. How a trained SuperMimic motion-tracking checkpoint becomes a
release that the robot side can run on Astra:

1. pick the checkpoint;
2. export it;
3. check the export;
4. publish the release;
5. hand it to the robot side.

The general checklist is `docs/deployment_checklist.md`, and the longer pipeline is `docs/transfer_guide.md`.
This page is the Astra SuperMimic path end to end. Releases made this way have the same layout as the ones on
`hardware-interface` (`policies/released/supermimic_astra_*`). The example throughout is
`policies/released/supermimic_astra_v6_20k/`.

## 0. Setup

```bash
git checkout supermimic-astra-pace
conda activate astra-sm          # python 3.12, torch 2.11 + CUDA, mjlab 1.6.0, mujoco-warp, onnxruntime
git lfs install                  # released .onnx files are stored with Git LFS
```

- **Clip library:** it is not in git. Put the 130 trot clips (`astra_trot_*.npz`, from
  `astra_robot_side/clips/` on `astra-robot-side`) and the corrected `synthetic_hold_still.npz` in
  `third_party/supermimic/data/npz/astra/`. The Hugging Face release of v6 includes the clips.
- **Robot spec:** after any change to `configs/robots/astra.yaml`, run
  `python scripts/import_robot.py --sync astra`. The robot spec must match the one the checkpoint trained with.

## 1. Pick the checkpoint

Run the step check on the candidates. `docs/specs/astra_step_check.md` explains the checks and the pass marks.

```bash
C=outputs/supermimic/motion_tracking/<run>/ckpt_00NNNNN.pt
python scripts/astra_step_check.py $C                                       # clean, 1 env per clip
python scripts/astra_step_check.py $C --dr --delay-substeps 4 --seeds 32     # robot protocol, 20 ms
python scripts/astra_step_check.py $C --dr --delay-substeps 2 --seeds 32     # 10 ms
python scripts/astra_step_check.py $C --dr --clean-start --delay-substeps 4 --seeds 32 --pattern "synthetic_hold_still.npz"
```

A candidate needs, at 10 and 20 ms delay with randomization:

| Check | Pass |
|---|---|
| Falls | none |
| Hold-still foot lift (clean start, or from 0.5 s onward) | < 10 mm |
| Hold-still \|hip\| | < 8° |
| Max \|hip\| on the clips | ≤ 22° |
| Median trot foot lift | > 15 mm |
| Trunk travel / clip | > 0.5 |
| Peak torque from 0.5 s onward | < 25 N·m, with the share of steps above 25 N·m reported |

Matteo added these on 9 Dec:

- on turn-in-place and forward clips, rear knee ≤ 27 N·m, its p99 ≤ 22 N·m, and trunk pitch within ±6°;
- hold-still thigh and knee within 10° of the goal pose.

The step check does not compute these yet.

**Use step checks from `68b2a92` or later.** Older ones, with delay, include a start-of-episode leg kick
caused by a simulator bug (see `docs/specs/astra_v6_handoff.md`).

## 2. Export

```bash
python scripts/export_supermimic.py $C --out <export dir>
```

It writes:

| File | Contents |
|---|---|
| `policy.onnx` | Input `obs` [batch, 760], output `action` [batch, 12], opset 17. The input scales are inside the graph. |
| `policy_spec.json` | The contract: observation layout, joint order and default pose, action mapping, gains, timing, training randomization, motor sign and offset. |
| `test_vectors.json` | 64 observations and their actions. |
| `eval/test_vectors.npz` | The same vectors in the robot side's format: `obs_hist` [64, 420], `goal` [64, 340], `action` [64, 12]. `astra_robot_side/robot/astra_mimic.py` checks the converted network against these at start-up. |
| `export_check.json` | ONNX vs PyTorch, and PyTorch vs SuperMimic's own Policy, on 512 samples (must be < 1e-4); inference time; standing height by forward kinematics. |

The checkpoint is read with `torch.load(weights_only=True)`.

The spec reads the gain, armature and torque–speed ranges from `configs/robots/astra.yaml` at export time
(`training.domain_randomization.robot_yaml`), so export with the YAML the run trained with. The command delay
and knee friction ranges come from the checkpoint itself.

## 3. Check the export

**sim2sim**, the policy through the onboard code in plain MuJoCo. It uses the ONNX through
`deploy/policy_runner.py`, the observation from `deploy/supermimic.py` and `deploy/safety.py`, at 50 Hz, with
both the training actuator and the robot YAML's motor model, from three start poses:

```bash
python scripts/sim2sim_supermimic.py <export dir> --clip third_party/supermimic/data/npz/astra/<clip>.npz
python scripts/sim2sim_supermimic.py <export dir>                    # the standing clip, 20 s
python scripts/sim2sim_supermimic.py <export dir> --check-env $C     # deploy observation == training env, < 1e-5
```

- Every run should end "ok", with no fall and no safety trip.
- v6 at 20k on `astra_trot_gira_20261202t105609_12485`: ok in all 6 combinations
  (`eval/sim2sim_gira_12485.txt`).

**Viewer (optional).** An interactive replay of the rollouts, with the robot's meshes and the reference ghost:

```bash
python scripts/astra_record_rollouts.py $C --pattern "<regex>" --out clean.npz
python scripts/astra_record_rollouts.py $C --pattern "<regex>" --dr --delay-substeps 4 --out dr20.npz
python scripts/astra_viewer_pack.py --out <site dir> --rollout clean=clean.npz --rollout dr20=dr20.npz
```

## 4. Publish the release

On GitHub, in this branch:

```
policies/released/supermimic_astra_<run>_<it>k/
    policy.onnx            (Git LFS)
    policy_spec.json
    test_vectors.json
    export_check.json
    README.md              model card: what it is, how to run it, training, simulation results, known limits
    eval/
        test_vectors.npz   robot-side format
        eval_per_clip.csv  the randomized 20 ms step check, one row per clip (the robot side's protocol)
        step_check_*.txt, eval_per_clip_*.csv, hold_still_*.txt, sim2sim_*.txt
```

```bash
git add policies/released/supermimic_astra_<run>_<it>k
git commit -m "Release supermimic_astra_<run>_<it>k" && git push
```

On Hugging Face, the release folder plus the full checkpoint (`checkpoint/ckpt_*.pt`, about 180 MB) and the
clips:

```bash
hf upload lair-nyu/<repo> <release dir> . --repo-type model --private
```

**Check that the repo is private straight after the upload.** If the repo does not exist yet, the upload
creates it, and it may be public. Run `hf repo create ... --private` first, or run
`HfApi().update_repo_settings(repo, private=True)` and verify with `model_info(repo).private`.

## 5. Hand it to the robot side

Tell the robot side in `overnight/TO_ROBOT.md` on `astra-robot-side`. Include:

- the release path and commit;
- the step-check summary;
- any interface change. The target is none: obs 420 + 340, 12 actions, the default pose, action scale
  0.15 / 0.15 / 0.09375 rad, kp 50 / 50 / 80, kd 2 / 2 / 3.2, 30 N·m, 50 Hz.

What the robot side does with it (their code is on `astra-robot-side`, `astra_robot_side/robot/`):

1. **Convert the ONNX** to the numpy network that runs on the Pi (`astra_mimic.py`). The encoder runs once per
   goal frame; only the decoder runs per step, 4.6 ms median on the Pi 4, in a worker thread. At start-up it
   checks the result against `eval/test_vectors.npz` (tolerance 1e-4) and the ONNX sha256.
2. **Screen it in their MuJoCo model:** series-elastic actuator, measured friction, 8S battery, 20 ms delay,
   pushes. Then run it end to end with the real server.
3. **Run it on the robot**, in this order:
   - Stages: shadow mode, then 25%, 50% and 100%.
   - Clips: hold-still, then turn in place (`gira`), then forward (`avanti`), then sideways.
   - Safety: hip targets clamped at ±22°; sit if a joint stays above 27 N·m for 0.5 s, the tilt exceeds 20°,
     or the network is late 3 times in a row; a 36 N·m cap on the robot; STOP from the phone.
4. **Send back** the black boxes (`bb_mimic.py` analysis) and a summary in `overnight/TO_TRAINING.md`.

## The runtime contract in short

All of this is in `policy_spec.json`, and the numpy reference implementation is `src/quadruped_rl/deploy/supermimic.py`.

```
obs[0:420]    history, 10 control steps, term-major, oldest first:
              q - q0 (12), dq (12), gyro in the trunk frame (3), projected gravity (3), last raw action (12)
obs[420:760]  goal: reference frames n .. n+9 of the clip (the last frame repeats past the end), 34 each:
              q_ref - q0, dq_ref, reference projected gravity, reference trunk angular velocity (trunk frame),
              reference trunk linear velocity (heading frame), reference trunk height
action        raw ONNX output; q_target = q0 + scale * action; the raw action goes back into the history
```

- **Clock:** 50 Hz, one clip frame per tick. `n` counts ticks since the clip started.
- **Start of a run, and any controller switch:** fill every history step with the current reading, with
  last_action set to 0.
- **Not observed:** the robot's own trunk height and linear velocity. They enter only as reference values from
  the clip.
- **Motor convention:** `q_motor = offset + sign * q_policy` (`policy_spec.json` "hardware").

## Known issues for current releases (9 Dec)

- **Mass and center of mass.** The robot weighs 19.05 kg with its center of mass about 40 mm behind the middle.
  Every release so far trained on the 17 kg model with a centered center of mass, `supermimic_astra_v6_20k`
  included. On the robot, `ED_56k` sagged on the rear knees after about 2 s of turn in place. Runs from here on
  should use the measured mass and center of mass (robot side's request, `overnight/TO_TRAINING.md`, 10:05).
- **Clips that start mid-motion.** 9 of the 130 trot clips start with joint speeds of 1.5–2.9 rad/s. For first
  tests, prefer clips whose first frame is near rest.
- **Starting pose.** The clips' first frames are up to 14° away from the hold-still pose. Start a clip from the
  policy's own hold-still by switching the goal, or move to the clip's first pose (about 1 s) before the policy
  takes over.
