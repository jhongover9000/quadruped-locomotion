# Released policies

## Where the weights are (since 9 Dec 2026)

The policy weights (`policy.onnx`, `model.pt`, training checkpoints) are **no longer tracked in git**.
They live on the Hugging Face Hub in one public repo, one folder per checkpoint:

**https://huggingface.co/Sparterr/Astra_policies**

| Release folder here | Hugging Face folder |
|---|---|
| `supermimic_astra_P_dtight_60k` | `supermimic_astra_P_dtight-step60000` |
| `supermimic_astra_ED_56k` | `supermimic_astra_ED-step56000` |
| `supermimic_astra_D_tight_56k` | `supermimic_astra_D_tight-step56000` |
| `supermimic_astra_R2_hip01_60k` / `_64k` / `_68k` | `supermimic_astra_R2_hip01-step60000` / `-step64000` / `-step68000` |
| `supermimic_astra_D_strong_60k` | `supermimic_astra_D_strong-step60000` |
| `supermimic_astra_A_tight_b_64k` | `supermimic_astra_A_tight_b-step64000` |
| `supermimic_astra_A_full_56k` | `supermimic_astra_A_full-step56000` |
| `supermimic_astra_50k` | `supermimic_astra_base-step50000` |
| `astra_hw_finetune_75k` (do not deploy: hip splay) | `supermimic_astra_hw_finetune-step75000` |
| `ppo_rough_astra_v1` / `_v2` | `ppo_rough_astra_v1-step1500` / `ppo_rough_astra_v2-step3000` |

Each Hugging Face folder holds the same files as the folder here plus the weights and the
SuperMimic training checkpoint (`checkpoint/ckpt_*.pt`). Get one with

    hf download Sparterr/Astra_policies --include "supermimic_astra_P_dtight-step60000/*" --local-dir .

The folders here keep the small files (`policy_spec.json`, README, eval results, test vectors) so the
interface and results stay reviewable in git. Older commits still contain the weights in Git LFS.
New exports: upload with `scripts/hf_upload_releases.py` (add the release to its table).

### Lab-box runs: lair-nyu/Astra_policies

Runs trained on the lab Linux box (branch `ssoftb-delay-fixes`, write-up `docs/specs/ssoftb.md`) are in a second
public repo with the same layout: **https://huggingface.co/lair-nyu/Astra_policies**

| Hugging Face folder | Notes |
|---|---|
| `supermimic_astra_edpose-step60000` / `-step64000` / `-step68000` / `-step72000` | ED_56k + Kamil's S_soft_d recipe + standing joint-pose and trunk-height terms. **Candidate**: 72k holds the pose like ED_56k (8°) with a level trunk; rear feet lift 2.3× the front. Waiting for the robot-side screen |
| `supermimic_astra_ssoftb2-step64000` / `-step68000` / `-step70000` | P_dtight 60k + PACE, real mass, soft contact, **real 0–40 ms delay** (the three sim fixes), standing-pitch penalty. **Not for hardware**: level, but stands 4.5 cm tall on straightened knees |
| `supermimic_astra_ssoftb-step64000` / `-step68000` / `-step70000` | **Not for hardware**: trained without delay (bug), stands ~8° nose-down. Kept for the comparison |

    hf download lair-nyu/Astra_policies --include "supermimic_astra_ssoftb2-step70000/*" --local-dir .

These checkpoints are saved on Linux and load directly. Kamil's checkpoints above pickle Windows paths: convert them
with `third_party/supermimic/scripts/convert_windows_ckpt.py` before loading on Linux. Upload new lab-box runs
with `scripts/hf_upload_lair.py` (add the run to its `RUNS` table).

## Hardware tests, 9 Dec 2026

First SuperMimic tests on the robot (P_dtight_60k and ED_56k): raw black boxes on the GitHub release
[astra-hw-2026-12-09](https://github.com/jhongover9000/quadruped-locomotion/releases/tag/astra-hw-2026-12-09),
summary in `astra_robot_side/HW_TESTS_2026-12-09.md` on branch `astra-robot-side`.
**The turn tests and the first forward run (10:39) were on a softer mat (foam)**; only the second forward run
(10:48) was on the hard floor, where ED_56k walked repeatably with a good gait but only ~47% of the reference
distance (rear feet barely lift).
The rear-knee sag of ED_56k on the turn clip (rear knees to −98°, trunk pitch −12°, stuck crouched after the clip) should be read with that
in mind: the overnight policies were judged in a stiff-contact simulator (feet sink < 1 mm), and
P_dtight_60k already fell once in 10 rollouts on soft ground in our sim.

## Release format

Policies approved for hardware, exported by `scripts/export_policy.py`. One folder per release:

    <algo>_<task>_<robot>_v<N>/
        policy.onnx        the actor; input "obs" [batch, n_obs], output "action" [batch, 12],
                           observation normalization baked in
        model.pt           the PyTorch checkpoint it was exported from
        policy_spec.json   the machine-readable contract: observation terms and slices, joint
                           order and default pose, action mapping, kp/kd and torque limits,
                           control rate, command ranges, hardware sign/offset, source run,
                           checkpoint and git commit
        config.yaml        the exact training config
        robot.yaml         the robot section of that config
        eval/              course/tour summaries (--eval) and the plain-MuJoCo sim2sim result
                           (--sim2sim, eval/sim2sim/)
        README.md          Hugging Face model card: what the policy is, the contract in prose,
                           evaluation, known limits, how to run it; the hardware test outcome
                           goes here

Make one with

    python scripts/export_policy.py outputs/ppo/rough_velocity/<run>/ --checkpoint model_N.pt \
        --name <release> --eval outputs/courses/<course>/ --sim2sim

It refuses to overwrite an existing release without `--force`. Publishing on the Hugging
Face Hub (pick a license first; the model card has a TODO for it):

    hf upload <user>/<release> policies/released/<release> . --private
