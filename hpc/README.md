# Training on the cluster (Slurm)

A chain of Slurm jobs that trains every implemented method (PPO, rsl_rl PPO, AMP,
DeepMimic, SuperMimic) and builds the MPC baseline, evaluates the results and collects a
report. Each stage starts when the one it depends on has finished.

```
check ──┬──> ppo (array) ──> motions ──┬──> mimic (array) ─────────────────────────────────┬──> evaluate
        │                              └──> supermimic 1 ──> supermimic 2 ──> supermimic 3 ┤
        └──> mpc ──────────────────────────────────────────────────────────────────────────┘
```

`evaluate` also waits for `ppo` (however each finished). With `--parallel`, `motions`
starts right after `check` instead of after `ppo`.

| Stage | File | What it does | Time limit |
|---|---|---|---|
| check | `10_check.slurm` | GPU visible, tests pass, a few training iterations of every method (AMP and DeepMimic only if the motion library exists), offscreen rendering | 45 min |
| ppo | `20_train_ppo.slurm` | PPO velocity policies; one array task per algorithm × task × seed | 8 h each |
| mpc | `22_mpc.slurm` | Builds the convex MPC baseline (nothing to train), unless it exists | 10 min |
| motions | `30_supermimic_motions.slurm` | Builds the SuperMimic motion library, unless it exists | 3 h |
| mimic | `35_train_mimic.slurm` | DeepMimic and AMP; one array task per `MIMIC_RUNS` entry × seed, one time-limited job each | `MIMIC_TIME` (20 h) each |
| supermimic | `40_train_supermimic.slurm` | SuperMimic training, as chained segments of one run | 20 h each |
| evaluate | `50_evaluate.slurm` | Evaluation table, training curves, videos, gathered in one folder | 4 h |

`submit_pipeline.sh` submits them with dependencies; `config.sh` holds every setting;
`lib.sh` has the shared helpers. `nn_refinement_job_example.slurm` is the example these
were modelled on.

## First time

1. **Put this repository on scratch.** The defaults in `config.sh` expect
   `/scratch/$USER/quadruped-locomotion` (clone it, with Git LFS for the meshes). The
   SuperMimic reference implementation comes with it, vendored at `third_party/supermimic`
   (`SUPERMIMIC_ROOT` defaults to that). Its motion data is not in git; copying the built
   library from your workstation saves rebuilding it on the cluster:

   ```bash
   rsync -a ~/code/quadruped-locomotion/third_party/supermimic/data/npz/go1/ \
       <cluster>:/scratch/$USER/quadruped-locomotion/third_party/supermimic/data/npz/go1/
   ```

2. **Set up the environment on the login node** (needs internet):

   ```bash
   cd /scratch/$USER/quadruped-locomotion
   bash hpc/00_setup.sh
   ```

   It creates the `mujoco` conda environment, installs this repository, checks that the
   vendored SuperMimic and its Go1 spec are there, and downloads the raw motion captures
   only if no built library was copied.

3. **Check your settings** in `hpc/config.sh`: partition, GPU type, seeds, environment
   counts. Put personal overrides in `hpc/config.local.sh` (not committed), for example
   `MAIL_USER=you@university.edu` (by default completion mail goes to your git e-mail).

4. **Dry run** every stage with tiny settings (about 20 minutes of GPU time):

   ```bash
   SMOKE=1 hpc/submit_pipeline.sh
   ```

## Running

```bash
hpc/submit_pipeline.sh                      # everything, one stage after another
hpc/submit_pipeline.sh --parallel           # PPO and the motion branch at the same time
hpc/submit_pipeline.sh --only ppo           # a single stage
hpc/submit_pipeline.sh --skip motions       # leave a stage out (repeatable)
hpc/submit_pipeline.sh --id paper_v1        # name the submission (default: date_time)
hpc/submit_pipeline.sh --dry-run            # print the sbatch commands only
hpc/submit_pipeline.sh --local              # no Slurm: run the stages here in order
```

Watch with `squeue -u $USER`; logs are in `/scratch/$USER/logs/quad_*`.

**Order and failures.** A failed check cancels everything after it. A failed PPO task
does not stop the motion branch (motions, mimic, SuperMimic). Evaluation runs on whatever
finished training.

**Where results go.** Runs: `outputs/<algo>/<task>/<id>_<robot>_s<seed>/`. The report:
`outputs/pipelines/<id>/report/` with `evaluation.csv`, `training_*.png` (not for the
MPC baseline, which logs no training), `compare_<task>.png` (a task with more than 8
trained runs gets one `compare_<task>_s<seed>.png` per seed instead, one run per method),
and per run a video, diagnostic plots, a summary and replay files.
Copy it home and watch rollouts offline, without a GPU:

```bash
rsync -a <cluster>:/scratch/$USER/quadruped-locomotion/outputs/pipelines/<id>/report/ ./report/
python scripts/replay.py ./report/<run>/
```

## Long runs, interruptions and hangs

* **SuperMimic takes longer than one job may run.** It trains in `SM_SEGMENTS` chained
  jobs. Each stops cleanly after `SM_SEGMENT_HOURS` and the next continues the same run
  directory from the last checkpoint (`scripts/train.py --continue-run`). A segment that
  finds the run finished exits at once. If the last segment ends before training does, its
  log prints the command that adds more segments.
* **DeepMimic and AMP get one job per run**, not a chain: each stops cleanly after
  `MIMIC_MAX_HOURS`. A run that did not reach its last iteration says so in its log;
  `hpc/submit_pipeline.sh --only mimic --id <id>` continues it.
* **Resubmitting is safe.** Run directories are named after the pipeline id, and a stage
  continues a run that already exists. After a node failure, submit the same stage again
  with the same `--id`.
* **Hangs.** Training runs under a supervisor (`--stall-timeout`): a run that makes no
  progress for `STALL_TIMEOUT_S` has its Python stacks printed to the `.err` log and is
  restarted from its last checkpoint, up to `STALL_RETRIES` times. This exists because
  the first `torch.compile` of a SuperMimic run sometimes never returns (it was seen stuck
  inside sympy for many minutes on a workstation); once the compiled kernels are cached
  (on scratch, `TORCHINDUCTOR_CACHE_DIR`), later starts take seconds.
  `kill -USR1 <pid>` on the node prints the stacks of a running job at any time.

## Sizing SuperMimic

One iteration is one control step in every environment. Measured on an RTX 4080 Laptop:
1024 environments use about 4 GiB of GPU memory and run 3000 iterations in 14 minutes.
The reference run (20480 environments, 50000 iterations) used about 72 GiB. The default
here, `SM_NUM_ENVS=8192`, is sized for a 40 GB A100; on an 80 GB A100 set
`SM_NUM_ENVS=20480`. If a job dies with CUDA out of memory, halve it. The speed on an
A100 has not been measured yet: the first segment's log shows iterations per second, and
`SM_SEGMENTS` should be set from that.

## DeepMimic, AMP and MPC settings

In `config.sh`, next to the PPO settings (override them in `config.local.sh` like the rest):

| Setting | Default | `SMOKE=1` | Meaning |
|---|---|---|---|
| `MIMIC_RUNS` | `deepmimic:motion_tracking amp:flat_velocity` | same | `algo:task` pairs; each is trained for every seed in `SEEDS` |
| `DM_NUM_ENVS`, `DM_ITERATIONS` | 4096, 2000 | 256, 3 | DeepMimic (2000 = `deepmimic.yaml`) |
| `AMP_NUM_ENVS`, `AMP_ITERATIONS` | 4096, 1500 | 64, 3 | AMP (1500 = `ppo.yaml`, which AMP inherits) |
| `MIMIC_MAX_HOURS` | 19 | 1 | each run stops cleanly after this long |
| `MIMIC_TIME` | `20:00:00` | `01:00:00` | Slurm time limit of each mimic job |

The time defaults mirror one SuperMimic segment and are provisional until the A100 speed
is measured. The MPC baseline has no settings here: stage `mpc` builds it on
`flat_velocity` from `configs/algorithms/mpc.yaml`.

## Not tested here

These scripts were written and exercised on a workstation without Slurm: the stage
scripts ran end to end through `SMOKE=1 hpc/submit_pipeline.sh --local`, and the
`sbatch` commands were checked with `--dry-run`. The Slurm submission itself, the
module/conda paths and EGL rendering on the compute nodes are untested until the first
`SMOKE=1` run on the cluster; stage `check` exists to surface those problems in minutes.
