# Training on native Windows (phase R)

Written 2026-12-09. How to run the phase R training (`docs/specs/r_team_retrain.md`) in
native Windows Python instead of WSL. The reason to try it: WSL keeps hanging (D state, the
GPU bridge), while native Windows Python ran the import trial 30 times out of 30 (12-03).
WSL remains the reference setup. `docs/setup_wsl2.md` covers it.

## Status

**Ready to run (12-09), and about 3x slower than WSL.**

- The Windows env matches the WSL env (versions in section 2). The repo is installed in it
  in editable mode from the Windows clone, and the O4 checkpoint has been copied over. The
  clone was at 7811bee: pull once more to get this file.
- Smoke tests passed on CUDA (`Device: cuda:0`):
  - astra_O4_trot, 64 envs, 2 iterations;
  - the real R1 command at 64 envs, 2 iterations: it resumed at iteration 1500 and ended at
    1502.

  Their run dirs, `outputs\debug\win_smoke*` and `win_speed_r1`, can be deleted.
- **Speed:** the R1 command at the preset's 4096 envs runs at about 16.8k steps/s on Windows
  (iterations 1501-1510). In WSL it is about 48k (`astra_O4_trot/progress.csv`), so Windows
  is 2.9x slower.
  - One iteration is 4096 x 24 = 98k steps: about 6 s on Windows, 2 s in WSL.
  - 1500 iterations take about 2.5 h on Windows and 50 min in WSL. R1 plus R2 is about 5 h
    on Windows against about 1 h 45 in WSL, plus the floor comparisons.
  - The cause has not been looked into. WDDM kernel-launch overhead, or warp not using CUDA
    graphs on Windows, are guesses.
- So train in WSL while it stays up, and switch to Windows when WSL keeps hanging.
- floor_compare and sim2sim have not been run on Windows yet.

## Where things are

| What | Path |
|---|---|
| Windows clone of the repo | `C:\Users\mainj\Documents\GitHub\quadruped-locomotion` (branch `ppo-tuning`) |
| Windows conda env | `C:\Users\mainj\miniconda3\envs\mujoco` |
| WSL repo (reference) | `\\wsl.localhost\Ubuntu\home\aimlab\code\quadruped-locomotion` |
| O4 checkpoint R1 starts from | `outputs\ppo\rough_velocity\astra_O4_trot\checkpoints\model_1500.pt` in the Windows clone (copied from WSL 12-09; `outputs/` is gitignored) |

## 1. Get the code onto the Windows side

1. In GitHub Desktop, with the WSL repo selected, push `ppo-tuning`. (Pushing from inside
   WSL hangs on the credential step.)
2. In GitHub Desktop, switch to the Windows clone and pull `ppo-tuning`. Or, in a terminal
   in the clone: `git pull --ff-only origin ppo-tuning`.

The repo is installed in the env in editable mode (`pip install -e`), so a pull takes
effect at once. Nothing needs reinstalling.

## 2. The Windows env (done 12-09, kept here to redo it)

Same versions as the WSL env. All packages come from PyPI except torch, which must be the
CUDA 13.2 build (`+cu132`), the same as WSL's. Run these in Anaconda Prompt, which is cmd,
so `^` continues a line, in the activated env:

```
python -m pip install mujoco==3.11.0 warp-lang==1.19.0 mjlab==1.6.0 mujoco-warp==3.11.0 ^
    rsl-rl-lib==5.4.2 mjviser==0.0.16 viser==1.1.1 tyro==1.0.17 onnx==1.23.2 ^
    onnxruntime==1.32.0 tensorboard==2.21.0 scipy==1.18.1
python -m pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu132 ^
    torch==2.15.0+cu132 torchvision==0.29.2+cu132
python -m pip install --no-deps -e C:\Users\mainj\Documents\GitHub\quadruped-locomotion
python -m pip check
python -c "import torch, warp as wp; wp.init(); print(torch.cuda.is_available(), wp.get_cuda_device_count())"
```

The last line must print `True 1`. A CPU-only torch (`2.15.0+cpu`, what the env had before)
trains on the CPU, and mujoco 4.x breaks mujoco_warp 3.11 (`MjModel has no attribute
'nflexevpair'`). `pyproject.toml` marks the simulator extra "Linux/WSL2". mjlab's authors do
not list Windows, so a later mjlab upgrade may break this setup.

## 3. Run phase R by hand

The queue (`scripts/dev/queue_phaseR.py`) does not run on Windows (section 5), so run its
steps one at a time. Open "Anaconda Prompt (miniconda3)", or PowerShell after
`conda init powershell`:

```
conda activate mujoco
cd C:\Users\mainj\Documents\GitHub\quadruped-locomotion
```

Environment variables: cmd uses `set NAME=value`, PowerShell uses `$env:NAME = "value"`.
In PowerShell `set` makes a shell variable that Python never sees. For example
`$env:PYTHONUTF8 = "1"`. `MUJOCO_GL` needs no setting: the code picks glfw on Windows.

The queue also runs the tests first. Optional: `python -m pytest tests/test_r_team.py -q`.

**R1, the fine-tune of O4** (1500 iterations on top of O4's 1500, so up to model_3000.
The zero-reward stop can end it early. It saves every 50 iterations.)

```
python scripts/train.py --algo ppo --preset astra_R1_ft --resume outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/model_1500.pt --run-dir outputs/ppo/rough_velocity/astra_R1_ft
```

**Floor comparison of R1** against the team's acceptance list. `--accept team` sets the team
tour, friction 1.0, delay 20 and 40 ms and a rigid floor. List O4 and the R1 checkpoints every
250 iterations that exist, plus R1's last one. A run dir with no `@` means its latest
checkpoint:

```
python scripts/floor_compare.py outputs/ppo/rough_velocity/astra_O4_trot@model_1500.pt outputs/ppo/rough_velocity/astra_R1_ft@model_1750.pt outputs/ppo/rough_velocity/astra_R1_ft@model_2000.pt outputs/ppo/rough_velocity/astra_R1_ft@model_2250.pt outputs/ppo/rough_velocity/astra_R1_ft@model_2500.pt outputs/ppo/rough_velocity/astra_R1_ft@model_2750.pt outputs/ppo/rough_velocity/astra_R1_ft --accept team --out outputs/floor/R1_win
```

**R2, the same task from scratch** (1500 iterations, the fallback):

```
python scripts/train.py --algo ppo --preset astra_R2_scratch --run-dir outputs/ppo/rough_velocity/astra_R2_scratch
python scripts/floor_compare.py outputs/ppo/rough_velocity/astra_O4_trot@model_1500.pt outputs/ppo/rough_velocity/astra_R2_scratch@model_250.pt outputs/ppo/rough_velocity/astra_R2_scratch@model_500.pt outputs/ppo/rough_velocity/astra_R2_scratch@model_750.pt outputs/ppo/rough_velocity/astra_R2_scratch@model_1000.pt outputs/ppo/rough_velocity/astra_R2_scratch@model_1250.pt outputs/ppo/rough_velocity/astra_R2_scratch --accept team --out outputs/floor/R2_win
```

- **Resume a run that stopped partway:** `python scripts/train.py --continue-run outputs/ppo/rough_velocity/astra_R1_ft/`.
  A floor comparison resumes by rerunning the same command: it skips tours that already have
  a `summary.txt`.
- **Do not pass `--stall-timeout` on Windows.** Its supervisor forwards Ctrl-C to the child
  with `send_signal(SIGINT)`, which raises `ValueError` on Windows
  (`src/quadruped_rl/utils/watchdog.py`, `supervise`). The stalls it guards against are a WSL
  problem anyway.
- **Use one GPU job at a time.** Do not train in WSL and on Windows together.
- To follow training: `tensorboard --logdir outputs` in the same env, then open
  http://localhost:6006.
- floor_compare and sim2sim run on the CPU (plain mujoco and onnxruntime). The code scan
  found nothing Linux-only in them, but neither has been run on Windows yet.

## 4. Bring the results back

Export, sim2sim of a release and the Hugging Face upload are all set up in WSL. Copy the run
folders into the WSL repo before exporting. Example, from a WSL shell:

```
cp -r /mnt/c/Users/mainj/Documents/GitHub/quadruped-locomotion/outputs/ppo/rough_velocity/astra_R1_ft outputs/ppo/rough_velocity/
cp -r /mnt/c/Users/mainj/Documents/GitHub/quadruped-locomotion/outputs/floor/R1_win outputs/floor/
```

Claude can also read them in place under `/mnt/c/...` to score them.

## 5. What does not work on Windows, and what fixing it would take

- **The job queue** (`src/quadruped_rl/utils/jobqueue.py`, used by every
  `scripts/dev/queue_phase*.py`):
  - It reads `/proc` to find processes. On Windows that fails quietly, so the pid lock,
    `--status` and `--stop-now` never find a running queue.
  - It calls `signal.SIGHUP` at start, which raises `AttributeError` on Windows. That breaks
    every queue run.
  - `os.killpg` and `signal.SIGKILL`, on stops and timeouts, raise `AttributeError` too.
  - `start_new_session=True` is silently ignored.
  - A port would use psutil for process state and child trees, `CREATE_NEW_PROCESS_GROUP`
    with `CTRL_BREAK_EVENT` (or `taskkill /T /F`) instead of `killpg`, and a guard on
    `SIGHUP`. Not done.
- **`train.py --stall-timeout`**: see section 3. The fix is two lines: forward SIGINT only
  when `os.name != "nt"`. Not done.
- Text files are written without `encoding="utf-8"` (floor_compare, sim2sim). That is
  harmless while every string is ASCII.
