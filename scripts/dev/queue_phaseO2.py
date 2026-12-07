"""Phase O2 queue (docs/my_tasks.md, 12-07): tests, the two astra_O2 runs, then courses and
sim2sim tours, unattended.

  1. Tests: tests/test_hw_retrain.py, test_gait_rewards.py and test_recording.py, sim tests
     included. If they fail, the training steps are skipped (the comparisons still run on
     whatever runs exist), since a failing test means the new code may be wrong.
  2. Train astra_O2_uniform, then astra_O2_step (1500 iterations each; same rewards, the
     softness differs: one per episode against redrawn at every footstep) into
     outputs/ppo/rough_velocity/<preset>
  3. Ladders at 0.25 m/s (the course default of 0.8 m/s is far above the policies' 0.3 m/s)
     into outputs/courses/O2_ladders: astra_O_hw at model_1500.pt and model_3000.pt, and the
     two O2 runs at model_1500.pt. A run whose checkpoint does not exist is left out.
  4. sim2sim, slow tour, at model_1500.pt of each run (and astra_O_hw's model_3000.pt), on
     rigid ground and on uneven soft ground (foot timeconst 0.05 0.08 0.04 0.07, FR FL RR RL)
     into outputs/debug/astra/O2_sim2sim/<run>@<ckpt>_<ground>. CPU only.
  5. The OK/FAILED lines and the ladder profile table

A run that is not finished is continued with --continue-run; a run dir with a config.yaml
but no checkpoint starts again. Training steps that stall (or exit 75) are retried once.

Run it with the mujoco env's python (conda activate mujoco), from anywhere:
    python scripts/dev/queue_phaseO2.py
    nohup python scripts/dev/queue_phaseO2.py > /dev/null 2>&1 &
Plan only:  python scripts/dev/queue_phaseO2.py --dry-run
Skip tests: python scripts/dev/queue_phaseO2.py --no-tests
Follow it:  tail -f outputs/queue/phaseO2_*.log
Check it:   python scripts/dev/queue_phaseO2.py --status
Stop it:    Ctrl-C, or python scripts/dev/queue_phaseO2.py --stop  (after the current step)
                       python scripts/dev/queue_phaseO2.py --stop-now
Resume:     rerun the same command (finished runs are skipped, unfinished ones continued).
A process stuck in state D (WSL GPU driver) stops the queue with exit 3: restart WSL
(PowerShell: wsl --shutdown) and rerun.
Exit codes: 0 all OK or skipped, 1 some step failed, 2 interrupted or stopped, 3 GPU hang.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # queue_phaseA4/A6

from queue_phaseA4 import STALL_S
from queue_phaseA6 import train_step

from quadruped_rl.utils.jobqueue import (
    JobQueue,
    QueueRunning,
    Step,
    queue_status,
    request_stop,
    stop_now,
)

REPO = Path(__file__).resolve().parents[2]
NAME = "phaseO2"
OUT = Path("outputs/queue")
ROOT = Path("outputs/ppo/rough_velocity")
PRESETS = ["astra_O2_uniform", "astra_O2_step"]
BASELINE = ROOT / "astra_O_hw"
ITERS = 1500
CKPT, CKPT_BASE_LONG = f"model_{ITERS}.pt", "model_3000.pt"
TESTS = ["tests/test_hw_retrain.py", "tests/test_gait_rewards.py", "tests/test_recording.py"]
TEST_LABEL = "tests"
LADDER_SPEED = 0.25
LADDERS_OUT = Path("outputs/courses/O2_ladders")
SIM2SIM_OUT = Path("outputs/debug/astra/O2_sim2sim")
GROUNDS = {"rigid": [], "uneven": ["--foot-timeconst", "0.05", "0.08", "0.04", "0.07"]}


def plan(q: JobQueue, tests: bool):
    py = sys.executable
    planned: list[Path] = []

    # 1. Tests (CPU; the sim tests build small CPU envs)
    if tests:
        yield Step(TEST_LABEL, [py, "-m", "pytest", "-v", "-m", "sim or not sim", *TESTS],
                   kind="test", stall_s=900.0, gpu=False)

    # 2. Training. The generator resumes after the test step, so q.failed is up to date.
    for preset in PRESETS:
        label = f"train {preset}"
        if TEST_LABEL in q.failed:
            q.skip(label, "the tests failed")
            continue
        step = train_step(q, label, ROOT / preset,
                          ["--algo", "ppo", "--preset", preset, "--seed", "0",
                           "--max-iterations", str(ITERS)], planned)
        if step:
            yield step

    # 3. Ladders
    def available(run_dir: Path, ckpt: str, what: str) -> bool:
        if (run_dir / "checkpoints" / ckpt).exists():
            return True
        if q.dry_run and run_dir in planned:
            q.echo(f"       {what} will include {run_dir}@{ckpt} if its training gets there")
            return True
        q.skip(f"{what} of {run_dir.name}@{Path(ckpt).stem}", f"no {ckpt}")
        return False

    pairs = [(BASELINE, CKPT), (BASELINE, CKPT_BASE_LONG)] + [(ROOT / p, CKPT) for p in PRESETS]
    pairs = [(r, c) for r, c in pairs if available(r, c, "ladders")]
    if pairs:
        cmd = [py, "scripts/course.py", *(str(r) for r, _ in pairs), "--course", "ladders",
               "--checkpoint", *(c for _, c in pairs), "--speed", str(LADDER_SPEED),
               "--out", str(LADDERS_OUT)]
        # course.py saves each finished unit to <out>/parts; the same command resumes
        yield Step("O2 ladders", cmd, kind="course", stall_s=STALL_S["course"],
                   retry_cmd=cmd, retry_codes=None)
    else:
        q.skip("O2 ladders", "no run has its checkpoint")

    # 4. sim2sim slow tours (plain MuJoCo on the CPU)
    for run_dir, ckpt in pairs:
        for ground, extra in GROUNDS.items():
            out = SIM2SIM_OUT / f"{run_dir.name}@{Path(ckpt).stem}_{ground}"
            if (out / "summary.txt").exists():
                q.skip(f"sim2sim {out.name}", f"{out}/summary.txt exists")
                continue
            yield Step(f"sim2sim {out.name}",
                       [py, "scripts/sim2sim.py", str(run_dir), "--checkpoint", ckpt,
                        "--tour", "slow", "--no-check-obs", *extra, "--out", str(out)],
                       kind="tour", stall_s=STALL_S["tour"], gpu=False)

    # 5. Results
    def results(q: JobQueue) -> None:
        """5. Results: OK/FAILED lines and the ladder profile table."""
        from datetime import datetime
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in q.log_path.read_text(errors="replace").splitlines():
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED|SKIP)", line):
                q.echo(line)
        summary = LADDERS_OUT / "summary.txt"
        if summary.exists():
            q.echo()
            q.echo(f"Ladders at {LADDER_SPEED} m/s ({summary}):")
            lines = summary.read_text(errors="replace").splitlines()
            start = next((i for i, s in enumerate(lines) if s.startswith("run ")), None)
            if start is not None:
                for s in lines[start:]:
                    if not s.strip():
                        break
                    q.echo("   " + s)
        q.echo()
        q.echo(f"sim2sim tours: {SIM2SIM_OUT}/*/summary.txt")

    yield results


def main() -> int:
    p = argparse.ArgumentParser(description="Phase O2 queue: tests, astra_O2_uniform and "
                                "astra_O2_step, ladders and sim2sim. See the module docstring.")
    p.add_argument("--no-tests", action="store_true", help="skip the test step")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan with skip/continue decisions; run nothing")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true", help="what the running queue is doing")
    g.add_argument("--stop", action="store_true", help="stop the queue after the current step")
    g.add_argument("--stop-now", action="store_true", help="stop the queue now")
    args = p.parse_args()

    os.chdir(REPO)
    if args.status:
        print(queue_status(NAME, OUT))
        return 0
    if args.stop:
        return request_stop(NAME, OUT)
    if args.stop_now:
        return stop_now(NAME, OUT)

    env = dict(os.environ, MUJOCO_GL="glfw")
    resume = shlex.join(["python", "scripts/dev/queue_phaseO2.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, tests=not args.no_tests))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
