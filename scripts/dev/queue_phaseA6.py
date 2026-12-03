"""Phase A6 queue (docs/specs/a6_queue.md): astra_K_heading on to 3000 iterations, the Go1 B1
learning checks, then courses and tours, unattended.

  1. Train astra_K_heading on from the A4 runs' model_1500.pt to 3000 iterations, seed 1 then
     seed 0, into outputs/ppo/rough_velocity/astra_K_heading_3000_s<seed> (checkpoints
     model_1600 to model_3000; the A4 dirs astra_K_heading_s<seed> are only read)
  2. B1, the Go1 learning checks (300 iterations each, never run on the GPU before):
     AMP on flat_velocity into outputs/debug/p5/amp_learn, DeepMimic into
     outputs/debug/p5/deepmimic_learn. --no-b1 leaves both out.
  3. Courses (ladders, gauntlet_directions; gauntlet_graded runs after the tours) into
     outputs/courses/A6_<course>: astra_K_heading_s1 at model_1500.pt (the current release),
     astra_K_heading_3000_s1 at model_3000.pt, then the same for seed 0. A run whose
     checkpoint does not exist is left out.
  4. A tour of each astra_K_heading_3000 run at model_3000.pt, for knee torque, into
     outputs/courses/A6_tours/<run name>@model_3000, on the run's own task (as in A4)
  5. The OK/FAILED lines, the knee rows of every tour's joint torque table, and the
     training_curves.png of the two B1 runs

A run that is not finished is continued with --continue-run: train.py --resume records the
absolute end (1500 + 1500) in config.yaml, so --continue-run goes on to 3000. A run dir with
a config.yaml but no checkpoint yet starts again (from the A4 model_1500.pt for the 3000
runs), since --continue-run would start that from scratch.

The B1 runs use A4's skip / continue logic: their config.yaml holds the absolute end point
(300), AMP and DeepMimic subclass PPOAgent, whose train() loads the --continue-run checkpoint
(with the discriminator or the reset sampler state), and the base resume_checkpoint finds it.

Run it with the mujoco env's python (conda activate mujoco), from anywhere: it works from
the repository root. Start it in the foreground, or so that it survives closing the terminal:
    python scripts/dev/queue_phaseA6.py
    nohup python scripts/dev/queue_phaseA6.py > /dev/null 2>&1 &
Without the B1 checks:
    nohup python scripts/dev/queue_phaseA6.py --no-b1 > /dev/null 2>&1 &
See the plan, with skip/continue decisions, without running anything:
    python scripts/dev/queue_phaseA6.py --dry-run
Follow it:  tail -f outputs/queue/phaseA6_*.log
Check it:   python scripts/dev/queue_phaseA6.py --status   (step, elapsed, last output,
            child pid and state; flags a child stuck in state D)
Stop it:    Ctrl-C in its terminal (the running step gets SIGINT, then SIGTERM after 30 s and
            SIGKILL after 10 s more; a second Ctrl-C kills it at once), or from another terminal
            python scripts/dev/queue_phaseA6.py --stop       (after the current step)
            python scripts/dev/queue_phaseA6.py --stop-now   (now, as Ctrl-C)
Resume:     rerun the same command. Finished runs are skipped, unfinished ones continued
            (as above).

A failed step is logged and the queue moves on. Training runs with --stall-timeout 900; a
training step that stalls (or exits 75) is retried once, continuing from what the first
attempt left. A course step that fails in any way is retried once with the same command
(course.py reuses the units it finished, in <out>/parts). A process stuck in state D (blocked
in the WSL GPU driver) cannot be killed by anything: the queue then stops (exit 3) and asks
for a WSL restart (PowerShell: wsl --terminate Ubuntu).
Exit codes: 0 all OK or skipped, 1 some step failed, 2 interrupted or stopped, 3 GPU hang.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # queue_phaseA4, also when imported

from queue_phaseA4 import (
    COURSES,
    LAST_COURSES,
    STALL_S,
    TRAIN_STALL_TIMEOUT,
    finished,
    knee_rows,
)

from quadruped_rl.algorithms.checkpoints import list_checkpoints
from quadruped_rl.utils.jobqueue import (
    JobQueue,
    QueueRunning,
    Step,
    queue_status,
    request_stop,
    stop_now,
)

REPO = Path(__file__).resolve().parents[2]
NAME = "phaseA6"
OUT = Path("outputs/queue")
PRESET = "astra_K_heading"
START, END = 1500, 3000
SEEDS = [1, 0]
ROOT = Path("outputs/ppo/rough_velocity")
CKPT, CKPT_LONG = f"model_{START}.pt", f"model_{END}.pt"
TOURS = Path("outputs/courses/A6_tours")
# B1 (docs/my_tasks.md): (label, run dir, train.py arguments before --run-dir)
B1 = [
    ("B1 amp go1", Path("outputs/debug/p5/amp_learn"),
     ["--algo", "amp", "--robot", "go1", "--task", "flat_velocity", "--num-envs", "1024",
      "--max-iterations", "300"]),
    ("B1 deepmimic go1", Path("outputs/debug/p5/deepmimic_learn"),
     ["--algo", "deepmimic", "--robot", "go1", "--num-envs", "1024", "--max-iterations", "300"]),
]


def base(s: int) -> Path:
    """The A4 run (1500 iterations): read only, never trained into."""
    return ROOT / f"{PRESET}_s{s}"


def long(s: int) -> Path:
    """The A6 run, resumed from the A4 run's model_1500.pt to 3000 iterations."""
    return ROOT / f"{PRESET}_{END}_s{s}"


def can_continue(run_dir: Path) -> bool:
    """--continue-run needs the run's config.yaml, and without a checkpoint it would start
    from scratch (for a 3000 run: not from the A4 checkpoint), so then the run starts again."""
    return (run_dir / "config.yaml").exists() and bool(
        list_checkpoints(run_dir, ("checkpoints/model_*.pt",)))


def train_step(q: JobQueue, label: str, run_dir: Path, args: list[str],
               planned: list[Path]) -> Step | None:
    """A4's logic: skip a finished run, continue an unfinished one, retry once on a stall or
    exit 75 (with --continue-run if the first attempt left something to continue)."""
    py = sys.executable
    fresh = [py, "scripts/train.py", *args, "--run-dir", str(run_dir),
             "--stall-timeout", str(TRAIN_STALL_TIMEOUT)]
    cont = [py, "scripts/train.py", "--continue-run", f"{run_dir}/",
            "--stall-timeout", str(TRAIN_STALL_TIMEOUT)]

    def retry(run_dir=run_dir, fresh=fresh, cont=cont):
        return cont if can_continue(run_dir) else fresh

    if (run_dir / "config.yaml").exists() and finished(run_dir):
        q.skip(label, f"{run_dir} finished")
        return None
    planned.append(run_dir)
    if can_continue(run_dir):
        return Step(f"{label} (continue)", cont, kind="train", stall_s=STALL_S["train"],
                    retry_cmd=retry)
    return Step(label, fresh, kind="train", stall_s=STALL_S["train"], retry_cmd=retry)


def plan(q: JobQueue, b1: bool):
    py = sys.executable
    planned: list[Path] = []

    # 1. K on to 3000 iterations, seed 1 then seed 0, resumed from the A4 runs
    for s in SEEDS:
        src, run_dir = base(s) / "checkpoints" / CKPT, long(s)
        assert run_dir.resolve() != base(s).resolve()      # never train into the A4 runs
        label = f"train {PRESET} {START}->{END} seed {s}"
        if (run_dir / "checkpoints" / CKPT_LONG).exists():
            q.skip(label, f"{run_dir}/checkpoints/{CKPT_LONG} exists")
            continue
        if not src.exists():
            q.skip(label, f"no {src} to resume from")
            continue
        step = train_step(q, label, run_dir,
                          ["--algo", "ppo", "--preset", PRESET, "--seed", str(s),
                           "--resume", str(src), "--max-iterations", str(END - START)], planned)
        if step:
            yield step

    # 2. B1 Go1 learning checks
    if b1:
        for label, run_dir, args in B1:
            step = train_step(q, label, run_dir, args, planned)
            if step:
                yield step

    # 3. Courses. This runs after the training steps, so it sees the checkpoints they wrote.
    def available(run_dir: Path, ckpt: str, what: str) -> bool:
        if (run_dir / "checkpoints" / ckpt).exists():
            return True
        if q.dry_run and run_dir in planned:
            q.echo(f"       {what} will include {run_dir}@{ckpt} if its training gets there")
            return True
        q.skip(f"{what} of {run_dir.name}@{Path(ckpt).stem}", f"no {ckpt}")
        return False

    pairs = []
    for s in SEEDS:
        pairs += [(base(s), CKPT), (long(s), CKPT_LONG)]   # the 3000 runs have no model_1500
    pairs = [(r, c) for r, c in pairs if available(r, c, "courses")]
    runs, ckpts = [r for r, _ in pairs], [c for _, c in pairs]

    def course_step(course: str) -> Step:
        cmd = [py, "scripts/course.py", *map(str, runs), "--course", course,
               "--checkpoint", *ckpts, "--out", f"outputs/courses/A6_{course}"]
        # course.py saves each finished unit to <out>/parts; the same command resumes
        return Step(f"A6 {course}", cmd, kind="course", stall_s=STALL_S["course"],
                    retry_cmd=cmd, retry_codes=None)

    def courses(names: list[str]):
        for course in names:
            if runs:
                yield course_step(course)
            else:
                q.skip(f"A6 {course}", "no run has its checkpoint")

    yield from courses(COURSES)

    # 4. Tours of the 3000-iteration runs, for knee torque
    tour_runs = [long(s) for s in SEEDS if available(long(s), CKPT_LONG, "tour")]
    for r in tour_runs:
        yield Step(f"A6 tour {r.name}@{Path(CKPT_LONG).stem}",
                   [py, "scripts/record.py", str(r), "--checkpoint", CKPT_LONG, "--no-video",
                    "--out", str(TOURS / f"{r.name}@{Path(CKPT_LONG).stem}")],
                   kind="tour", stall_s=STALL_S["tour"])

    yield from courses(LAST_COURSES)

    # 5. Results
    def results(q: JobQueue) -> None:
        """5. Results: OK/FAILED lines, the knee torque rows of every tour, the B1 curves."""
        from datetime import datetime
        log_lines = q.log_path.read_text(errors="replace").splitlines()
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in log_lines:
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED) ", line):
                q.echo(line)
        q.echo()
        q.echo(f"Knee (calf) torque, N m, at {CKPT_LONG}: segment, RMS (* above the rating), peak")
        for r in tour_runs:
            name = f"{r.name}@{Path(CKPT_LONG).stem}"
            q.echo(f"== {name}")
            for row in knee_rows(TOURS / name / "summary.txt"):
                q.echo(row)
        if b1:
            q.echo()
            q.echo("B1 training curves:")
            for label, run_dir, _ in B1:
                png = run_dir / "training_curves.png"
                q.echo(f"   {label}: {png}" if png.exists() else f"   {label}: missing ({png})")

    if not b1:                  # the --dry-run plan line
        results.__doc__ = "5. Results: OK/FAILED lines and the knee torque rows of every tour."
    yield results


def main() -> int:
    p = argparse.ArgumentParser(description="Phase A6 queue: astra_K_heading to 3000 iterations, "
                                "the Go1 B1 checks, then courses and tours. See the module docstring.")
    p.add_argument("--no-b1", action="store_true", help="leave out the two Go1 B1 learning checks")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan with skip/continue decisions; run nothing")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true", help="what the running queue is doing")
    g.add_argument("--stop", action="store_true", help="stop the queue after the current step")
    g.add_argument("--stop-now", action="store_true",
                   help="stop the queue now (SIGTERM: the running step is stopped as by Ctrl-C)")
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
    resume = shlex.join(["python", "scripts/dev/queue_phaseA6.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, b1=not args.no_b1))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
