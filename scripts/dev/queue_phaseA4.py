"""Phase A4 queue (docs/specs/a4_variants.md): PPO variants of astra_J_rough, unattended.

  1. Train astra_K_heading, astra_L_torque, astra_M_tall, astra_N_stand (1500 iterations
     each): all four at seed 0, then all four at seed 1
  2. Courses (ladders, gauntlet_directions; gauntlet_graded runs after the tours) into outputs/courses/A4_<course>:
     J seeds 0 and 1 at model_1500.pt (the fair baseline), J seed 0 at model_3000.pt as a
     reference (labelled astra_J_rough_s0@model_3000), then every finished variant run at
     model_1500.pt
  3. A tour of each of those runs at model_1500.pt, for knee torque, into
     outputs/courses/A4_tours/<run name>
  4. The OK/FAILED lines, and the segment / calf RMS / calf peak columns of every tour's
     joint torque table

The tours run on each run's own task (rough_velocity, the play terrain grid), as J's
earlier tours did. record.py --task flat_velocity would load the plain flat_velocity.yaml
and drop the preset's task overrides: the policy would act with effort_relative action
scaling (calf 0.094 rad per unit) instead of the 0.25 rad it was trained with.

Run it with the mujoco env's python (conda activate mujoco), from anywhere: it works from
the repository root. Start it in the foreground, or so that it survives closing the terminal:
    python scripts/dev/queue_phaseA4.py
    nohup python scripts/dev/queue_phaseA4.py > /dev/null 2>&1 &
Only some presets (training only; the courses and tours still take every finished run):
    nohup python scripts/dev/queue_phaseA4.py astra_K_heading astra_N_stand > /dev/null 2>&1 &
See the plan, with skip/continue decisions, without running anything:
    python scripts/dev/queue_phaseA4.py --dry-run
Follow it:  tail -f outputs/queue/phaseA4_*.log
Check it:   python scripts/dev/queue_phaseA4.py --status   (step, elapsed, last output,
            child pid and state; flags a child stuck in state D)
Stop it:    Ctrl-C in its terminal (the running step gets SIGINT, then SIGTERM after 30 s and
            SIGKILL after 10 s more; a second Ctrl-C kills it at once), or from another terminal
            python scripts/dev/queue_phaseA4.py --stop       (after the current step)
            python scripts/dev/queue_phaseA4.py --stop-now   (now, as Ctrl-C)
Resume:     rerun the same command. A run dir with a config.yaml that is not finished is
            continued (--continue-run); a finished one is skipped.

A failed step is logged and the queue moves on. Training runs with --stall-timeout 900; a
training step that stalls (or exits 75) is retried once with --continue-run. A course step
that fails in any way is retried once with the same command: course.py runs each run (or run
and ladder) in a child process, retries a child that crashes or stalls (--unit-stall 900) once,
saves every finished one to <out>/parts, and the rerun reuses those and runs only the rest. A process stuck
in state D (blocked in the WSL GPU driver) cannot be killed by anything: the queue then stops
(exit 3) and asks for a WSL restart (PowerShell: wsl --terminate Ubuntu).
Exit codes: 0 all OK or skipped, 1 some step failed, 2 interrupted or stopped, 3 GPU hang.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path

from quadruped_rl.utils.jobqueue import (
    JobQueue,
    QueueRunning,
    Step,
    queue_status,
    request_stop,
    stop_now,
)

REPO = Path(__file__).resolve().parents[2]
NAME = "phaseA4"
OUT = Path("outputs/queue")
ALL_PRESETS = ["astra_K_heading", "astra_L_torque", "astra_M_tall", "astra_N_stand"]
ROOT = Path("outputs/ppo/rough_velocity")
J0, J1 = ROOT / "astra_J_rough_s0", ROOT / "astra_J_rough_s1"
CKPT = "model_1500.pt"
# Order: what decides the selection first (ladders, directional), then the tours, then the
# graded gauntlet (one overall score, mostly repeats the ladders), so a bad night still
# leaves the deciding results.
COURSES = ["ladders", "gauntlet_directions"]
LAST_COURSES = ["gauntlet_graded"]
TRAIN_STALL_TIMEOUT = 900      # train.py --stall-timeout: it exits 75 after this long without progress
# queue: no output for this long. course.py stops a silent unit itself after 900 s and goes
# on, so the course stall only guards course.py's own (parent) process.
STALL_S = {"train": 1200.0, "course": 3600.0, "tour": 3600.0}


def finished(run_dir: Path) -> bool:
    """True if the run's status.json says finished."""
    p = run_dir / "status.json"
    try:
        return bool(p.exists() and json.loads(p.read_text()).get("finished"))
    except (OSError, ValueError):
        return False


def train_steps(q: JobQueue, presets: list[str], seeds: list[int], planned: list[Path]):
    """1. Train (seed 0 of every preset first, so a cut-off queue still compares all four)."""
    py = sys.executable
    for s in seeds:
        for p in presets:
            run_dir = ROOT / f"{p}_s{s}"
            label = f"train {p} seed {s}"
            fresh = [py, "scripts/train.py", "--algo", "ppo", "--preset", p, "--seed", str(s),
                     "--run-dir", str(run_dir), "--stall-timeout", str(TRAIN_STALL_TIMEOUT)]
            cont = [py, "scripts/train.py", "--continue-run", f"{run_dir}/",
                    "--stall-timeout", str(TRAIN_STALL_TIMEOUT)]

            def retry(run_dir=run_dir, fresh=fresh, cont=cont):
                # --continue-run needs the run's config.yaml; a run that stalled before
                # writing it starts again
                return cont if (run_dir / "config.yaml").exists() else fresh

            if (run_dir / "config.yaml").exists() and finished(run_dir):
                q.skip(label, f"{run_dir} finished")
                continue
            planned.append(run_dir)
            if (run_dir / "config.yaml").exists():
                yield Step(f"{label} (continue)", cont, kind="train", stall_s=STALL_S["train"],
                           retry_cmd=retry)
            else:
                yield Step(label, fresh, kind="train", stall_s=STALL_S["train"], retry_cmd=retry)


def plan(q: JobQueue, presets: list[str], seeds: list[int]):
    py = sys.executable
    planned: list[Path] = []
    yield from train_steps(q, presets, seeds, planned)

    # 2. Courses: J s0, J s1, J s0 @3000, then every finished variant run (all presets).
    # This runs after the training steps, so it sees the runs they finished.
    runs, ckpts = [J0, J1, J0], [CKPT, CKPT, "model_3000.pt"]
    tour_runs = [J0, J1]
    for p in ALL_PRESETS:
        for s in seeds:
            run_dir = ROOT / f"{p}_s{s}"
            if finished(run_dir) and (run_dir / "checkpoints" / CKPT).exists():
                pass
            elif q.dry_run and run_dir in planned:
                q.echo(f"       courses and tour include {run_dir} if its training finishes")
            else:
                q.skip(f"courses and tour of {run_dir.name}", f"not finished or no {CKPT}")
                continue
            runs.append(run_dir)
            ckpts.append(CKPT)
            tour_runs.append(run_dir)
    def course_step(course: str) -> Step:
        cmd = [py, "scripts/course.py", *map(str, runs), "--course", course,
               "--checkpoint", *ckpts, "--out", f"outputs/courses/A4_{course}"]
        # course.py saves each finished unit to <out>/parts; the same command resumes
        return Step(f"A4 {course}", cmd, kind="course", stall_s=STALL_S["course"],
                    retry_cmd=cmd, retry_codes=None)

    for course in COURSES:
        yield course_step(course)

    # 3. Tours, for knee torque
    for r in tour_runs:
        yield Step(f"A4 tour {r.name}", [py, "scripts/record.py", str(r), "--checkpoint", CKPT,
                                         "--no-video", "--out", f"outputs/courses/A4_tours/{r.name}"],
                   kind="tour", stall_s=STALL_S["tour"])

    for course in LAST_COURSES:
        yield course_step(course)

    # 4. Results
    def results(q: JobQueue) -> None:
        """4. Results: OK/FAILED lines and the knee torque rows of every tour."""
        from datetime import datetime
        log_lines = q.log_path.read_text(errors="replace").splitlines()
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in log_lines:
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED) ", line):
                q.echo(line)
        q.echo()
        q.echo(f"Knee (calf) torque, N m, at {CKPT}: segment, RMS (* above the rating), peak")
        for r in tour_runs:
            q.echo(f"== {r.name}")
            for row in knee_rows(Path("outputs/courses/A4_tours") / r.name / "summary.txt"):
                q.echo(row)

    yield results


def knee_rows(summary: Path) -> list[str]:
    """The joint torque table of a tour summary, columns 1-28, 51-61 and 86-97 (as cut -c)."""
    if not summary.exists():
        return ["   (no summary)"]
    rows, inside = [], False
    for line in summary.read_text(errors="replace").splitlines():
        if not inside and line.startswith("Joint torque"):
            inside = True
            continue
        if inside:
            if line == "":
                inside = False
            elif not line.startswith("*"):
                rows.append(line[0:28] + line[50:61] + line[85:97])
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description="Phase A4 queue: train the J variants, then courses "
                                "and tours. See the module docstring.")
    p.add_argument("presets", nargs="*", metavar="PRESET",
                   help=f"train only these (default: all of {' '.join(ALL_PRESETS)})")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan with skip/continue decisions; run nothing")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true", help="what the running queue is doing")
    g.add_argument("--stop", action="store_true", help="stop the queue after the current step")
    g.add_argument("--stop-now", action="store_true",
                   help="stop the queue now (SIGTERM: the running step is stopped as by Ctrl-C)")
    args = p.parse_args()
    for preset in args.presets:
        if preset not in ALL_PRESETS:
            p.error(f"unknown preset {preset} ({' '.join(ALL_PRESETS)})")
    presets = args.presets or ALL_PRESETS

    os.chdir(REPO)
    if args.status:
        print(queue_status(NAME, OUT))
        return 0
    if args.stop:
        return request_stop(NAME, OUT)
    if args.stop_now:
        return stop_now(NAME, OUT)

    env = dict(os.environ, MUJOCO_GL="glfw")
    resume = shlex.join(["python", "scripts/dev/queue_phaseA4.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, presets, args.seeds))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
