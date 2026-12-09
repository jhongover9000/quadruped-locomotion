"""Phase P queue (docs/specs/p_stance_ablation.md, 12-09): tests, the stance ablation from J
(astra_P1_stance: J with astra_stance4's pose; astra_P2_robot: + the team's robot model and
randomization; astra_P3_slow: + the slow-speed and standing requests), then gauntlets and
sim2sim tours against astra_J_rough_s0, unattended.

  1. Tests: tests/test_hw_retrain.py, test_gait_rewards.py and test_recording.py, sim tests
     included. If they fail, the training steps are skipped (the comparisons still run on
     whatever runs exist), since a failing test means the new code may be wrong.
  2. Train astra_P1_stance, astra_P2_robot, astra_P3_slow in that order, 1500 iterations,
     seed 0, each into outputs/ppo/rough_velocity/<preset>.
  3. Gauntlet at --speed 0.8 (J's speeds; the stance question) of astra_J_rough_s0, P1, P2 and
     P3 at model_1500.pt into outputs/courses/P_gauntlet_fast (course gauntlet, seed 1000,
     16 robots, plots of robots 0 and 3). J's run dir is an existing run with a non-preset
     name: outputs/ppo/rough_velocity/astra_J_rough_s0, checkpoint model_1500.pt (it is not
     trained here). A run whose checkpoint does not exist is left out, with a SKIP line.
  4. Gauntlet at the course's default speed (0.25 m/s) of P2 (for contrast) and P3 into
     outputs/courses/P_gauntlet_slow, same seed, robots and plots.
  5. sim2sim, slow and default tours, at model_1500.pt of J, P1, P2 and P3, on rigid ground,
     into outputs/debug/astra/P_sim2sim/<run>@<ckpt>_<tour>. CPU only.
  6. The OK/FAILED lines, both gauntlet summary paths, and per tour a table of the actual
     speed (trunk frame, mean) in every moving segment. No ladders (the user checks the
     gauntlet videos first).

A run that is not finished is continued with --continue-run; a run dir with a config.yaml
but no checkpoint starts again. Training steps that stall (or exit 75) are retried once.

Run it with the mujoco env's python (conda activate mujoco), from anywhere:
    python scripts/dev/queue_phaseP.py
    nohup python scripts/dev/queue_phaseP.py > /dev/null 2>&1 &
Plan only:  python scripts/dev/queue_phaseP.py --dry-run
Skip tests: python scripts/dev/queue_phaseP.py --no-tests
Follow it:  tail -f outputs/queue/phaseP_*.log
Check it:   python scripts/dev/queue_phaseP.py --status
Stop it:    Ctrl-C, or python scripts/dev/queue_phaseP.py --stop  (after the current step)
                       python scripts/dev/queue_phaseP.py --stop-now
Resume:     rerun the same command (finished runs are skipped, unfinished ones continued).
A process stuck in state D (WSL GPU driver) stops the queue with exit 3: restart WSL
(PowerShell: wsl --shutdown) and rerun.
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
NAME = "phaseP"
OUT = Path("outputs/queue")
ROOT = Path("outputs/ppo/rough_velocity")
PRESETS = ["astra_P1_stance", "astra_P2_robot", "astra_P3_slow"]   # trained here, in this order
J_RUN = ROOT / "astra_J_rough_s0"                    # the reference, an existing run (not trained here)
ITERS = 1500
CKPT = f"model_{ITERS}.pt"
TESTS = ["tests/test_hw_retrain.py", "tests/test_gait_rewards.py", "tests/test_recording.py"]
TEST_LABEL = "tests"
SIM2SIM_OUT = Path("outputs/debug/astra/P_sim2sim")
TOURS = ["slow", "default"]                          # scripts/sim2sim.py --tour, rigid ground
# Gauntlet as the user ran O2_uniform ... O6 (outputs/courses/*gauntlet/meta.json): course
# gauntlet, seed 1000, 16 robots; diagnostic plots (no video) of robots 0 and 3.
GAUNTLET_ARGS = ["--course", "gauntlet", "--seeds", "1000", "--num-envs", "16",
                 "--plots", "--robots", "0", "3"]          # plots_robot<r>[_end].png per robot
# J's speeds (the stance question): every run at 0.8 m/s
GAUNTLET_FAST_OUT = Path("outputs/courses/P_gauntlet_fast")
GAUNTLET_FAST_SPEED = 0.8
GAUNTLET_FAST = [J_RUN, *(ROOT / p for p in PRESETS)]
# The course's default speed (0.25 m/s since 12-08, the team's R3): P3, and P2 for contrast
GAUNTLET_SLOW_OUT = Path("outputs/courses/P_gauntlet_slow")
GAUNTLET_SLOW = [ROOT / "astra_P2_robot", ROOT / "astra_P3_slow"]
SIM2SIM_RUNS = [J_RUN, *(ROOT / p for p in PRESETS)]


def plan(q: JobQueue, tests: bool):
    py = sys.executable
    planned: list[Path] = []

    # 1. Tests (CPU; the sim tests build small CPU envs)
    if tests:
        yield Step(TEST_LABEL, [py, "-m", "pytest", "-v", "-m", "sim or not sim", *TESTS],
                   kind="test", stall_s=900.0, gpu=False)

    # 2. Training, P1 -> P3. The generator resumes after the test step, so q.failed is up to date.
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

    def available(run_dir: Path, ckpt: str, what: str) -> bool:
        if (run_dir / "checkpoints" / ckpt).exists():
            return True
        if q.dry_run and run_dir in planned:
            q.echo(f"       {what} will include {run_dir}@{ckpt} if its training gets there")
            return True
        q.skip(f"{what} of {run_dir.name}@{Path(ckpt).stem}", f"no {ckpt}")
        return False

    def gauntlet(label: str, runs: list[Path], out: Path, speed: list[str]):
        pairs = [(r, CKPT) for r in runs if available(r, CKPT, label)]
        if not pairs:
            q.skip(label, "no run has its checkpoint")
            return None
        cmd = [py, "scripts/course.py", *(str(r) for r, _ in pairs), *GAUNTLET_ARGS, *speed,
               "--checkpoint", *(c for _, c in pairs), "--out", str(out)]
        # course.py saves each finished unit to <out>/parts; the same command resumes
        return Step(label, cmd, kind="course", stall_s=STALL_S["course"],
                    retry_cmd=cmd, retry_codes=None)

    # 3. Gauntlet at J's speeds: J, P1, P2, P3
    step = gauntlet("P gauntlet fast", GAUNTLET_FAST, GAUNTLET_FAST_OUT,
                    ["--speed", str(GAUNTLET_FAST_SPEED)])
    if step:
        yield step

    # 4. Gauntlet at the course's default speed: P2, P3
    step = gauntlet("P gauntlet slow", GAUNTLET_SLOW, GAUNTLET_SLOW_OUT, [])
    if step:
        yield step

    # 5. sim2sim slow and default tours, rigid ground (plain MuJoCo on the CPU)
    pairs = [(r, CKPT) for r in SIM2SIM_RUNS if available(r, CKPT, "sim2sim")]
    for run_dir, ckpt in pairs:
        for tour in TOURS:
            out = SIM2SIM_OUT / f"{run_dir.name}@{Path(ckpt).stem}_{tour}"
            if (out / "summary.txt").exists():
                q.skip(f"sim2sim {out.name}", f"{out}/summary.txt exists")
                continue
            yield Step(f"sim2sim {out.name}",
                       [py, "scripts/sim2sim.py", str(run_dir), "--checkpoint", ckpt,
                        "--tour", tour, "--no-check-obs", "--out", str(out)],
                       kind="tour", stall_s=STALL_S["tour"], gpu=False)

    # 6. Results
    def results(q: JobQueue) -> None:
        """6. Results: OK/FAILED lines, where the gauntlet summaries are, and the actual
        speed per tour segment."""
        from datetime import datetime
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in q.log_path.read_text(errors="replace").splitlines():
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED|SKIP)", line):
                q.echo(line)
        q.echo()
        for title, out in ((f"Gauntlet at {GAUNTLET_FAST_SPEED} m/s (J, P1, P2, P3)", GAUNTLET_FAST_OUT),
                           ("Gauntlet at the course's default speed (P2, P3)", GAUNTLET_SLOW_OUT)):
            summary = out / "summary.txt"
            q.echo(f"{title}: {summary}" + ("" if summary.exists() else " (not written)"))
        q.echo()
        q.echo(f"sim2sim tours: {SIM2SIM_OUT}/*/summary.txt")
        speed_table(q, pairs)

    yield results


AXES = ("vx", "vy", "wz")


def speed_table(q: JobQueue, pairs) -> None:
    """Per tour, one row per run: the actual mean speed (trunk frame) of the commanded axis
    in every moving segment of the sim2sim tour (vx, vy m/s; wz rad/s)."""
    for tour in TOURS:
        rows, labels = [], None
        for run_dir, ckpt in pairs:
            name = f"{run_dir.name}@{Path(ckpt).stem}_{tour}"
            path = SIM2SIM_OUT / name / "summary.json"
            if not path.exists():
                continue
            segs = [s for s in json.loads(path.read_text())["segments"]
                    if any(c != 0.0 for c in s["command"])]
            # column heads from the command: vx +0.05, vy -0.1, wz +0.3 (m/s, rad/s)
            labels = labels or [" ".join(f"{k} {c:+g}" for k, c in zip(AXES, s["command"]) if c != 0.0)
                                for s in segs]
            cells = []
            for s in segs:
                vals = [a for c, a in zip(s["command"], s["actual_mean"]) if c != 0.0]
                cells.append(" ".join("n/a" if a != a else f"{a:+.2f}" for a in vals))   # a != a: nan
            rows.append((name, cells))
        if not rows:
            continue
        q.echo()
        q.echo(f"Actual speed per moving segment, sim2sim {tour} tour (mean, trunk frame; "
               "column: command; vx vy m/s, wz rad/s):")
        q.echo("   " + f"{'run':<40}" + "".join(f"{s:>12}" for s in labels))
        for name, cells in rows:
            q.echo("   " + f"{name:<40}" + "".join(f"{c:>12}" for c in cells))


def main() -> int:
    p = argparse.ArgumentParser(description="Phase P queue: tests, astra_P1_stance, astra_P2_robot, "
                                "astra_P3_slow, gauntlets and sim2sim. See the module docstring.")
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
    resume = shlex.join(["python", "scripts/dev/queue_phaseP.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, tests=not args.no_tests))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
