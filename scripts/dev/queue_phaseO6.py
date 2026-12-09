"""Phase O6 queue (docs/specs/o6_posture.md, 12-08): tests, the astra_O6_posture run
(astra_O5_tall plus a stance knee over-bend cost, a stronger tilt cost, the stumble cost and
half of the training commands from the team's slow range), then courses and sim2sim tours,
unattended.

  1. Tests: tests/test_hw_retrain.py, test_gait_rewards.py and test_recording.py, sim tests
     included. If they fail, the training step is skipped (the comparisons still run on
     whatever runs exist), since a failing test means the new code may be wrong.
  2. Train astra_O6_posture (rigid ground, as astra_O5_tall), 1500 iterations, seed 0, into
     outputs/ppo/rough_velocity/astra_O6_posture.
  3. Ladders at the course's default speed (0.25 m/s since 12-08, the team's R3) into
     outputs/courses/O6_ladders: astra_O6_posture at model_1500.pt. O5's ladders at 0.25 m/s
     are in outputs/courses/O5_ladders (printed in the results for comparison). A run whose
     checkpoint does not exist is left out, with a SKIP line in the log.
  4. sim2sim, slow tour, at model_1500.pt of astra_O6_posture, on rigid ground and on uneven
     soft ground (foot timeconst 0.05 0.08 0.04 0.07, FR FL RR RL) into
     outputs/debug/astra/O6_sim2sim/<run>@<ckpt>_<ground>. CPU only. O5's tours are in
     outputs/debug/astra/O5_sim2sim.
  5. Gauntlet of astra_O5_tall AND astra_O6_posture at model_1500.pt into
     outputs/courses/O6_gauntlet (course gauntlet, its default speed, now 0.25 m/s; O5's
     earlier gauntlet ran at 0.8 m/s; seed 1000, 16 robots, plots of robots 0 and 3).
  6. The OK/FAILED lines, the ladder profile table, and per policy and ground the flight %,
     <3 feet %, diag %, min duty and swing cm of every moving segment.

A run that is not finished is continued with --continue-run; a run dir with a config.yaml
but no checkpoint starts again. Training steps that stall (or exit 75) are retried once.

Run it with the mujoco env's python (conda activate mujoco), from anywhere:
    python scripts/dev/queue_phaseO6.py
    nohup python scripts/dev/queue_phaseO6.py > /dev/null 2>&1 &
Plan only:  python scripts/dev/queue_phaseO6.py --dry-run
Skip tests: python scripts/dev/queue_phaseO6.py --no-tests
Follow it:  tail -f outputs/queue/phaseO6_*.log
Check it:   python scripts/dev/queue_phaseO6.py --status
Stop it:    Ctrl-C, or python scripts/dev/queue_phaseO6.py --stop  (after the current step)
                       python scripts/dev/queue_phaseO6.py --stop-now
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
NAME = "phaseO6"
OUT = Path("outputs/queue")
ROOT = Path("outputs/ppo/rough_velocity")
PRESETS = ["astra_O6_posture"]                       # trained here
COMPARED = ["astra_O5_tall"]                         # trained by phase O5, gauntlet only here
ITERS = 1500
CKPT = f"model_{ITERS}.pt"
TESTS = ["tests/test_hw_retrain.py", "tests/test_gait_rewards.py", "tests/test_recording.py"]
TEST_LABEL = "tests"
LADDERS_OUT = Path("outputs/courses/O6_ladders")     # ladders at the course's default speed
SIM2SIM_OUT = Path("outputs/debug/astra/O6_sim2sim")
# O5's at 0.25 m/s, for comparison (phase O5)
O5_LADDERS = Path("outputs/courses/O5_ladders")
O5_SIM2SIM = Path("outputs/debug/astra/O5_sim2sim")
# Gauntlet as the user ran O2_uniform ... O5_tall (outputs/courses/*gauntlet/meta.json): course
# gauntlet at its default speed (0.25 m/s since 12-08), seed 1000, 16 robots; diagnostic plots
# (no video) of robots 0 and 3, as the user plotted O3_rigid.
GAUNTLET_OUT = Path("outputs/courses/O6_gauntlet")
GAUNTLET_ARGS = ["--course", "gauntlet", "--seeds", "1000", "--num-envs", "16",
                 "--plots", "--robots", "0", "3"]          # plots_robot<r>[_end].png per robot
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

    pairs = [(ROOT / p, CKPT) for p in PRESETS]
    pairs = [(r, c) for r, c in pairs if available(r, c, "ladders")]
    if pairs:
        cmd = [py, "scripts/course.py", *(str(r) for r, _ in pairs), "--course", "ladders",
               "--checkpoint", *(c for _, c in pairs), "--out", str(LADDERS_OUT)]
        # course.py saves each finished unit to <out>/parts; the same command resumes
        yield Step("O6 ladders", cmd, kind="course", stall_s=STALL_S["course"],
                   retry_cmd=cmd, retry_codes=None)
    else:
        q.skip("O6 ladders", "no run has its checkpoint")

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

    # 5. Gauntlet of O5 and the new run, both at the new default speed
    gauntlet = [(ROOT / p, CKPT) for p in COMPARED + PRESETS]
    gauntlet = [(r, c) for r, c in gauntlet if available(r, c, "gauntlet")]
    if gauntlet:
        cmd = [py, "scripts/course.py", *(str(r) for r, _ in gauntlet), *GAUNTLET_ARGS,
               "--checkpoint", *(c for _, c in gauntlet), "--out", str(GAUNTLET_OUT)]
        yield Step("O6 gauntlet", cmd, kind="course", stall_s=STALL_S["course"],
                   retry_cmd=cmd, retry_codes=None)

    # 6. Results
    def results(q: JobQueue) -> None:
        """6. Results: OK/FAILED lines, the ladder profile table, the gait table and where
        the gauntlet summary is."""
        from datetime import datetime
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in q.log_path.read_text(errors="replace").splitlines():
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED|SKIP)", line):
                q.echo(line)
        summary = LADDERS_OUT / "summary.txt"
        if summary.exists():
            q.echo()
            q.echo(f"Ladders at the course's default speed ({summary}):")
            lines = summary.read_text(errors="replace").splitlines()
            start = next((i for i, s in enumerate(lines) if s.startswith("run ")), None)
            if start is not None:
                for s in lines[start:]:
                    if not s.strip():
                        break
                    q.echo("   " + s)
        q.echo()
        q.echo(f"O5's ladders at 0.25 m/s, for comparison: {O5_LADDERS / 'summary.txt'}")
        q.echo()
        q.echo(f"sim2sim tours: {SIM2SIM_OUT}/*/summary.txt")
        q.echo(f"O5's sim2sim tours, for comparison: {O5_SIM2SIM}/*/summary.txt")
        gait_table(q, pairs)
        if (GAUNTLET_OUT / "summary.txt").exists():
            q.echo()
            q.echo(f"Gauntlet: {GAUNTLET_OUT / 'summary.txt'}")

    yield results


# summary.json key -> table title and cell format, for the gait table
GAIT_COLUMNS = {
    "flight_pct": ("flight % (control steps with fewer than 2 feet on the ground)", "{:.0f}"),
    "below3_pct": ("<3 feet % (fewer than 3 feet down: two-leg support or less)", "{:.0f}"),
    "diag_pct": ("diag % (FL/RR both down or both up, and FR/RL too: a trot's pattern)", "{:.0f}"),
    "min_duty": ("min duty (lowest per-foot share of steps in contact; low: a leg held up)", "{:.2f}"),
    "swing_cm": ("swing cm (median swing peak above the previous contact, per touchdown)", "{:.1f}"),
}


def gait_table(q: JobQueue, pairs) -> None:
    """The gait of every moving segment of the slow tour (sim2sim), one row per run and
    ground, one table per quantity: flight %, <3 feet %, diag %, min duty and swing cm."""
    rows, labels = [], None
    for run_dir, ckpt in pairs:
        for ground in GROUNDS:
            name = f"{run_dir.name}@{Path(ckpt).stem}_{ground}"
            path = SIM2SIM_OUT / name / "summary.json"
            if not path.exists():
                continue
            segs = [s for s in json.loads(path.read_text())["segments"]
                    if any(c != 0.0 for c in s["command"])]
            # column heads from the command: vx +0.05, vy -0.1, wz +0.3 (m/s, rad/s)
            labels = labels or [" ".join(f"{k} {c:+g}" for k, c in zip(("vx", "vy", "wz"), s["command"])
                                         if c != 0.0) for s in segs]
            rows.append((name, segs))
    if not rows:
        return
    q.echo()
    q.echo("Gait per moving segment (sim2sim slow tour):")
    for key, (title, fmt) in GAIT_COLUMNS.items():
        q.echo()
        q.echo(f"   {title}")
        q.echo("   " + f"{'run':<40}" + "".join(f"{s:>12}" for s in labels))
        for name, segs in rows:
            cells = ["n/a" if s.get(key) is None else fmt.format(s[key]) for s in segs]
            q.echo("   " + f"{name:<40}" + "".join(f"{c:>12}" for c in cells))


def main() -> int:
    p = argparse.ArgumentParser(description="Phase O6 queue: tests, astra_O6_posture, ladders, "
                                "sim2sim and the gauntlet. See the module docstring.")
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
    resume = shlex.join(["python", "scripts/dev/queue_phaseO6.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, tests=not args.no_tests))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
