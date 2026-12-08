"""Phase O3 queue (docs/specs/o3_hopping.md, 12-08): tests, the two astra_O3 hopping
ablations, then courses and sim2sim tours, unattended.

  1. Tests: tests/test_hw_retrain.py, test_gait_rewards.py and test_recording.py, sim tests
     included. If they fail, the training steps are skipped (the comparisons still run on
     whatever runs exist), since a failing test means the new code may be wrong.
  2. Train astra_O3_nohop (feet_air_time capped, low_support -0.5 below 3 feet down), then
     astra_O3_rigid (no ground-softness randomization), 1500 iterations each, seed 0, into
     outputs/ppo/rough_velocity/<preset>. nohop first: it is the one more likely to keep the
     foam-mat robustness.
  3. Ladders at 0.25 m/s into outputs/courses/O3_ladders: astra_O2_uniform and the two O3
     runs, all at model_1500.pt. A run whose checkpoint does not exist is left out.
  4. sim2sim, slow tour, at model_1500.pt of the same three runs, on rigid ground and on
     uneven soft ground (foot timeconst 0.05 0.08 0.04 0.07, FR FL RR RL) into
     outputs/debug/astra/O3_sim2sim/<run>@<ckpt>_<ground>. CPU only. O2_uniform is rerun so
     its summary has the flight % and <3 feet % columns.
  5. The OK/FAILED lines, the ladder profile table and flight % / <3 feet % per moving segment

A run that is not finished is continued with --continue-run; a run dir with a config.yaml
but no checkpoint starts again. Training steps that stall (or exit 75) are retried once.

Run it with the mujoco env's python (conda activate mujoco), from anywhere:
    python scripts/dev/queue_phaseO3.py
    nohup python scripts/dev/queue_phaseO3.py > /dev/null 2>&1 &
Plan only:  python scripts/dev/queue_phaseO3.py --dry-run
Skip tests: python scripts/dev/queue_phaseO3.py --no-tests
Follow it:  tail -f outputs/queue/phaseO3_*.log
Check it:   python scripts/dev/queue_phaseO3.py --status
Stop it:    Ctrl-C, or python scripts/dev/queue_phaseO3.py --stop  (after the current step)
                       python scripts/dev/queue_phaseO3.py --stop-now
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
NAME = "phaseO3"
OUT = Path("outputs/queue")
ROOT = Path("outputs/ppo/rough_velocity")
PRESETS = ["astra_O3_nohop", "astra_O3_rigid"]       # trained here, in this order
BASELINE = ROOT / "astra_O2_uniform"
ITERS = 1500
CKPT = f"model_{ITERS}.pt"
TESTS = ["tests/test_hw_retrain.py", "tests/test_gait_rewards.py", "tests/test_recording.py"]
TEST_LABEL = "tests"
LADDER_SPEED = 0.25
LADDERS_OUT = Path("outputs/courses/O3_ladders")
SIM2SIM_OUT = Path("outputs/debug/astra/O3_sim2sim")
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

    pairs = [(BASELINE, CKPT)] + [(ROOT / p, CKPT) for p in PRESETS]
    pairs = [(r, c) for r, c in pairs if available(r, c, "ladders")]
    if pairs:
        cmd = [py, "scripts/course.py", *(str(r) for r, _ in pairs), "--course", "ladders",
               "--checkpoint", *(c for _, c in pairs), "--speed", str(LADDER_SPEED),
               "--out", str(LADDERS_OUT)]
        # course.py saves each finished unit to <out>/parts; the same command resumes
        yield Step("O3 ladders", cmd, kind="course", stall_s=STALL_S["course"],
                   retry_cmd=cmd, retry_codes=None)
    else:
        q.skip("O3 ladders", "no run has its checkpoint")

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
        """5. Results: OK/FAILED lines, the ladder profile table and foot support."""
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
        flight_table(q, pairs)

    yield results


def flight_table(q: JobQueue, pairs) -> None:
    """Foot support of every moving segment of the slow tour (sim2sim), one row per run and
    ground: flight % (control steps with fewer than 2 feet on the ground) and <3 feet %
    (fewer than 3: two-leg support or less), as "flight / <3 feet"."""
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
            rows.append((name, [(s.get("flight_pct"), s.get("below3_pct")) for s in segs]))
    if not rows:
        return
    fmt = lambda v: "n/a" if v is None else f"{v:.0f}"          # noqa: E731
    q.echo()
    q.echo("Foot support per moving segment (sim2sim slow tour), flight % / <3 feet %: control "
           "steps with fewer than 2 / fewer than 3 feet on the ground:")
    q.echo("   " + f"{'run':<40}" + "".join(f"{s:>12}" for s in labels))
    for name, values in rows:
        q.echo("   " + f"{name:<40}" + "".join(f"{fmt(a) + ' / ' + fmt(b):>12}" for a, b in values))


def main() -> int:
    p = argparse.ArgumentParser(description="Phase O3 queue: tests, astra_O3_nohop and "
                                "astra_O3_rigid, ladders and sim2sim. See the module docstring.")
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
    resume = shlex.join(["python", "scripts/dev/queue_phaseO3.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, tests=not args.no_tests))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
