"""Phase R queue (docs/specs/r_team_retrain.md, 12-09, deadline): the robot team's retrain.
Tests, then astra_R1_ft (O4's model_1500 fine-tuned on astra_stance3_v8b), astra_R2_scratch
(the same task from scratch) and astra_R2b_scratch (R2 with a cold start that survives,
docs/specs/r2b_cold_start.md), each followed by a floor comparison of its checkpoints,
unattended. No O4 tours and no gauntlets (they crash this WSL VM at the end of long rollouts).

  1. Tests: tests/test_r_team.py, test_o4_v8.py and test_o4_soft.py, sim tests included. If
     they fail, both training steps are skipped (the floor comparisons still run on whatever
     checkpoints exist).
  2. Train astra_R1_ft, resumed from outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/
     model_1500.pt, into outputs/ppo/rough_velocity/astra_R1_ft (up to 1500 more iterations,
     ended early by the zero-reward stop). A run dir with a checkpoint that is not finished is
     continued with --continue-run; a run whose status.json says finished, or stopped (the
     zero-reward stop fired), is skipped.
  3. If scripts/floor_compare.py exists: R1's checkpoints every 250 iterations (model_1750 ...
     model_3000 that exist) plus its last, and O4's model_1500, on the measured robot
     (floor_compare's default robot config), friction 1.0, delay 20 and 40 ms, rigid floor,
     into outputs/floor/R1_<date>. With the team's acceptance tour if floor_compare has it
     (sim2sim --tour team, floor_compare --accept team; checked when the step is planned).
  4. Train astra_R2_scratch from scratch into outputs/ppo/rough_velocity/astra_R2_scratch
     (1500 iterations; same skip / continue rules).
  5. Floor comparison of R2 as in 3 (model_250 ... model_1500 plus its last, and O4's
     model_1500), into outputs/floor/R2_<date>.
  6. Train astra_R2b_scratch from scratch into outputs/ppo/rough_velocity/astra_R2b_scratch
     (1500 iterations; same skip / continue rules; its zero-reward stop also has the
     dead-start rule).
  7. Floor comparison of R2b as in 5, into outputs/floor/R2b_<date>.
  8. Results: the OK/FAILED lines, whether and when each run's zero-reward stop fired, and
     the floor comparisons' summary.md paths.

--runs TAG [TAG ...] (R1, R2, R2b; default all) plans only those runs' training and floor
comparison, and no test step (as --no-tests).

<date> is the day the step is planned (YYYYMMDD); floor_compare skips the tours whose
summary.txt exists, so a rerun on the same day resumes. Training steps that stall (or exit 75)
are retried once.

Run it with the mujoco env's python (conda activate mujoco), from anywhere:
    python scripts/dev/queue_phaseR.py
    nohup python scripts/dev/queue_phaseR.py > /dev/null 2>&1 &
Plan only:  python scripts/dev/queue_phaseR.py --dry-run
Skip tests: python scripts/dev/queue_phaseR.py --no-tests
Only R2b:   python scripts/dev/queue_phaseR.py --runs R2b
Follow it:  tail -f outputs/queue/phaseR_*.log
Check it:   python scripts/dev/queue_phaseR.py --status
Stop it:    Ctrl-C, or python scripts/dev/queue_phaseR.py --stop  (after the current step)
                       python scripts/dev/queue_phaseR.py --stop-now
Resume:     rerun the same command (finished runs are skipped, unfinished runs continued).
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
from datetime import datetime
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
NAME = "phaseR"
OUT = Path("outputs/queue")
ROOT = Path("outputs/ppo/rough_velocity")
BASE = ROOT / "astra_O4_trot"                         # O4: read only, never trained into
BASE_CKPT = "model_1500.pt"
EVERY = 250
# (tag, preset, run dir, resumed from O4?, first iteration, last iteration)
RUNS = [("R1", "astra_R1_ft", ROOT / "astra_R1_ft", True, 1500, 3000),
        ("R2", "astra_R2_scratch", ROOT / "astra_R2_scratch", False, 0, 1500),
        ("R2b", "astra_R2b_scratch", ROOT / "astra_R2b_scratch", False, 0, 1500)]
TESTS = ["tests/test_r_team.py", "tests/test_o4_v8.py", "tests/test_o4_soft.py"]
TEST_LABEL = "tests"
FLOOR_COMPARE = Path("scripts/floor_compare.py")
SIM2SIM = Path("scripts/sim2sim.py")
FLOOR_OUT = Path("outputs/floor")
FLOOR_ARGS = ["--friction", "1.0", "--delay-ms", "20", "40"]


def read_status(run_dir: Path) -> dict:
    """The run's status.json ({} if there is none or it cannot be read)."""
    try:
        return json.loads((run_dir / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def _iteration(ckpt: str) -> int:
    return int(re.search(r"(\d+)\.pt$", ckpt).group(1))


def last_checkpoint(run_dir: Path) -> str | None:
    """status.json's latest_checkpoint if it exists, else the highest model_<N>.pt, or None."""
    latest = read_status(run_dir).get("latest_checkpoint")
    if latest and (run_dir / "checkpoints" / Path(latest).name).exists():
        return Path(latest).name
    found = sorted((p.name for p in (run_dir / "checkpoints").glob("model_*.pt")
                    if re.fullmatch(r"model_\d+\.pt", p.name)), key=_iteration)
    return found[-1] if found else None


def team_args() -> list[str]:
    """--tour team (if sim2sim has the team tour) and with it --accept team (if floor_compare
    has the option): the robot team's acceptance check, read from the scripts' source."""
    args = []
    try:
        sim2sim, floor = (REPO / SIM2SIM).read_text(), (REPO / FLOOR_COMPARE).read_text()
    except OSError:
        return args
    if re.search(r"""^TOURS\s*=\s*\{[^}]*["']team["']\s*:""", sim2sim, re.M):
        args += ["--tour", "team"]
        if '"--accept"' in floor:              # its criteria are on the team tour
            args += ["--accept", "team"]
    return args


def floor_out(tag: str) -> Path:
    return FLOOR_OUT / f"{tag}_{datetime.now():%Y%m%d}"


def floor_step(q: JobQueue, tag: str, run_dir: Path, first: int, last: int,
               planned: list[Path], refs: list[str] | None = None):
    """floor_compare of run_dir's checkpoints every EVERY iterations plus its last, and O4's
    model_1500; yields nothing (with a SKIP line) when there is nothing to compare. ``refs``:
    extra ``run@ckpt`` policies put after O4's, each only if its checkpoint exists (in a dry
    run, also if its run's training is planned)."""
    label = f"floor_compare {tag}"
    if not (REPO / FLOOR_COMPARE).exists():
        q.skip(label, f"no {FLOOR_COMPARE}")
        return
    wanted = [f"model_{i}.pt" for i in range(first + EVERY, last + 1, EVERY)]
    if q.dry_run and run_dir in planned:
        q.echo(f"       {label} will include {run_dir}@{wanted[0]} ... {wanted[-1]} and its "
               "last checkpoint, if its training gets there")
        ckpts = wanted
    else:
        ckpts = [c for c in wanted if (run_dir / "checkpoints" / c).exists()]
        final = last_checkpoint(run_dir)
        if final and final not in ckpts and _iteration(final) > first:
            ckpts.append(final)
    if not ckpts:
        q.skip(label, f"no checkpoints of {run_dir}")
        return
    policies = [f"{run_dir}@{c}" for c in ckpts]
    for ref in reversed(refs or []):
        ref_dir, ref_ckpt = ref.rsplit("@", 1)
        if ((Path(ref_dir) / "checkpoints" / ref_ckpt).exists()
                or (q.dry_run and Path(ref_dir) in planned)):
            policies.insert(0, ref)
    if (BASE / "checkpoints" / BASE_CKPT).exists():
        policies.insert(0, f"{BASE}@{BASE_CKPT}")
    out = floor_out(tag)
    yield Step(label, [sys.executable, str(FLOOR_COMPARE), *policies, *FLOOR_ARGS,
                       *team_args(), "--out", str(out)],
               kind="tour", stall_s=STALL_S["tour"], gpu=False)


def plan(q: JobQueue, tests: bool, runs: list[str] | None = None):
    """The queue's steps; ``runs``: the tags of RUNS to plan (None: all)."""
    py = sys.executable
    planned: list[Path] = []
    floors: list[tuple[str, Path]] = []
    selected = [r for r in RUNS if runs is None or r[0] in runs]

    # 1. Tests (CPU; the sim tests build small CPU envs)
    if tests:
        yield Step(TEST_LABEL, [py, "-m", "pytest", "-v", "-m", "sim or not sim", *TESTS],
                   kind="test", stall_s=900.0, gpu=False)

    for tag, preset, run_dir, resumed, first, last in selected:
        # 2. / 4. / 6. Training. The generator resumes after the previous step, so q.failed and
        # the run dirs are up to date.
        label = f"train {preset}"
        assert run_dir.resolve() != BASE.resolve()          # never train into O4's run
        src = BASE / "checkpoints" / BASE_CKPT
        stopped = read_status(run_dir).get("stopped")
        args = ["--algo", "ppo", "--preset", preset]
        if TEST_LABEL in q.failed:
            q.skip(label, "the tests failed")
        elif stopped:
            q.skip(label, f"{run_dir} was ended by the zero-reward stop ({stopped})")
        elif resumed and not src.exists():
            q.skip(label, f"no {src} to resume from")
        else:
            step = train_step(q, label, run_dir,
                              args + (["--resume", str(src)] if resumed else []), planned)
            if step:
                # Retry once on any failure, not only exit 75: this WSL VM crashes python at
                # random (glibc double free, CUDA "invalid kernel image", segfault on exit). The
                # retry uses --continue-run when there is a checkpoint, which resumes a crashed
                # run and exits 0 at once for a run that finished before crashing on exit.
                step.retry_codes = None
                yield step

        # 3. / 5. / 7. Floor comparison of the run's checkpoints (CPU, plain MuJoCo)
        for step in floor_step(q, tag, run_dir, first, last, planned):
            floors.append((tag, Path(step.cmd[step.cmd.index("--out") + 1])))
            yield step

    # 8. Results
    def results(q: JobQueue) -> None:
        """8. Results: OK/FAILED lines, each run's zero-reward stop, the floor summaries."""
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in q.log_path.read_text(errors="replace").splitlines():
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED|SKIP)", line):
                q.echo(line)
        q.echo()
        for tag, preset, run_dir, *_ in selected:
            st = read_status(run_dir)
            if st.get("stopped"):
                q.echo(f"{tag} {preset}: zero-reward stop fired ({st['stopped']}); checkpoint "
                       f"{st.get('latest_checkpoint')}")
            elif st:
                q.echo(f"{tag} {preset}: zero-reward stop did not fire (run at "
                       f"{st.get('iteration')}/{st.get('target_iterations')}, finished "
                       f"{st.get('finished')})")
            else:
                q.echo(f"{tag} {preset}: no status.json in {run_dir}")
        for tag, out in floors:
            summary = out / "summary.md"
            q.echo(f"{tag} floor comparison: {summary}"
                   + ("" if summary.exists() else " (not written)"))

    yield results


def main() -> int:
    p = argparse.ArgumentParser(description="Phase R queue: tests, astra_R1_ft (fine-tune of O4), "
                                "astra_R2_scratch and astra_R2b_scratch, each followed by "
                                "floor_compare. See the module docstring.")
    p.add_argument("--no-tests", action="store_true", help="skip the test step")
    p.add_argument("--runs", nargs="+", metavar="TAG", choices=[r[0] for r in RUNS],
                   help="plan only these runs' training and floor comparison, without the "
                   f"test step ({', '.join(r[0] for r in RUNS)}; default: all, with the tests)")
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
    resume = shlex.join(["python", "scripts/dev/queue_phaseR.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, tests=not args.no_tests and args.runs is None, runs=args.runs))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
