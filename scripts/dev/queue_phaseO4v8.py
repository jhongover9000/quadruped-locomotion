"""Phase O4v8 queue (docs/specs/o4_soft_finetune.md rev 2, 12-09): O4 on the measured robot in
sim2sim first, then tests, the astra_O4_v8soft fine-tune (astra_O4_trot's model_1500.pt resumed
on the measured robot, astra_stance3_v8, and soft ground for up to 1500 more iterations, ended
early by the zero-reward stop), then sim2sim tours and gauntlets of its checkpoints, unattended.

  1. sim2sim slow tours of O4 (astra_O4_trot model_1500.pt) on the measured robot
     (--robot-config configs/robots/astra_stance3_v8.yaml: 19.05 kg, COM -40 mm, PACE actuator
     values; sim2sim runs it nominal, no randomization) at a command delay of 0, 20 and 40 ms
     (--action-delay-ms), on rigid ground and on uneven soft ground (foot timeconst 0.05 0.08
     0.04 0.07, FR FL RR RL), into outputs/debug/astra/O4v8_sim2sim/o4_1500_<delay>ms_<ground>.
     CPU only; they run before training, so O4's measured-robot result comes first.
  2. Tests: tests/test_o4_v8.py, test_o4_soft.py, test_hw_retrain.py, test_gait_rewards.py and
     test_recording.py, sim tests included. If they fail, the training step is skipped (the
     evaluations still run on whatever checkpoints exist).
  3. Train astra_O4_v8soft, resumed from outputs/ppo/rough_velocity/astra_O4_trot/checkpoints/
     model_1500.pt, into outputs/ppo/rough_velocity/astra_O4_v8soft. A run dir with a
     checkpoint that is not finished is continued with --continue-run; a run whose status.json
     says finished, or stopped (the zero-reward stop fired), is skipped.
  4. Fine-tune checkpoints evaluated: model_1750, 2000, 2250, 2500, 2750 and 3000 that exist,
     plus the stop checkpoint if the stop fired elsewhere.
  5. sim2sim slow tours of each at 20 and 40 ms on the measured robot, rigid and uneven soft,
     into outputs/debug/astra/O4v8_sim2sim/v8soft_<iteration>_<delay>ms_<ground>.
  6. Gauntlet at the course's default speed (0.25 m/s), seed 1000, 16 robots, one course.py
     call per checkpoint into outputs/courses/O4v8_gauntlet_<iteration>, and O4's model_1500
     into outputs/courses/O4v8_gauntlet_o4_1500. course.py runs a policy on its own training
     robot only (--robot is for runs without a policy), so each gauntlet uses its run's robot:
     O4 on astra_stance3_rigid, the fine-tune on astra_stance3_v8 (course delay: the middle of
     the training range, 0 and 20 ms).
  7. Results: the OK/FAILED lines, whether and when the zero-reward stop fired, the gauntlet
     table (sections done / finished / falls / t-o) and per ground and delay the tours' falls
     and actual speed per moving segment. (sim2sim reports no trunk pitch or knee angle: the
     rear-sag signature is not in the table.)

sim2sim exits 1 when the robot falls, so a tour with a fall shows as FAILED; its summary is
still written and read into the table. Training steps that stall (or exit 75) are retried once.

Run it with the mujoco env's python (conda activate mujoco), from anywhere:
    python scripts/dev/queue_phaseO4v8.py
    nohup python scripts/dev/queue_phaseO4v8.py > /dev/null 2>&1 &
Plan only:  python scripts/dev/queue_phaseO4v8.py --dry-run
Skip tests: python scripts/dev/queue_phaseO4v8.py --no-tests
Follow it:  tail -f outputs/queue/phaseO4v8_*.log
Check it:   python scripts/dev/queue_phaseO4v8.py --status
Stop it:    Ctrl-C, or python scripts/dev/queue_phaseO4v8.py --stop  (after the current step)
                       python scripts/dev/queue_phaseO4v8.py --stop-now
Resume:     rerun the same command (finished runs and existing summaries are skipped,
            unfinished runs continued).
A process stuck in state D (WSL GPU driver) stops the queue with exit 3: restart WSL
(PowerShell: wsl --shutdown) and rerun.
Exit codes: 0 all OK or skipped, 1 some step failed, 2 interrupted or stopped, 3 GPU hang.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import sys
from collections import defaultdict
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
NAME = "phaseO4v8"
OUT = Path("outputs/queue")
ROOT = Path("outputs/ppo/rough_velocity")
PRESET = "astra_O4_v8soft"
RUN = ROOT / PRESET                                   # the fine-tune, trained here
BASE = ROOT / "astra_O4_trot"                         # O4: read only, never trained into
START, END, EVERY = 1500, 3000, 250
BASE_CKPT = f"model_{START}.pt"
MEASURED_ROBOT = "configs/robots/astra_stance3_v8.yaml"   # sim2sim --robot-config
BASE_DELAYS_MS = [0, 20, 40]                          # O4 on the measured robot
RUN_DELAYS_MS = [20, 40]                              # the fine-tune's checkpoints
TESTS = ["tests/test_o4_v8.py", "tests/test_o4_soft.py", "tests/test_hw_retrain.py",
         "tests/test_gait_rewards.py", "tests/test_recording.py"]
TEST_LABEL = "tests"
SIM2SIM_OUT = Path("outputs/debug/astra/O4v8_sim2sim")
GAUNTLET_PREFIX = "outputs/courses/O4v8_gauntlet_"
# Course gauntlet at its default speed (0.25 m/s since 12-08), seed 1000, 16 robots, no plots
# requested (course.py's own default decides).
GAUNTLET_ARGS = ["--course", "gauntlet", "--seeds", "1000", "--num-envs", "16"]
GROUNDS = {"rigid": [], "uneven": ["--foot-timeconst", "0.05", "0.08", "0.04", "0.07"]}


def read_status(run_dir: Path) -> dict:
    """The run's status.json ({} if there is none or it cannot be read)."""
    try:
        return json.loads((run_dir / "status.json").read_text())
    except (OSError, ValueError):
        return {}


def stop_checkpoint(run_dir: Path) -> str | None:
    """The checkpoint the zero-reward stop saved (status.json "stopped"), or None."""
    st = read_status(run_dir)
    if st.get("stopped") and st.get("latest_checkpoint"):
        return Path(st["latest_checkpoint"]).name
    return None


def ckpt_tag(run_dir: Path, ckpt: str) -> str:
    """o4_1500 for O4's checkpoint, v8soft_<iteration> for the fine-tune's."""
    it = re.search(r"(\d+)\.pt$", ckpt).group(1)
    return f"o4_{it}" if run_dir == BASE else f"v8soft_{it}"


def tour_name(run_dir: Path, ckpt: str, delay_ms: int, ground: str) -> str:
    return f"{ckpt_tag(run_dir, ckpt)}_{delay_ms}ms_{ground}"


def gauntlet_out(run_dir: Path, ckpt: str) -> Path:
    it = re.search(r"(\d+)\.pt$", ckpt).group(1)
    return Path(GAUNTLET_PREFIX + (f"o4_{it}" if run_dir == BASE else it))


def delays_for(run_dir: Path) -> list[int]:
    return BASE_DELAYS_MS if run_dir == BASE else RUN_DELAYS_MS


def tour_steps(q: JobQueue, run_dir: Path, ckpt: str):
    """sim2sim slow tours of run_dir@ckpt on the measured robot, per delay and ground."""
    py = sys.executable
    for delay in delays_for(run_dir):
        for ground, extra_args in GROUNDS.items():
            name = tour_name(run_dir, ckpt, delay, ground)
            out = SIM2SIM_OUT / name
            if (out / "summary.txt").exists():
                q.skip(f"sim2sim {name}", f"{out}/summary.txt exists")
                continue
            yield Step(f"sim2sim {name}",
                       [py, "scripts/sim2sim.py", str(run_dir), "--checkpoint", ckpt,
                        "--tour", "slow", "--no-check-obs", "--robot-config", MEASURED_ROBOT,
                        "--action-delay-ms", str(delay), *extra_args, "--out", str(out)],
                       kind="tour", stall_s=STALL_S["tour"], gpu=False)


def plan(q: JobQueue, tests: bool):
    py = sys.executable
    planned: list[Path] = []

    # 1. O4 on the measured robot, before anything else (CPU)
    base_ok = (BASE / "checkpoints" / BASE_CKPT).exists()
    if base_ok:
        yield from tour_steps(q, BASE, BASE_CKPT)
    else:
        q.skip(f"sim2sim of {BASE.name}@{Path(BASE_CKPT).stem}", f"no {BASE_CKPT}")

    # 2. Tests (CPU; the sim tests build small CPU envs)
    if tests:
        yield Step(TEST_LABEL, [py, "-m", "pytest", "-v", "-m", "sim or not sim", *TESTS],
                   kind="test", stall_s=900.0, gpu=False)

    # 3. Training. The generator resumes after the test step, so q.failed is up to date.
    label = f"train {PRESET}"
    src = BASE / "checkpoints" / BASE_CKPT
    assert RUN.resolve() != BASE.resolve()                  # never train into O4's run
    stopped = read_status(RUN).get("stopped")
    if TEST_LABEL in q.failed:
        q.skip(label, "the tests failed")
    elif stopped:
        q.skip(label, f"{RUN} was ended by the zero-reward stop ({stopped})")
    elif not src.exists():
        q.skip(label, f"no {src} to resume from")
    else:
        step = train_step(q, label, RUN, ["--algo", "ppo", "--preset", PRESET,
                                          "--resume", str(src)], planned)
        if step:
            yield step

    # 4. Fine-tune checkpoints. This runs after training, so it sees what it wrote.
    def available(run_dir: Path, ckpt: str, what: str) -> bool:
        if (run_dir / "checkpoints" / ckpt).exists():
            return True
        if q.dry_run and run_dir in planned:
            q.echo(f"       {what} will include {run_dir}@{ckpt} if its training gets there")
            return True
        q.skip(f"{what} of {run_dir.name}@{Path(ckpt).stem}", f"no {ckpt}")
        return False

    ckpts = [f"model_{i}.pt" for i in range(START + EVERY, END + 1, EVERY)]
    extra = stop_checkpoint(RUN)
    if extra and extra not in ckpts:
        ckpts.append(extra)
    run_pairs = [(RUN, c) for c in ckpts if available(RUN, c, "evaluation")]
    pairs = ([(BASE, BASE_CKPT)] if base_ok else []) + run_pairs

    # 5. sim2sim slow tours of the fine-tune (plain MuJoCo on the CPU)
    for run_dir, ckpt in run_pairs:
        yield from tour_steps(q, run_dir, ckpt)

    # 6. Gauntlet, one course.py call per checkpoint, each on its run's own robot
    for run_dir, ckpt in pairs:
        out = gauntlet_out(run_dir, ckpt)
        label = f"gauntlet {run_dir.name}@{Path(ckpt).stem}"
        if (out / "summary.txt").exists():
            q.skip(label, f"{out}/summary.txt exists")
            continue
        cmd = [py, "scripts/course.py", str(run_dir), *GAUNTLET_ARGS, "--checkpoint", ckpt,
               "--out", str(out)]
        # course.py saves each finished unit to <out>/parts; the same command resumes
        yield Step(label, cmd, kind="course", stall_s=STALL_S["course"],
                   retry_cmd=cmd, retry_codes=None)

    # 7. Results
    def results(q: JobQueue) -> None:
        """7. Results: OK/FAILED lines, the zero-reward stop, and the per-checkpoint tables."""
        from datetime import datetime
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in q.log_path.read_text(errors="replace").splitlines():
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED|SKIP)", line):
                q.echo(line)
        q.echo()
        st = read_status(RUN)
        if st.get("stopped"):
            q.echo(f"Zero-reward stop: fired ({st['stopped']}); checkpoint {st.get('latest_checkpoint')}")
        elif st:
            q.echo(f"Zero-reward stop: did not fire (run at {st.get('iteration')}/"
                   f"{st.get('target_iterations')}, finished {st.get('finished')})")
        else:
            q.echo(f"Zero-reward stop: no status.json in {RUN}")
        # the stop checkpoint may be new since the plan was made
        final = stop_checkpoint(RUN)
        rows = list(pairs)
        if final and (RUN, final) not in rows and (RUN / "checkpoints" / final).exists():
            rows.append((RUN, final))
        results_table(q, rows)

    yield results


def gauntlet_stats(out: Path) -> str:
    """'sections done (mean per robot / total), finished, falls, t-o' from results.csv."""
    path = out / "results.csv"
    if not path.exists():
        return "n/a"
    robots: dict[tuple, dict] = defaultdict(lambda: {"done": 0, "status": None, "fell": False})
    sections = set()
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["run"], r["seed"], r["robot"])
            sections.add(r["section"])
            robots[key]["done"] += r["exited"] == "True"
            robots[key]["status"] = r["robot_status"]
            robots[key]["fell"] = r["robot_fell"] == "True"
    if not robots:
        return "n/a"
    n = len(robots)
    done = sum(v["done"] for v in robots.values()) / n
    finished = sum(v["status"] == "finished" for v in robots.values())
    falls = sum(v["fell"] for v in robots.values())
    timeouts = n - finished - falls
    return f"{done:5.1f}/{len(sections)}  {finished:2d}/{n}  {falls:5d}  {timeouts:4d}"


def tour_stats(path: Path) -> tuple[str, list[str], list[str]]:
    """(falls, segment labels, actual speed per moving segment along its command)."""
    if not path.exists():
        return "n/a", [], []
    summary = json.loads(path.read_text())
    labels, cells = [], []
    for s in summary["segments"]:
        cmd = s["command"]
        if not any(c != 0.0 for c in cmd):
            continue
        axis = max(range(3), key=lambda i: abs(cmd[i]))
        labels.append(f"{('vx', 'vy', 'wz')[axis]} {cmd[axis]:+g}")
        cells.append(f"{s['actual_mean'][axis]:+.2f}")
    return str(summary["meta"].get("falls", "n/a")), labels, cells


def results_table(q: JobQueue, rows) -> None:
    """One row per checkpoint: gauntlet sections done / finished / falls / t-o; then per
    ground, one row per checkpoint and delay: the slow tour's falls and actual speed (along
    each moving segment's command) on the measured robot."""
    if not rows:
        return
    q.echo()
    q.echo("Gauntlet (0.25 m/s, seed 1000, 16 robots, each run's own robot): sections done "
           "(mean per robot / total), finished, falls, t-o")
    q.echo("   " + f"{'checkpoint':<30}{'sections':>11}{'finished':>9}{'falls':>7}{'t-o':>6}")
    for run_dir, ckpt in rows:
        q.echo("   " + f"{run_dir.name + '@' + Path(ckpt).stem:<30}"
               + gauntlet_stats(gauntlet_out(run_dir, ckpt)).rjust(33))
    for ground in GROUNDS:
        lines, labels = [], None
        for run_dir, ckpt in rows:
            for delay in delays_for(run_dir):
                name = tour_name(run_dir, ckpt, delay, ground)
                falls, seg_labels, cells = tour_stats(SIM2SIM_OUT / name / "summary.json")
                labels = labels or seg_labels or None
                row = f"{ckpt_tag(run_dir, ckpt)} {delay} ms"
                lines.append(f"{row:<24}{falls:>6}" + "".join(f"{c:>11}" for c in cells))
        q.echo()
        q.echo(f"sim2sim slow tour on the measured robot ({MEASURED_ROBOT}), {ground} ground: "
               "falls, actual speed per moving segment (m/s or rad/s along the command)")
        q.echo("   " + f"{'checkpoint, delay':<24}{'falls':>6}"
               + "".join(f"{s:>11}" for s in labels or []))
        for line in lines:
            q.echo("   " + line)
    q.echo()
    q.echo(f"Details: {GAUNTLET_PREFIX}*/summary.txt, {SIM2SIM_OUT}/*/summary.txt")


def main() -> int:
    p = argparse.ArgumentParser(description="Phase O4v8 queue: O4 on the measured robot, tests, "
                                "the astra_O4_v8soft fine-tune, sim2sim and gauntlets. See the "
                                "module docstring.")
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
    resume = shlex.join(["python", "scripts/dev/queue_phaseO4v8.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q, tests=not args.no_tests))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
