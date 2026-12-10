"""Phase R2b queue (docs/specs/r2b_videos_ext.md, 12-10): videos of astra_R2b_scratch at 1500,
then its extension to 3000 iterations (astra_R2b_ext) and the same checks on model_3000,
unattended.

  0. Wait for the phase R queue: if outputs/queue/phaseR_status.json says running and its pid
     is alive (read from /proc/<pid>/stat only), poll every 30 s until that pid is gone. One
     line when the wait starts and one when it ends, on stdout and in
     outputs/queue/phaseR2b_wait.log. The JobQueue (pid file, log, status) starts after it:
     while it waits, --status says no queue is running and shows the wait log's last line,
     and --stop does not reach it (kill <pid>, the pid is in the wait log).
  1. Train astra_R2b_scratch to 1500 (outputs/ppo/rough_velocity/astra_R2b_scratch): a finished
     run is skipped, an unfinished one continued (--continue-run), a stopped one skipped.
  2. Terrain recordings of R2b@model_1500 (scripts/record.py, GPU, the run's own task): the
     tour (robots 0 and 3) into <run>/recordings/model_1500_tour and 30 s of random commands
     (robot 0) into <run>/recordings/model_1500_random.
  3. floor_compare of R2b's model_250 ... model_1500 plus its last, and O4's model_1500, into
     outputs/floor/R2b_<date>.
  4. Gauntlet with video of R2b@model_1500 (scripts/course.py, robots 0 and 3, the course's
     default speed) into outputs/courses/R2b_1500_gauntlet.
  5. Train astra_R2b_ext: 1500 more iterations from R2b's model_1500 into
     outputs/ppo/rough_velocity/astra_R2b_ext (preset astra_R2b_scratch, to iteration 3000).
     Runs whatever happened in steps 2-4; skipped if model_1500 is missing or the run stopped.
  6. floor_compare of the extension's model_1750 ... model_3000 plus its last, O4's model_1500
     and R2b@model_1500, into outputs/floor/R2b_ext_<date>.
  7. Terrain recordings of R2b_ext@model_3000, as in 2 (model_3000_tour, model_3000_random).
  8. Gauntlet with video of R2b_ext@model_3000 into outputs/courses/R2b_3000_gauntlet.
  9. Results: the OK/FAILED/STALLED/SKIP lines, each run's zero-reward stop, the floor
     summary.md and gauntlet summary.txt paths, and the videos found.

Recordings and gauntlets are skipped (SKIP line) when their checkpoint is missing.

Run it with the mujoco env's python (conda activate mujoco), from anywhere:
    nohup python scripts/dev/queue_phaseR2b.py > /dev/null 2>&1 &
Plan only:  python scripts/dev/queue_phaseR2b.py --dry-run   (says whether it would wait)
Follow it:  cat outputs/queue/phaseR2b_wait.log; tail -f outputs/queue/phaseR2b_*.log
Check it:   python scripts/dev/queue_phaseR2b.py --status
Stop it:    Ctrl-C, or python scripts/dev/queue_phaseR2b.py --stop  (after the current step)
                       python scripts/dev/queue_phaseR2b.py --stop-now
Resume:     rerun the same command. Finished runs are skipped and unfinished ones continued, a
recording whose videos exist and a gauntlet whose summary.txt exists are skipped, and
floor_compare skips the tours whose summary.txt exists (same day: same <date> out dir).
Exit codes: 0 all OK or skipped, 1 some step failed, 2 interrupted or stopped, 3 GPU hang.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # queue_phaseA4/A6/R

from queue_phaseA4 import STALL_S
from queue_phaseA6 import train_step
from queue_phaseR import BASE, OUT, REPO, ROOT, floor_step, read_status

from quadruped_rl.utils.jobqueue import (
    JobQueue,
    QueueRunning,
    Step,
    pid_alive,
    queue_status,
    request_stop,
    stop_now,
)

NAME = "phaseR2b"
WAIT_FOR = "phaseR"                                   # the queue this one waits for
WAIT_POLL_S = 30.0
WAIT_LOG = OUT / f"{NAME}_wait.log"
PRESET = "astra_R2b_scratch"
R2B = ROOT / "astra_R2b_scratch"
EXT = ROOT / "astra_R2b_ext"
CKPT, CKPT_EXT = "model_1500.pt", "model_3000.pt"
# (name, scenario args, robots filmed). record.py writes video.mp4 for robot 0 alone, else
# video_robot<r>.mp4 per robot.
RECORDINGS = [("tour", ["--scenario", "tour"], [0, 3]),
              ("random", ["--scenario", "random", "--duration", "30"], [0])]
# The O6 queue's gauntlet (course default speed, seed 1000, 16 robots, plots of robots 0 and
# 3) plus their follow-camera videos.
GAUNTLET_ARGS = ["--course", "gauntlet", "--seeds", "1000", "--num-envs", "16",
                 "--plots", "--video", "--robots", "0", "3"]
GAUNTLET_OUT = {CKPT: Path("outputs/courses/R2b_1500_gauntlet"),
                CKPT_EXT: Path("outputs/courses/R2b_3000_gauntlet")}


# ---------------------------------------------------------------- 0. wait for phaseR

def _say(line: str) -> None:
    print(line, flush=True)
    try:
        with open(REPO / WAIT_LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def running_pid(name: str) -> int | None:
    """The pid in outputs/queue/<name>_status.json if it says running and the pid is alive."""
    try:
        st = json.loads((REPO / OUT / f"{name}_status.json").read_text())
    except (OSError, ValueError):
        return None
    pid = st.get("pid")
    return pid if st.get("running") and isinstance(pid, int) and pid_alive(pid) else None


def wait_for_queue(name: str, dry_run: bool, poll_s: float = WAIT_POLL_S) -> None:
    """Block until queue ``name`` has exited (only print what it would wait for in a dry run).
    Liveness from /proc/<pid>/stat only (jobqueue.pid_alive): ps/pgrep hang on this WSL."""
    pid = running_pid(name)
    if pid is None:
        print(f"queue {name} is not running: no wait", flush=True)
        return
    if dry_run:
        print(f"WAIT   would wait for queue {name} (pid {pid}, still running) to exit, "
              f"checking every {poll_s:g} s", flush=True)
        return
    _say(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  {NAME} (pid {os.getpid()}): waiting for "
         f"queue {name} (pid {pid}) to exit, checking every {poll_s:g} s")
    while pid_alive(pid):
        time.sleep(poll_s)
    _say(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue {name} (pid {pid}) has exited: "
         f"starting {NAME}")


# ---------------------------------------------------------------- the steps

def plan(q: JobQueue):
    py = sys.executable
    planned: list[Path] = []
    floors: list[tuple[str, Path]] = []
    rec_dirs: list[Path] = []
    gauntlets: list[Path] = []
    for run_dir in (R2B, EXT):
        assert run_dir.resolve() != BASE.resolve()          # never train into O4's run
    assert EXT.resolve() != R2B.resolve()

    def available(run_dir: Path, ckpt: str, label: str) -> bool:
        """The checkpoint exists, or (dry run) a training step planned earlier will write it."""
        if (run_dir / "checkpoints" / ckpt).exists():
            return True
        if q.dry_run and run_dir in planned:
            q.echo(f"       {label} will use {run_dir}@{ckpt} if its training gets there")
            return True
        q.skip(label, f"no {run_dir}/checkpoints/{ckpt}")
        return False

    def train(label: str, run_dir: Path, args: list[str]):
        stopped = read_status(run_dir).get("stopped")
        if stopped:
            q.skip(label, f"{run_dir} was ended by the zero-reward stop ({stopped})")
            return
        step = train_step(q, label, run_dir, args, planned)
        if step:
            step.retry_codes = None          # any failure: this WSL VM crashes python at random
            yield step

    def recordings(run_dir: Path, ckpt: str):
        stem = Path(ckpt).stem
        for name, scenario, robots in RECORDINGS:
            label = f"record {run_dir.name}@{stem} {name}"
            out = run_dir / "recordings" / f"{stem}_{name}"
            rec_dirs.append(out)
            if not available(run_dir, ckpt, label):
                continue
            videos = [out / ("video.mp4" if robots == [0] else f"video_robot{r}.mp4")
                      for r in robots]
            if all(v.exists() for v in videos):
                q.skip(label, f"{', '.join(map(str, videos))} exist(s)")
                continue
            cmd = [py, "scripts/record.py", str(run_dir), "--checkpoint", ckpt, *scenario,
                   "--robots", *map(str, robots), "--out", str(out)]
            # render_video prints a progress line every 250 frames, so the course limit holds
            yield Step(label, cmd, kind="record", stall_s=STALL_S["course"],
                       retry_cmd=cmd, retry_codes=None)

    def gauntlet(run_dir: Path, ckpt: str):
        label = f"gauntlet {run_dir.name}@{Path(ckpt).stem}"
        out = GAUNTLET_OUT[ckpt]
        gauntlets.append(out)
        if not available(run_dir, ckpt, label):
            return
        if (out / "summary.txt").exists():
            q.skip(label, f"{out}/summary.txt exists")
            return
        cmd = [py, "scripts/course.py", str(run_dir), *GAUNTLET_ARGS, "--checkpoint", ckpt,
               "--out", str(out)]
        # One run, one seed: one unit, run in course.py's own process (not isolated, so
        # --unit-stall does not apply). The videos are rendered last in that process and
        # render_video prints "rendering ...: frame i/n" every 250 frames and "saved" after
        # each video, so a 30 min render is never silent for STALL_S["course"] (1 h).
        # course.py keeps the finished unit in <out>/parts: the retry resumes from it.
        yield Step(label, cmd, kind="course", stall_s=STALL_S["course"],
                   retry_cmd=cmd, retry_codes=None)

    def floor(tag: str, run_dir: Path, first: int, last: int, refs: list[str] | None = None):
        for step in floor_step(q, tag, run_dir, first, last, planned, refs=refs):
            floors.append((tag, Path(step.cmd[step.cmd.index("--out") + 1])))
            yield step

    # 1. Train R2b to 1500
    # yield from train(f"train {PRESET}", R2B, ["--algo", "ppo", "--preset", PRESET])
    # 2. Terrain recordings of R2b@model_1500
    yield from recordings(R2B, CKPT)
    # 3. floor_compare R2b
    # yield from floor("R2b", R2B, 0, 1500)
    # 4. Gauntlet with video of R2b@model_1500
    yield from gauntlet(R2B, CKPT)
    # 5. Extension to 3000 (not skipped when 2-4 failed)
    label = f"train {EXT.name}"
    if available(R2B, CKPT, label):
        yield from train(label, EXT, ["--algo", "ppo", "--preset", PRESET, "--resume",
                                      str(R2B / "checkpoints" / CKPT), "--max-iterations", "1500"])
    # 6. floor_compare of the extension, with R2b@model_1500
    yield from floor("R2b_ext", EXT, 1500, 3000, refs=[f"{R2B}@{CKPT}"])
    # 7. Terrain recordings of R2b_ext@model_3000
    yield from recordings(EXT, CKPT_EXT)
    # 8. Gauntlet with video of R2b_ext@model_3000
    yield from gauntlet(EXT, CKPT_EXT)

    # 9. Results
    def results(q: JobQueue) -> None:
        """9. Results: OK/FAILED lines, zero-reward stops, floor and gauntlet summaries, videos."""
        q.echo()
        q.echo(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  queue done. Log: {q.log_path}")
        for line in q.log_path.read_text(errors="replace").splitlines():
            if re.match(r"^=== \S+ \S+  (OK|FAILED|STALLED|SKIP)", line):
                q.echo(line)
        q.echo()
        for run_dir in (R2B, EXT):
            st = read_status(run_dir)
            if st.get("stopped"):
                q.echo(f"{run_dir.name}: zero-reward stop fired ({st['stopped']}); checkpoint "
                       f"{st.get('latest_checkpoint')}")
            elif st:
                q.echo(f"{run_dir.name}: zero-reward stop did not fire (run at "
                       f"{st.get('iteration')}/{st.get('target_iterations')}, finished "
                       f"{st.get('finished')})")
            else:
                q.echo(f"{run_dir.name}: no status.json in {run_dir}")
        for tag, out in floors:
            summary = out / "summary.md"
            q.echo(f"{tag} floor comparison: {summary}"
                   + ("" if summary.exists() else " (not written)"))
        for out in gauntlets:
            summary = out / "summary.txt"
            q.echo(f"gauntlet: {summary}" + ("" if summary.exists() else " (not written)"))
        q.echo("videos:")
        for d in rec_dirs + gauntlets:
            videos = sorted(d.rglob("*.mp4")) if d.exists() else []
            for v in videos:
                q.echo(f"  {v}")
            if not videos:
                q.echo(f"  none under {d}")

    yield results


def main() -> int:
    p = argparse.ArgumentParser(description="Phase R2b queue: waits for phaseR, then videos of "
                                "astra_R2b_scratch@1500, its extension to 3000 and the same "
                                "checks on model_3000. See the module docstring.")
    p.add_argument("--dry-run", action="store_true",
                   help="print the wait and the plan with skip/continue decisions; run nothing")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true", help="what the running queue is doing")
    g.add_argument("--stop", action="store_true", help="stop the queue after the current step")
    g.add_argument("--stop-now", action="store_true", help="stop the queue now")
    args = p.parse_args()

    os.chdir(REPO)
    if args.status:
        print(queue_status(NAME, OUT))
        try:
            print(f"wait log ({WAIT_LOG}), last line: "
                  + WAIT_LOG.read_text().splitlines()[-1])
        except (OSError, IndexError):
            pass
        return 0
    if args.stop:
        return request_stop(NAME, OUT)
    if args.stop_now:
        return stop_now(NAME, OUT)

    try:
        wait_for_queue(WAIT_FOR, args.dry_run)       # before the JobQueue takes its pid file
    except KeyboardInterrupt:
        _say(f"=== {datetime.now():%Y-%m-%d %H:%M:%S}  interrupted while waiting for {WAIT_FOR}")
        return 2
    env = dict(os.environ, MUJOCO_GL="glfw")
    resume = shlex.join(["python", "scripts/dev/queue_phaseR2b.py", *sys.argv[1:]])
    q = JobQueue(NAME, out_dir=OUT, cwd=REPO, env=env, resume_hint=resume, dry_run=args.dry_run)
    try:
        return q.run(plan(q))
    except QueueRunning as e:
        print(f"queue {NAME} is already running (pid {e.pid}). Check it with --status, stop it "
              "with --stop or --stop-now.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
