"""Run velocity-command policies on a fixed evaluation course and compare them.

    python scripts/course.py <run> [<run> ...] --course gauntlet          # one lane per robot
    python scripts/course.py <run> --course beacon --seeds 1000 1001 1002  # walk to a beacon
    python scripts/course.py <run> --course gauntlet --video --robots 0 3  # + follow-camera videos
    python scripts/course.py <run> --course gauntlet --plots --robots 0 3  # + diagnostic plots
    python scripts/course.py --replot outputs/courses/<dir> [--robots 0 3] # plots of saved recordings
    python scripts/course.py <run> [<run> ...] --course ladders [--tracks stairs curb]   # one ladder at a time
    python scripts/course.py <run> --course gauntlet_directions             # sideways, backward, spin
    python scripts/course.py --robot astra_stance2 --course gauntlet --preview   # course PNGs only
    python scripts/course.py --robot go1 --course beacon --num-envs 2 --time-limit 5   # zero actions

Courses (configs/courses/<name>.yaml; envs/courses.py builds them):

    gauntlet   a straight ~55 m track of sections (low friction, ramps of 10 and 20 deg,
               rough, stairs, blocks, curbs, a slippery decline, waves), one lane per robot.
               A lane-following controller commands vx = --speed and steers back to the lane.
    gauntlet_graded   one mixed track of levels L1..L5, every challenge type in each level,
               harder each level; the summary gives the furthest level reached.
    gauntlet_directions   a ~57 m track walked facing different ways (sideways, backward,
               diagonal) and with a spin on the spot; adds heading error and command tracking.
    ladders    one track per challenge type (slope, stairs, curb, friction, slippery decline,
               rough, blocks, wave) whose levels rise past the training range. Each ladder is
               its own pass with every robot on an identical lane; a robot's score is the
               highest level it fully exits. --tracks picks ladders (default: all).
    beacon     a 60 x 60 m field of rocky, hilly ground with friction patches; each robot
               walks from its start to a goal 20 m away with a shared homing controller.
               --seeds choose the start and goal pairs (default: the course's default_seeds,
               disjoint from training seeds); the field itself is fixed by the YAML.

The policy only does locomotion; the controller is the same for every policy. No domain
randomization, no observation noise, deterministic actions, exact start poses. A robot's
attempt ends at its first fall (or when it leaves the terrain); later steps are not scored.
Velocity-command runs only (ppo, ppo_rslrl, amp, mpc).

Writes <out>/ (default outputs/courses/<time>_<course>/):

    results.csv    one row per robot and section (gauntlet, ladders: with a ladder column) or
                   per attempt (beacon), with run and seed columns
    ladder_scores.csv   ladders: one row per robot and ladder (score, where and how it ended)
    profile.png    ladders: median level per ladder and run, with the IQR
    summary.txt    aggregate tables per run, then a side-by-side comparison (ladders: the
                   capability profile first)
    meta.json      the resolved course, seeds, git hash, checkpoints, evaluation conditions
    recordings/<run>/seed<k>/   with --video or --plots: rollout.npz, model.mjb.gz, meta.json
                   (python scripts/replay.py <dir> works on it), with --video video_robot<r>.mp4,
                   with --plots plots_robot<r>.png and plots_robot<r>_end.png
                   (ladders: recordings/<run>/<ladder>/seed<k>/)
    *.png          with --preview: gauntlet_top/side.png, ladders_side.png or beacon_top.png

Videos (--video) are rendered last, from the saved recordings, after results.csv,
summary.txt and meta.json are written, so a failed video never costs the results. A video
that fails is reported (robot, file, traceback) and skipped; the run still exits 0. By
default every 2nd control step is drawn (--video-stride 2: 25 frames/s of a 50 Hz rollout,
played at real speed) at 960x540 (--video-size), without shadows (the shadow pass was 80% of
the render time); re-render any recording at full rate, size and with shadows with
scripts/replay.py <dir> --video.

Plots (--plots) are the diagnostics scripts/record.py writes as plots.png: commanded vs actual
velocity, joint angles, torques against the actuator limits (red dashed), actions, and a
foot-contact gait diagram, falls as red lines. Gauntlet-type courses mark on the time axis
when the robot entered each section (rough, stairs up, curb up, ...), up to its first fall;
the beacon has no sections. A second figure, plots_robot<r>_end.png, shows the same panels
from 5 s before the robot entered the last section it reached to 15 s after (the approach to
where it stopped or fell; no sections: the last 20 s); --plot-window START END (s) sets that
span instead. No rendering: they are drawn after the results, before any video.
--replot <dir> draws them again for every recording under <dir> (a course output directory or
one recording) without running anything; --robots picks the robots (default: those with a
video_robot<r>.mp4 in the recording, else robot 0). --course is not needed with --replot.

Crash tolerance. The work is split into units: one per run (and checkpoint) on a gauntlet-type
course or the beacon, one per run and ladder on the ladders. Each finished unit is saved to
<out>/parts/<key>.json, key <run index>_<label>[__<ladder>] (00_astra_J_rough_s0,
01_astra_J_rough_s1__stairs), and results.csv, summary.txt and the rest are built from the
parts. With more than one unit (or --isolate) every unit runs in a child process of its own
(course.py <same args> --unit <key>) whose output is passed through; this process builds no
environment. A child that crashes, exits nonzero or prints nothing for --unit-stall seconds
(default 900: its process group gets SIGTERM, then SIGKILL 10 s later) is run once more. If it
fails again, the unit is listed under "Not evaluated:" in summary.txt, the other units'
results are still written, and the script exits 1. Rerun the same command with the same --out
to resume: a part is reused ("reusing <key>") while its fingerprint (course, run dir,
checkpoint, seeds, robots, time limit, speed, ladder) matches; --fresh ignores the parts.
--no-isolate runs every unit in this process, as before (the parts are still written).

Runs on the GPU like record.py, or on the CPU with --device cpu (slow: use few robots and
--time-limit).
"""

from __future__ import annotations

import argparse
import codecs
import datetime
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from quadruped_rl.evaluation.render import setup_gl

setup_gl()  # must run before mujoco is imported

import numpy as np  # noqa: E402

from quadruped_rl.envs import courses as C  # noqa: E402
from quadruped_rl.evaluation import courses as E  # noqa: E402
from quadruped_rl.utils.config import available  # noqa: E402
from quadruped_rl.utils.paths import OUTPUT_DIR, REPO_ROOT  # noqa: E402

SCRIPT = Path(__file__).resolve()   # what a unit's child process runs
TERM_GRACE_S = 10.0                 # a stalled child: SIGTERM, then SIGKILL this much later
KILL_WAIT_S = 60.0                  # then wait this long for it to go (state D: it never does)
POLL_S = 0.2


def git_hash() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=REPO_ROOT, capture_output=True, text=True, timeout=10).stdout
        return head + ("-dirty" if dirty.strip() else "")
    except Exception:  # noqa: BLE001 - not a git checkout
        return "unknown"


def video_size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected WxH, e.g. 960x540, got {text!r}") from None
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"width and height must be positive, got {text!r}")
    return w, h


def render_videos(jobs: list[tuple[Path, list[int]]], args) -> list[str]:
    """Render the follow-camera videos of the saved recordings ``jobs`` ([(dir, robots)]).
    Each video is independent: a failure is printed with its traceback and the next video
    goes on. Returns the videos that failed."""
    import traceback

    from quadruped_rl.evaluation import render

    width, height = args.video_size
    failed = []
    for rec, robots in jobs:
        try:
            model, rollout, meta = render.load_recording(rec)
        except Exception:  # noqa: BLE001 - keep going with the other recordings
            print(f"ERROR: could not load recording {rec}; skipping its videos\n"
                  f"{traceback.format_exc()}", file=sys.stderr, flush=True)
            failed += [str(rec / f"video_robot{r}.mp4") for r in robots]
            continue
        for r in robots:
            path = rec / f"video_robot{r}.mp4"
            try:
                render.render_video(model, rollout, meta, [path], robot=r, width=width,
                                    height=height, stride=args.video_stride,
                                    shadows=False)
                print(f"  saved {path}", flush=True)
            except Exception:  # noqa: BLE001 - keep going with the other videos
                print(f"ERROR: video of robot {r} failed: {path}\n{traceback.format_exc()}",
                      file=sys.stderr, flush=True)
                failed.append(str(path))
    return failed


def plot_recordings(jobs: list[tuple[Path, list[int]]],
                    window: tuple[float, float] | None = None) -> list[str]:
    """Write plots_robot<r>.png and plots_robot<r>_end.png (``window``, default around the
    robot's last section) into each saved recording of ``jobs`` ([(dir, robots)]).
    A failure is printed with its traceback and the next recording goes on. Returns the
    plots that failed."""
    import traceback

    from quadruped_rl.evaluation.plots import plot_recording

    failed = []
    for rec, robots in jobs:
        try:
            for path in plot_recording(rec, robots, window):
                print(f"  saved {path}", flush=True)
        except Exception:  # noqa: BLE001 - keep going with the other recordings
            print(f"ERROR: plots of {rec} failed\n{traceback.format_exc()}", file=sys.stderr,
                  flush=True)
            failed += [str(rec / f"plots_robot{r}{e}.png") for r in robots for e in ("", "_end")]
    return failed


def replot(root: Path, robots: list[int] | None, window: tuple[float, float] | None = None) -> int:
    """--replot: plots of every recording under ``root`` (a course output directory or one
    recording), for ``robots`` or, if None, the robots that have a video (else robot 0)."""
    recs = sorted({p.parent for p in Path(root).rglob("rollout.npz")})
    if not recs:
        sys.exit(f"--replot: no recordings (rollout.npz) under {root}")
    jobs = []
    for rec in recs:
        filmed = sorted(int(m.group(1)) for f in rec.glob("video_robot*.mp4")
                        if (m := re.fullmatch(r"video_robot(\d+)\.mp4", f.name)))
        jobs.append((rec, list(robots) if robots else (filmed or [0])))
    print(f"Plotting {len(recs)} recording(s) under {root}")
    failed = plot_recordings(jobs, window)
    if failed:
        print(f"\n{len(failed)} plots failed: {', '.join(failed)}")
    return 1 if failed else 0


def run_label(run_dir: Path | None, robot_name: str) -> str:
    return run_dir.name if run_dir else f"zero_actions_{robot_name}"


def saved_algo_and_task(run_dir: Path) -> tuple[str, dict]:
    import yaml

    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    return saved["algo"]["name"], saved["task"]


# ---- units and parts ----------------------------------------------------------------
# A unit is one call of run_course: one (run, checkpoint) on a gauntlet-type course or the
# beacon, one (run, ladder) on the ladders. Its results go to <out>/parts/<key>.json.

def unit_key(index: int, label: str, tag: str | None) -> str:
    raw = f"{index:02d}_{label}" + (f"__{tag}" if tag else "")
    return re.sub(r"[^A-Za-z0-9._@=+-]", "_", raw)


def unit_fingerprint(args, run_dir: Path | None, ckpt: str | None, seeds: list[int],
                     tag: str | None) -> dict:
    """What a part's results depend on; a part is reused only while this matches."""
    ckpt_path = None
    if run_dir is not None:
        from quadruped_rl.evaluation.rollout import resolve_checkpoint

        try:
            ckpt_path = str(resolve_checkpoint(run_dir, ckpt).resolve())
        except FileNotFoundError:                     # the unit fails when it runs
            ckpt_path = ckpt
    fp = {"course": args.course, "run_dir": str(Path(run_dir).resolve()) if run_dir else None,
          "checkpoint": ckpt_path, "seeds": list(seeds), "num_envs": args.num_envs,
          "time_limit": args.time_limit, "speed": args.speed, "tag": tag}
    if run_dir is None:                               # zero actions: the robot and task matter
        fp.update(robot=args.robot, task=args.task)
    return json.loads(json.dumps(fp))


def make_units(args, kind: str, runs: list, ckpts: list, tracks: list[str] | None,
               seeds: list[int]) -> list[dict]:
    units = []
    repeated = len(set(runs)) < len(runs)             # one run at several checkpoints
    for i, (run_dir, ckpt) in enumerate(zip(runs, ckpts)):
        label = run_label(run_dir, args.robot)
        if repeated and ckpt:
            label += f"@{Path(ckpt).stem}"
        for tag in (tracks if kind == "ladders" else [None]):
            units.append({"key": unit_key(i, label, tag), "run_dir": run_dir, "ckpt": ckpt,
                          "label": label, "tag": tag,
                          "fingerprint": unit_fingerprint(args, run_dir, ckpt, seeds, tag)})
    return units


def part_path(out: Path, key: str) -> Path:
    return out / "parts" / f"{key}.json"


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_part(out: Path, part: dict) -> dict:
    """Write a part atomically (tmp file, then rename); returns it as read back."""
    path = part_path(out, part["key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(part, default=_plain)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return json.loads(text)


def load_part(out: Path, unit: dict, video: bool) -> dict | None:
    """The unit's saved part, or None if there is none, it is unreadable, its fingerprint
    differs, or --video / --plots (``video``) needs recordings it does not have."""
    try:
        part = json.loads(part_path(out, unit["key"]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(part, dict) or part.get("fingerprint") != unit["fingerprint"]:
        return None
    if video and not (part.get("recordings")
                      and all(Path(r).is_dir() for r in part["recordings"])):
        return None
    return part


def run_unit(args, course: dict, unit: dict, seeds: list[int], out: Path) -> dict:
    """Run one unit in this process and save its part."""
    tag = unit["tag"]
    lc = C.ladder_course(course, tag) if tag else course
    run_meta, videos = [], []
    rows, robots = run_course(args, lc, unit["run_dir"], unit["ckpt"], seeds, unit["label"], out,
                              run_meta, videos, tag=tag)
    part = write_part(out, {"key": unit["key"], "fingerprint": unit["fingerprint"],
                            "label": unit["label"], "tag": tag, "rows": rows, "robots": robots,
                            "run_meta": run_meta,
                            "recordings": [str(rec) for rec, _ in videos],
                            "video_robots": list(args.robots) if args.video else []})
    print(f"  saved {part_path(out, unit['key'])}", flush=True)
    return part


# ---- child processes ------------------------------------------------------------------

def unit_command(argv: list[str], out: Path, key: str) -> list[str]:
    """The child process for one unit: this script, the same arguments, --unit <key>."""
    return [sys.executable, str(SCRIPT), *argv, "--out", str(out), "--unit", key]


def die_with_parent() -> None:
    """In a unit's child: get SIGKILL when the parent dies (Linux PR_SET_PDEATHSIG). The
    child has a process group of its own, so killing the parent's group would miss it."""
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)
    except (OSError, AttributeError):
        return
    if os.getppid() == 1:                             # the parent died before prctl
        os._exit(1)


def _killpg(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _say(text: str) -> None:
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except (OSError, ValueError):
        pass


def _end_group(proc: subprocess.Popen) -> None:
    """SIGTERM to the child's process group, SIGKILL TERM_GRACE_S later."""
    for sig, wait in ((signal.SIGTERM, TERM_GRACE_S), (signal.SIGKILL, KILL_WAIT_S)):
        _killpg(proc.pid, sig)
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            pass
    print(f"WARNING: child {proc.pid} survived SIGKILL (stuck in the kernel?); going on",
          flush=True)


def run_child(cmd: list[str], key: str, stall_s: float) -> str | None:
    """Run one unit's child process, passing its output through. None if it exited 0,
    else why it failed (exit code, signal, or stall)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=env, start_new_session=True)
    last = [time.monotonic()]

    def pump() -> None:
        decode = codecs.getincrementaldecoder("utf-8")(errors="replace").decode
        fd = proc.stdout.fileno()
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            last[0] = time.monotonic()
            _say(decode(chunk))
        _say(decode(b"", final=True))

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    stalled = False
    try:
        while proc.poll() is None:
            if time.monotonic() - last[0] > stall_s:
                print(f"--- unit {key}: no output for {stall_s:g} s; stopping its process "
                      f"group {proc.pid}", flush=True)
                _end_group(proc)
                stalled = True
                break
            time.sleep(POLL_S)
    except BaseException:                             # Ctrl-C or SIGTERM: take the child along
        _end_group(proc)
        raise
    finally:
        _killpg(proc.pid, signal.SIGKILL)             # whatever it left behind in its group
        reader.join(timeout=5)
        proc.stdout.close()
    if stalled:
        return f"stalled (no output for {stall_s:g} s)"
    code = proc.returncode
    if code == 0:
        return None
    if code is not None and code < 0:
        try:
            return f"crashed ({signal.Signals(-code).name})"
        except ValueError:
            return f"crashed (signal {-code})"
    return f"exit {code}"


def _raise_interrupt(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


def run_isolated(argv: list[str], out: Path, unit: dict, video: bool,
                 stall_s: float) -> tuple[dict | None, list[str]]:
    """Run a unit in a child process, once more if it fails: (part or None, failures)."""
    reasons = []
    for attempt in (1, 2):
        what = f"unit {unit['key']}" + (" (retry)" if attempt == 2 else "")
        print(f"\n=== {what}", flush=True)
        reason = run_child(unit_command(argv, out, unit["key"]), unit["key"], stall_s)
        part = load_part(out, unit, video)
        if part is not None:
            # A child can crash in teardown after saving its part (the WSL "double free"
            # aborts came right after a rollout ended); the saved part is complete.
            if reason is not None:
                print(f"=== {what}: {reason} after saving its part; using the part", flush=True)
            return part, reasons
        if reason is None:
            reason = "exited 0 without a valid part"
        reasons.append(reason)
        print(f"=== {what} failed: {reason}"
              + ("; trying once more" if attempt == 1 else "; not evaluated"), flush=True)
    return None, reasons


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="training run directories (none: zero actions)")
    p.add_argument("--course",
                   help=f"course name ({', '.join(available('courses'))}) or a YAML path")
    p.add_argument("--num-envs", type=int, default=16, help="robots (gauntlet: lanes)")
    p.add_argument("--seeds", type=int, nargs="+", help="default: the course's default_seeds")
    p.add_argument("--speed", type=float, help="gauntlet target speed, m/s (default: the YAML's)")
    p.add_argument("--tracks", nargs="+", help="ladders only: which ladders to run (default: all)")
    p.add_argument("--time-limit", type=float, help="s, overrides the course's time limit")
    p.add_argument("--checkpoint", nargs="+",
                   help="checkpoint per run (one name for all runs, or one per run; default latest)")
    p.add_argument("--robot", default="go1", choices=available("robots"), help="without a run only")
    p.add_argument("--task", default="flat_velocity", choices=available("tasks"),
                   help="without a run only: the task whose commands and observations to use")
    p.add_argument("--device", default=None)
    p.add_argument("--video", action="store_true", help="follow-camera videos of --robots")
    p.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True,
                   help="diagnostic plots (velocity, joints, torques vs limits, actions, foot "
                        "contact) of --robots, plots_robot<r>.png next to each recording "
                        "(default on; --no-plots skips them and the recordings they need)")
    p.add_argument("--replot", type=Path, metavar="DIR",
                   help="only draw the plots of the recordings already under DIR (a course "
                        "output directory or one recording); runs no course")
    p.add_argument("--plot-window", type=float, nargs=2, metavar=("START", "END"),
                   help="s: time span of the plots_robot<r>_end.png plots (default: 5 s before "
                        "the robot entered its last section to 15 s after; no sections: the "
                        "last 20 s)")
    p.add_argument("--robots", type=int, nargs="+",
                   help="robots to film / plot (default 0; --replot: those with videos)")
    p.add_argument("--video-stride", type=int, default=2,
                   help="draw every N-th control step (playback stays real time)")
    p.add_argument("--video-size", type=video_size, default=(960, 540), metavar="WxH",
                   help="video frame size (default 960x540)")
    p.add_argument("--preview", action="store_true", help="only draw the course (no policy, no sim)")
    p.add_argument("--out", type=Path, help="output directory")
    p.add_argument("--isolate", action=argparse.BooleanOptionalAction, default=None,
                   help="run each unit (run, or run and ladder) in a child process of its own "
                        "(default: when there is more than one unit)")
    p.add_argument("--unit-stall", type=float, default=900.0, metavar="S",
                   help="isolated: stop a unit's child after this long without output, and "
                        "retry it once (default 900)")
    p.add_argument("--fresh", action="store_true",
                   help="ignore the parts saved in --out by an earlier call; rerun every unit")
    p.add_argument("--unit", help=argparse.SUPPRESS)  # child: run this unit, save its part
    args = p.parse_args(argv)
    if args.plot_window is not None and not args.plot_window[0] < args.plot_window[1]:
        p.error("--plot-window needs START < END")
    if args.replot is not None:
        return replot(args.replot, args.robots, args.plot_window)
    if args.course is None:
        p.error("--course is required (unless --replot)")
    args.robots = args.robots or [0]
    if args.unit is not None:
        die_with_parent()

    course = C.load_course(args.course)
    kind = course["kind"]
    seeds = args.seeds or [int(s) for s in course.get("default_seeds", [0])]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or OUTPUT_DIR / "courses" / f"{stamp}_{kind}{'_preview' if args.preview else ''}"

    tracks = None
    if args.tracks:
        if kind != "ladders":
            sys.exit("--tracks is for the ladders course only")
        unknown = [t for t in args.tracks if t not in C.ladder_names(course)]
        if unknown:
            sys.exit(f"Unknown ladders {unknown}; the course has {C.ladder_names(course)}")
        tracks = list(args.tracks)
    elif kind == "ladders":
        tracks = C.ladder_names(course)

    if args.preview:
        paths = (E.preview_gauntlet(course, out) if kind == "gauntlet" else
                 E.preview_ladders(course, out, tracks) if kind == "ladders" else
                 E.preview_beacon(course, out, args.num_envs, seeds[0]))
        for path in paths:
            print(f"Saved {path}")
        return 0

    if any(not 0 <= r < args.num_envs for r in args.robots):
        sys.exit(f"--robots must be between 0 and {args.num_envs - 1}")
    if args.video_stride < 1:
        sys.exit("--video-stride must be at least 1")
    if args.unit_stall <= 0:
        sys.exit("--unit-stall must be positive")
    runs = args.runs or [None]
    ckpts = args.checkpoint or [None]
    if len(ckpts) not in (1, len(runs)):
        sys.exit("--checkpoint takes one name for all runs or one per run")
    ckpts = ckpts * len(runs) if len(ckpts) == 1 else ckpts
    for run_dir in args.runs:                         # refuse before building anything
        algo, task = saved_algo_and_task(run_dir)
        try:
            E.check_compatible(algo, task)
        except ValueError as e:
            sys.exit(f"{run_dir}: {e}")
    units = make_units(args, kind, runs, ckpts, tracks, seeds)

    if args.unit is not None:                         # a child: one unit, its part, done
        unit = next((u for u in units if u["key"] == args.unit), None)
        if unit is None:
            sys.exit(f"--unit {args.unit}: no such unit ({', '.join(u['key'] for u in units)})")
        run_unit(args, course, unit, seeds, out)
        return 0

    t_start = time.perf_counter()
    isolate = args.isolate if args.isolate is not None else len(units) > 1
    parts: dict[str, dict] = {}
    failed: dict[str, list[str]] = {}                 # key -> why each attempt failed
    saved = None
    if isolate and threading.current_thread() is threading.main_thread():
        saved = signal.signal(signal.SIGTERM, _raise_interrupt)   # so the child is taken along
    try:
        for unit in units:
            key = unit["key"]
            part = None if args.fresh else load_part(out, unit, args.video or args.plots)
            if part is not None:
                print(f"reusing {key}", flush=True)
                parts[key] = part
            elif not isolate:
                parts[key] = run_unit(args, course, unit, seeds, out)
            else:
                part, reasons = run_isolated(argv, out, unit, args.video or args.plots,
                                             args.unit_stall)
                if part is None:
                    failed[key] = reasons
                else:
                    parts[key] = part
    finally:
        if saved is not None:
            signal.signal(signal.SIGTERM, saved)

    out.mkdir(parents=True, exist_ok=True)
    text, run_meta, recs = build_outputs(args, course, tracks, seeds, units, parts, failed, out)
    meta = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "git": git_hash(),
            "course_name": args.course, "course": course, "seeds": seeds, "num_envs": args.num_envs,
            "speed": args.speed, "time_limit_override_s": args.time_limit, "tracks": tracks,
            "runs": run_meta,
            "command": " ".join(sys.argv)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print("\n" + text)
    print(f"Saved to {out}/  ({time.perf_counter() - t_start:.0f} s)")
    if failed:
        print(f"{len(failed)} of {len(units)} units not evaluated: {', '.join(failed)}")

    if recs and args.plots:                           # after the results, before the videos
        print(f"\nPlotting robots {args.robots} for {len(recs)} recording(s)")
        failed_plots = plot_recordings(recs, args.plot_window)
        if failed_plots:
            print(f"\n{len(failed_plots)} of {2 * len(recs) * len(args.robots)} plots failed: "
                  f"{', '.join(failed_plots)}")
    if recs and args.video:                           # last: a failure here keeps the results
        print(f"\nRendering videos of robots {args.robots} for {len(recs)} recording(s)")
        failed_videos = render_videos(recs, args)
        n = len(recs) * len(args.robots)
        if failed_videos:
            print(f"\n{len(failed_videos)} of {n} videos failed: {', '.join(failed_videos)}")
        else:
            print(f"All {n} videos saved  ({time.perf_counter() - t_start:.0f} s in total)")
    return 1 if failed else 0


def build_outputs(args, course: dict, tracks: list[str] | None, seeds: list[int],
                  units: list[dict], parts: dict[str, dict], failed: dict[str, list[str]],
                  out: Path) -> tuple[str, list[dict], list[tuple[Path, list[int]]]]:
    """Write results.csv, summary.txt (ladders: also ladder_scores.csv, profile.png) from the
    parts there are. Returns (summary text, run meta, recording jobs for --video / --plots)."""
    kind = course["kind"]
    rows_all, per_run_rows, blocks, run_meta = [], {}, [], []
    scores_all, per_run_scores = [], {}
    videos = []                                       # (recording dir, robots): drawn last
    for unit in units:
        part = parts.get(unit["key"])
        if part is None:
            continue
        label, name = part["label"], part["tag"]
        rows_u, robots_u = part["rows"], part["robots"]
        run_meta += part["run_meta"]
        if args.video or args.plots:
            videos += [(Path(rec), list(args.robots)) for rec in part.get("recordings", [])]
        if kind == "ladders":                         # one pass per ladder, all robots on it
            rows_all += [{"run": label, "ladder": name, **r} for r in rows_u]
            scores = E.ladder_scores(rows_u, C.ladder_course(course, name))
            per_run_scores.setdefault(label, []).extend(scores)
            scores_all += [{"run": label, **r} for r in scores]
            blocks.append(E.format_gauntlet(f"{label}, ladder {name}", rows_u, robots_u))
            continue
        rows_all += [{"run": label, **r} for r in rows_u]
        per_run_rows[label] = rows_u
        blocks.append(E.format_gauntlet(label, rows_u, robots_u) if kind == "gauntlet"
                      else E.format_beacon(label, rows_u))

    E.write_csv(rows_all, out / "results.csv")
    header = (f"Course: {kind} ({args.course})   seeds: {seeds}   robots per seed: {args.num_envs}\n"
              f"Conditions: no domain randomization, no observation noise, deterministic actions, "
              f"exact start poses; an attempt ends at its first fall.\n")
    if failed:
        header += ("\nNot evaluated (failed twice; rerun the same command to retry only these):\n"
                   + "".join(f"  {k}: {'; '.join(why)}\n" for k, why in failed.items()))
    if kind == "ladders":
        E.write_csv(scores_all, out / "ladder_scores.csv")
        profile = ""
        if per_run_scores:
            E.plot_ladder_profile(per_run_scores, course, out / "profile.png")
            profile = E.format_ladders(per_run_scores, course)
        text = (header + f"Ladders: {', '.join(tracks)}\n\n" + profile
                + "\nPer ladder and section\n\n" + "\n".join(blocks))
    else:
        compare = ("" if not per_run_rows else E.compare_gauntlet(per_run_rows) if kind == "gauntlet"
                   else E.compare_beacon(per_run_rows))
        text = header + "\n" + "\n".join(blocks) + "\n" + compare
    (out / "summary.txt").write_text(text)
    return text, run_meta, videos


def run_course(args, course: dict, run_dir: Path | None, ckpt: str | None, seeds: list[int],
               label: str, out: Path, run_meta: list, videos: list, tag: str | None = None
               ) -> tuple[list[dict], list[dict]]:
    """Run one gauntlet-kind course (a ladder: ``tag`` = its name) or the beacon field.
    With --video or --plots, saves each seed's recording and adds it to ``videos`` for main
    to render and plot."""
    import mujoco

    from quadruped_rl.evaluation import render
    from quadruped_rl.evaluation.plots import model_torque_limits
    from quadruped_rl.evaluation.rollout import load_run, record_rollout
    from quadruped_rl.robots import load_robot

    kind = course["kind"]
    run = load_run(run_dir, ckpt, robot_name=args.robot, task_name=None if run_dir else args.task,
                   num_envs=args.num_envs, device=args.device, seed=seeds[0],
                   task_override=lambda t: E.course_task(t, course, args.num_envs),
                   robot_override=E.eval_robot)
    if run.kind != "velocity":
        sys.exit(f"{run_dir}: not a velocity-command run")
    env = run.env
    model = env.sim.mj_model
    root = f"robot/{run.robot.base_body}"
    mass = float(model.body_subtreemass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)])
    legs = list(run.robot.foot_sites)
    continuous = run.robot.actuator.continuous_torque
    if continuous is None:
        try:
            continuous = load_robot(run.robot.name).actuator.continuous_torque
        except Exception:  # noqa: BLE001 - no such config any more
            continuous = None
    ranges = E.command_ranges(run.task)
    dt = float(env.step_dt)
    frame = C.course_frame(course, args.num_envs)
    fld = C.beacon_field(course) if kind == "beacon" else None
    print(f"{label}: {kind}{f' ({tag})' if tag else ''}, {args.num_envs} robots, seeds {seeds}"
          + (f", checkpoint {run.checkpoint}" if run.checkpoint else ", zero actions"))

    rows, robots_all = [], []
    for seed in seeds:
        if kind == "gauntlet":
            ctrl = E.GauntletController(course, args.num_envs, ranges, dt, speed=args.speed,
                                        time_limit_s=args.time_limit)
            goals_w = None
        else:
            starts, goals = C.beacon_pairs(course, args.num_envs, seed)
            corner = np.array([frame["x0"], frame["y0"]])
            starts_w = np.column_stack([starts + corner, C.spawn_height(fld, starts)])
            goals_w = np.column_stack([goals + corner, fld.height(goals[:, 0], goals[:, 1])])
            import torch

            env.scene.terrain.env_origins[:] = torch.tensor(starts_w, dtype=torch.float,
                                                            device=env.device)
            ctrl = E.BeaconController(course, starts_w, goals_w, ranges, dt,
                                      time_limit_s=args.time_limit)
        driver = E.EnvDriver(ctrl, run.robot.base_height_nominal)
        print(f"  seed {seed}: time limit {ctrl.time_limit_s:.1f} s")
        rollout = record_rollout(run, None, ctrl.time_limit_s, controller=driver)
        if kind == "gauntlet":
            seed_rows, robots = E.gauntlet_results(rollout, ctrl, mass, legs, continuous)
            robots_all += [{"seed": seed, **r} for r in robots]
        else:
            seed_rows = E.beacon_results(rollout, ctrl, fld, frame, mass, legs, continuous)
        rows += [{"seed": seed, **r} for r in seed_rows]

        if args.video or args.plots:
            rec = out / "recordings" / label / (tag or "") / f"seed{seed}"
            meta = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
                    "run_dir": str(run.run_dir) if run.run_dir else None, "run_name": label,
                    "checkpoint": str(run.checkpoint) if run.checkpoint else None,
                    "checkpoint_name": run.checkpoint.name if run.checkpoint else "",
                    "task_name": run.task.get("name"), "robot_name": run.robot.name,
                    "scenario": f"course {args.course}{f' {tag}' if tag else ''}", "course": kind, "segments": [],
                    "dt": dt, "num_envs": args.num_envs, "seed": seed, "root_body": root,
                    "mass": mass, "joint_names": list(run.robot.joint_names), "foot_names": legs,
                    "continuous_torque": continuous, "kind": run.kind,
                    "torque_limits": model_torque_limits(model),
                    "goals_w": goals_w.tolist() if goals_w is not None else None,
                    "outcomes": [str(s) for s in ctrl.attempts.status]}
            if kind == "gauntlet":                    # for the HUD: section and mode
                meta["course_x0"] = frame["x0"]
                meta["course_sections"] = [{"label": s.label, "x0": s.x0, "x1": s.x1,
                                            "mode": s.mode} for s in C.gauntlet_sections(course)]
            render.save_recording(rec, rollout, model, meta)
            videos.append((rec, list(args.robots)))
            print(f"  recording: {rec}  (python scripts/replay.py {rec})")

    run_meta.append({"run": label, **({"ladder": tag} if tag else {}),
                     "run_dir": str(run_dir) if run_dir else None,
                     "checkpoint": str(run.checkpoint) if run.checkpoint else None,
                     "robot": run.robot.name, "task": run.task.get("name"),
                     "command_ranges": ranges, "dt": dt, "mass": mass,
                     "conditions": E.eval_conditions(run.robot)})
    env.close()
    return rows, robots_all


if __name__ == "__main__":
    sys.exit(main())
