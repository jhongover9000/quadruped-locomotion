"""Run command steps one after another, unattended, and stop them cleanly (stdlib only).

A queue is a list (or generator) of ``Step`` objects, each one child process. Used by
scripts/dev/queue_phaseA4.py.

* Each step runs in its own process group. Its stdout and stderr are merged and streamed
  line by line to the terminal and to ``<out_dir>/<name>_<stamp>.log``, framed by
  timestamped ``=== <date> <time>  START/OK/FAILED/SKIP/STALLED/INTERRUPTED <label>`` lines.
  A failed step is logged and the queue goes on.
* Ctrl-C or SIGTERM to the queue: SIGINT to the step's group, ``int_grace_s`` (30 s) later
  SIGTERM, ``term_grace_s`` (10 s) later SIGKILL; a second Ctrl-C sends SIGKILL at once.
  The queue then exits with code 2 and prints how to resume.
* From another terminal: ``request_stop()`` (a stop file: the queue ends after the current
  step), ``stop_now()`` (SIGTERM to the queue pid from ``<name>.pid``) and
  ``queue_status()`` (reads ``<name>_status.json``, which the queue keeps up to date).
* Stall: a step that prints nothing for its ``stall_s`` gets SIGTERM, ``term_grace_s``
  later SIGKILL, and is logged STALLED. A step with a ``retry_cmd`` that stalled, or exited
  with one of its ``retry_codes`` (``None``: any failure), is run once more with that command.
* A process that survives SIGKILL for ``kill_wait_s`` (60 s) is stuck in the kernel (state
  D: under WSL, the GPU driver). Nothing can kill it, so the queue stops at once (exit 3)
  and asks for a WSL restart.
* Before every GPU step a preflight (``gpu_preflight``: nvidia-smi, then a tiny CUDA
  tensor) checks the GPU. A preflight that hangs, or fails twice ``preflight_retry_s``
  (60 s) apart, stops the queue with exit 3.

Exit codes: 0 every step OK or skipped, 1 some step failed, 2 interrupted or stopped,
3 GPU/driver hang.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

EXIT_OK, EXIT_FAILED, EXIT_STOPPED, EXIT_GPU_HANG = 0, 1, 2, 3
OK, FAILED, STALLED, TIMEOUT = "ok", "failed", "stalled", "timeout"
WSL_HINT = "Restart WSL (PowerShell: wsl --terminate Ubuntu), then rerun this queue."
TORCH_CHECK = ("import torch; x=torch.ones(1,device='cuda'); torch.cuda.synchronize(); "
               "print(x.item())")


@dataclass
class Step:
    """One child process of the queue."""

    label: str
    cmd: list[str]
    kind: str = "other"                  # "train", "course", "tour", ...: shown in --status
    stall_s: float | None = 3600.0       # killed after this long without output (None: never)
    gpu: bool = True                     # run the GPU preflight first
    # Run once more if the step stalled or exited with one of retry_codes (None: any
    # failure). A callable is called at retry time (the right command can depend on what
    # the first attempt left).
    retry_cmd: list[str] | Callable[[], list[str]] | None = None
    retry_codes: tuple[int, ...] | None = (75,)


class QueueRunning(RuntimeError):
    """Another copy of this queue is running (its pid file names a live process)."""

    def __init__(self, pid: int):
        super().__init__(f"another copy of this queue is running (pid {pid})")
        self.pid = pid


class _Abort(Exception):
    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------- /proc helpers
# Only /proc/<pid>/stat is read: reading cmdline or environ of a process in state D can
# block (that is why ps hangs on it), stat does not.

def parse_proc_stat(text: str) -> dict:
    """pid, comm, state, ppid and pgrp from the text of /proc/<pid>/stat.

    comm may hold spaces and parentheses, so it ends at the last ')'.
    """
    lpar, rpar = text.index("("), text.rindex(")")
    rest = text[rpar + 1:].split()
    return {"pid": int(text[:lpar]), "comm": text[lpar + 1:rpar], "state": rest[0],
            "ppid": int(rest[1]), "pgrp": int(rest[2])}


def proc_stat(pid: int) -> dict | None:
    try:
        return parse_proc_stat(Path(f"/proc/{pid}/stat").read_text())
    except (OSError, ValueError, IndexError):
        return None


def proc_state(pid: int) -> str | None:
    """R, S, D, Z, ... from /proc, or None when there is no such process."""
    st = proc_stat(pid)
    return st["state"] if st else None


def pid_alive(pid: int) -> bool:
    state = proc_state(pid)
    return state is not None and state not in ("Z", "X")


def group_members(pgid: int) -> list[dict]:
    """Live (not zombie) processes in process group ``pgid``."""
    out = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if name.isdigit():
            st = proc_stat(int(name))
            if st and st["pgrp"] == pgid and st["state"] not in ("Z", "X"):
                out.append(st)
    return out


def _killpg(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _duration(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def _paths(name: str, out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir = Path(out_dir)
    return out_dir / f"{name}.pid", out_dir / f"{name}.stop", out_dir / f"{name}_status.json"


def _running_pid(pid_path: Path) -> int | None:
    try:
        pid = int(pid_path.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if pid_alive(pid) else None


# ---------------------------------------------------------------- preflight

def gpu_preflight(q: JobQueue) -> bool:
    """One GPU check: nvidia-smi (30 s), then a CUDA tensor in a fresh python (180 s).

    Each runs in its own process group and is killed like a stalled step on timeout; a
    process that cannot be killed ends the queue (exit 3) from inside ``run_check``.
    """
    if q.run_check("nvidia-smi", ["nvidia-smi"], timeout_s=30.0) != OK:
        return False
    return q.run_check("torch cuda", [sys.executable, "-c", TORCH_CHECK], timeout_s=180.0) == OK


# ---------------------------------------------------------------- the queue

class JobQueue:
    def __init__(self, name: str, *, out_dir: str | Path = "outputs/queue",
                 cwd: str | Path | None = None, env: dict | None = None,
                 preflight: Callable[[JobQueue], bool] = gpu_preflight,
                 int_grace_s: float = 30.0, term_grace_s: float = 10.0,
                 kill_wait_s: float = 60.0, preflight_retry_s: float = 60.0,
                 poll_s: float = 0.25, status_every_s: float = 5.0,
                 resume_hint: str = "", dry_run: bool = False):
        self.name, self.out_dir = name, Path(out_dir)
        self.cwd = cwd
        self.env = dict(os.environ if env is None else env)
        self.env.setdefault("PYTHONUNBUFFERED", "1")   # piped python output would stall the log
        self.preflight = preflight
        self.int_grace_s, self.term_grace_s, self.kill_wait_s = int_grace_s, term_grace_s, kill_wait_s
        self.preflight_retry_s, self.poll_s, self.status_every_s = preflight_retry_s, poll_s, status_every_s
        self.resume_hint, self.dry_run = resume_hint, dry_run
        self.pid_path, self.stop_path, self.status_path = _paths(name, self.out_dir)
        self.log_path: Path | None = None
        self.failed: list[str] = []
        self._log = None
        self._lock = threading.RLock()
        self._tty = True
        self._interrupts = 0
        self._signame = ""
        self._status: dict = {}
        self._status_written = 0.0

    # ------------------------------------------------------------ output

    def _emit(self, text: str) -> None:
        with self._lock:
            if self._tty:
                try:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                except (OSError, ValueError):       # terminal gone: keep the log only
                    self._tty = False
            if self._log is not None:
                self._log.write(text)
                self._log.flush()

    def echo(self, line: str = "") -> None:
        """A line to the terminal and the log."""
        self._emit(line + "\n")

    def _mark(self, word: str, label: str) -> None:
        self.echo(f"=== {_now()}  {word:<6} {label}")

    def skip(self, label: str, reason: str) -> None:
        """Log a step that is not run."""
        self._mark("SKIP", f"{label}: {reason}")

    # ------------------------------------------------------------ status file

    def _write_status(self, **fields) -> None:
        if self.dry_run:
            return
        self._status.update(fields, updated=time.time())
        self._status_written = time.monotonic()
        tmp = self.status_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self._status, indent=1))
            os.replace(tmp, self.status_path)
        except OSError:
            pass

    # ------------------------------------------------------------ signals

    def _on_signal(self, signum, _frame) -> None:
        self._interrupts += 1               # acted on by the main loop (no printing here)
        self._signame = signal.Signals(signum).name

    def _install_handlers(self) -> dict:
        saved = {}
        sigs = [signal.SIGINT, signal.SIGTERM]
        if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:   # not under nohup
            sigs.append(signal.SIGHUP)
        for sig in sigs:
            saved[sig] = signal.signal(sig, self._on_signal)
        return saved

    def _check_interrupt(self, before: str) -> None:
        if self._interrupts:
            self._mark("INTERRUPTED", f"({self._signame}) before {before}")
            raise _Abort(EXIT_STOPPED)

    def _check_stop(self, before: str) -> None:
        if self.stop_path.exists():
            self.stop_path.unlink(missing_ok=True)
            self._mark("STOP", f"stop file found: ending the queue before {before}")
            raise _Abort(EXIT_STOPPED)

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self._interrupts:
                self._check_interrupt("the next GPU check")
            time.sleep(min(self.poll_s, max(end - time.monotonic(), 0)))

    # ------------------------------------------------------------ running children

    def _pump(self, stream, last: dict, quiet: list | None) -> None:
        fd = stream.fileno()
        out = quiet.append if quiet is not None else self._emit
        buf = b""
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            last["mono"], last["wall"] = time.monotonic(), time.time()
            buf += chunk
            while True:
                cut = [i for i in (buf.find(b"\n"), buf.find(b"\r")) if i >= 0]
                if not cut:
                    break
                i = min(cut) + 1
                seg, buf = buf[:i].decode(errors="replace"), buf[i:]
                out(seg)
            if len(buf) > 65536:
                seg, buf = buf.decode(errors="replace"), b""
                out(seg)
        if buf:
            seg = buf.decode(errors="replace") + "\n"
            out(seg)

    def _wait_exit(self, proc: subprocess.Popen, seconds: float, break_at: int | None = None) -> bool:
        """True once the child exits; False after ``seconds`` or when Ctrl-C count reaches break_at."""
        end = time.monotonic() + seconds
        while True:
            if proc.poll() is not None:
                return True
            if break_at is not None and self._interrupts >= break_at:
                return False
            if time.monotonic() >= end:
                return False
            time.sleep(min(self.poll_s, 0.1))

    def _unkillable(self, pid: int, state: str | None) -> _Abort:
        self.echo(f"=== {_now()}  GPU/driver hang: process {pid} is unkillable (state {state}). "
                  f"{WSL_HINT}")
        self._write_status(hang_pid=pid, hang_state=state)
        return _Abort(EXIT_GPU_HANG)

    def _signal(self, pgid: int, sig: signal.Signals) -> None:
        self.echo(f"--- {_now()}  sending {sig.name} to process group {pgid}")
        _killpg(pgid, sig)

    def _escalate(self, proc: subprocess.Popen, interrupt: bool) -> None:
        """End the child's group: [SIGINT,] SIGTERM, SIGKILL. Raises _Abort(3) if it survives."""
        pgid = proc.pid
        stages = [(signal.SIGINT, self.int_grace_s)] if interrupt else []
        stages.append((signal.SIGTERM, self.term_grace_s))
        for sig, wait in stages:
            if interrupt and self._interrupts >= 2:
                break
            self._signal(pgid, sig)
            if self._wait_exit(proc, wait, break_at=2 if interrupt else None):
                return
        self._signal(pgid, signal.SIGKILL)
        if not self._wait_exit(proc, self.kill_wait_s):
            raise self._unkillable(proc.pid, proc_state(proc.pid))

    def _reap_group(self, pgid: int) -> None:
        """SIGKILL what is left of a finished child's group; raises _Abort(3) if something stays."""
        left = group_members(pgid)
        if not left:
            return
        self.echo(f"--- {_now()}  killing {len(left)} leftover process(es) of group {pgid}: "
                  + ", ".join(f"{m['pid']} ({m['comm']}, state {m['state']})" for m in left))
        _killpg(pgid, signal.SIGKILL)
        end = time.monotonic() + self.kill_wait_s
        while left and time.monotonic() < end:
            time.sleep(min(self.poll_s, 0.1))
            left = group_members(pgid)
        if left:
            stuck = next((m for m in left if m["state"] == "D"), left[0])
            raise self._unkillable(stuck["pid"], stuck["state"])

    def _run_child(self, label: str, cmd: list[str], *, kind: str = "",
                   stall_s: float | None = None, timeout_s: float | None = None,
                   quiet: list | None = None) -> tuple[str, int | None]:
        """Run one child to the end: (OK | FAILED | STALLED | TIMEOUT, exit code)."""
        start_wall = time.time()
        self._write_status(step=label, kind=kind, step_started=start_wall, last_output=start_wall,
                           child_pid=None, log=str(self.log_path))
        proc = subprocess.Popen(cmd, cwd=self.cwd, env=self.env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True)
        last = {"mono": time.monotonic(), "wall": start_wall}
        start = last["mono"]
        reader = threading.Thread(target=self._pump, args=(proc.stdout, last, quiet), daemon=True)
        reader.start()
        self._write_status(child_pid=proc.pid)
        result = None
        try:
            while True:
                code = proc.poll()
                if code is not None:
                    result = OK if code == 0 else FAILED
                    break
                if self._interrupts:
                    self.echo(f"--- {_now()}  {self._signame}: stopping {label!r} (Ctrl-C again "
                              "to kill it at once)")
                    self._escalate(proc, interrupt=True)
                    self._reap_group(proc.pid)
                    reader.join(timeout=5)
                    self._mark("INTERRUPTED", label)
                    raise _Abort(EXIT_STOPPED)
                now = time.monotonic()
                if stall_s and now - last["mono"] > stall_s:
                    self.echo(f"--- {_now()}  no output for {now - last['mono']:.0f} s: ending {label!r}")
                    self._escalate(proc, interrupt=False)
                    result, code = STALLED, proc.returncode
                    break
                if timeout_s and now - start > timeout_s:
                    self.echo(f"--- {_now()}  {label!r} still running after {timeout_s:g} s: ending it")
                    self._escalate(proc, interrupt=False)
                    result, code = TIMEOUT, proc.returncode
                    break
                if now - self._status_written > self.status_every_s:
                    self._write_status(last_output=last["wall"])
                time.sleep(self.poll_s)
            self._reap_group(proc.pid)
            reader.join(timeout=5)
            return result, code
        finally:
            self._write_status(child_pid=None, last_output=last["wall"])
            if proc.stdout:
                proc.stdout.close()

    def _attempt(self, label: str, cmd: list[str], step: Step) -> tuple[str, int | None]:
        self.echo()
        self._mark("START", label)
        self.echo(f"    {shlex.join(cmd)}")
        status, code = self._run_child(label, cmd, kind=step.kind, stall_s=step.stall_s)
        if status == OK:
            self._mark("OK", label)
        elif status == STALLED:
            self._mark("STALLED", f"{label} (no output for {step.stall_s:g} s)")
        else:
            self._mark("FAILED", f"{label} (exit {code})")
        return status, code

    def run_check(self, label: str, cmd: list[str], timeout_s: float) -> str:
        """A preflight command: output shown only if it fails. Returns OK, FAILED or TIMEOUT."""
        lines: list[str] = []
        status, code = self._run_child(f"GPU check: {label}", cmd, kind="preflight",
                                       timeout_s=timeout_s, quiet=lines)
        if status == OK:
            self.echo(f"--- {_now()}  GPU check {label}: ok")
        else:
            for seg in lines[-40:]:
                self._emit("    " + seg)
            what = f"timed out after {timeout_s:g} s" if status == TIMEOUT else f"exit {code}"
            self.echo(f"--- {_now()}  GPU check {label}: FAILED ({what})")
        return status

    def _gpu_check(self, before: str) -> None:
        for attempt in (1, 2):
            if self.preflight(self):
                return
            if attempt == 1:
                self.echo(f"--- {_now()}  GPU check failed before {before}; trying again in "
                          f"{self.preflight_retry_s:g} s")
                self._sleep(self.preflight_retry_s)
        self.echo(f"=== {_now()}  GPU/driver check failed twice before {before}. {WSL_HINT}")
        raise _Abort(EXIT_GPU_HANG)

    def _run_step(self, step: Step) -> None:
        if step.gpu:
            self._gpu_check(step.label)
        status, code = self._attempt(step.label, step.cmd, step)
        if status != OK and step.retry_cmd is not None and (
                status == STALLED or step.retry_codes is None or code in step.retry_codes):
            cmd = step.retry_cmd() if callable(step.retry_cmd) else step.retry_cmd
            label = f"{step.label} (retry)"
            self._check_interrupt(label)
            self._check_stop(label)
            if step.gpu:
                self._gpu_check(label)
            status, code = self._attempt(label, cmd, step)
        if status != OK:
            self.failed.append(step.label)

    # ------------------------------------------------------------ entry points

    def _acquire(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pid = _running_pid(self.pid_path)
        if pid is not None and pid != os.getpid():
            raise QueueRunning(pid)
        self.pid_path.write_text(f"{os.getpid()}\n")
        self.stop_path.unlink(missing_ok=True)       # a stale stop request

    def _release(self) -> None:
        try:
            if int(self.pid_path.read_text().strip()) == os.getpid():
                self.pid_path.unlink()
        except (OSError, ValueError):
            pass

    def run(self, steps: Iterable[Step | Callable[[JobQueue], None]]) -> int:
        """Run every step (a Step, or a callable taking the queue) and return the exit code.

        ``steps`` may be a generator: it runs between steps, so later steps can depend on
        what earlier ones produced. Raises QueueRunning if another copy holds the pid file.
        """
        if self.dry_run:
            return self._run_dry(steps)
        self._acquire()
        saved = {}
        code = EXIT_OK
        try:
            self.log_path = self.out_dir / f"{self.name}_{datetime.now():%Y%m%d_%H%M%S}.log"
            self._log = open(self.log_path, "a")  # noqa: SIM115 (open for the whole run)
            saved = self._install_handlers()
            self._status = {"name": self.name, "pid": os.getpid(), "log": str(self.log_path),
                            "started": time.time(), "running": True, "step": None}
            self._write_status()
            self.echo(f"=== {_now()}  queue {self.name}: pid {os.getpid()}, log {self.log_path}")
            try:
                for item in steps:
                    label = item.label if isinstance(item, Step) else getattr(item, "__name__", "step")
                    self._check_interrupt(label)
                    self._check_stop(label)
                    if isinstance(item, Step):
                        self._run_step(item)
                    else:
                        item(self)
                    self._write_status(step=None, kind="")
                code = EXIT_FAILED if self.failed else EXIT_OK
            except _Abort as e:
                code = e.code
                if code == EXIT_STOPPED:
                    self.echo(f"=== {_now()}  queue stopped. To resume, rerun the same command"
                              + (f": {self.resume_hint}" if self.resume_hint else "")
                              + " (finished runs are skipped, unfinished ones continued)")
            if self.failed:
                self.echo(f"=== {_now()}  failed steps: {', '.join(self.failed)}")
            self.echo(f"=== {_now()}  queue exit code {code}. Log: {self.log_path}")
            return code
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)
            self._write_status(running=False, step=None, child_pid=None, exit_code=code)
            if self._log is not None:
                self._log.close()
                self._log = None
            self._release()

    def _run_dry(self, steps: Iterable[Step | Callable[[JobQueue], None]]) -> int:
        for item in steps:
            if isinstance(item, Step):
                self.echo(f"PLAN   {item.label}{'  [GPU check first]' if item.gpu else ''}")
                self.echo(f"    {shlex.join(item.cmd)}")
                if item.retry_cmd is not None:
                    retry = item.retry_cmd() if callable(item.retry_cmd) else item.retry_cmd
                    codes = ("any failure" if item.retry_codes is None else
                             "exit " + "/".join(str(c) for c in item.retry_codes))
                    when = " (chosen at retry time; as of now)" if callable(item.retry_cmd) else ""
                    self.echo(f"    on stall or {codes}, once{when}: {shlex.join(retry)}")
            else:
                doc = (getattr(item, "__doc__", None) or getattr(item, "__name__", "step")).strip()
                self.echo(f"PLAN   {doc.splitlines()[0]}")
        return EXIT_OK


# ---------------------------------------------------------------- from another terminal

def queue_status(name: str, out_dir: str | Path = "outputs/queue") -> str:
    """What the queue is doing, from its pid file, status file and /proc."""
    pid_path, stop_path, status_path = _paths(name, Path(out_dir))
    pid = _running_pid(pid_path)
    try:
        st = json.loads(status_path.read_text())
    except (OSError, ValueError):
        st = {}
    if pid is None:
        msg = f"no queue running ({name})"
        if st.get("log"):
            msg += f"\nlast run: log {st['log']}, exit code {st.get('exit_code', '?')}"
        return msg
    now = time.time()
    lines = [f"queue {name} running: pid {pid} (state {proc_state(pid)})",
             f"log:         {st.get('log', '?')}"]
    if stop_path.exists():
        lines.append("stop requested: the queue ends after the current step")
    if st.get("pid") not in (None, pid):
        lines.append("(the status file belongs to another run: no step details)")
        return "\n".join(lines)
    if not st.get("step"):
        lines.append("step:        none (between steps)")
        return "\n".join(lines)
    lines.append(f"step:        {st['step']}" + (f"  [{st['kind']}]" if st.get("kind") else ""))
    if st.get("step_started"):
        lines.append(f"elapsed:     {_duration(now - st['step_started'])}")
    if st.get("last_output"):
        lines.append(f"last output: {now - st['last_output']:.0f} s ago (updated every few s)")
    child = st.get("child_pid")
    if child:
        state = proc_state(child)
        lines.append(f"child:       pid {child}, state {state}")
        stuck = {m["pid"]: m["comm"] for m in group_members(child) if m["state"] == "D"}
        if state == "D":
            stuck.setdefault(child, "the child")
        for spid, comm in stuck.items():
            lines.append(f"WARNING: process {spid} ({comm}) is in state D (uninterruptible "
                         "sleep). Brief D is normal disk I/O; if it stays there it is a GPU/driver "
                         f"hang that no signal can end. {WSL_HINT}")
    return "\n".join(lines)


def request_stop(name: str, out_dir: str | Path = "outputs/queue") -> int:
    """Create the stop file: the queue ends after the current step. 0, or 1 if none runs."""
    pid_path, stop_path, _ = _paths(name, Path(out_dir))
    pid = _running_pid(pid_path)
    if pid is None:
        print(f"no queue running ({name})")
        return 1
    stop_path.touch()
    print(f"queue {name} (pid {pid}) will stop after the current step ({stop_path})")
    return 0


def stop_now(name: str, out_dir: str | Path = "outputs/queue") -> int:
    """SIGTERM to the queue: the current step is interrupted as by Ctrl-C. 0, or 1 if none runs."""
    pid_path, _, _ = _paths(name, Path(out_dir))
    pid = _running_pid(pid_path)
    if pid is None:
        print(f"no queue running ({name})")
        return 1
    os.kill(pid, signal.SIGTERM)
    print(f"sent SIGTERM to queue {name} (pid {pid}): it stops the current step "
          "(SIGINT, then SIGTERM and SIGKILL if needed) and exits")
    return 0
