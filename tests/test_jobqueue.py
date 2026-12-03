"""The unattended step queue (utils/jobqueue.py), with tiny python -c children."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from quadruped_rl.utils import jobqueue
from quadruped_rl.utils.jobqueue import JobQueue, QueueRunning, Step

PY = sys.executable
SRC = str(Path(jobqueue.__file__).resolve().parents[2])


def child(code: str) -> list[str]:
    return [PY, "-c", code]


def make_queue(tmp_path, **kw) -> JobQueue:
    kw.setdefault("preflight", lambda q: True)
    fast = {"int_grace_s": 1.0, "term_grace_s": 1.0, "kill_wait_s": 3.0,
            "preflight_retry_s": 0.05, "poll_s": 0.05, "status_every_s": 0.2}
    for key, value in fast.items():
        kw.setdefault(key, value)
    return JobQueue("t", out_dir=tmp_path, **kw)


def log_text(tmp_path) -> str:
    logs = sorted(tmp_path.glob("t_*.log"))
    return logs[-1].read_text() if logs else ""


def marks(text: str, word: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("=== ") and f"  {word}" in line]


def test_parse_proc_stat_fixture():
    text = ("12345 (python (x) y) D 1 12340 12340 0 -1 4194560 2210 0 0 0 51 9 0 0 20 0 3 0 "
            "8812 1024000 3000 18446744073709551615 1 1 0 0 0 0 0 16781312 2 0 0 0 17 5 0 0\n")
    st = jobqueue.parse_proc_stat(text)
    assert st == {"pid": 12345, "comm": "python (x) y", "state": "D", "ppid": 1, "pgrp": 12340}
    assert jobqueue.proc_state(os.getpid()) in ("R", "S")
    assert jobqueue.proc_state(2 ** 22 + 12345) is None


def test_ok_fail_ok_continues(tmp_path):
    q = make_queue(tmp_path)
    steps = [Step("one", child("print('first')"), gpu=False),
             Step("two", child("import sys; print('second'); sys.exit(4)"), gpu=False),
             Step("three", child("print('third')"), gpu=False)]
    assert q.run(steps) == jobqueue.EXIT_FAILED
    text = log_text(tmp_path)
    assert "first" in text and "second" in text and "third" in text
    assert len(marks(text, "OK")) == 2
    assert any("FAILED two (exit 4)" in line for line in marks(text, "FAILED"))
    assert q.failed == ["two"]
    assert not q.pid_path.exists()                     # removed at exit


def test_all_ok_exit_zero_and_callable_step(tmp_path):
    seen = []
    q = make_queue(tmp_path)
    assert q.run([Step("a", child("print(1)"), gpu=False), lambda q: seen.append(q.log_path)]) == 0
    assert seen == [q.log_path]


def _driver(tmp_path, steps, **kw) -> subprocess.Popen:
    """The queue in its own python process, so signals to it don't reach pytest."""
    cfg = {"out": str(tmp_path), "steps": steps, "kw": kw}
    code = (
        "import json, sys\n"
        "from quadruped_rl.utils.jobqueue import JobQueue, Step\n"
        "cfg = json.loads(sys.argv[1])\n"
        "kw = dict(int_grace_s=1.0, term_grace_s=1.0, kill_wait_s=3.0, poll_s=0.05,\n"
        "          status_every_s=0.2, resume_hint='python my_queue.py')\n"
        "kw.update(cfg['kw'])\n"
        "q = JobQueue('t', out_dir=cfg['out'], preflight=lambda q: True, **kw)\n"
        "sys.exit(q.run([Step(l, c, gpu=False) for l, c in cfg['steps']]))\n"
    )
    env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.Popen([PY, "-c", code, json.dumps(cfg)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _wait_for(tmp_path, text: str, timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if text in log_text(tmp_path):
            return
        time.sleep(0.05)
    raise AssertionError(f"{text!r} never appeared in the log:\n{log_text(tmp_path)}")


GOT_SIGINT = ("import signal, sys, time\n"
              "def h(*a):\n"
              "    print('child got SIGINT', flush=True); sys.exit(5)\n"
              "signal.signal(signal.SIGINT, h)\n"
              "print('ready', flush=True)\n"
              "time.sleep(30)\n")


def test_sigint_mid_step_stops_queue(tmp_path):
    proc = _driver(tmp_path, [["one", child(GOT_SIGINT)], ["two", child("print('step two ran')")]])
    _wait_for(tmp_path, "ready")
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=20) == jobqueue.EXIT_STOPPED, proc.stderr.read().decode()
    text = log_text(tmp_path)
    assert "child got SIGINT" in text
    assert marks(text, "INTERRUPTED")
    assert "step two ran" not in text and "START  two" not in text
    assert "rerun the same command: python my_queue.py" in text
    assert not (tmp_path / "t.pid").exists()


IGNORES_ALL = ("import signal, time\n"
               "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
               "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
               "print('ready', flush=True)\n"
               "time.sleep(60)\n")


def test_child_ignoring_sigint_and_sigterm_is_killed(tmp_path):
    proc = _driver(tmp_path, [["stubborn", child(IGNORES_ALL)]])
    _wait_for(tmp_path, "ready")
    start = time.monotonic()
    proc.send_signal(signal.SIGTERM)                    # as --stop-now does
    assert proc.wait(timeout=20) == jobqueue.EXIT_STOPPED, proc.stderr.read().decode()
    assert time.monotonic() - start < 10
    text = log_text(tmp_path)
    assert "sending SIGINT" in text and "sending SIGTERM" in text and "sending SIGKILL" in text
    assert marks(text, "INTERRUPTED")


def test_second_ctrl_c_kills_at_once(tmp_path):
    proc = _driver(tmp_path, [["stubborn", child(IGNORES_ALL)]], int_grace_s=30.0)
    _wait_for(tmp_path, "ready")
    proc.send_signal(signal.SIGINT)
    _wait_for(tmp_path, "sending SIGINT")
    start = time.monotonic()
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=20) == jobqueue.EXIT_STOPPED
    assert time.monotonic() - start < 5
    text = log_text(tmp_path)
    assert "sending SIGKILL" in text and "sending SIGTERM" not in text


SILENT = "import time; print('started', flush=True); time.sleep(60)"


def test_stall_is_killed_and_logged(tmp_path):
    q = make_queue(tmp_path)
    start = time.monotonic()
    code = q.run([Step("quiet", child(SILENT), stall_s=0.5, gpu=False),
                  Step("after", child("print('after ran')"), gpu=False)])
    assert code == jobqueue.EXIT_FAILED
    assert time.monotonic() - start < 10
    text = log_text(tmp_path)
    assert len(marks(text, "STALLED")) == 1
    assert "after ran" in text                          # the queue went on


def test_stalled_train_step_retried_once(tmp_path):
    q = make_queue(tmp_path)
    ok_retry = Step("train x", child(SILENT), kind="train", stall_s=0.5, gpu=False,
                    retry_cmd=child("print('continued run')"))
    assert q.run([ok_retry]) == jobqueue.EXIT_OK
    text = log_text(tmp_path)
    assert len(marks(text, "STALLED")) == 1 and "continued run" in text
    assert any("OK     train x (retry)" in line for line in marks(text, "OK"))


def test_retry_happens_only_once_and_on_exit_75(tmp_path):
    q = make_queue(tmp_path)
    calls = []

    def retry():
        calls.append(1)
        return child(SILENT)

    steps = [Step("train y", child(SILENT), kind="train", stall_s=0.5, gpu=False, retry_cmd=retry),
             Step("train z", child("import sys; sys.exit(75)"), kind="train", gpu=False,
                  retry_cmd=child("print('z continued')")),
             Step("train w", child("import sys; sys.exit(1)"), kind="train", gpu=False,
                  retry_cmd=child("print('w must not retry')"))]
    assert q.run(steps) == jobqueue.EXIT_FAILED
    text = log_text(tmp_path)
    assert calls == [1]
    assert len(marks(text, "STALLED")) == 2             # train y and its one retry
    assert "z continued" in text and "w must not retry" not in text
    assert q.failed == ["train y", "train w"]


def test_stop_file_ends_queue_after_current_step(tmp_path):
    q = make_queue(tmp_path)
    touch = f"import pathlib; pathlib.Path({str(q.stop_path)!r}).touch(); print('one done')"
    code = q.run([Step("one", child(touch), gpu=False),
                  Step("two", child("print('two ran')"), gpu=False)])
    assert code == jobqueue.EXIT_STOPPED
    text = log_text(tmp_path)
    assert "one done" in text and "two ran" not in text
    assert any("OK     one" in line for line in marks(text, "OK"))
    assert not q.stop_path.exists()


def test_failing_preflight_exits_3(tmp_path):
    calls = []

    def bad_gpu(q):
        calls.append(time.monotonic())
        return False

    q = make_queue(tmp_path, preflight=bad_gpu)
    code = q.run([Step("cpu", child("print('cpu ran')"), gpu=False),
                  Step("gpu", child("print('gpu ran')")),
                  Step("later", child("print('later ran')"), gpu=False)])
    assert code == jobqueue.EXIT_GPU_HANG
    assert len(calls) == 2                              # tried twice
    text = log_text(tmp_path)
    assert "cpu ran" in text and "gpu ran" not in text and "later ran" not in text
    assert "wsl --terminate Ubuntu" in text


def test_preflight_ok_after_one_failure(tmp_path):
    answers = iter([False, True])
    q = make_queue(tmp_path, preflight=lambda q: next(answers))
    assert q.run([Step("gpu", child("print('gpu ran')"))]) == jobqueue.EXIT_OK
    assert "gpu ran" in log_text(tmp_path)


def test_unkillable_leftover_exits_3(tmp_path, monkeypatch):
    stuck = {"pid": 999999, "comm": "python", "state": "D", "ppid": 1, "pgrp": 1}
    monkeypatch.setattr(jobqueue, "group_members", lambda pgid: [dict(stuck, pgrp=pgid)])
    q = make_queue(tmp_path, kill_wait_s=0.3)
    code = q.run([Step("one", child("print(1)"), gpu=False),
                  Step("two", child("print('two ran')"), gpu=False)])
    assert code == jobqueue.EXIT_GPU_HANG
    text = log_text(tmp_path)
    assert "GPU/driver hang: process 999999 is unkillable (state D)" in text
    assert "two ran" not in text


def test_second_instance_refused(tmp_path):
    sleeper = subprocess.Popen(child("import time; time.sleep(30)"))
    try:
        q = make_queue(tmp_path)
        q.pid_path.write_text(f"{sleeper.pid}\n")
        with pytest.raises(QueueRunning) as e:
            q.run([Step("one", child("print(1)"), gpu=False)])
        assert e.value.pid == sleeper.pid
        assert q.pid_path.read_text().strip() == str(sleeper.pid)    # left alone
        assert "running: pid" in jobqueue.queue_status("t", tmp_path)
    finally:
        sleeper.kill()
        sleeper.wait()
    # a stale pid file (dead process) is taken over
    q = make_queue(tmp_path)
    assert q.run([Step("one", child("print(1)"), gpu=False)]) == 0


def test_status_json_tracks_current_step(tmp_path):
    q = make_queue(tmp_path)
    read = ("import json, os, time; time.sleep(0.5); "
            f"s = json.load(open({str(q.status_path)!r})); "
            "print('status', s['step'], s['kind'], s['child_pid'] == os.getpid(), s['running'])")
    assert q.run([Step("train k", child(read), kind="train", gpu=False)]) == 0
    assert "status train k train True True" in log_text(tmp_path)
    final = json.loads(q.status_path.read_text())
    assert final["running"] is False and final["step"] is None and final["exit_code"] == 0
    assert jobqueue.queue_status("t", tmp_path).startswith("no queue running")


def test_queue_status_text_flags_state_d(tmp_path, monkeypatch):
    sleeper = subprocess.Popen(child("import time; print('ready', flush=True); time.sleep(30)"),
                               start_new_session=True, stdout=subprocess.PIPE)
    try:
        assert sleeper.stdout.readline().strip() == b"ready"     # asleep (S) from here on
        time.sleep(0.2)
        pid_path, _, status_path = jobqueue._paths("t", tmp_path)
        pid_path.write_text(f"{os.getpid()}\n")
        now = time.time()
        status_path.write_text(json.dumps({"pid": os.getpid(), "log": "x.log", "step": "train k",
                                           "kind": "train", "step_started": now - 65,
                                           "last_output": now - 7, "child_pid": sleeper.pid}))
        text = jobqueue.queue_status("t", tmp_path)
        assert "train k" in text and "1m0" in text and "7 s ago" in text
        assert f"pid {sleeper.pid}, state S" in text and "WARNING" not in text
        real = jobqueue.proc_stat
        monkeypatch.setattr(jobqueue, "proc_stat", lambda pid: (
            dict(real(pid), state="D") if pid == sleeper.pid and real(pid) else real(pid)))
        text = jobqueue.queue_status("t", tmp_path)
        assert "state D" in text and "WARNING" in text and "wsl --terminate" in text
    finally:
        sleeper.kill()
        sleeper.wait()


def test_request_stop_without_queue(tmp_path, capsys):
    assert jobqueue.request_stop("t", tmp_path) == 1
    assert jobqueue.stop_now("t", tmp_path) == 1
    assert "no queue running" in capsys.readouterr().out
    assert not (tmp_path / "t.stop").exists()


def test_dry_run_runs_nothing(tmp_path, capsys):
    q = make_queue(tmp_path, dry_run=True)
    marker = tmp_path / "ran"
    code = q.run([Step("one", child(f"open({str(marker)!r}, 'w')"),
                       retry_cmd=child("print(1)"))])
    assert code == 0 and not marker.exists()
    out = capsys.readouterr().out
    assert "PLAN   one" in out and "on stall or exit 75" in out
    assert not list(tmp_path.iterdir())


def test_course_step_retried_once_on_any_failure(tmp_path):
    """Course steps retry the same command on any failure (course.py resumes from its parts)."""
    q = make_queue(tmp_path)
    marker = tmp_path / "tried"
    flaky = (f"import pathlib, sys; p = pathlib.Path({str(marker)!r}); first = not p.exists(); "
             "p.touch(); print('course try', 1 if first else 2); sys.exit(1 if first else 0)")
    crash = "import os, resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); os.abort()"
    steps = [Step("A4 ladders", child(flaky), kind="course", gpu=False, retry_cmd=child(flaky),
                  retry_codes=None),
             Step("A4 graded", child(crash), kind="course", gpu=False, retry_cmd=child(crash),
                  retry_codes=None)]
    assert q.run(steps) == jobqueue.EXIT_FAILED
    text = log_text(tmp_path)
    assert "course try 1" in text and "course try 2" in text
    assert any("OK     A4 ladders (retry)" in line for line in marks(text, "OK"))
    assert len([m for m in marks(text, "FAILED") if "A4 graded" in m]) == 2   # once retried
    assert q.failed == ["A4 graded"]


def test_phase_a4_course_steps_retry_the_same_command(tmp_path, capsys):
    import importlib.util

    path = Path(SRC).parent / "scripts" / "dev" / "queue_phaseA4.py"
    spec = importlib.util.spec_from_file_location("queue_phaseA4", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    q = make_queue(tmp_path, dry_run=True)
    courses = [s for s in mod.plan(q, [], [0]) if isinstance(s, Step) and s.kind == "course"]
    assert len(courses) == len(mod.COURSES) + len(mod.LAST_COURSES)
    for s in courses:
        assert s.retry_cmd == s.cmd and s.retry_codes is None
    q.run(courses)
    assert "on stall or any failure, once" in capsys.readouterr().out
