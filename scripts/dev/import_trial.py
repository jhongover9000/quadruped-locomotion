"""Hang/corruption trial: start N fresh Python processes one after another and count how many
finish, hang or crash. Standard library only, so it runs the same in WSL and in native
Windows Python. Use it to tell host or hardware faults apart from WSL faults.

Each child does two things:
  1. imports the packages in --imports (default torch,warp,mujoco), with the GPU hidden
     (CUDA_VISIBLE_DEVICES="" unless --gpu);
  2. a pure-Python workload: ast-parses every .py file of the standard library, then hashes
     the dumps. The hash must be the same in every run. A different hash means memory was
     silently corrupted, even if nothing hung.

    python scripts/dev/import_trial.py                   # 30 runs, 120 s limit each
    python scripts/dev/import_trial.py -n 50 --imports none          # stdlib workload only
    python scripts/dev/import_trial.py --imports torch,warp,mujoco_warp,mjlab   # WSL, full stack

Writes a log next to the current directory (import_trial_<host>_<time>.log) and prints a
summary. Exit code: 0 if every run finished with the same hash, 1 otherwise.
A hung child is killed; on WSL a child stuck in state D cannot be killed. The trial then
notes it and moves on, and you should restart WSL afterwards.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

CHILD = r"""
import sys, time, os, ast, hashlib, sysconfig
t0 = time.time()
mods = [m for m in sys.argv[1].split(",") if m and m != "none"]
for m in mods:
    __import__(m)
t_imp = time.time() - t0
h = hashlib.sha256()
root = sysconfig.get_paths()["stdlib"]
n = 0
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = sorted(d for d in dirnames if d not in ("site-packages", "test", "tests", "idlelib", "__pycache__"))
    for f in sorted(filenames):
        if f.endswith(".py"):
            try:
                src = open(os.path.join(dirpath, f), encoding="utf-8").read()
                h.update(ast.dump(ast.parse(src)).encode())
                n += 1
            except (SyntaxError, UnicodeDecodeError, ValueError):
                pass
print(f"RESULT imports={t_imp:.1f}s files={n} work={time.time() - t0 - t_imp:.1f}s hash={h.hexdigest()[:16]}")
"""


def proc_state(pid: int) -> str:
    """Linux only: the State and wchan of a hung child, read via short-timeout subprocesses."""
    if not Path(f"/proc/{pid}").exists():
        return ""
    try:
        st = subprocess.run(["timeout", "5", "grep", "^State", f"/proc/{pid}/status"],
                            capture_output=True, text=True).stdout.strip()
        wc = subprocess.run(["timeout", "5", "cat", f"/proc/{pid}/wchan"],
                            capture_output=True, text=True).stdout.strip()
        return f"{st} wchan={wc}"
    except OSError:
        return ""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-n", type=int, default=30, help="number of runs (default 30)")
    p.add_argument("--timeout", type=float, default=120.0, help="seconds per run (default 120)")
    p.add_argument("--imports", default="torch,warp,mujoco",
                   help="comma-separated modules to import, or 'none' (default torch,warp,mujoco)")
    p.add_argument("--gpu", action="store_true", help="leave the GPU visible (default: hidden)")
    args = p.parse_args()

    env = dict(os.environ)
    if not args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    host = "wsl" if "microsoft" in platform.release().lower() else platform.system().lower()
    log = Path(f"import_trial_{host}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    def out(line: str) -> None:
        print(line, flush=True)
        with log.open("a") as f:
            f.write(line + "\n")

    out(f"# {platform.platform()} | python {sys.version.split()[0]} ({sys.executable})")
    out(f"# runs={args.n} timeout={args.timeout:.0f}s imports={args.imports} gpu={'visible' if args.gpu else 'hidden'}")
    counts, hashes = Counter(), Counter()
    for i in range(1, args.n + 1):
        t0 = time.time()
        child = subprocess.Popen([sys.executable, "-c", CHILD, args.imports], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            so, se = child.communicate(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            state = proc_state(child.pid)
            child.kill()
            try:
                child.communicate(timeout=10)
                killed = "killed"
            except subprocess.TimeoutExpired:
                killed = "COULD NOT BE KILLED"
            counts["hung"] += 1
            out(f"run {i:3d}: HUNG after {args.timeout:.0f}s, {killed} {state}")
            continue
        dt = time.time() - t0
        res = next((l for l in so.splitlines() if l.startswith("RESULT")), None)
        if child.returncode == 0 and res:
            h = res.rsplit("hash=", 1)[1]
            hashes[h] += 1
            counts["ok"] += 1
            out(f"run {i:3d}: ok {dt:5.1f}s  {res[7:]}")
        else:
            counts["crashed"] += 1
            last = (se.strip().splitlines() or ["(no stderr)"])[-1][:150]
            out(f"run {i:3d}: CRASHED exit {child.returncode} after {dt:.1f}s: {last}")

    out(f"# summary: ok {counts['ok']}, hung {counts['hung']}, crashed {counts['crashed']} of {args.n}")
    if len(hashes) > 1:
        out(f"# HASH MISMATCH (silent corruption): {dict(hashes)}")
    elif hashes:
        out(f"# all {counts['ok']} finished runs gave the same hash")
    out(f"# log: {log.resolve()}")
    return 0 if counts["ok"] == args.n and len(hashes) == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
