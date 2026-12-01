"""Test helper for tests/test_course_units.py: scripts/course.py with a fake run_course.

Run as a script it stands in for a unit's child process
(python tests/_course_fake.py <course.py arguments> --unit <key>). The directory
$COURSE_FAKE_DIR holds:
    plan.json      {"<label>[__<ladder>]": [action of attempt 1, of attempt 2, ...]};
                   actions: ok, crash (SIGABRT), hang (silent, ignores SIGTERM), fail (exit 2).
                   Units not listed are ok.
    results.json   {"gauntlet" or a ladder name: [rows, robots]}, returned by the fake
    calls.txt      appended: one line "<label>[__<ladder>]" per call
"""

from __future__ import annotations

import importlib.util
import json
import os
import resource
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_course_script():
    spec = importlib.util.spec_from_file_location("course_script", ROOT / "scripts" / "course.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_run_course(args, course, run_dir, ckpt, seeds, label, out, run_meta, videos, tag=None):
    d = Path(os.environ["COURSE_FAKE_DIR"])
    name = label + (f"__{tag}" if tag else "")
    calls = d / "calls.txt"
    before = calls.read_text().splitlines().count(name) if calls.exists() else 0
    with open(calls, "a") as f:
        f.write(name + "\n")
    plan = json.loads((d / "plan.json").read_text()) if (d / "plan.json").exists() else {}
    actions = plan.get(name, ["ok"])
    action = actions[min(before, len(actions) - 1)]
    print(f"fake unit {name}: {action}", flush=True)
    if action == "crash":
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.abort()
    if action == "hang":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(120)
    if action == "fail":
        sys.exit(2)
    rows, robots = json.loads((d / "results.json").read_text())[tag or "gauntlet"]
    run_meta.append({"run": label, **({"ladder": tag} if tag else {}),
                     "run_dir": str(run_dir) if run_dir else None, "checkpoint": ckpt})
    return rows, robots


if __name__ == "__main__":
    print("fake child started", flush=True)
    course_script = load_course_script()
    course_script.run_course = fake_run_course
    sys.exit(course_script.main(sys.argv[1:]))
