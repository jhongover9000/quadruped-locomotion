"""Pass / fail on standing pitch from eval_rollout.py results (robot side's hold-pose mark: |pitch| < 3 deg).

    python scripts/check_static_pitch.py logs/ssoftb_eval/<run>_*.json [--limit 3]

Per results file:
  * synthetic_hold_still: max |pitch| over the clip (after eval_rollout's --skip-s) below the limit;
  * every <clip>_then_hold clip: |pitch| at the end of the hold below the limit, and the worst joint error at
    the end of the hold below --joint-limit (robot side accepts <= 10 deg; ED_56k does ~9 deg);
  * no falls on any clip.
Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--limit", type=float, default=3.0, help="pitch limit, deg")
    ap.add_argument("--joint-limit", type=float, default=10.0, help="end-of-hold joint error limit, deg")
    a = ap.parse_args()
    ok_all = True
    for path in a.results:
        res = json.loads(path.read_text())["results"]
        checks = []
        for r in res:
            if r["clip"] == "synthetic_hold_still":
                lean = f", mean {r['pitch_mean_deg']:+.1f} (+ = nose down)" if "pitch_mean_deg" in r else ""
                checks.append((f"hold-still max |pitch| {r['pitch_max_abs_deg']:.1f} deg{lean}", r["pitch_max_abs_deg"] < a.limit))
            if "hold_end_pitch_deg" in r:
                checks.append((f"{r['clip'].replace('astra_trot_', '')[:24]}: pitch at end of hold {r['hold_end_pitch_deg']:.1f} deg",
                               r["hold_end_pitch_deg"] < a.limit))
                checks.append((f"{r['clip'].replace('astra_trot_', '')[:24]}: joint error at end of hold {r['hold_end_joint_err_deg']:.1f} deg",
                               r["hold_end_joint_err_deg"] <= a.joint_limit))
        falls = sum(r["falls"] for r in res)
        checks.append((f"falls {falls}/{sum(r['envs'] for r in res)}", falls == 0))
        print(path.name)
        for text, ok in checks:
            print(f"   {'PASS' if ok else 'FAIL'}  {text}")
            ok_all &= ok
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
