"""Write the SuperMimic manifest for Astra's own clip library (no dog motion capture).

    python scripts/astra_clip_manifest.py third_party/supermimic/data/npz/astra [--index indice_clip.json]

The library folder holds the robot's trot clips (astra_trot_<type>_<time>_<id>.npz, recorded on
Astra running its IK trot generator) and synthetic_hold_still.npz. Every 10th clip of each type,
in name order, goes to ``holdout``; the rest to ``train``. Turn-in-place (gira) clips and
forward (avanti) clips slower than the forward median get weight 2, as the robot side asked;
everything else weight 1. With ``--index`` (the robot side's indice_clip.json) the forward
speed comes from it; otherwise from the clip's trunk displacement.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("library", type=Path)
    p.add_argument("--index", type=Path, default=None)
    p.add_argument("--holdout-every", type=int, default=10)
    args = p.parse_args()

    speed: dict[str, float] = {}
    if args.index:
        for c in json.loads(args.index.read_text())["clip"]:
            speed[c["clip"]] = float(c["vel_media_m_s"])
    by_type: dict[str, list[str]] = defaultdict(list)
    others = []
    for f in sorted(args.library.glob("*.npz")):
        name = f.stem
        if name.startswith("astra_trot_"):
            by_type[name.split("_")[2]].append(name)
            if name not in speed:
                z = np.load(f)
                pos = z["body_pos_w"][:, 0, :2]
                speed[name] = float(np.linalg.norm(pos[-1] - pos[0]) * z["fps"] / max(len(pos) - 1, 1))
        else:
            others.append(name)
    fwd = [speed[n] for n in by_type.get("avanti", [])]
    slow = float(np.median(fwd)) if fwd else 0.0

    rows = [{"name": n, "keep": 1, "group": "train", "weight": 1.0} for n in others]
    for kind, names in sorted(by_type.items()):
        for i, n in enumerate(names):
            group = "holdout" if i % args.holdout_every == args.holdout_every - 1 else "train"
            w = 2.0 if kind == "gira" or (kind == "avanti" and speed[n] <= slow) else 1.0
            rows.append({"name": n, "keep": 1, "group": group, "weight": w})
    out = args.library / "manifest.csv"
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["name", "keep", "group", "weight"])
        wr.writeheader()
        wr.writerows(rows)
    count = defaultdict(int)
    for r in rows:
        count[r["group"]] += 1
    print(f"wrote {out}: {len(rows)} clips, {dict(count)}; types "
          f"{ {k: len(v) for k, v in sorted(by_type.items())} }, others {others}")


if __name__ == "__main__":
    main()
