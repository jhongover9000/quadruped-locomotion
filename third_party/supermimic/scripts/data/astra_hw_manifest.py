"""Rebuild data/npz/astra_hw/manifest_astra.csv (the column set mirror_astra_clips.py and chain_astra_clips.py
expect) from a plain name,keep,group,weight manifest of the Astra hardware clips.

    python scripts/data/astra_hw_manifest.py --src <dir with the 130 astra_trot_*.npz + manifest.csv> \
        --hold <synthetic_hold_still.npz> --dir data/npz/astra_hw

Copies every clip the source manifest names into --dir (the hold-still clip from --hold), then writes
manifest_astra.csv with category from the clip name (gira -> turn_in_place, which is what the chain script keys
on), frames and duration. Source manifests with Windows line endings are handled. Then run, from this directory:

    PYTHONPATH=src python scripts/data/mirror_astra_clips.py --dir data/npz/astra_hw \
        --manifest manifest_astra.csv --out-manifest manifest_astra_mirror.csv
    PYTHONPATH=src python scripts/data/chain_astra_clips.py --dir data/npz/astra_hw \
        --manifest manifest_astra_mirror.csv --out-manifest manifest_astra_p2.csv
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

CATEGORY = {"gira": "turn_in_place", "avanti": "forward", "indietro": "backward", "curva": "curve",
            "destra": "lateral", "sinistra": "lateral", "diagonale": "diagonal"}
COLUMNS = ["name", "keep", "group", "category", "source", "origin", "frames", "duration_s", "mirror_of", "replay_return", "weight"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path, help="directory holding the clips and the source manifest")
    ap.add_argument("--src-manifest", default="manifest.csv")
    ap.add_argument("--hold", required=True, type=Path, help="synthetic_hold_still.npz to use")
    ap.add_argument("--dir", required=True, type=Path, help="output directory (data/npz/astra_hw)")
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.src / a.src_manifest, newline="")))
    out = []
    for r in rows:
        r = {k.strip(): (v or "").strip() for k, v in r.items()}
        n = r["name"]
        if n.endswith("_mirror") or n.startswith("chain_"):
            continue  # rebuilt by the mirror / chain scripts
        shutil.copy(a.hold if n == "synthetic_hold_still" else a.src / f"{n}.npz", a.dir / f"{n}.npz")
        frames = len(np.load(a.dir / f"{n}.npz")["joint_pos"])
        hold = "hold" in n
        out.append(dict(name=n, keep=r["keep"], group=r["group"], category="hold" if hold else CATEGORY[n.split("_")[2]],
                        source="synthetic" if hold else "astra_hw", origin="", frames=frames,
                        duration_s=round(frames / 50.0, 2), mirror_of="", replay_return="", weight=r.get("weight") or "1"))
    with open(a.dir / "manifest_astra.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.dir / 'manifest_astra.csv'}: {len(out)} clips {dict(Counter(o['category'] for o in out))}")


if __name__ == "__main__":
    main()
