"""Evaluation clips with a hold phase after the clip: <clip> -> 0.5 s blend -> 4 s hold-still.

    python scripts/data/then_hold_clips.py --dir data/npz/astra_hw astra_trot_gira_20261127t122443_02472 ...

Writes <clip>_then_hold.npz plus <clip>_then_hold.json {"hold_start": frame where the hold-still goal starts,
"clip_end": last frame of the original clip}. Built like the training chains (chain_astra_clips.py): the hold
segment is re-anchored to where the clip ended and all body states are recomputed by FK. Used to measure the
robot side's check "back to the hold pose within 2 s after the clip ends".
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import mujoco
import numpy as np

from supermimic.data.clips import body_states_from_pose, load_clip
from supermimic.robots.astra import astra_spec

_spec = importlib.util.spec_from_file_location("chain", Path(__file__).with_name("chain_astra_clips.py"))
chain = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chain)

HOLD_S = 4.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    d = Path(a.dir)
    spec = astra_spec()
    model = mujoco.MjModel.from_xml_path(str(spec.xml_path))
    hold = load_clip(d / "synthetic_hold_still.npz")
    ri = hold.body_names.index(spec.root_body)
    n_hold = int(HOLD_S * hold.fps)
    for name in a.clips:
        c = load_clip(d / f"{name}.npz")
        seg_c = chain.segment(c, ri)
        seg_h = chain.place(chain.segment(hold, ri, 0, n_hold), seg_c[0][-1, :2], float(chain.yaw_of(seg_c[1][-1])))
        parts = [seg_c, chain.blend(seg_c, seg_h), seg_h]
        p, q, j = (np.concatenate([x[k] for x in parts]) for k in range(3))
        out = body_states_from_pose(model, spec, p, q, j, 1.0 / c.fps)
        assert out.body_names == c.body_names
        np.savez(d / f"{name}_then_hold.npz", **out.to_npz_dict())
        meta = {"clip_end": c.frames - 1, "hold_start": c.frames + chain.BLEND, "frames": out.frames}
        (d / f"{name}_then_hold.json").write_text(json.dumps(meta))
        print(f"{name}_then_hold: {out.frames} frames, clip ends at {meta['clip_end']}, hold goal from {meta['hold_start']}")


if __name__ == "__main__":
    main()
