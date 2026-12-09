"""Build chained Astra clips: hold -> turn -> hold -> walk -> hold, as ordinary npz clips.

    python scripts/data/chain_astra_clips.py --dir data/npz/astra_hw \
        --manifest manifest_astra_mirror.csv --out-manifest manifest_astra_p2.csv --n 60

Every segment after the first is rotated about z and shifted so it starts where the previous one ended
(position and heading); a 0.5 s blend interpolates joints, trunk height and roll/pitch between the last
frame of one segment and the first of the next. All body states and velocities are then recomputed by FK
(``body_states_from_pose``), exactly like any other clip. Hold segments are 2-4 s cuts of
synthetic_hold_still. Checks per chain: no frame-to-frame jump larger than inside the source clips.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np

from supermimic.data.clips import body_states_from_pose, load_clip
from supermimic.robots.astra import astra_spec

BLEND = 25  # frames (0.5 s at 50 fps)


def yaw_of(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(a):
    return np.stack([np.cos(a / 2), np.zeros_like(a), np.zeros_like(a), np.sin(a / 2)], -1)


def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def segment(clip, ri, start=0, end=None):
    end = clip.frames if end is None else end
    return clip.body_pos_w[start:end, ri].copy(), clip.body_quat_w[start:end, ri].copy(), clip.joint_pos[start:end].copy()


def place(seg, pos_end, yaw_end):
    """Rotate/shift a segment so its first frame has the xy position and heading (pos_end, yaw_end)."""
    p, q, j = seg
    d = yaw_end - yaw_of(q[0])
    c, s = np.cos(d), np.sin(d)
    rel = p[:, :2] - p[0, :2]
    p = p.copy()
    p[:, 0] = pos_end[0] + c * rel[:, 0] - s * rel[:, 1]
    p[:, 1] = pos_end[1] + s * rel[:, 0] + c * rel[:, 1]
    q = qmul(np.broadcast_to(yaw_quat(np.array(d)), q.shape), q)
    q *= np.sign(q[:, :1] + 1e-12)
    return p, q, j


def blend(a, b):
    """BLEND frames from a's last frame to b's first frame, standing in place (xy and heading fixed)."""
    pa, qa, ja = a[0][-1], a[1][-1], a[2][-1]
    pb, qb, jb = b[0][0], b[1][0], b[2][0]
    t = (np.arange(1, BLEND + 1) / (BLEND + 1))[:, None]
    t = t * t * (3 - 2 * t)  # smoothstep: zero velocity at both ends
    p = np.repeat(pa[None], BLEND, 0)
    p[:, 2] = pa[2] + t[:, 0] * (pb[2] - pa[2])
    if np.dot(qa, qb) < 0:
        qb = -qb
    q = qa[None] * (1 - t) + qb[None] * t
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    j = ja[None] * (1 - t) + jb[None] * t
    return p, q, j


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--manifest", default="manifest_astra_mirror.csv")
    ap.add_argument("--out-manifest", default="manifest_astra_p2.csv")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source-group", default=None, help="only chain clips of this manifest group (e.g. train, holdout)")
    ap.add_argument("--out-group", default="train", help="manifest group of the chains")
    ap.add_argument("--prefix", default="chain_")
    a = ap.parse_args()
    d = Path(a.dir)
    rng = np.random.default_rng(a.seed)
    spec = astra_spec()
    model = mujoco.MjModel.from_xml_path(str(spec.xml_path))
    rows = list(csv.DictReader(open(d / a.manifest, newline="")))
    keep = [r for r in rows if r["keep"] == "1" and not r["name"].startswith(("chain_", a.prefix))
            and (a.source_group is None or r["group"] == a.source_group)]
    cat = lambda r: r.get("category") or ("turn_in_place" if "_gira_" in r["name"] else "walk")  # noqa: E731
    turns = [r["name"] for r in keep if cat(r) == "turn_in_place"]
    walks = [r["name"] for r in keep if cat(r) not in ("turn_in_place",) and "hold" not in r["name"] and "stand" not in r["name"] and "idle" not in r["name"]]
    hold = load_clip(d / "synthetic_hold_still.npz")
    ri = hold.body_names.index(spec.root_body)
    cache = {}

    def clip(n):
        if n not in cache:
            cache[n] = load_clip(d / f"{n}.npz")
        return cache[n]

    src_jump = max(float(np.abs(np.diff(clip(n).joint_pos, axis=0)).max()) for n in turns + walks[:40])
    print(f"{len(turns)} turn clips, {len(walks)} walk clips; largest joint step inside sources {src_jump:.3f} rad")
    out_rows = [r for r in rows if not r["name"].startswith(a.prefix)]
    for k in range(a.n):
        plan = ["hold", str(rng.choice(turns)), "hold", str(rng.choice(walks)), "hold"]
        parts = []
        pos_end, yaw_end = None, None
        for name in plan:
            if name == "hold":
                n = int(rng.integers(100, 201))
                s0 = int(rng.integers(0, hold.frames - n))
                seg = segment(hold, ri, s0, s0 + n)
            else:
                seg = segment(clip(name), ri)
            if pos_end is not None:
                seg = place(seg, pos_end, yaw_end)
                parts.append(blend(parts[-1], seg))
            parts.append(seg)
            pos_end, yaw_end = seg[0][-1, :2], float(yaw_of(seg[1][-1]))
        p = np.concatenate([x[0] for x in parts])
        q = np.concatenate([x[1] for x in parts])
        j = np.concatenate([x[2] for x in parts])
        c = body_states_from_pose(model, spec, p, q, j, 1.0 / hold.fps)
        assert c.body_names == hold.body_names
        jump = float(np.abs(np.diff(c.joint_pos, axis=0)).max())
        root_step = float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=-1).max())
        assert jump <= src_jump + 1e-6 and root_step < 0.05, (k, jump, root_step)
        name = f"{a.prefix}{k:03d}"
        np.savez(d / f"{name}.npz", **c.to_npz_dict())
        extra = {"category": "chain", "source": "chain", "origin": "chain:" + "+".join(x.replace("astra_trot_", "")[:28] for x in plan),
                 "frames": c.frames, "duration_s": round(c.frames / hold.fps, 2), "mirror_of": "", "replay_return": ""}
        out_rows.append({**{k2: v for k2, v in keep[0].items()}, "name": name, "group": a.out_group, "weight": "1",
                         **{k2: v for k2, v in extra.items() if k2 in keep[0]}})
        if k < 3 or k == a.n - 1:
            print(f"{name}: {c.frames / hold.fps:5.1f} s  max joint step {jump:.3f}  root step {root_step * 1e3:.1f} mm  {' -> '.join(x.replace('astra_trot_', '')[:20] for x in plan)}")
    with open(d / a.out_manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {a.out_manifest}: {len(out_rows)} rows ({a.n} chains)")


if __name__ == "__main__":
    main()
