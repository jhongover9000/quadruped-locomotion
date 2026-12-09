"""Build left-right mirrored copies of the Astra hardware clips and a manifest that includes them.

    python scripts/data/mirror_astra_clips.py --dir data/npz/astra_hw \
        --manifest manifest_astra.csv --out-manifest manifest_astra_mirror.csv

Each mirror is re-derived by FK from the permuted / sign-flipped joints and the reflected root pose
(``supermimic.data.clips.mirror_clip``). Checks per clip, any failure aborts:
  * body-position mirror consistency < 1 mm (a wrong joint sign shows up as centimetres);
  * the mirror of the mirror reproduces the original joints (< 1e-5 rad);
  * yaw change and lateral travel flip sign; forward travel is unchanged.
Symmetric clips (the mirror equals the clip, e.g. hold-still) are not duplicated.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import mujoco
import numpy as np

from supermimic.data.clips import is_symmetric, load_clip, mirror_clip, mirror_consistency
from supermimic.robots.astra import astra_spec


def yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--manifest", default="manifest_astra.csv")
    ap.add_argument("--out-manifest", default="manifest_astra_mirror.csv")
    a = ap.parse_args()
    d = Path(a.dir)
    spec = astra_spec()
    model = mujoco.MjModel.from_xml_path(str(spec.xml_path))
    rows = list(csv.DictReader(open(d / a.manifest, newline="")))
    out = []
    root = spec.root_body
    for r in rows:
        out.append(r)
        if r["keep"] != "1" or r["name"].endswith("_mirror"):
            continue
        c = load_clip(d / f"{r['name']}.npz")
        m = mirror_clip(c, spec, model)
        if is_symmetric(c, m):
            print(f"{r['name']:45s} symmetric, not mirrored")
            continue
        assert m.body_names == c.body_names, (m.body_names, c.body_names)
        err = mirror_consistency(c, m, spec)
        mm = mirror_clip(m, spec, model)
        back = float(np.abs(mm.joint_pos - c.joint_pos).max())
        ri = c.body_names.index(root)
        dyaw_c = float(yaw(c.body_quat_w[:, ri])[-1] - yaw(c.body_quat_w[:, ri])[0])
        dyaw_m = float(yaw(m.body_quat_w[:, ri])[-1] - yaw(m.body_quat_w[:, ri])[0])
        dp_c = c.body_pos_w[-1, ri] - c.body_pos_w[0, ri]
        dp_m = m.body_pos_w[-1, ri] - m.body_pos_w[0, ri]
        ok = err < 1e-3 and back < 1e-5 and abs(dyaw_c + dyaw_m) < 1e-3 and abs(dp_c[0] - dp_m[0]) < 1e-4 and abs(dp_c[1] + dp_m[1]) < 1e-4
        print(f"{r['name']:45s} body err {err * 1e3:.3f} mm  back {back:.1e}  yaw {np.degrees(dyaw_c):+6.1f} -> {np.degrees(dyaw_m):+6.1f}  "
              f"dy {dp_c[1]:+.3f} -> {dp_m[1]:+.3f}  {'OK' if ok else 'FAIL'}")
        assert ok, r["name"]
        name = f"{r['name']}_mirror"
        np.savez(d / f"{name}.npz", **m.to_npz_dict())
        out.append({**r, "name": name, **({"mirror_of": r["name"], "origin": "mirror"} if "mirror_of" in r else {})})
    with open(d / a.out_manifest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {a.out_manifest}: {len(out)} rows ({len(out) - len(rows)} mirrors)")


if __name__ == "__main__":
    main()
