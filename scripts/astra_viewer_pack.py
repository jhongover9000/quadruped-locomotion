"""Pack the Astra model and recorded rollouts (scripts/astra_record_rollouts.py) for the browser viewer:

    python scripts/astra_viewer_pack.py --out <dir> --rollout clean=<a.npz> --rollout dr20=<b.npz> ... [--cell 0.003]

writes <dir>/model.json (body tree, visual geoms, mesh table), <dir>/meshes.bin (decimated visual
meshes: float32 xyz then uint32 triangle indices per mesh) and <dir>/rollouts.bin + the rollout
index inside model.json. Meshes come from MuJoCo's compiled model (mesh_vert / mesh_face, with the
geom pose MuJoCo computed), so they sit exactly where the simulator puts them. They are decimated by
vertex clustering on a grid of --cell metres.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "third_party" / "supermimic" / "src"))


def cluster(v: np.ndarray, f: np.ndarray, cell: float):
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nv = inv.max() + 1
    cnt = np.bincount(inv, minlength=nv)[:, None]
    nv_pos = np.zeros((nv, 3))
    np.add.at(nv_pos, inv, v)
    nv_pos /= cnt
    nf = inv[f]
    keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = np.unique(np.sort(nf[keep], axis=1), axis=0, return_index=True)[1]
    tri = inv[f][keep][np.sort(nf)]
    return nv_pos.astype(np.float32), tri.astype(np.uint32)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rollout", action="append", default=[], metavar="NAME=FILE")
    p.add_argument("--labels", default="", help="NAME=label;NAME=label")
    p.add_argument("--cell", type=float, default=0.004)
    p.add_argument("--manifest", type=Path, default=REPO / "third_party" / "supermimic" / "data" / "npz" / "astra" / "manifest.csv")
    a = p.parse_args(argv)
    import mujoco

    xml = importlib.import_module("supermimic.robots.astra").XML
    m = mujoco.MjModel.from_xml_path(str(xml))
    a.out.mkdir(parents=True, exist_ok=True)

    bodies = []
    for b in range(1, m.nbody):
        j = m.body_jntadr[b]
        jt = int(m.jnt_type[j]) if m.body_jntnum[b] else -1
        bodies.append({
            "name": m.body(b).name, "parent": int(m.body_parentid[b]) - 1,
            "pos": m.body_pos[b].round(6).tolist(), "quat": m.body_quat[b].round(8).tolist(),
            "joint": None if jt != int(mujoco.mjtJoint.mjJNT_HINGE) else {
                "name": m.joint(j).name, "qadr": int(m.jnt_qposadr[j]),
                "axis": m.jnt_axis[j].round(6).tolist(), "pos": m.jnt_pos[j].round(6).tolist()},
            "free": jt == int(mujoco.mjtJoint.mjJNT_FREE),
        })
    meshes, geoms, blob, off = [], [], [], 0
    mesh_index = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
            continue
        mid = int(m.geom_dataid[g])
        if mid not in mesh_index:
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            v, f = cluster(m.mesh_vert[va:va + vn].astype(np.float64), m.mesh_face[fa:fa + fn], a.cell)
            meshes.append({"name": m.mesh(mid).name, "vOff": off, "nV": len(v), "fOff": off + v.nbytes, "nF": len(f),
                           "facesBefore": int(fn)})
            blob += [v.tobytes(), f.tobytes()]
            off += v.nbytes + f.nbytes
            mesh_index[mid] = len(meshes) - 1
        geoms.append({"body": int(m.geom_bodyid[g]) - 1, "mesh": mesh_index[mid],
                      "pos": m.geom_pos[g].round(6).tolist(), "quat": m.geom_quat[g].round(8).tolist()})
    (a.out / "meshes.bin").write_bytes(b"".join(blob))
    foot = []
    for leg in ("FR", "FL", "RR", "RL"):
        g = m.geom(f"{leg}_foot_collision")
        foot.append({"body": int(m.geom_bodyid[g.id]) - 1, "pos": m.geom_pos[g.id].round(6).tolist(), "r": float(m.geom_size[g.id][0])})

    import csv
    group = {r["name"]: r["group"] for r in csv.DictReader(open(a.manifest))} if a.manifest.exists() else {}
    labels = dict(kv.split("=", 1) for kv in a.labels.split(";") if kv)
    runs, rblob, roff = [], [], 0
    for item in a.rollout:
        name, file = item.split("=", 1)
        z = np.load(file, allow_pickle=False)
        clips = []
        for i, c in enumerate(z["clips"]):
            L = int(z["lengths"][i])
            tau = z["tau"][i, :L].copy()
            tau[0] = np.nan  # frame 0: the actuator force left from before the reset, not a command of this episode
            arr = np.concatenate([z["qpos"][i, :L], z["ref"][i, :L], tau, z["feet"][i, :L]], axis=1).astype(np.float32)
            clips.append({"name": str(c), "frames": L, "off": roff, "failed": bool(z["failed"][i]), "group": group.get(str(c), "")})
            rblob.append(arr.tobytes())
            roff += arr.nbytes
        runs.append({"id": name, "label": labels.get(name, name), "dr": bool(z["dr"]), "delaySubsteps": int(z["delay_substeps"]),
                     "checkpoint": Path(str(z["checkpoint"])).as_posix().split("motion_tracking/")[-1], "clips": clips})
    (a.out / "rollouts.bin").write_bytes(b"".join(rblob))
    nq = 7 + 12
    model = {"bodies": bodies, "geoms": geoms, "meshes": meshes, "feet": foot, "dt": 0.02,
             "layout": {"stride": 2 * nq + 12 + 4, "qpos": 0, "ref": nq, "tau": 2 * nq, "feet": 2 * nq + 12, "nq": nq},
             "jointNames": [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE],
             "runs": runs}
    (a.out / "model.json").write_text(json.dumps(model, separators=(",", ":")))
    tris = sum(x["nF"] for x in meshes)
    before = sum(x["facesBefore"] for x in meshes)
    print(f"meshes: {len(meshes)} ({before} -> {tris} triangles, {off / 1e6:.2f} MB); rollouts {roff / 1e6:.2f} MB; geoms {len(geoms)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
