"""Load an Astra black box (zip) and extract the policy-mode data in the policy's own conventions.

    python bb_policy.py blackbox/blackbox_2026-12-06_19-31-56_run.zip        # summary of the policy rows
    >>> import bb_policy as B
    >>> d = B.load("blackbox/....zip")          # dict of numpy arrays, one entry per control row
    >>> d["phase"], d["alpha"], d["obs"], d["action"], d["q_target_policy"], d["q"], d["dq"], d["tau"], d["q_target"]

Only numpy is needed. Conventions (see README.md):
  * motor columns  <id>_pos / _vel / _torque / _cmd_pos are moteus OUTPUT-side values: revolutions, rev/s, N m
    (10:1 reducer already included). Ids: FR 11,12,13 · FL 21,22,23 · RL 31,32,33 · RR 41,42,43 (leg 3 = RL!).
  * motor -> URDF:   q_urdf = sign_cal * 2 pi * pos + offset_cal            (joint_calibration.json)
  * URDF -> policy:  q      = sign_spec * (q_urdf - offset_spec)            (policy_spec_v1.json, "hardware")
  * the torque sign follows the motor; tau_policy = sign_cal * sign_spec * torque.
  * IMU: imu_roll/pitch/yaw are the pi3hat attitude (deg, z-down world): body roll = roll - 180 (wrapped),
    body pitch = -pitch. imu_gx/gy/gz = body rates, deg/s, x forward y left z up.
  * policy columns (only while the policy mode is active, empty otherwise):
      utente_cmd      "vx;vy;wz"  velocity command fed to the observation
      andatura        "policy:<phase>:<alpha>"
      fase_gambe      12 raw ONNX actions (policy joint order)
      piedi_target    45 observations exactly as fed to the network
      piedi_calcolati 12 policy joint targets (rad): default + 0.25*action, clipped to the joint limits and to
                      0.35 rad per step, BEFORE the alpha blend (the target actually sent is <id>_cmd_pos)
"""
import csv
import io
import json
import math
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "policy", "policy_spec_v1.json")))
CAL = json.load(open(os.path.join(HERE, "policy", "joint_calibration.json")))
URDF = SPEC["hardware"]["urdf_joint_names"]
PER = {j["urdf_joint"]: j for j in CAL["joints"]}
IDS = [int(PER[u]["moteus_id"]) for u in URDF]                    # policy order: FR, FL, RR, RL
S_CAL = np.array([float(PER[u]["sign"]) for u in URDF])
O_CAL = np.array([float(PER[u]["offset_rad"]) for u in URDF])
S_SPEC = np.array(SPEC["hardware"]["sign"], float)
O_SPEC = np.array(SPEC["hardware"]["offset"], float)
NAMES = SPEC["joints"]["names"]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _vec(s, n):
    if not s:
        return [math.nan] * n
    v = [_f(x) for x in s.split(";")]
    return v if len(v) == n else [math.nan] * n


def rows(path):
    """All control rows of a black box zip, in time order (the zip holds 5 s pieces control_NNNN.csv)."""
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if re.search(r"control_\d+\.csv$", n))
    out = []
    for n in names:
        out += list(csv.DictReader(io.StringIO(z.read(n).decode())))
    out.sort(key=lambda r: _f(r["t_pi"]))
    return out


def events(path):
    z = zipfile.ZipFile(path)
    ev = []
    for n in sorted(n for n in z.namelist() if re.search(r"events_\d+\.csv$", n)):
        ev += [(_f(r["t_pi"]), r["tipo"], r["testo"]) for r in csv.DictReader(io.StringIO(z.read(n).decode()))]
    return sorted(set(ev))


def load(path, only_policy=False):
    R = rows(path)
    if only_policy:
        R = [r for r in R if (r.get("andatura") or "").startswith("policy:")]
    d = {"t": np.array([_f(r["t_pi"]) for r in R]), "mode": [r["fase"] for r in R]}
    giri = np.array([[_f(r[f"{m}_pos"]) for m in IDS] for r in R])
    giri_s = np.array([[_f(r[f"{m}_vel"]) for m in IDS] for r in R])
    cmd = np.array([[_f(r[f"{m}_cmd_pos"]) for m in IDS] for r in R])
    d["q"] = S_SPEC * (S_CAL * 2 * np.pi * giri + O_CAL - O_SPEC)
    d["dq"] = S_SPEC * S_CAL * 2 * np.pi * giri_s
    d["q_target"] = S_SPEC * (S_CAL * 2 * np.pi * cmd + O_CAL - O_SPEC)
    d["tau"] = S_SPEC * S_CAL * np.array([[_f(r[f"{m}_torque"]) for m in IDS] for r in R])
    d["tau_max_cmd"] = np.array([[_f(r[f"{m}_cmd_coppia_max"]) for m in IDS] for r in R])
    roll = np.array([(_f(r["imu_roll"]) - 180.0 + 180.0) % 360.0 - 180.0 for r in R])
    d["roll_deg"], d["pitch_deg"] = roll, -np.array([_f(r["imu_pitch"]) for r in R])
    d["gyro"] = np.radians([[_f(r["imu_gx"]), _f(r["imu_gy"]), _f(r["imu_gz"])] for r in R])
    an = [(r.get("andatura") or "") for r in R]
    d["phase"] = [a.split(":")[1] if a.startswith("policy:") else "" for a in an]
    d["alpha"] = np.array([_f(a.split(":")[2]) if a.startswith("policy:") else math.nan for a in an])
    d["command"] = np.array([_vec(r.get("utente_cmd"), 3) for r in R])
    d["action"] = np.array([_vec(r.get("fase_gambe"), 12) for r in R])
    d["obs"] = np.array([_vec(r.get("piedi_target"), 45) for r in R])
    d["q_target_policy"] = np.array([_vec(r.get("piedi_calcolati"), 12) for r in R])
    d["q_obs"] = d["obs"][:, 9:21] + np.array(SPEC["joints"]["default_joint_pos"])   # q inside the observation
    d["loop_ms"] = np.array([_f(r["durata_ciclo_ms"]) for r in R])
    return d


if __name__ == "__main__":
    p = sys.argv[1]
    d = load(p)
    pol = np.array([x != "" for x in d["phase"]])
    print(f"{p}: {len(d['t'])} rows, {pol.sum()} in policy mode")
    if pol.any():
        # check: q from the motor columns == q in the logged observation (they are the same reading)
        ok = np.isfinite(d["q_obs"]).all(1) & np.array([x == "attiva" for x in d["phase"]])   # exit rows: stale label
        if ok.any():
            e = np.abs(d["q"][ok] - d["q_obs"][ok])
            print(f"|q(motor columns) - q(in obs)|: median {np.nanmedian(e):.4f}, max {np.nanmax(e):.3f} rad "
                  "(obs is refreshed every 20 ms, rows every ~7-15 ms)")
        for ph in dict.fromkeys(p_ for p_ in d["phase"] if p_):
            m = np.array([x == ph for x in d["phase"]])
            print(f"  {ph:10s} {m.sum():6d} rows  alpha {np.nanmin(d['alpha'][m]):.2f}-{np.nanmax(d['alpha'][m]):.2f}  "
                  f"roll {np.nanmin(d['roll_deg'][m]):+.1f}..{np.nanmax(d['roll_deg'][m]):+.1f}  "
                  f"|tau|max {np.nanmax(np.abs(d['tau'][m])):.1f} N m")
    for t, k, s in events(p):
        if k in ("evento", "trotto", "diagnosi_blocco", "errore_ciclo") and not s.startswith("Calibrazione"):
            print(f"  {t - d['t'][0]:8.2f} s  {s[:150]}")
