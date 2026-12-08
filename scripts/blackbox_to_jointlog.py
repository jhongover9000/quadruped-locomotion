"""Convert Astra server black boxes from PACE sessions into JointLog .npz files (one per run).

    python scripts/blackbox_to_jointlog.py BLACKBOX_DIR [BLACKBOX_DIR ...] --out data/sysid/processed/pace_2026-12-08

A black box is the unzipped folder ``blackbox_<date>_<time>_run/``. It holds control_*.csv
(5 s chunks, one row per loop cycle), events_*.csv and config/moteus_parametri_letti.json.
Runs are taken from the ``pace`` events: only the ones that ``completed`` and were not dry runs.
Rows count as part of a run if their t_pi falls between its start and end events and they carry
the label ``pace:<file>:<t_file>``. That covers the ramp, the hold and the sweep.

Units: moteus output revolutions go to policy-convention radians, through the joint calibration
(q_urdf = sign * 2 pi * rev + offset_rad) and the robot YAML hardware section
(q_urdf = offset + sign * q_policy). Gains: kp = kp_scale * servo.pid_position.kp / 2 pi, and the
same for kd. The torque limit comes from ``<id>_cmd_coppia_max``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from quadruped_rl.robots.config import load_robot
from quadruped_rl.sysid.actuator_data import JointLog
from quadruped_rl.utils.config import load_group
from quadruped_rl.utils.paths import REPO_ROOT

DEFAULT_CAL = REPO_ROOT / "assets/astra_policy_v1_hw_2026-12-06/policy/joint_calibration.json"
RUN_RE = re.compile(r"PACE (start|end) (\S+)( \(dry run\))?(?: \((.*)\))?$")


def read_csv_chunks(folder: Path, prefix: str) -> tuple[list[str], list[list[str]]]:
    header, rows = None, []
    for f in sorted(folder.glob(f"{prefix}_*.csv")):
        with open(f, newline="") as fh:
            r = csv.reader(fh)
            h = next(r)
            header = header or h
            if h != header:
                raise ValueError(f"{f}: header differs from the first chunk")
            rows.extend(r)
    if header is None:
        raise FileNotFoundError(f"no {prefix}_*.csv in {folder}")
    return header, rows


def pace_runs(folder: Path) -> list[dict]:
    """Completed, non-dry PACE runs from the event log: file, t_start, t_end."""
    _, rows = read_csv_chunks(folder, "events")
    runs, open_run = [], None
    for t_pi, _t_mac, kind, text in rows:
        if kind != "pace":
            continue
        m = RUN_RE.match(text)
        if not m:
            continue
        what, file, dry, outcome = m.groups()
        if what == "start":
            open_run = {"file": file, "t_start": float(t_pi), "dry": bool(dry)}
        elif open_run and open_run["file"] == file:
            open_run.update(t_end=float(t_pi), outcome=outcome or "")
            if not open_run["dry"] and open_run["outcome"] == "completed":
                runs.append(open_run)
            open_run = None
    return runs


def joint_maps(robot, cal_path: Path):
    hw = load_group("robots", robot.name)["hardware"]
    by_name = {j["urdf_joint"]: j for j in json.loads(cal_path.read_text())["joints"]}
    ids = [int(by_name[n]["moteus_id"]) for n in hw["urdf_joint_names"]]
    cs = np.array([float(by_name[n]["sign"]) for n in hw["urdf_joint_names"]])
    co = np.array([float(by_name[n]["offset_rad"]) for n in hw["urdf_joint_names"]])
    sign = np.asarray(hw["sign"], float)
    off = np.asarray(hw["offset"], float)

    def rev_to_policy(rev: np.ndarray) -> np.ndarray:
        return (cs * 2 * np.pi * rev + co - off) / sign

    def vel_to_policy(v: np.ndarray) -> np.ndarray:
        return cs * 2 * np.pi * v / sign

    def torque_to_policy(tau: np.ndarray) -> np.ndarray:
        return cs * tau / sign

    return ids, rev_to_policy, vel_to_policy, torque_to_policy


def convert(folder: Path, robot, cal_path: Path) -> list[JointLog]:
    header, rows = read_csv_chunks(folder, "control")
    col = {h: i for i, h in enumerate(header)}
    board = json.loads((folder / "config" / "moteus_parametri_letti.json").read_text())
    ids, to_q, to_dq, to_tau = joint_maps(robot, cal_path)
    names = robot.joint_names

    # label column: whichever column carries "pace:" strings
    label_col = next(i for i in range(len(header)) if any(r[i].startswith("pace:") for r in rows[:: max(1, len(rows) // 2000)] if len(r) > i))
    t_pi = np.array([float(r[col["t_pi"]]) for r in rows])

    def num(name: str, sel: np.ndarray) -> np.ndarray:
        return np.array([[float(rows[k][col[f"{i}_{name}"]] or "nan") for i in ids] for k in sel])

    logs = []
    for run in pace_runs(folder):
        sel = np.flatnonzero((t_pi >= run["t_start"]) & (t_pi <= run["t_end"]))
        sel = np.array([k for k in sel if rows[k][label_col].startswith(f"pace:{run['file']}:")])
        if sel.size < 100:
            print(f"  skip {run['file']} at {run['t_start']:.0f}: {sel.size} rows")
            continue
        t_file = np.array([float(rows[k][label_col].rsplit(":", 1)[1]) for k in sel])
        # the first row of a run can carry the previous run's last file time: start after any jump back
        back = np.flatnonzero(np.diff(t_file) < 0)
        if back.size:
            sel, t_file = sel[back[-1] + 1:], t_file[back[-1] + 1:]
        kp_s, kd_s, tl = num("cmd_kp_scale", sel), num("cmd_kd_scale", sel), num("cmd_coppia_max", sel)
        for arr, what in ((kp_s, "kp_scale"), (kd_s, "kd_scale"), (tl, "torque limit")):
            spread = np.nanmax(arr, 0) - np.nanmin(arr, 0)
            if np.any(spread > 1e-6):
                print(f"  warning: {what} changes during {run['file']} (max spread {spread.max():.3g})")
        kp_board = np.array([board[str(i)]["servo.pid_position.kp"] for i in ids])
        kd_board = np.array([board[str(i)]["servo.pid_position.kd"] for i in ids])
        modes = {rows[k][col[f"{i}_mode"]] for k in sel for i in ids}
        faults = {rows[k][col[f"{i}_fault"]] for k in sel for i in ids} - {"0", ""}
        set_name, _, leg_file = run["file"].partition("/per_leg/")
        leg = leg_file.removeprefix("chirp_").removesuffix(".csv")
        log = JointLog(
            t=t_pi[sel] - t_pi[sel][0],
            q_target=to_q(num("cmd_pos", sel)),
            q=to_q(num("pos", sel)),
            dq=to_dq(num("vel", sel)),
            tau=to_tau(num("torque", sel)),
            kp=np.median(kp_s, 0) * kp_board / (2 * np.pi),
            kd=np.median(kd_s, 0) * kd_board / (2 * np.pi),
            torque_limit=np.median(tl, 0),
            joint_names=list(names),
            meta={"source": str(folder.name), "file": run["file"], "leg": leg, "set": set_name,
                  "t_pi_start": float(t_pi[sel][0]), "t_file": t_file.tolist(),
                  "modes": sorted(modes), "faults": sorted(faults),
                  "row_rate": float((sel.size - 1) / (t_pi[sel][-1] - t_pi[sel][0]))},
        )
        log.validate()
        logs.append(log)
    return logs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("blackboxes", nargs="+", type=Path)
    p.add_argument("--robot", default="astra_stance3")
    p.add_argument("--calibration", type=Path, default=DEFAULT_CAL)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    robot = load_robot(args.robot)
    args.out.mkdir(parents=True, exist_ok=True)
    count: dict[tuple[str, str], int] = {}
    for folder in args.blackboxes:
        print(folder.name)
        for log in convert(folder, robot, args.calibration):
            key = (log.meta["leg"], log.meta["set"])
            count[key] = count.get(key, 0) + 1
            name = f"{key[0]}_{key[1]}_{count[key]}"
            log.save(args.out / f"{name}.npz")
            m = log.meta
            print(f"  {name}: {log.t.size} rows, {log.duration:.1f} s, {m['row_rate']:.0f} rows/s, "
                  f"modes {m['modes']}, faults {m['faults'] or 'none'}")


if __name__ == "__main__":
    main()
