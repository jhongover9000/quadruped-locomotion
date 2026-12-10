"""Floor comparison: several policies on the measured robot, one table per floor condition
(docs/specs/floor_compare.md).

    python scripts/floor_compare.py POLICY [POLICY ...] [--robot-config YAML]
        [--friction 0.6 1.0 1.5] [--delay-ms 20 40] [--tour slow] [--foot-timeconst S ...]
        [--accept team] [--out outputs/floor/<time>] [--fresh]

POLICY is a run dir (its latest checkpoint), ``run_dir@model_N.pt`` (that checkpoint) or a
release folder (policies/released/<name>). Each is labelled ``run_name@N`` or the release's
name; the labels must be unique (the same run may appear with several checkpoints).

For every policy x friction x delay, one scripts/sim2sim.py tour (--tour, default slow; the
measured robot through --robot-config, default configs/robots/astra_stance3_v8.yaml, which
keeps each policy's default pose and joint order; --floor-friction, --action-delay-ms;
rigid floor unless --foot-timeconst; no observation self-check) runs as a subprocess, one at a
time, timeout TOUR_TIMEOUT_S, into <out>/tours/<label>_mu<f>_<d>ms/ (its output in
sim2sim.log there; a tour takes about 10 s). The WSL VM sometimes corrupts memory, so a tour that ends without a
summary.txt (crash, hang) is retried twice, then marked FAILED and the rest go on. A tour whose
summary.txt exists is skipped unless --fresh, so a rerun resumes. A fall is a result, not a
failure (sim2sim exits 1 and still writes its summary). A hung tour (on POSIX) gets SIGABRT
before the kill, and the child runs with PYTHONFAULTHANDLER=1, so its Python stack lands in
sim2sim.log.

Each summary.txt is parsed into <out>/results.csv (one row per policy x condition x segment,
every column of sim2sim's tour table) and <out>/summary.md: the conditions, one table per
condition (a row per policy) and one overall table. The best value of each column is in bold;
there is no combined score. Prints the summary.md path; exit 0 even if tours FAILED (listed).

``--accept team`` (defaults then: --tour team, friction 1.0, delay 20 and 40 ms, rigid, as the
robot team checks it) adds the team's floor criteria (TEAM_ACCEPT) to summary.md: per policy x
condition PASS/FAIL with the measured value: hold |pitch| and |roll| < 2 deg and foot lift
< 10 mm; actual vx >= 0.15 at 0.2 and >= 0.22 at 0.3 m/s; yaw drift < 10 deg in every moving
segment without a yaw command; turns at +-0.4 rad/s at least 0.3 rad/s along the command with
lateral drift < 0.1 m; while moving, |pitch| < 4 deg, knee RMS < 13 N m and knee > 27 N m for at
most 100 ms at a stretch per segment; no falls. Overall PASS only if all pass in every
condition. sim2sim measures over each segment's scoring window (its first second excluded).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM2SIM = ROOT / "scripts" / "sim2sim.py"
DEFAULT_ROBOT = "configs/robots/astra_stance3_v8.yaml"
TOUR_TIMEOUT_S = 180     # a tour takes about 10 s; hangs (WSL) used to cost 900 s per try
RETRIES = 2

# sim2sim's tour table, in order (format_summary); the last four came with the posture metrics
SEG_COLUMNS = ["cmd_vx", "cmd_vy", "cmd_wz", "act_vx", "act_vy", "act_wz", "rmse_xy", "rmse_wz",
               "falls", "trips", "knee_rms", "knee_peak", "flight_pct", "below3_pct", "diag_pct",
               "min_duty", "swing_cm"]
POSTURE_COLUMNS = ["pitch_mean_deg", "pitch_min_deg", "calf_rear_rad", "calf_front_rad"]
TEAM_COLUMNS = ["yaw_drift_deg", "lateral_drift_m", "max_roll_deg", "max_pitch_deg",
                "foot_lift_mm", "knee_high_ms"]
# the slow tour's commands in the per-condition table: (title, command)
SPEED_COLUMNS = [("vx @0.15", (0.15, 0.0, 0.0)), ("vx @0.25", (0.25, 0.0, 0.0)),
                 ("vy @+0.1", (0.0, 0.1, 0.0)), ("vy @-0.1", (0.0, -0.1, 0.0)),
                 ("wz @+0.3", (0.0, 0.0, 0.3)), ("wz @-0.3", (0.0, 0.0, -0.3))]
TEAM_SPEED_COLUMNS = [("vx @0.2", (0.2, 0.0, 0.0)), ("vx @0.3", (0.3, 0.0, 0.0)),
                      ("vy @+0.1", (0.0, 0.1, 0.0)), ("vy @-0.1", (0.0, -0.1, 0.0)),
                      ("wz @+0.4", (0.0, 0.0, 0.4)), ("wz @-0.4", (0.0, 0.0, -0.4))]
TOUR_SPEED_COLUMNS = {"team": TEAM_SPEED_COLUMNS}      # any other tour: SPEED_COLUMNS
# --accept team: the robot team's floor criteria (12-09), checked on each tour of the team tour
TEAM_ACCEPT = {"hold_tilt_deg": 2.0, "hold_lift_mm": 10.0, "vx_0.2_min": 0.15, "vx_0.3_min": 0.22,
               "yaw_drift_deg": 10.0, "turn_wz_min": 0.3, "turn_lateral_m": 0.1,
               "walk_pitch_deg": 4.0, "walk_knee_rms": 13.0, "walk_knee_high_ms": 100.0}


# ---- policies ---------------------------------------------------------------------------

@dataclass
class Policy:
    spec: str                      # as given on the command line
    label: str                     # run_name@N or the release name
    run_dir: Path | None = None
    checkpoint: str | None = None  # with run_dir: checkpoint file name or path
    release: Path | None = None

    def sim2sim_args(self) -> list[str]:
        if self.release is not None:
            return ["--release", str(self.release)]
        return [str(self.run_dir), "--checkpoint", self.checkpoint]


def _ckpt_number(name: str) -> int:
    m = re.search(r"(\d+)\.pt$", name)
    if not m:
        raise ValueError(f"checkpoint '{name}': expected a numbered .pt file such as model_1500.pt")
    return int(m.group(1))


def parse_policy(text: str) -> Policy:
    """A POLICY argument: ``run_dir``, ``run_dir@model_N.pt`` or a release folder."""
    from quadruped_rl.algorithms.checkpoints import list_checkpoints

    if "@" in text:
        run, ckpt = text.rsplit("@", 1)
        run_dir = Path(run)
        if not run_dir.is_dir():
            raise ValueError(f"{text}: run directory {run_dir} not found")
        n = _ckpt_number(ckpt)
        found = [c for c in (Path(ckpt), run_dir / "checkpoints" / ckpt, run_dir / ckpt) if c.exists()]
        if not found:
            raise ValueError(f"{text}: checkpoint {ckpt} not found in {run_dir}")
        return Policy(text, f"{run_dir.name}@{n}", run_dir=run_dir, checkpoint=ckpt)
    path = Path(text)
    if (path / "policy_spec.json").exists():
        return Policy(text, path.name, release=path)
    if path.is_dir():
        ckpts = list_checkpoints(path)
        if not ckpts:
            raise ValueError(f"{text}: no checkpoints in the run directory (and no "
                             "policy_spec.json: not a release)")
        return Policy(text, f"{path.name}@{_ckpt_number(ckpts[-1].name)}", run_dir=path,
                      checkpoint=ckpts[-1].name)
    raise ValueError(f"{text}: not a run directory, run_dir@checkpoint or release folder")


def parse_policies(texts: list[str]) -> list[Policy]:
    policies = [parse_policy(t) for t in texts]
    seen: dict[str, str] = {}
    for p in policies:
        if p.label in seen:
            raise ValueError(f"duplicate label '{p.label}' ({seen[p.label]} and {p.spec})")
        seen[p.label] = p.spec
    return policies


# ---- tours ------------------------------------------------------------------------------

def tour_name(label: str, friction: float, delay_ms: float) -> str:
    return f"{label}_mu{friction:g}_{delay_ms:g}ms"


def tour_command(policy: Policy, friction: float, delay_ms: float, out_dir: Path,
                 robot_config: str, tour: str, foot_timeconst: list[float] | None) -> list[str]:
    cmd = [sys.executable, str(SIM2SIM), *policy.sim2sim_args(), "--tour", tour,
           "--no-check-obs", "--robot-config", str(robot_config),
           "--action-delay-ms", f"{delay_ms:g}", "--floor-friction", f"{friction:g}",
           "--out", str(out_dir)]
    if foot_timeconst:
        cmd += ["--foot-timeconst", *(f"{v:g}" for v in foot_timeconst)]
    return cmd


def run_subprocess(cmd: list[str], log_path: Path, timeout_s: float) -> int | None:
    """Run one tour, output appended to log_path; its exit code, None after a timeout (the
    process is killed; a process the kernel will not reap in 30 s is left behind)."""
    with open(log_path, "a") as log:
        log.write(f"=== {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(cmd)}\n")
        log.flush()
        env = {**os.environ, "PYTHONFAULTHANDLER": "1"}   # stack dump on SIGABRT / SIGBUS
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if os.name == "posix":          # faulthandler writes the hung stack to the log
                proc.send_signal(signal.SIGABRT)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            proc.kill()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            log.write(f"=== timeout after {timeout_s:g} s: killed\n")
            return None


def run_tours(jobs: list[dict], fresh: bool = False, runner=run_subprocess,
              timeout_s: float = TOUR_TIMEOUT_S, retries: int = RETRIES) -> dict[str, str]:
    """jobs: {"name", "cmd", "out"}. Runs them one at a time; {name: "skipped" | "ok" |
    "FAILED"}. Success is a summary.txt in out after the run (whatever the exit code)."""
    status = {}
    for i, job in enumerate(jobs, 1):
        out, name = Path(job["out"]), job["name"]
        summary = out / "summary.txt"
        if summary.exists() and not fresh:
            print(f"[{i}/{len(jobs)}] {name}: summary.txt exists, skipped", flush=True)
            status[name] = "skipped"
            continue
        out.mkdir(parents=True, exist_ok=True)
        status[name] = "FAILED"
        for attempt in range(1 + retries):
            for stale in ("summary.txt", "summary.json"):     # --fresh or a broken earlier try
                (out / stale).unlink(missing_ok=True)
            print(f"[{i}/{len(jobs)}] {name}" + (f" (retry {attempt})" if attempt else "")
                  + " ...", flush=True)
            code = runner(job["cmd"], out / "sim2sim.log", timeout_s)
            if summary.exists():
                status[name] = "ok"
                print(f"    done (exit {code})", flush=True)
                break
            print(f"    no summary.txt ({'timeout' if code is None else f'exit {code}'}); "
                  f"log: {out / 'sim2sim.log'}", flush=True)
        if status[name] == "FAILED":
            print(f"    {name}: FAILED", flush=True)
    return status


# ---- parsing ----------------------------------------------------------------------------

def _num(tok: str) -> float:
    return float(tok.rstrip("*"))


def parse_summary(path: Path) -> dict:
    """A sim2sim tour summary.txt: {"policy", "falls", "knee_rating", "floor_friction",
    "floor_friction_nominal", "segments": [{label, SEG_COLUMNS..., knee_over, POSTURE_COLUMNS,
    TEAM_COLUMNS (nan in a summary without them)}]}. The table rounds (actual speed to 0.01):
    where the tour's summary.json sits next to it with the same segments, the numbers are
    taken from it at full precision."""
    lines = Path(path).read_text(errors="replace").splitlines()
    out: dict = {"policy": None, "falls": None, "knee_rating": None, "floor_friction": None,
                 "floor_friction_nominal": None, "segments": []}
    start = None
    for i, line in enumerate(lines):
        if line.startswith("Policy: "):
            out["policy"] = line[len("Policy: "):].strip()
        elif m := re.match(r"Total falls: (\d+)", line):
            out["falls"] = int(m.group(1))
        elif m := re.match(r"Foot-floor friction: (\S+) .*nominal (\S+?)\)$", line):
            out["floor_friction"], out["floor_friction_nominal"] = m.group(1), m.group(2)
        elif m := re.search(r"above the continuous rating \(([-\d.]+) N m\)", line):
            out["knee_rating"] = float(m.group(1))
        elif line.startswith("segment ") and start is None:
            start = i
    if start is None:
        raise ValueError(f"{path}: no segment table")
    columns = (SEG_COLUMNS + (POSTURE_COLUMNS if "front calf" in lines[start] else [])
               + (TEAM_COLUMNS if "knee>27" in lines[start] else []))
    n = len(columns)
    for line in lines[start + 1:]:
        if not line.strip():
            break
        toks = line.split()
        label, vals = " ".join(toks[:-n]), toks[-n:]
        seg = {"label": label}
        for key, tok in zip(columns, vals):
            seg[key] = int(tok) if key in ("falls", "trips") else _num(tok)
        seg["knee_over"] = vals[SEG_COLUMNS.index("knee_rms")].endswith("*")
        for key in POSTURE_COLUMNS + TEAM_COLUMNS:
            seg.setdefault(key, float("nan"))
        out["segments"].append(seg)
    _overlay_json(Path(path).with_name("summary.json"), out["segments"])
    return out


def _overlay_json(path: Path, segs: list[dict]) -> None:
    """Full-precision numbers from sim2sim's summary.json (when its segments match)."""
    try:
        js = json.loads(path.read_text())["segments"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    if [j.get("label") for j in js] != [s["label"] for s in segs]:
        return
    for s, j in zip(segs, js):
        for k, key in enumerate(("act_vx", "act_vy", "act_wz")):
            if isinstance(j.get("actual_mean"), list) and len(j["actual_mean"]) == 3:
                s[key] = float(j["actual_mean"][k])
        for key in SEG_COLUMNS + POSTURE_COLUMNS + TEAM_COLUMNS:
            if key in j and isinstance(j[key], (int, float)) and not isinstance(j[key], bool):
                s[key] = j[key] if key == "falls" else float(j[key])


# ---- tables -----------------------------------------------------------------------------

def _finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def _cmd(seg: dict) -> tuple[float, float, float]:
    return seg["cmd_vx"], seg["cmd_vy"], seg["cmd_wz"]


def _find(segs: list[dict], cmd) -> dict | None:
    return next((s for s in segs if all(abs(a - b) < 1e-6 for a, b in zip(_cmd(s), cmd))), None)


def _forward(segs: list[dict]) -> list[dict]:
    return [s for s in segs if s["cmd_vx"] > 0 and s["cmd_vy"] == 0 and s["cmd_wz"] == 0]


def _moving(segs: list[dict]) -> list[dict]:
    return [s for s in segs if any(c != 0 for c in _cmd(s))]


def _speed_error(seg: dict) -> float:
    """|actual - command| along the segment's commanded axis (m/s or rad/s)."""
    cmd = _cmd(seg)
    axis = max(range(3), key=lambda k: abs(cmd[k]))
    return abs((seg["act_vx"], seg["act_vy"], seg["act_wz"])[axis] - cmd[axis])


def _mean(vals) -> float:
    vals = [v for v in vals if _finite(v)]
    return statistics.fmean(vals) if vals else float("nan")


def _extreme(vals, fn) -> float:
    vals = [v for v in vals if _finite(v)]
    return fn(vals) if vals else float("nan")


def tour_metrics(parsed: dict, speeds=SPEED_COLUMNS) -> dict:
    """One tour's row of the per-condition table (and what the overall table needs)."""
    segs = parsed["segments"]
    rating = parsed["knee_rating"]
    m = {"falls": parsed["falls"] if parsed["falls"] is not None else sum(s["falls"] for s in segs)}
    for title, cmd in speeds:
        s = _find(segs, cmd)
        axis = max(range(3), key=lambda k: abs(cmd[k]))
        m[title] = (s["act_vx"], s["act_vy"], s["act_wz"])[axis] if s else float("nan")
    m["knee_rms"] = _extreme((s["knee_rms"] for s in segs), max)
    m["knee_over"] = (any(s["knee_over"] for s in segs) if rating is None
                      else _finite(m["knee_rms"]) and m["knee_rms"] > rating)
    m["knee_peak"] = _extreme((s["knee_peak"] for s in segs), max)
    fwd = _forward(segs)
    swings = [s["swing_cm"] for s in fwd if _finite(s["swing_cm"])]
    m["swing_cm"] = statistics.median(swings) if swings else float("nan")
    m["pitch_min_deg"] = _extreme((s["pitch_min_deg"] for s in segs), min)
    m["calf_rear_rad"] = _mean(s["calf_rear_rad"] for s in fwd)
    m["speed_errors"] = [_speed_error(s) for s in _moving(segs)]
    return m


def _bold_best(cells: list[str], values: list, score) -> list[str]:
    """Bold the cells whose value has the lowest ``score`` (None / nan values left out)."""
    scores = [score(v) if _finite(v) else None for v in values]
    valid = [s for s in scores if s is not None]
    if not valid:
        return cells
    best = min(valid)
    return [f"**{c}**" if s is not None and abs(s - best) < 1e-9 else c
            for c, s in zip(cells, scores)]


def _fmt(v, fmt: str) -> str:
    return format(v, fmt) if _finite(v) else "-"


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def condition_table(policies: list[Policy], metrics: dict[str, dict | None],
                    speeds=SPEED_COLUMNS) -> list[str]:
    """One condition: a row per policy (metrics[label] None = FAILED)."""
    header = (["policy", "falls"] + [t for t, _ in speeds]
              + ["worst knee RMS", "knee peak", "swing cm (fwd)", "min pitch", "rear calf (fwd)"])
    columns: list[tuple[list[str], list, object]] = []

    def column(key, fmt, score, suffix=None):
        vals = [None if metrics[p.label] is None else metrics[p.label][key] for p in policies]
        cells = []
        for p, v in zip(policies, vals):
            if metrics[p.label] is None:
                cells.append("FAILED" if key == "falls" else "-")
            else:
                cells.append(_fmt(v, fmt) + (suffix(metrics[p.label]) if suffix else ""))
        columns.append(_bold_best(cells, vals, score))

    column("falls", "d", lambda v: v)
    for title, cmd in speeds:
        target = cmd[max(range(3), key=lambda k: abs(cmd[k]))]
        column(title, "+.2f", lambda v, t=target: abs(v - t))
    column("knee_rms", ".2f", lambda v: v, lambda m: "*" if m["knee_over"] else "")
    column("knee_peak", ".2f", lambda v: v)
    column("swing_cm", ".1f", lambda v: -v)
    column("pitch_min_deg", "+.1f", abs)
    column("calf_rear_rad", "+.2f", lambda v: -v)
    rows = [[p.label] + [col[i] for col in columns] for i, p in enumerate(policies)]
    return _md_table(header, rows)


def overall_table(policies: list[Policy], per_cond: list[dict[str, dict | None]]) -> list[str]:
    """Per policy over all conditions. A policy with a FAILED tour is not marked best."""
    header = ["policy", "falls", "mean abs speed error", "worst knee RMS", "min swing cm (fwd)",
              "min pitch", "tours done"]
    vals: dict[str, list] = {k: [] for k in ("falls", "err", "knee", "swing", "pitch")}
    done_cells, complete = [], []
    for p in policies:
        ms = [c[p.label] for c in per_cond if c[p.label] is not None]
        complete.append(len(ms) == len(per_cond))
        done_cells.append(f"{len(ms)}/{len(per_cond)}")
        vals["falls"].append(sum(m["falls"] for m in ms) if ms else float("nan"))
        vals["err"].append(_mean(e for m in ms for e in m["speed_errors"]))
        vals["knee"].append(_extreme((m["knee_rms"] for m in ms), max))
        vals["swing"].append(_extreme((m["swing_cm"] for m in ms), min))
        vals["pitch"].append(_extreme((m["pitch_min_deg"] for m in ms), min))

    def column(key, fmt, score):
        cells = [_fmt(v, fmt) for v in vals[key]]
        marked = [v if ok else None for v, ok in zip(vals[key], complete)]
        return _bold_best(cells, marked, score)

    cols = [column("falls", "d", lambda v: v),
            column("err", ".3f", lambda v: v), column("knee", ".2f", lambda v: v),
            column("swing", ".1f", lambda v: -v), column("pitch", "+.1f", abs), done_cells]
    rows = [[p.label] + [c[i] for c in cols] for i, p in enumerate(policies)]
    return _md_table(header, rows)


def _worst(vals) -> float:
    """max of the values; nan if there are none or one is not finite (a check then fails)."""
    vals = list(vals)
    return max(vals) if vals and all(_finite(v) for v in vals) else float("nan")


def team_acceptance(parsed: dict) -> list[tuple[str, bool, str]]:
    """The robot team's criteria (TEAM_ACCEPT) on one team-tour summary: [(criterion, passed,
    measured value)]. A missing segment or value fails."""
    a = TEAM_ACCEPT
    segs = parsed["segments"]
    nan = float("nan")
    rows: list[tuple[str, bool, str]] = []

    def check(name: str, value, ok, fmt: str, shown=None) -> None:
        rows.append((name, bool(_finite(value) and ok(value)),
                     _fmt(value if shown is None else shown, fmt)))

    def get(seg, key):
        return nan if seg is None else seg[key]

    hold = next((s for s in segs if s["label"] == "hold"), None)
    check(f"hold: max \\|pitch\\| < {a['hold_tilt_deg']:g} deg", get(hold, "max_pitch_deg"),
          lambda v: v < a["hold_tilt_deg"], ".2f")
    check(f"hold: max \\|roll\\| < {a['hold_tilt_deg']:g} deg", get(hold, "max_roll_deg"),
          lambda v: v < a["hold_tilt_deg"], ".2f")
    check(f"hold: foot lift < {a['hold_lift_mm']:g} mm", get(hold, "foot_lift_mm"),
          lambda v: v < a["hold_lift_mm"], ".1f")
    for vx in (0.2, 0.3):
        lim = a[f"vx_{vx:g}_min"]
        check(f"vx {vx:g}: actual >= {lim:g} m/s", get(_find(segs, (vx, 0.0, 0.0)), "act_vx"),
              lambda v, lim=lim: v >= lim, "+.3f")
    straight = [s for s in _moving(segs) if s["cmd_wz"] == 0]
    check(f"yaw drift < {a['yaw_drift_deg']:g} deg (each wz = 0 moving segment, worst)",
          _worst(abs(s["yaw_drift_deg"]) for s in straight), lambda v: v < a["yaw_drift_deg"], ".2f")
    for wz in (0.4, -0.4):
        s = _find(segs, (0.0, 0.0, wz))
        act = get(s, "act_wz")
        check(f"wz {wz:+g}: actual along the command >= {a['turn_wz_min']:g} rad/s",
              act * math.copysign(1.0, wz), lambda v: v >= a["turn_wz_min"], "+.3f", shown=act)
        check(f"wz {wz:+g}: lateral drift < {a['turn_lateral_m']:g} m", get(s, "lateral_drift_m"),
              lambda v: v < a["turn_lateral_m"], ".3f")
    walk = _moving(segs)
    check(f"walking: max \\|pitch\\| < {a['walk_pitch_deg']:g} deg (worst segment)",
          _worst(s["max_pitch_deg"] for s in walk), lambda v: v < a["walk_pitch_deg"], ".2f")
    check(f"walking: knee RMS < {a['walk_knee_rms']:g} N m (worst segment)",
          _worst(s["knee_rms"] for s in walk), lambda v: v < a["walk_knee_rms"], ".2f")
    check(f"walking: knee > 27 N m at most {a['walk_knee_high_ms']:g} ms per segment (worst)",
          _worst(s["knee_high_ms"] for s in walk), lambda v: v <= a["walk_knee_high_ms"], ".0f")
    check("0 falls", parsed["falls"] if parsed["falls"] is not None else nan,
          lambda v: v == 0, "d")
    return rows


def acceptance_section(policies: list[Policy], conditions: list[tuple[float, float]],
                       parsed: dict[tuple, dict | None]) -> tuple[list[str], dict[str, bool]]:
    """--accept team: the overall table and one table per policy (criteria x conditions);
    and {label: overall PASS}. A FAILED tour fails every criterion."""
    titles = [f"mu {f:g}, {d:g} ms" for f, d in conditions]
    results, overall = {}, {}
    for p in policies:
        per = [None if parsed[(p.label, f, d)] is None else team_acceptance(parsed[(p.label, f, d)])
               for f, d in conditions]
        results[p.label] = per
        overall[p.label] = all(r is not None and all(ok for _, ok, _ in r) for r in per)
    lines = ["## Acceptance: team", "",
             "The robot team's floor criteria (12-09) on each tour; the measured value next to "
             "each verdict. Overall PASS only if every criterion passes in every condition.", ""]
    rows = []
    for p in policies:
        cells = []
        for r in results[p.label]:
            if r is None:
                cells.append("FAIL (tour FAILED)")
            else:
                n_fail = sum(not ok for _, ok, _ in r)
                cells.append("PASS" if not n_fail else f"FAIL ({n_fail} criteria)")
        rows.append([p.label] + cells + ["**PASS**" if overall[p.label] else "FAIL"])
    lines += _md_table(["policy"] + titles + ["overall"], rows)
    for p in policies:
        per = results[p.label]
        names = next((r for r in per if r is not None), None)
        lines += ["", f"### {p.label}: {'PASS' if overall[p.label] else 'FAIL'}", ""]
        if names is None:
            lines.append("No tour finished.")
            continue
        body = []
        for i, (name, _, _) in enumerate(names):
            cells = [("FAIL (tour FAILED)" if r is None else
                      f"{'PASS' if r[i][1] else '**FAIL**'} {r[i][2]}") for r in per]
            body.append([name] + cells)
        lines += _md_table(["criterion"] + titles, body)
    return lines, overall


def format_summary_md(policies: list[Policy], frictions: list[float], delays: list[float],
                      args, parsed: dict[tuple, dict | None], tours_dir: Path,
                      failed: list[str], accept_lines: list[str] | None = None) -> str:
    """parsed: {(label, friction, delay): parse_summary result or None (FAILED)};
    accept_lines: the --accept section (acceptance_section), after the conditions."""
    ground = ("rigid floor" if not args.foot_timeconst else
              "soft floor, foot solref timeconst " + " / ".join(f"{v:g}" for v in args.foot_timeconst) + " s")
    some = next((v for v in parsed.values() if v is not None), None)
    nominal = some.get("floor_friction_nominal") if some else None
    rating = some.get("knee_rating") if some else None
    lines = ["# Floor comparison", "",
             f"Written {datetime.datetime.now():%Y-%m-%d %H:%M} by scripts/floor_compare.py. "
             "No combined score: the best value of each column is in **bold**.", "",
             "## Conditions", "",
             f"- Robot: {args.robot_config} (sim2sim --robot-config: each policy keeps its default "
             "pose and joint order), plain MuJoCo (sim2sim), nominal model, no randomization",
             f"- Tour: {args.tour}; {ground}",
             "- Foot-floor friction: " + ", ".join(f"{f:g}" for f in frictions)
             + " (sim2sim --floor-friction: the foot geoms' sliding friction, which wins over the "
             f"floor by contact priority; sim2sim's nominal: {nominal or 'n/a'})",
             "- Command delay: " + ", ".join(f"{d:g} ms" for d in delays),
             f"- Tours: {tours_dir}/<label>_mu<f>_<d>ms/summary.txt", "- Policies:"]
    lines += [f"  - {p.label}: {p.spec}" for p in policies]
    if failed:
        lines += ["", "FAILED tours (no summary after a retry): " + ", ".join(failed)]
    if accept_lines:
        lines += [""] + accept_lines
    speeds = TOUR_SPEED_COLUMNS.get(args.tour, SPEED_COLUMNS)
    lines += ["", "Per condition: falls (whole tour); actual speed (mean, trunk frame) along the "
              "command in the tour's segments (" + ", ".join(t for t, _ in speeds) + ", m/s or "
              "rad/s); worst knee RMS over the segments (N m, * above the continuous "
              f"rating, {rating} N m) and knee peak; median of the forward segments' swing cm; min "
              "trunk pitch (deg, nose down negative); mean rear calf angle over the forward "
              "segments (rad; rear sag drives it down, the team saw -1.71). Best: fewest falls, "
              "speed closest to the command, lowest knee torques, highest swing, pitch closest "
              "to 0, least folded rear calf (highest)."]
    per_cond = []
    for f in frictions:
        for d in delays:
            metrics = {p.label: (None if parsed[(p.label, f, d)] is None
                                 else tour_metrics(parsed[(p.label, f, d)], speeds))
                       for p in policies}
            per_cond.append(metrics)
            lines += ["", f"## Friction {f:g}, delay {d:g} ms", ""]
            lines += condition_table(policies, metrics, speeds)
    lines += ["", "## Overall", "",
              "Over all conditions: falls (sum), mean |actual - command| over the moving segments "
              "(m/s and rad/s mixed), worst knee RMS, the lowest per-condition forward swing cm, "
              "min pitch. Only policies with every tour done are marked best.", ""]
    lines += overall_table(policies, per_cond)
    return "\n".join(lines) + "\n"


def write_results_csv(path: Path, policies: list[Policy], frictions: list[float],
                      delays: list[float], parsed: dict[tuple, dict | None],
                      names: dict[tuple, str]) -> None:
    fields = (["policy", "friction", "delay_ms", "tour", "status", "segment_index", "segment"]
              + SEG_COLUMNS + ["knee_over"] + POSTURE_COLUMNS + TEAM_COLUMNS)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for p in policies:
            for f in frictions:
                for d in delays:
                    key = (p.label, f, d)
                    base = {"policy": p.label, "friction": f"{f:g}", "delay_ms": f"{d:g}",
                            "tour": names[key]}
                    if parsed[key] is None:
                        w.writerow({**base, "status": "FAILED"})
                        continue
                    for i, s in enumerate(parsed[key]["segments"]):
                        w.writerow({**base, "status": "ok", "segment_index": i,
                                    **{k: v for k, v in s.items() if k != "label"},
                                    "segment": s["label"]})


# ---- main -------------------------------------------------------------------------------

def main(argv: list[str] | None = None, runner=run_subprocess) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies", nargs="+", metavar="POLICY",
                   help="run dir, run_dir@model_N.pt or release folder")
    p.add_argument("--robot-config", default=DEFAULT_ROBOT, help="robot YAML (sim2sim --robot-config)")
    p.add_argument("--friction", type=float, nargs="+",
                   help="foot-floor sliding frictions (sim2sim --floor-friction; default 0.6 1.0 "
                        "1.5, with --accept team 1.0)")
    p.add_argument("--delay-ms", type=float, nargs="+",
                   help="command delays, ms (sim2sim --action-delay-ms; default 20 40)")
    p.add_argument("--tour", help="sim2sim --tour (default slow, with --accept team: team)")
    p.add_argument("--accept", choices=["team"],
                   help="team: also check the robot team's floor criteria on each tour (PASS/FAIL "
                        "per policy x condition, overall PASS only if all pass)")
    p.add_argument("--foot-timeconst", type=float, nargs="+", metavar="S",
                   help="soft floor (sim2sim --foot-timeconst); default rigid")
    p.add_argument("--out", type=Path, help="output dir (default outputs/floor/<time>)")
    p.add_argument("--fresh", action="store_true", help="rerun tours whose summary.txt exists")
    args = p.parse_args(argv)
    if args.accept == "team":
        if args.tour not in (None, "team"):
            p.error("--accept team needs --tour team (its criteria are on the team tour)")
        args.tour = "team"
        args.friction = args.friction or [1.0]
    args.tour = args.tour or "slow"
    args.friction = args.friction or [0.6, 1.0, 1.5]
    args.delay_ms = args.delay_ms or [20.0, 40.0]
    if any(f <= 0 for f in args.friction):
        p.error("--friction values must be positive")
    try:
        policies = parse_policies(args.policies)
    except ValueError as e:
        p.error(str(e))
    out = args.out or ROOT / "outputs" / "floor" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tours_dir = out / "tours"
    tours_dir.mkdir(parents=True, exist_ok=True)

    jobs, names = [], {}
    for pol in policies:
        for f in args.friction:
            for d in args.delay_ms:
                name = tour_name(pol.label, f, d)
                names[(pol.label, f, d)] = name
                jobs.append({"name": name, "out": tours_dir / name,
                             "cmd": tour_command(pol, f, d, tours_dir / name, args.robot_config,
                                                 args.tour, args.foot_timeconst)})
    status = run_tours(jobs, fresh=args.fresh, runner=runner)

    parsed: dict[tuple, dict | None] = {}
    failed = []
    for key, name in names.items():
        summary = tours_dir / name / "summary.txt"
        try:
            parsed[key] = parse_summary(summary) if status[name] != "FAILED" else None
        except (OSError, ValueError) as e:
            print(f"{name}: could not parse {summary}: {e}", flush=True)
            parsed[key] = None
        if parsed[key] is None:
            failed.append(name)
    write_results_csv(out / "results.csv", policies, args.friction, args.delay_ms, parsed, names)
    accept_lines, accepted = None, {}
    if args.accept == "team":
        conditions = [(f, d) for f in args.friction for d in args.delay_ms]
        accept_lines, accepted = acceptance_section(policies, conditions, parsed)
    (out / "summary.md").write_text(format_summary_md(policies, args.friction, args.delay_ms, args,
                                                      parsed, tours_dir, failed, accept_lines))
    if failed:
        print(f"FAILED tours ({len(failed)}): " + ", ".join(failed))
    for label, ok in accepted.items():
        print(f"Acceptance (team) {label}: {'PASS' if ok else 'FAIL'}")
    print(f"Wrote {out / 'results.csv'}")
    print(f"Wrote {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
