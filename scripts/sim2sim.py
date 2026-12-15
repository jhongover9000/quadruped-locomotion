"""Run a policy trained on the GPU backend in plain CPU MuJoCo, through the onboard code.
If it fails here, it has overfit to simulator quirks and will not survive hardware.

    python scripts/sim2sim.py outputs/ppo/rough_velocity/<run>/ [--checkpoint model_1500.pt]
    python scripts/sim2sim.py --release policies/released/<name>/
    python scripts/sim2sim.py <run> --check-obs        # observation self-check only
    python scripts/sim2sim.py --release policies/released/<name>/ --tour slow \
        --robot-config configs/robots/astra_stance2.yaml --foot-timeconst 0.1 --out <dir>
    python scripts/sim2sim.py --release <dir> --tour slow \
        --robot-config configs/robots/astra_stance3_v8.yaml --action-delay-ms 40
    python scripts/sim2sim.py --release <dir> --course gauntlet          # rough terrain
    python scripts/sim2sim.py --release <dir> --course ladders --ladder stairs [--speed 0.6]

What runs is what will run on the robot: the exported ONNX policy (a run is exported to a
temporary file first), deploy/obs_builder.py, deploy/safety.py and deploy/policy_runner.py at
50 Hz, on envs/backends/mujoco_cpu.py (mujoco.mj_step, the training scene on flat ground, no
randomization, the PD + DC-motor torque law in numpy every physics step, motor-angle
convention through hardware.sign/offset).

A scripted tour (stand, forward 0.5 and 1.0 m/s, backward 0.5, sideways +-0.4, turn +-1.0,
stand; ``--tour slow``: stand 3 s, forward 0.05, 0.15, 0.25 m/s, stop, sideways +-0.1, turn
+-0.3 rad/s, stop, 4 s each; ``--tour team``, the robot team's floor acceptance tour, 8 s
each: hold, forward 0.2, 0.3 m/s, stop, turn +-0.4 rad/s, sideways +-0.1 m/s, stop). ``--robot-config`` simulates another robot YAML instead of the
run's (or release's) robot section, e.g. the current configs/robots/<name>.yaml: its model,
mass and COM (trunk_mass_add, trunk_com_dx), actuator and joint values; the policy's joint
order must match it, and the policy's default pose and spawn height are kept.
``--action-delay-ms`` (tour only) delays every command by that many ms, a whole number of
physics steps (5 ms), fixed: the target sent at a control step reaches the PD law that much
later (training randomizes this delay; sim2sim has none without the flag).
``--foot-timeconst`` softens the ground: the foot contact solref timeconst in seconds (the
training scene's 0.01 is rigid). ``--floor-friction MU`` (tour only) sets the foot-floor
contact's sliding friction to MU the way training's ``friction`` randomization does: the foot
geoms' sliding friction (robot.foot_geoms, friction axis 0). The feet have contact priority 1
over the floor plane's 0 (envs/builder.py), so MuJoCo takes the pair's friction from the foot
geom, not the max of the two. The summary always gives the effective foot-floor friction (the
nominal model's: 1, the feet's). Per segment: falls (a trunk geom touching the ground), safety trips, tracking RMSE
(planar velocity and yaw rate, trunk frame, excluding each segment's first second and the
second after a reset), knee (calf) RMS and peak torque, flight % and <3 feet % (the share of
control steps, same window, with fewer than 2 or fewer than 3 feet touching the ground:
flight phases, and two-leg support or less), diag % (the share of those steps where FL and RR
are both down or both up, and FR and RL too: a trot's footfall pattern) and min duty (the
lowest per-foot share of those steps in contact: a leg held up shows a low value) and swing
cm (the median over the segment's touchdowns of the swing's peak foot height above the foot's
previous contact, cm), and the posture over the same window: mean and min trunk pitch (deg,
nose down negative) and the mean rear and front calf joint angle (rad, the model's joint
convention), and the robot team's acceptance metrics, same window: yaw drift (deg, segments
without a yaw command), lateral drift (m, across the commanded direction; with no linear
command the horizontal displacement), max |roll| and |pitch| (deg), foot lift (zero-command
segments, mm) and the longest stretch with a knee |torque| above 27 N m (ms). After a fall or a trip the robot is
put back at the spawn pose and the safety latch cleared. ONNX is also checked against
PyTorch on every observation the tour produced (when the checkpoint is at hand).

Before the tour, the observation self-check (``--check-obs`` runs only it): at sampled
states the deployment observation (backend read_state -> ObservationBuilder) must equal the
training environment's actor observation (mjlab on the CPU) within 1e-5.

``--course NAME`` replaces the tour with an evaluation course (configs/courses/NAME.yaml, the
fixed terrain scripts/course.py scores on the GPU; a gauntlet, or one ladder of a ladders
course with --ladder): the course's lane is compiled into the CPU model in place of the flat
plane (envs/backends/mujoco_cpu.py, CourseLane) and the robot, spawned at the lane start,
is driven along +x by the GPU evaluation's lane-following controller at the course's speed
(--speed overrides). After a fall, a safety trip or getting stuck it is respawned at the
start of the next section, so every section is tried. Per section: how the robot got there,
the distance reached, cleared or not, falls, trips, stuck, time, speed, tracking RMSE, and
knee RMS and peak torque against the continuous rating; plus the clean-run distance (to the
first failure, the GPU evaluation's measure) and an event list.

Writes <run>/sim2sim/<time>/summary.txt and summary.json (--release: the release's source run
if it exists, else <release>/sim2sim/; --out overrides; --course adds _<course> to <time>).
Exit code 1 on a fall, a safety trip or a failed check (--course: also on getting stuck or not
reaching the finish line).
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

# (seconds, vx m/s, vy m/s, wz rad/s, label)
TOUR = [
    (3.0, 0.0, 0.0, 0.0, "stand"),
    (4.0, 0.5, 0.0, 0.0, "forward 0.5 m/s"),
    (4.0, 1.0, 0.0, 0.0, "forward 1.0 m/s"),
    (4.0, -0.5, 0.0, 0.0, "backward 0.5 m/s"),
    (4.0, 0.0, 0.4, 0.0, "sideways left 0.4 m/s"),
    (4.0, 0.0, -0.4, 0.0, "sideways right 0.4 m/s"),
    (4.0, 0.0, 0.0, 1.0, "turn left 1.0 rad/s"),
    (4.0, 0.0, 0.0, -1.0, "turn right 1.0 rad/s"),
    (3.0, 0.0, 0.0, 0.0, "stand"),
]
# The slow speeds the team needs first (RESULTS_AND_REQUESTS 12-06, R3), and a clean stop.
SLOW_TOUR = [
    (3.0, 0.0, 0.0, 0.0, "stand"),
    (4.0, 0.05, 0.0, 0.0, "forward 0.05 m/s"),
    (4.0, 0.15, 0.0, 0.0, "forward 0.15 m/s"),
    (4.0, 0.25, 0.0, 0.0, "forward 0.25 m/s"),
    (4.0, 0.0, 0.0, 0.0, "stop"),
    (4.0, 0.0, 0.1, 0.0, "sideways left 0.1 m/s"),
    (4.0, 0.0, -0.1, 0.0, "sideways right 0.1 m/s"),
    (4.0, 0.0, 0.0, 0.3, "turn left 0.3 rad/s"),
    (4.0, 0.0, 0.0, -0.3, "turn right 0.3 rad/s"),
    (4.0, 0.0, 0.0, 0.0, "stop"),
]
# The robot team's floor acceptance tour (12-09): 8 s segments, commands switched as in the
# slow tour (scripts/floor_compare.py --accept team checks the criteria).
TEAM_TOUR = [
    (8.0, 0.0, 0.0, 0.0, "hold"),
    (8.0, 0.2, 0.0, 0.0, "forward 0.2 m/s"),
    (8.0, 0.3, 0.0, 0.0, "forward 0.3 m/s"),
    (8.0, 0.0, 0.0, 0.0, "stop"),
    (8.0, 0.0, 0.0, 0.4, "turn left 0.4 rad/s"),
    (8.0, 0.0, 0.0, -0.4, "turn right 0.4 rad/s"),
    (8.0, 0.0, 0.1, 0.0, "sideways left 0.1 m/s"),
    (8.0, 0.0, -0.1, 0.0, "sideways right 0.1 m/s"),
    (8.0, 0.0, 0.0, 0.0, "stop"),
]
TOURS = {"default": TOUR, "slow": SLOW_TOUR, "team": TEAM_TOUR}
KNEE_HIGH_NM = 27.0     # knee |torque| threshold of the "knee>27 ms" column (robot team, 12-09)
SETTLE_S = 1.0          # excluded from the RMSE and torque stats at each segment start / reset
FALL_HEIGHT = 0.15      # m: trunk below this (above the ground under it) also counts as a fall

# --course
SPAWN_SETTLE_S = 1.0    # standing (zero command) after every spawn; not in the section stats
STUCK_WINDOW_S = 10.0   # stuck: the furthest x grows less than STUCK_PROGRESS_M in this window
STUCK_PROGRESS_M = 0.3  # (a course's outcome.stuck_window_s / stuck_progress_m override them)
RESPAWN_IN_M = 0.05     # a respawn puts the rearmost foot this far into the next section


def load_inputs(args) -> dict:
    """spec, config, onnx path, checkpoint path, source run, default output dir."""
    from quadruped_rl.deploy import export

    if args.release:
        rel = Path(args.release)
        spec = json.loads((rel / "policy_spec.json").read_text())
        config = export.load_config(rel / "config.yaml")
        run_dir = Path(spec["source"]["run_dir"])
        out_root = (run_dir if run_dir.is_dir() else rel) / "sim2sim"
        ckpt = rel / "model.pt"
        return {"spec": spec, "config": config, "onnx": rel / spec["onnx"]["file"],
                "checkpoint": ckpt if ckpt.exists() else None, "label": str(rel),
                "out_root": out_root}
    run_dir = Path(args.run_dir)
    config = export.load_config(run_dir)
    ckpt = export.resolve_checkpoint(run_dir, args.checkpoint)
    spec = export.policy_spec(run_dir, ckpt, config=config)
    tmp = Path(tempfile.mkdtemp(prefix="sim2sim_")) / "policy.onnx"   # removed at exit
    atexit.register(shutil.rmtree, tmp.parent, ignore_errors=True)
    export.export_onnx(export.load_actor(ckpt, config=config), tmp)
    return {"spec": spec, "config": config, "onnx": tmp, "checkpoint": ckpt,
            "label": str(run_dir), "out_root": run_dir / "sim2sim"}


def run_tour(inputs: dict, tour=TOUR, progress: bool = True,
             foot_timeconst: float | list[float] | None = None, delay_substeps: int = 0,
             floor_friction: float | None = None) -> dict:
    from quadruped_rl.deploy.policy_runner import PolicyRunner
    from quadruped_rl.deploy.safety import SafetyLayer
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend
    from quadruped_rl.envs.rewards import leg_index
    from quadruped_rl.robots import robot_from_dict

    spec, config = inputs["spec"], inputs["config"]
    robot = robot_from_dict(config["robot"])
    backend = MujocoCpuBackend(robot, config["task"], convention="motor",
                               foot_timeconst=foot_timeconst, delay_substeps=delay_substeps)
    friction_nominal = foot_floor_friction(backend)
    if floor_friction is not None:
        set_floor_friction(backend, floor_friction)
    safety = SafetyLayer(spec)
    runner = PolicyRunner(inputs["onnx"], spec, backend, safety)
    dt = runner.dt
    calf = [i for i, n in enumerate(spec["joints"]["names"]) if "calf" in n]
    calf_legs = leg_index([spec["joints"]["names"][i] for i in calf])   # positions in calf
    cont = (spec["actuator"].get("continuous_torque") or [None] * len(spec["joints"]["names"]))
    not_robot = _non_robot_geoms(backend)
    legs = leg_index(robot.foot_geoms)           # backend.foot_geom_ids follow robot.foot_geoms
    swings = SwingTracker(backend.model.geom_size[backend.foot_geom_ids, 0])
    segments, all_obs = [], []
    for dur, vx, vy, wz, label in tour:
        cmd = np.array([vx, vy, wz])
        runner.command = cmd
        seg = {"label": label, "duration_s": dur, "command": cmd.tolist(), "falls": 0,
               "trips": [], "v": [], "w": [], "tau": [], "clamped_limit": 0, "clamped_rate": 0,
               "feet_down": [], "feet_mask": [], "swing": [], "dt": dt,
               "physics_dt": float(backend.model.opt.timestep), "pieces": [], "knee_high": []}
        steps = int(round(dur / dt))
        since_reset = 0.0
        piece = lift_ref = None     # window piece since the last reset: [start xy, yaw, end xy]
        for k in range(steps):
            t_seg = k * dt
            n_tau = len(backend.torque_log)
            rec = runner.step()
            all_obs.append(rec.obs)
            seg["clamped_limit"] += rec.safety.clamped_limit
            seg["clamped_rate"] += rec.safety.clamped_rate
            since_reset += dt
            fell = backend.base_contact() or backend.base_height() < FALL_HEIGHT
            if rec.safety.tripped or fell:
                if fell:
                    seg["falls"] += 1
                if rec.safety.tripped:
                    seg["trips"].append(rec.safety.reason)
                backend.reset()
                safety.reset()
                runner.last_action[:] = 0.0
                runner.clock_step = 0                       # the gait clock restarts too
                since_reset = 0.0
                swings.reset()
                if piece is not None:
                    seg["pieces"].append(piece)
                piece = lift_ref = None
                seg["knee_high"].append(False)              # a reset breaks a stretch
                continue
            mask = feet_contact_mask(backend, not_robot)
            peaks = swings.update(backend.foot_positions()[:, 2], mask)
            if t_seg >= SETTLE_S and since_reset >= SETTLE_S:
                v = backend.base_lin_vel_b()
                seg["v"].append(v[:2] - cmd[:2])
                seg["w"].append(backend.base_ang_vel_b()[2] - cmd[2])
                seg.setdefault("v_actual", []).append([v[0], v[1], backend.base_ang_vel_b()[2]])
                seg["tau"].extend(backend.torque_log[n_tau:])
                seg["feet_down"].append(int(mask.sum()))
                seg["feet_mask"].append(mask)
                seg["swing"].extend(peaks)
                seg.setdefault("pitch", []).append(trunk_pitch_deg(backend.base_quat()))
                seg.setdefault("calf_q", []).append(backend.data.qpos[backend.qadr[calf]].copy())
                quat, xy = backend.base_quat(), backend.base_pos()[:2].copy()
                seg.setdefault("roll", []).append(trunk_roll_deg(quat))
                if piece is None:
                    piece = [xy, yaw_rad(quat), xy]
                piece[2] = xy
                foot_z = backend.foot_positions()[:, 2]
                if lift_ref is None:
                    lift_ref = foot_z.copy()
                seg.setdefault("foot_lift", []).append(float(np.max(foot_z - lift_ref)))
                seg["knee_high"].extend(bool(np.any(np.abs(np.asarray(t)[calf]) > KNEE_HIGH_NM))
                                        for t in backend.torque_log[n_tau:])
        if piece is not None:
            seg["pieces"].append(piece)
        segments.append(_segment_stats(seg, calf, cont, legs, calf_legs))
        if progress:
            s = segments[-1]
            print(f"  {label:<24} falls {s['falls']}  trips {len(s['trips'])}  rmse xy "
                  f"{s['rmse_xy']:.3f}  wz {s['rmse_wz']:.3f}  knee rms {s['knee_rms']:.2f} "
                  f"peak {s['knee_peak']:.2f}  flight {s['flight_pct']:.1f}%  <3 feet "
                  f"{s['below3_pct']:.1f}%  diag {s['diag_pct']:.1f}%  min duty "
                  f"{s['min_duty']:.2f}  swing {s['swing_cm']:.1f} cm  pitch "
                  f"{s['pitch_mean_deg']:.1f}/{s['pitch_min_deg']:.1f} deg  calf rear "
                  f"{s['calf_rear_rad']:.2f} front {s['calf_front_rad']:.2f}", flush=True)
        backend.torque_log.clear()
    return {"segments": segments, "obs": np.asarray(all_obs, dtype=np.float32),
            "floor_friction": foot_floor_friction(backend), "floor_friction_nominal": friction_nominal,
            "overruns": runner.stats.overruns, "steps": runner.stats.steps,
            "mean_compute_ms": 1e3 * runner.stats.total_compute_s / max(1, runner.stats.steps)}


def _non_robot_geoms(backend) -> np.ndarray:
    """[ngeom] bool: geoms outside the robot's body tree (the floor or the terrain)."""
    m = backend.model
    root = m.body_rootid[backend.trunk_id]
    return m.body_rootid[m.geom_bodyid] != root


def foot_floor_friction(backend) -> float | list[float]:
    """The sliding friction MuJoCo gives a contact between a foot geom and a geom outside the
    robot (the floor): the higher-``priority`` geom's, the max of the two at equal priority
    (MuJoCo's rule for dynamic contacts; the scene has no explicit <pair>). One value, or the
    sorted distinct values when the pairs differ."""
    m = backend.model
    if m.npair:
        raise ValueError("the model has explicit contact pairs: foot_floor_friction does not "
                         "handle them")
    out = set()
    for f in backend.foot_geom_ids:
        for g in np.flatnonzero(_non_robot_geoms(backend)):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue                                     # visual only, never in contact
            pf, pg = m.geom_priority[f], m.geom_priority[g]
            mu = (m.geom_friction[f, 0] if pf > pg else m.geom_friction[g, 0] if pg > pf
                  else max(m.geom_friction[f, 0], m.geom_friction[g, 0]))
            out.add(float(mu))
    vals = sorted(out)
    return vals[0] if len(vals) == 1 else vals


def set_floor_friction(backend, mu: float) -> None:
    """--floor-friction: the foot geoms' sliding friction set to ``mu`` in backend.model, as
    training's ``friction`` randomization does (envs/domain_randomization.py: mjlab
    geom_friction on robot.foot_geoms, axis 0, "abs"). The feet have contact priority over the
    floor (envs/builder.py), so the foot-floor pair gets exactly ``mu`` (checked: ValueError
    otherwise, or for mu <= 0)."""
    if not mu > 0:
        raise ValueError(f"--floor-friction must be positive, got {mu}")
    backend.model.geom_friction[backend.foot_geom_ids, 0] = mu
    eff = foot_floor_friction(backend)
    if not isinstance(eff, float) or abs(eff - mu) > 1e-12:
        raise ValueError(f"--floor-friction {mu:g}: the foot-floor pair friction is {eff}, not "
                         f"{mu:g} (do the feet still have contact priority over the floor?)")


def trunk_pitch_deg(quat) -> float:
    """Trunk pitch from its (w, x, y, z) world quaternion, deg: the elevation of the trunk's
    forward (x) axis above the horizontal, nose down negative."""
    w, x, y, z = (float(v) for v in quat)
    return float(np.degrees(np.arcsin(np.clip(2.0 * (x * z - w * y), -1.0, 1.0))))


def trunk_roll_deg(quat) -> float:
    """Trunk roll from its (w, x, y, z) world quaternion, deg: the elevation of the trunk's
    left (y) axis above the horizontal (right side down positive)."""
    w, x, y, z = (float(v) for v in quat)
    return float(np.degrees(np.arcsin(np.clip(2.0 * (y * z + w * x), -1.0, 1.0))))


def yaw_rad(quat) -> float:
    """Heading of the trunk's forward axis in the world xy plane, rad."""
    w, x, y, z = (float(v) for v in quat)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def longest_run(flags) -> int:
    """Length of the longest stretch of consecutive True values."""
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def feet_contact_mask(backend, not_robot: np.ndarray) -> np.ndarray:
    """[n_feet] bool, backend.foot_geom_ids order: which foot geoms are in contact with the
    floor or terrain (a geom outside the robot) right now, from MuJoCo's contact list."""
    d = backend.data
    feet = set(backend.foot_geom_ids)
    down = set()
    for i in range(d.ncon):
        c = d.contact[i]
        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if a in feet and not_robot[b]:
                down.add(a)
    return np.array([g in down for g in backend.foot_geom_ids], dtype=bool)


class SwingTracker:
    """Per foot: the peak height of the foot's lowest point (geom centre minus radius) above
    its last contact height during each swing, sampled every control step. update() returns
    the peaks (m) of the swings that ended in a touchdown on this step; the first touchdown
    after a reset has no reference height and is not counted."""

    def __init__(self, radius):
        self.radius = np.asarray(radius, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.ref = np.full(len(self.radius), np.nan)
        self.peak = np.zeros(len(self.radius))
        self.prev = None

    def update(self, centre_z, contact) -> list[float]:
        low = np.asarray(centre_z, dtype=np.float64) - self.radius
        contact = np.asarray(contact, dtype=bool)
        out = []
        for f in range(len(low)):
            if contact[f]:
                if self.prev is not None and not self.prev[f] and not np.isnan(self.ref[f]):
                    out.append(float(self.peak[f]))
                self.ref[f], self.peak[f] = low[f], 0.0
            elif not np.isnan(self.ref[f]):
                self.peak[f] = max(self.peak[f], low[f] - self.ref[f])
        self.prev = contact.copy()
        return out


def gait_pattern_stats(mask: np.ndarray, legs: dict[str, int]) -> tuple[float, float]:
    """[steps, n_feet] contact booleans -> (diag %, min duty). diag %: share of steps where
    FL and RR agree (both down or both up) and FR and RL agree; min duty: the lowest per-foot
    share of steps in contact (0-1). nan, nan without steps."""
    if not len(mask):
        return float("nan"), float("nan")
    mask = np.asarray(mask, dtype=bool)
    diag = ((mask[:, legs["FL"]] == mask[:, legs["RR"]])
            & (mask[:, legs["FR"]] == mask[:, legs["RL"]]))
    return 100.0 * float(np.mean(diag)), float(np.min(np.mean(mask, axis=0)))


def _segment_stats(seg: dict, calf: list[int], cont, legs: dict[str, int] | None = None,
                   calf_legs: dict[str, int] | None = None) -> dict:
    """``calf_legs``: each leg's position in ``calf`` (rear / front calf angle columns)."""
    v = np.asarray(seg["v"]).reshape(-1, 2)
    w = np.asarray(seg["w"])
    tau = np.asarray(seg["tau"]).reshape(-1, len(cont))
    actual = np.asarray(seg.get("v_actual", [])).reshape(-1, 3)
    nan = float("nan")
    knee = tau[:, calf] if len(tau) else np.zeros((0, len(calf)))
    knee_rms = np.sqrt(np.mean(knee ** 2, axis=0)) if len(knee) else np.full(len(calf), nan)
    knee_cont = [cont[i] for i in calf]
    down = np.asarray(seg.get("feet_down", []))
    diag_pct, min_duty = (gait_pattern_stats(seg.get("feet_mask", []), legs) if legs is not None
                          else (nan, nan))
    swing = seg.get("swing", [])
    pitch = np.asarray(seg.get("pitch", []), dtype=np.float64)
    calf_q = np.asarray(seg.get("calf_q", []), dtype=np.float64).reshape(-1, len(calf))

    def calf_mean(pair: tuple[str, str]) -> float:
        if calf_legs is None or not len(calf_q):
            return nan
        return float(np.mean(calf_q[:, [calf_legs[k] for k in pair]]))

    return {
        "label": seg["label"], "duration_s": seg["duration_s"], "command": seg["command"],
        "actual_mean": actual.mean(axis=0).tolist() if len(actual) else [nan] * 3,
        "falls": seg["falls"], "trips": seg["trips"],
        "rmse_xy": float(np.sqrt(np.mean(np.sum(v ** 2, axis=1)))) if len(v) else nan,
        "rmse_wz": float(np.sqrt(np.mean(w ** 2))) if len(w) else nan,
        "knee_rms": float(np.max(knee_rms)), "knee_rms_per_leg": knee_rms.tolist(),
        "knee_peak": float(np.max(np.abs(knee))) if len(knee) else nan,
        "knee_continuous_rating": knee_cont[0] if knee_cont and len(set(knee_cont)) == 1 else knee_cont,
        "clamped_limit": seg["clamped_limit"], "clamped_rate": seg["clamped_rate"],
        "samples": len(v),
        "flight_pct": 100.0 * float(np.mean(down < 2)) if len(down) else nan,
        "below3_pct": 100.0 * float(np.mean(down < 3)) if len(down) else nan,
        "diag_pct": diag_pct, "min_duty": min_duty,
        "swing_cm": 100.0 * float(np.median(swing)) if len(swing) else nan,
        "touchdowns": len(swing),
        "pitch_mean_deg": float(np.mean(pitch)) if len(pitch) else nan,
        "pitch_min_deg": float(np.min(pitch)) if len(pitch) else nan,
        "calf_rear_rad": calf_mean(("RL", "RR")), "calf_front_rad": calf_mean(("FL", "FR")),
        **_drift_stats(seg, actual, pitch),
    }


def _drift_stats(seg: dict, actual: np.ndarray, pitch: np.ndarray) -> dict:
    """The robot team's acceptance metrics over the scoring window (see format_summary)."""
    nan = float("nan")
    cmd = np.asarray(seg["command"], dtype=np.float64)
    roll = np.asarray(seg.get("roll", []), dtype=np.float64)
    pieces = seg.get("pieces", [])
    yaw_drift = (float(np.degrees(np.sum(actual[:, 2]) * seg["dt"]))
                 if cmd[2] == 0 and len(actual) and "dt" in seg else nan)
    lateral = nan
    if pieces:
        disp = np.zeros(2)            # summed over the pieces, each in its start heading's frame
        for start, yaw, end in pieces:
            c, s = np.cos(yaw), np.sin(yaw)
            d = np.asarray(end) - np.asarray(start)
            disp += (c * d[0] + s * d[1], -s * d[0] + c * d[1])
        lin = cmd[:2]
        if np.linalg.norm(lin) > 0:
            u = lin / np.linalg.norm(lin)
            lateral = float(abs(u[0] * disp[1] - u[1] * disp[0]))
        else:
            lateral = float(np.linalg.norm(disp))
    lift = seg.get("foot_lift", [])
    knee_high = seg.get("knee_high", [])
    return {
        "yaw_drift_deg": yaw_drift, "lateral_drift_m": lateral,
        "max_roll_deg": float(np.max(np.abs(roll))) if len(roll) else nan,
        "max_pitch_deg": float(np.max(np.abs(pitch))) if len(pitch) else nan,
        "foot_lift_mm": (1e3 * float(np.max(lift)) if lift and not np.any(cmd) else nan),
        "knee_high_ms": (1e3 * longest_run(knee_high) * seg["physics_dt"]
                         if "physics_dt" in seg and len(actual) else nan),
    }


def _fmt_tc(tc) -> str:
    """A foot timeconst for the summary: one value, or the four (FR FL RR RL)."""
    return f"{tc:g}" if isinstance(tc, (int, float)) else " / ".join(f"{v:g}" for v in tc)


def format_summary(meta: dict, segments: list[dict]) -> str:
    ground = ("flat ground" if meta.get("foot_timeconst") is None else
              f"flat soft ground (foot solref timeconst {_fmt_tc(meta['foot_timeconst'])} s)")
    lines = [f"Policy: {meta['label']}",
             f"ONNX: {meta['onnx']}   checkpoint: {meta.get('checkpoint')}",
             f"Robot: {meta['robot']}"
             + (f" (from {meta['robot_config']})" if meta.get("robot_config") else "")
             + (f", trunk {meta['trunk_mass_add']:+g} kg, trunk COM x {meta['trunk_com_dx']:+g} m"
                if meta.get("trunk_mass_add") or meta.get("trunk_com_dx") else "")
             + f"   plain MuJoCo {meta['mujoco']} (CPU mj_step), {ground}, "
             f"nominal model, no randomization, "
             + (f"command delay {meta['action_delay_ms']:g} ms ({meta['action_delay_substeps']} "
                "physics steps)" if meta.get("action_delay_substeps") else "no delay"),
             f"Tour: {meta.get('tour', 'default')}"]
    if meta.get("floor_friction") is not None:
        how = ("--floor-friction" if meta.get("floor_friction_set") else "nominal model")
        lines.append(f"Foot-floor friction: {_fmt_tc(meta['floor_friction'])} ({how}; the sliding "
                     "friction of the foot geoms, which have contact priority over the floor, as "
                     "in training's friction randomization; nominal "
                     f"{_fmt_tc(meta.get('floor_friction_nominal'))})")
    lines += [
             f"Control {meta['control_hz']:.0f} Hz, physics {meta['physics_dt']} s, actuator "
             f"{meta['actuator']} (PD + torque-speed clip"
             f"{' + power cap' if meta.get('power_limit_w') else ''} in numpy every physics step)",
             f"Observation self-check: {meta['check_obs']}",
             f"ONNX vs PyTorch on the tour's observations: {meta.get('onnx_vs_torch')}",
             f"Total falls: {meta['falls']}   safety trips: {meta['trips']}   control overruns: "
             f"{meta['overruns']}",
             "",
             f"{'segment':<24}{'command':>18}{'actual (mean)':>21}{'rmse xy':>9}{'rmse wz':>9}"
             f"{'falls':>7}{'trips':>7}{'knee rms':>10}{'knee peak':>11}{'flight %':>10}{'<3 feet %':>11}"
             f"{'diag %':>8}{'min duty':>10}{'swing cm':>10}"
             f"{'pitch':>8}{'pitch min':>11}{'rear calf':>11}{'front calf':>12}"
             f"{'yaw drift':>11}{'lat drift':>11}{'max roll':>10}{'max pitch':>11}"
             f"{'foot lift':>11}{'knee>27 ms':>12}"]
    for s in segments:
        c, a = s["command"], s["actual_mean"]
        rating = s["knee_continuous_rating"]
        star = "*" if isinstance(rating, (int, float)) and s["knee_rms"] > rating else " "
        lines.append(f"{s['label']:<24}{c[0]:+6.2f}{c[1]:+6.2f}{c[2]:+6.2f}   "
                     f"{a[0]:+6.2f}{a[1]:+6.2f}{a[2]:+6.2f}{s['rmse_xy']:9.3f}{s['rmse_wz']:9.3f}"
                     f"{s['falls']:7d}{len(s['trips']):7d}{s['knee_rms']:9.2f}{star}"
                     f"{s['knee_peak']:11.2f}{s.get('flight_pct', float('nan')):10.1f}"
                     f"{s.get('below3_pct', float('nan')):11.1f}"
                     f"{s.get('diag_pct', float('nan')):8.1f}{s.get('min_duty', float('nan')):10.2f}"
                     f"{s.get('swing_cm', float('nan')):10.1f}"
                     f"{s.get('pitch_mean_deg', float('nan')):8.1f}"
                     f"{s.get('pitch_min_deg', float('nan')):11.1f}"
                     f"{s.get('calf_rear_rad', float('nan')):11.2f}"
                     f"{s.get('calf_front_rad', float('nan')):12.2f}"
                     f"{s.get('yaw_drift_deg', float('nan')):11.2f}"
                     f"{s.get('lateral_drift_m', float('nan')):11.3f}"
                     f"{s.get('max_roll_deg', float('nan')):10.2f}"
                     f"{s.get('max_pitch_deg', float('nan')):11.2f}"
                     f"{s.get('foot_lift_mm', float('nan')):11.1f}"
                     f"{s.get('knee_high_ms', float('nan')):12.0f}")
    lines += ["",
              "Columns: command and actual are vx m/s, vy m/s, wz rad/s (trunk frame); rmse "
              f"excludes the first {SETTLE_S:.0f} s of each segment and after each reset.",
              "Knee = calf joints, N m, from the applied motor torque at every physics step; rms "
              "is the largest over the four legs, peak the largest |torque|.",
              f"* knee RMS above the continuous rating ({meta.get('knee_rating')} N m).",
              "flight % / <3 feet % = share of control steps (same window as rmse) with fewer "
              "than 2 / fewer than 3 feet touching the",
              "ground (foot geom contacts with the floor or terrain). flight: a walk or a trot "
              "keeps 2 feet down (0 %), hopping and",
              "bounding raise it. <3 feet: two-leg support or less; a trot is near 100 %, a "
              "walk with three feet down is low.",
              "diag % = share of those steps where FL and RR are both down or both up, and FR "
              "and RL too (a trot's pattern; all four",
              "down counts as well, so standing is 100 %). min duty = the lowest per-foot share "
              "of those steps with the foot down",
              "(0-1); a leg held up shows a low value. swing cm = median over the segment's "
              "touchdowns of the swing's peak height of",
              "the foot's lowest point above its previous contact, cm (control-step samples; "
              "the swing_height reward's target is 8 cm).",
              "pitch / pitch min = mean / min trunk pitch over those steps, deg (nose down "
              "negative); rear calf / front calf = mean calf joint",
              "angle of the two rear / front legs over those steps, rad (the model's joint "
              "convention; rear sag shows as a lower rear calf and pitch).",
              "yaw drift = the actual yaw rate integrated over those steps, deg (segments with "
              "no yaw command); lat drift = trunk displacement",
              "over those steps across the commanded direction (in the heading at the window's "
              "start), m; with no linear command (turn in",
              "place, stand) the whole horizontal displacement. max roll / max pitch = largest "
              "|roll| / |pitch| over those steps, deg.",
              "foot lift = (segments with a zero command) the largest rise of any foot above its "
              "height at the window's start, mm.",
              f"knee>27 ms = the longest continuous stretch of physics steps (same window) with "
              f"any knee |torque| > {KNEE_HIGH_NM:g} N m, ms."]
    trips =[(s["label"], t) for s in segments for t in s["trips"]]
    if trips:
        lines.append("Safety trips: " + "; ".join(f"{lab}: {t}" for lab, t in trips))
    clamps = [(s["label"], s["clamped_limit"], s["clamped_rate"]) for s in segments
              if s["clamped_limit"] or s["clamped_rate"]]
    if clamps:
        lines.append("Safety clamps (joint-steps clamped by limit / by rate): " + "; ".join(
            f"{lab} {a}/{b}" for lab, a, b in clamps))
    return "\n".join(lines) + "\n"


# ---- --course: an evaluation course instead of the flat tour --------------------------

def load_course_arg(name: str, ladder: str | None = None) -> tuple[dict, str]:
    """(gauntlet course dict, label) for ``--course`` / ``--ladder``."""
    from quadruped_rl.envs import courses as C

    course = C.load_course(name)
    label = Path(name).stem if Path(name).suffix in (".yaml", ".yml") else str(name)
    if course["kind"] == "ladders":
        if not ladder:
            raise ValueError(f"course '{label}' is a ladders course: give --ladder, one of "
                             f"{C.ladder_names(course)}")
        course, label = C.ladder_course(course, ladder), f"{label}/{ladder}"
    elif ladder:
        raise ValueError("--ladder goes with a ladders course")
    if course["kind"] != "gauntlet":
        raise ValueError(f"sim2sim runs gauntlet courses and ladders, not kind "
                         f"'{course['kind']}' ({label})")
    return course, label


def run_course(inputs: dict, course: dict, speed: float | None = None,
               progress: bool = True) -> dict:
    """Drive the policy along one lane of ``course`` (a gauntlet) to its finish line.

    The command comes from the GPU course evaluation's controller
    (evaluation/courses.GauntletController: lane following along +x at the course's speed,
    clipped to the trained command range). The robot stands for SPAWN_SETTLE_S after every
    spawn. A fall (a trunk geom touching anything, or the trunk FALL_HEIGHT above the
    ground under it), a safety trip, or getting stuck (STUCK_WINDOW_S without
    STUCK_PROGRESS_M of new progress) is charged to the furthest section the trunk entered
    since its spawn (as the GPU evaluation does). The robot is then respawned at the start
    of the next section, so every section is tried; the simulation is deterministic, so
    trying the same section again from the same pose would repeat the result.
    """
    from quadruped_rl.deploy.policy_runner import PolicyRunner
    from quadruped_rl.deploy.safety import SafetyLayer
    from quadruped_rl.envs.backends.mujoco_cpu import CourseLane, MujocoCpuBackend
    from quadruped_rl.evaluation import courses as E
    from quadruped_rl.robots import robot_from_dict

    spec, config = inputs["spec"], inputs["config"]
    robot = robot_from_dict(config["robot"])
    backend = MujocoCpuBackend(robot, config["task"], convention="motor", course=course)
    lane = CourseLane(course, backend)
    safety = SafetyLayer(spec)
    runner = PolicyRunner(inputs["onnx"], spec, backend, safety)
    dt = runner.dt
    ctrl = E.GauntletController(course, 1, E.command_ranges(config["task"]), dt, speed=speed)
    names = spec["joints"]["names"]
    calf = [i for i, n in enumerate(names) if "calf" in n]
    cont = spec["actuator"].get("continuous_torque") or [None] * len(names)
    outcome = course.get("outcome") or {}
    stuck_steps = int(round(float(outcome.get("stuck_window_s", STUCK_WINDOW_S)) / dt))
    stuck_progress = float(outcome.get("stuck_progress_m", STUCK_PROGRESS_M))
    settle_steps = int(round(SPAWN_SETTLE_S / dt))
    max_steps = int(round(ctrl.time_limit_s / dt))
    sections = lane.sections
    acc = [{"entry": None, "x_max": None, "cleared": False, "falls": 0, "trips": [], "stuck": 0,
            "time": 0.0, "vx": [], "v_err": [], "w_err": [], "lat": [], "tau": [],
            "clamped_limit": 0, "clamped_rate": 0} for _ in sections]
    events, all_obs = [], []
    st: dict = {}

    def spawn(x: float, entry: str) -> None:
        k = lane.section_at(x)
        pos, quat = lane.spawn_pose(x, float(ctrl.yaw_des[k]),
                                    clearance=0.0 if entry == "start" else 0.02)
        backend.reset(pos, quat)
        safety.reset()
        runner.last_action[:] = 0.0
        runner.clock_step = 0                               # the gait clock restarts too
        if acc[k]["entry"] is None:
            acc[k]["entry"] = entry
        st.update(k_seen=k, x_far=x, since_spawn=0, far_log=[])

    def respawn_x(k: int) -> float | None:
        """Course x of a respawn at the start of section k: the rearmost foot RESPAWN_IN_M
        into it (None past the finish line)."""
        if k >= len(sections):
            return None
        yaw = float(ctrl.yaw_des[k])
        c, s = np.cos(yaw), np.sin(yaw)
        back = -float(np.min(c * lane.feet_b[:, 0] - s * lane.feet_b[:, 1]))
        x = sections[k].x0 + back + RESPAWN_IN_M
        return x if x < lane.finish_x else None

    spawn(lane.spawn_x, "start")
    finished, first_failure, end_reason = False, None, "time limit"
    step = 0
    for step in range(max_steps):
        settling = st["since_spawn"] < settle_steps
        pos = backend.base_pos()
        yaw = float(E.yaw_from_quat(backend.base_quat()))
        cmd = np.zeros(3) if settling else ctrl.command(pos[None], np.array([yaw]))[0]
        runner.command = cmd
        backend.torque_log.clear()
        rec = runner.step()
        all_obs.append(rec.obs)
        st["since_spawn"] += 1
        t = (step + 1) * dt

        pos = backend.base_pos()
        x = lane.course_x(pos)
        k = lane.section_at(x)
        a = acc[k]
        if a["entry"] is None:
            a["entry"] = "walked"
        for j in range(st["k_seen"], k):              # walked past the end of these
            acc[j]["cleared"] = True
        st["k_seen"] = max(st["k_seen"], k)
        a["x_max"] = x if a["x_max"] is None else max(a["x_max"], x)
        a["clamped_limit"] += rec.safety.clamped_limit
        a["clamped_rate"] += rec.safety.clamped_rate
        if not settling:
            v_b = backend.base_lin_vel_b()
            a["time"] += dt
            a["vx"].append(float(backend.data.qvel[backend.free_v]))     # world +x
            a["v_err"].append(v_b[:2] - cmd[:2])
            a["w_err"].append(backend.base_ang_vel_b()[2] - cmd[2])
            a["lat"].append(pos[1] - lane.lane_y)
            a["tau"].extend(backend.torque_log)
        st["x_far"] = max(st["x_far"], x)
        k_far = lane.section_at(st["x_far"])

        if x >= lane.finish_x:                         # the finish line is in the last section
            a["cleared"] = True
            finished, end_reason = True, "finished"
            break
        height = float(pos[2] - lane.ground(pos[0], pos[1]))
        contact = backend.base_contact()
        fell = contact or height < FALL_HEIGHT
        stuck = False
        if not settling:
            st["far_log"].append(st["x_far"])
            log = st["far_log"]
            stuck = len(log) > stuck_steps and log[-1] - log[-1 - stuck_steps] < stuck_progress
        if not (fell or rec.safety.tripped or stuck):
            continue
        what = []
        if fell:
            acc[k_far]["falls"] += 1
            what.append("fall (" + ("trunk contact" if contact else
                                    f"trunk {height:.2f} m above the ground") + ")")
        if rec.safety.tripped:
            acc[k_far]["trips"].append(rec.safety.reason)
            what.append(f"safety trip ({rec.safety.reason})")
        if stuck and not (fell or rec.safety.tripped):
            acc[k_far]["stuck"] += 1
            what.append(f"stuck (< {stuck_progress:g} m in {stuck_steps * dt:.0f} s)")
        feet = sorted({lane.section_at(lane.course_x(p)) for p in backend.foot_positions()})
        ev = {"t_s": t, "kind": ", ".join(what), "section": sections[k_far].label, "x_m": x,
              "x_far_m": st["x_far"], "while_settling": settling,
              "feet_sections": [sections[j].label for j in feet]}
        if first_failure is None:
            first_failure = ev
        nxt = respawn_x(k_far + 1)
        ev["respawn_section"] = None if nxt is None else sections[lane.section_at(nxt)].label
        ev["respawn_x_m"] = nxt
        events.append(ev)
        if progress:
            print(f"  {t:7.1f} s  {ev['kind']} in '{ev['section']}' at x = {x:.2f} m"
                  + (f" -> respawn in '{ev['respawn_section']}' at x = {nxt:.2f} m"
                     if nxt is not None else " -> no section left"), flush=True)
        if nxt is None:
            end_reason = "no section left after the last failure"
            break
        spawn(nxt, "respawn")
    else:
        end_reason = "time limit"
        events.append({"t_s": max_steps * dt, "kind": f"time limit ({ctrl.time_limit_s:.0f} s)",
                       "section": sections[lane.section_at(st["x_far"])].label,
                       "x_m": lane.course_x(backend.base_pos()), "x_far_m": st["x_far"],
                       "while_settling": False, "feet_sections": [],
                       "respawn_section": None, "respawn_x_m": None})
    rows = [_course_section_stats(s, a, calf, cont, lane.finish_x if s is sections[-1] else s.x1)
            for s, a in zip(sections, acc)]
    if progress:
        for r in rows:
            print(f"  {r['label']:<20} {r['entry'] or '-':<8} reached {_fmt(r['reached_m'], '.2f')}"
                  f"/{r['length_m']:.2f}  {'cleared' if r['cleared'] else '       '}  falls "
                  f"{r['falls']}  trips {len(r['trips'])}  stuck {r['stuck']}  knee rms "
                  f"{_fmt(r['knee_rms'], '.2f')} peak {_fmt(r['knee_peak'], '.2f')}", flush=True)
    return {"sections": rows, "events": events, "finished": finished, "end_reason": end_reason,
            "first_failure": first_failure, "sim_time_s": (step + 1) * dt,
            "obs": np.asarray(all_obs, dtype=np.float32), "overruns": runner.stats.overruns,
            "steps": runner.stats.steps, "speed": float(ctrl.gains["speed"]),
            "gains": dict(ctrl.gains), "time_limit_s": ctrl.time_limit_s,
            "finish_x_m": lane.finish_x, "spawn_x_m": lane.spawn_x,
            "mean_compute_ms": 1e3 * runner.stats.total_compute_s / max(1, runner.stats.steps)}


def _fmt(v, fmt: str, width: int = 0) -> str:
    s = "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)
    return s.rjust(width) if width else s


def _course_section_stats(s, a: dict, calf: list[int], cont, end_x: float) -> dict:
    """One section's row. ``end_x``: where it counts as cleared (the finish line in the last
    section). Time, speed, tracking and torques cover the walking steps with the trunk in
    the section (not the standing after a spawn)."""
    tau = np.asarray(a["tau"]).reshape(-1, len(cont))
    knee = tau[:, calf]
    knee_rms = np.sqrt(np.mean(knee ** 2, axis=0)) if len(knee) else None
    knee_cont = [cont[i] for i in calf]
    v = np.asarray(a["v_err"]).reshape(-1, 2)
    w = np.asarray(a["w_err"])
    length = end_x - s.x0
    reached = (length if a["cleared"] else
               None if a["x_max"] is None else float(np.clip(a["x_max"] - s.x0, 0.0, length)))
    return {
        "label": s.label, "type": s.type, "friction": s.friction, "x0_m": s.x0,
        "length_m": length, "entry": a["entry"], "reached_m": reached, "cleared": a["cleared"],
        "falls": a["falls"], "trips": a["trips"], "stuck": a["stuck"],
        "time_s": a["time"] if len(v) else None,
        "mean_speed": float(np.mean(a["vx"])) if a["vx"] else None,
        "rmse_xy": float(np.sqrt(np.mean(np.sum(v ** 2, axis=1)))) if len(v) else None,
        "rmse_wz": float(np.sqrt(np.mean(w ** 2))) if len(w) else None,
        "lateral_max_m": float(np.max(np.abs(a["lat"]))) if a["lat"] else None,
        "knee_rms": float(np.max(knee_rms)) if knee_rms is not None else None,
        "knee_rms_per_leg": None if knee_rms is None else knee_rms.tolist(),
        "knee_peak": float(np.max(np.abs(knee))) if len(knee) else None,
        "knee_continuous_rating": knee_cont[0] if knee_cont and len(set(knee_cont)) == 1 else knee_cont,
        "clamped_limit": a["clamped_limit"], "clamped_rate": a["clamped_rate"],
        "samples": len(v),
    }


def format_course_summary(meta: dict, result: dict) -> str:
    rows, ff = result["sections"], result["first_failure"]
    rating = meta.get("knee_rating")
    cleared = sum(r["cleared"] for r in rows)
    g = result["gains"]
    lines = [f"Policy: {meta['label']}",
             f"ONNX: {meta['onnx']}   checkpoint: {meta.get('checkpoint')}",
             f"Robot: {meta['robot']}   plain MuJoCo {meta['mujoco']} (CPU mj_step), course "
             f"{meta['course']} ({meta['course_length_m']:.1f} m, one lane, seed "
             f"{meta['course_seed']}), nominal model, no randomization, no delay",
             f"Control {meta['control_hz']:.0f} Hz, physics {meta['physics_dt']} s, actuator "
             f"{meta['actuator']} (PD + torque-speed clip in numpy every physics step)",
             f"Observation self-check: {meta['check_obs']}",
             f"ONNX vs PyTorch on the run's observations: {meta.get('onnx_vs_torch')}",
             f"Driving: lane following along +x at {result['speed']:.2f} m/s (scripts/course.py's "
             f"controller: vy = -{g['k_y']:g} x lateral error, wz = {g['k_yaw']:g} x heading "
             f"error), standing {SPAWN_SETTLE_S:.0f} s after every spawn; start at x = "
             f"{result['spawn_x_m']:.1f} m, finish line at x = {result['finish_x_m']:.1f} m",
             f"Outcome: {'finished' if result['finished'] else 'did not finish: ' + result['end_reason']}"
             f" after {result['sim_time_s']:.1f} s simulated; {cleared} of {len(rows)} sections "
             f"cleared",
             "Without respawns: " + ("finished with no fall, trip or stuck" if ff is None else
                                     f"reached x = {ff['x_far_m']:.2f} m, ended by a "
                                     f"{ff['kind']} in '{ff['section']}'"),
             f"Total falls: {meta['falls']}   safety trips: {meta['trips']}   stuck: "
             f"{meta['stuck']}   respawns: {meta['respawns']}   control overruns: "
             f"{meta['overruns']}",
             "",
             f"{'section':<20}{'type':<8}{'mu':>5}{'entry':>9}{'reached m':>13}{'cleared':>9}"
             f"{'time s':>8}{'speed':>7}{'rmse xy':>9}{'falls':>7}{'trips':>7}{'stuck':>7}"
             f"{'knee rms':>10}{'knee peak':>11}"]
    for r in rows:
        rated = isinstance(rating, (int, float)) and r["knee_rms"] is not None
        star = "*" if rated and r["knee_rms"] > rating else " "
        reached = f"{_fmt(r['reached_m'], '.2f')}/{r['length_m']:.2f}"
        lines.append(f"{r['label']:<20}{r['type']:<8}{r['friction']:5.2f}{r['entry'] or '-':>9}"
                     f"{reached:>13}{'yes' if r['cleared'] else 'no':>9}"
                     f"{_fmt(r['time_s'], '.1f', 8)}{_fmt(r['mean_speed'], '.2f', 7)}"
                     f"{_fmt(r['rmse_xy'], '.3f', 9)}{r['falls']:7d}{len(r['trips']):7d}"
                     f"{r['stuck']:7d}{_fmt(r['knee_rms'], '.2f', 9)}{star}"
                     f"{_fmt(r['knee_peak'], '.2f', 11)}")
    lines += ["",
              "Columns: entry = how the trunk got into the section (start, walked in from the "
              "previous one, or respawn after a failure there); reached = furthest trunk x into "
              "the section / its length (to the finish line in the last one); cleared = the "
              "trunk walked past its end.",
              "time s, speed (mean world vx, m/s), rmse xy (planar velocity vs command, trunk "
              "frame) and the knee torques cover the walking steps in the section, not the "
              f"standing after a spawn. falls / trips / stuck are charged to the furthest "
              "section entered since the last spawn.",
              "Knee = calf joints, N m, from the applied motor torque at every physics step; rms "
              "is the largest over the four legs, peak the largest |torque|.",
              f"* knee RMS above the continuous rating ({rating} N m)."]
    if result["events"]:
        lines.append("Events:")
        for e in result["events"]:
            then = (f" -> respawn in '{e['respawn_section']}' at x = {e['respawn_x_m']:.2f} m"
                    if e["respawn_x_m"] is not None else
                    "" if e["kind"].startswith("time limit") else " -> no section left")
            feet = e.get("feet_sections") or []
            on = (f", feet on {', '.join(repr(f) for f in feet)}"
                  if feet and feet != [e["section"]] else "")
            lines.append(f"  {e['t_s']:7.1f} s  {e['kind']} in '{e['section']}' at x = "
                         f"{e['x_m']:.2f} m (furthest {e['x_far_m']:.2f} m{on})"
                         + (" while standing after a spawn" if e["while_settling"] else "") + then)
    clamps = [(r["label"], r["clamped_limit"], r["clamped_rate"]) for r in rows
              if r["clamped_limit"] or r["clamped_rate"]]
    if clamps:
        lines.append("Safety clamps (joint-steps clamped by limit / by rate): " + "; ".join(
            f"{lab} {a}/{b}" for lab, a, b in clamps))
    return "\n".join(lines) + "\n"


def course_main(inputs: dict, course: dict, course_label: str, speed: float | None, out: Path,
                check: dict | None, check_text: str, stamp: str) -> int:
    import mujoco

    from quadruped_rl.deploy import export
    from quadruped_rl.envs import courses as C
    from quadruped_rl.robots import robot_from_dict

    spec, config = inputs["spec"], inputs["config"]
    robot = robot_from_dict(config["robot"])
    print(f"Course {course_label} in plain MuJoCo ({C.course_length(course):.1f} m) ...", flush=True)
    result = run_course(inputs, course, speed=speed)
    rows = result["sections"]
    onnx_vs_torch = None
    if inputs["checkpoint"] is not None:
        try:
            v = export.verify(inputs["onnx"], inputs["checkpoint"], obs=result["obs"], n=200,
                              config=config)
            onnx_vs_torch = f"max |diff| {v['max_abs_diff_real']:.2e} on {v['n_real']} observations"
        except export.ExportError as e:
            onnx_vs_torch = f"FAIL: {e}"
    falls = sum(r["falls"] for r in rows)
    trips = sum(len(r["trips"]) for r in rows)
    stuck = sum(r["stuck"] for r in rows)
    meta = {"label": inputs["label"], "onnx": str(inputs["onnx"]),
            "checkpoint": None if inputs["checkpoint"] is None else str(inputs["checkpoint"]),
            "robot": robot.name, "mujoco": mujoco.__version__,
            "control_hz": spec["timing"]["control_hz"], "physics_dt": spec["timing"]["physics_dt"],
            "actuator": robot.actuator.model, "check_obs": check_text,
            "onnx_vs_torch": onnx_vs_torch, "falls": falls, "trips": trips, "stuck": stuck,
            "respawns": sum(e["respawn_x_m"] is not None for e in result["events"]),
            "overruns": result["overruns"], "knee_rating": rows[0]["knee_continuous_rating"],
            "mean_compute_ms": result["mean_compute_ms"], "stamp": stamp,
            "source": spec["source"], "course": course_label,
            "course_length_m": C.course_length(course), "course_seed": course.get("seed"),
            "finished": result["finished"], "end_reason": result["end_reason"],
            "first_failure": result["first_failure"], "sim_time_s": result["sim_time_s"],
            "speed": result["speed"], "time_limit_s": result["time_limit_s"]}
    text = format_course_summary(meta, result)
    (out / "summary.txt").write_text(text)
    (out / "summary.json").write_text(json.dumps(
        {"meta": meta, "sections": rows, "events": result["events"], "course": course,
         "check_obs": None if check is None else {k: v for k, v in check.items() if k != "samples"}},
        indent=2, default=float))
    print()
    print(text)
    print(f"Wrote {out / 'summary.txt'} and summary.json")
    failed = (not result["finished"] or falls > 0 or trips > 0 or stuck > 0
              or (check is not None and not check["ok"]) or (onnx_vs_torch or "").startswith("FAIL"))
    return 1 if failed else 0


def delay_ms_to_substeps(ms: float, physics_dt: float) -> int:
    """--action-delay-ms as a whole number of physics steps (ValueError otherwise)."""
    n = ms / (1e3 * physics_dt)
    if ms < 0 or abs(n - round(n)) > 1e-6:
        raise ValueError(f"--action-delay-ms {ms:g}: needs a multiple of the physics step "
                         f"({1e3 * physics_dt:g} ms), >= 0")
    return int(round(n))


def keep_policy_pose(robot_raw: dict, policy_robot: dict, spec: dict) -> dict:
    """--robot-config: the new robot section, with the policy's default pose and spawn
    height (default_joint_pos, base_height_nominal from the run's robot section). Its joint
    order must be the policy's (ValueError otherwise): the actions and observations follow it."""
    names = list(spec["joints"]["names"])
    if list(robot_raw["joint_names"]) != names:
        raise ValueError(f"--robot-config: joint_names {robot_raw['joint_names']} differ from the "
                         f"policy's {names}")
    out = dict(robot_raw)
    for key in ("default_joint_pos", "base_height_nominal"):
        if out.get(key) != policy_robot.get(key):
            print(f"--robot-config: {key} kept from the policy ({policy_robot.get(key)}; the "
                  f"robot YAML has {out.get(key)})", flush=True)
            out[key] = policy_robot[key]
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?", type=Path, help="training run directory")
    p.add_argument("--release", type=Path, help="a release folder (export_policy.py) instead of a run")
    p.add_argument("--checkpoint", help="with a run: checkpoint file name or path (default: latest)")
    p.add_argument("--out", type=Path, help="output directory (default: see above)")
    p.add_argument("--check-obs", action="store_true", help="run only the observation self-check")
    p.add_argument("--no-check-obs", action="store_true", help="skip the observation self-check")
    p.add_argument("--obs-states", type=int, default=8, help="states for the self-check")
    p.add_argument("--tour", choices=sorted(TOURS), default="default",
                   help="default: up to 1 m/s; slow: 0.05-0.25 m/s, +-0.1 m/s, +-0.3 rad/s; team: "
                        "the robot team's acceptance tour (0.2, 0.3 m/s, +-0.4 rad/s, +-0.1 m/s)")
    p.add_argument("--robot-config", type=Path, metavar="YAML",
                   help="robot YAML (or a configs/robots name) to simulate instead of the "
                        "run's / release's robot section")
    p.add_argument("--foot-timeconst", type=float, nargs="+", metavar="S",
                   help="soft ground: foot contact solref timeconst, s (0.01 = the training's "
                        "rigid); one value, or four (FR FL RR RL) for uneven ground")
    p.add_argument("--action-delay-ms", type=float, metavar="MS",
                   help="tour: fixed command delay, ms, a multiple of the physics step (5 ms)")
    p.add_argument("--floor-friction", type=float, metavar="MU",
                   help="tour: the foot-floor sliding friction (the foot geoms', as training's "
                        "friction randomization; nominal 1)")
    p.add_argument("--course", help="instead of the flat tour, drive along an evaluation course: "
                   "configs/courses/<name>.yaml (gauntlet, gauntlet_graded, ...) or a YAML path")
    p.add_argument("--ladder", help="with a ladders course: which ladder")
    p.add_argument("--speed", type=float,
                   help="with --course: travel speed, m/s (default: the course's controller.speed)")
    args = p.parse_args(argv)
    if args.foot_timeconst is not None:
        if len(args.foot_timeconst) not in (1, 4):
            p.error("--foot-timeconst takes one value or four (FR FL RR RL)")
        args.foot_timeconst = (args.foot_timeconst[0] if len(args.foot_timeconst) == 1
                               else list(args.foot_timeconst))
    if (args.run_dir is None) == (args.release is None):
        p.error("give a run directory or --release DIR (one of them)")
    if (args.ladder or args.speed is not None) and not args.course:
        p.error("--ladder and --speed go with --course")
    if args.action_delay_ms is not None and args.course:
        p.error("--action-delay-ms goes with the tour, not --course")
    if args.floor_friction is not None:
        if args.course:
            p.error("--floor-friction goes with the tour, not --course (a course sets its own "
                    "friction per section)")
        if not args.floor_friction > 0:
            p.error("--floor-friction must be positive")
    course = course_label = None
    if args.course and not args.check_obs:
        try:
            course, course_label = load_course_arg(args.course, args.ladder)
        except (ValueError, FileNotFoundError, KeyError) as e:
            p.error(str(e))

    import mujoco

    from quadruped_rl.deploy import export
    from quadruped_rl.envs.backends.mujoco_cpu import check_observations
    from quadruped_rl.robots import robot_from_dict

    inputs = load_inputs(args)
    spec, config = inputs["spec"], inputs["config"]
    if args.robot_config is not None:
        from quadruped_rl.utils.config import load_config, load_group

        rc = args.robot_config
        policy_robot = config["robot"]
        config["robot"] = load_config(rc.resolve()) if rc.exists() else load_group("robots", str(rc))
        try:
            config["robot"] = keep_policy_pose(config["robot"], policy_robot, spec)
        except ValueError as e:
            p.error(str(e))
    robot = robot_from_dict(config["robot"])
    delay_substeps = 0
    if args.action_delay_ms is not None:
        try:
            delay_substeps = delay_ms_to_substeps(args.action_delay_ms,
                                                  float(config["task"]["sim"]["physics_dt"]))
        except ValueError as e:
            p.error(str(e))
    tour = TOURS[args.tour]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = ("_check_obs" if args.check_obs else
              "" if course is None else "_" + course_label.replace("/", "_"))
    out = args.out or inputs["out_root"] / (stamp + suffix)
    out.mkdir(parents=True, exist_ok=True)

    check = None
    if not args.no_check_obs:
        print("Observation self-check (training env on the CPU vs deployment builder) ...", flush=True)
        check = check_observations(robot, config["task"], spec, n_states=args.obs_states)
        worst = max(check["per_term"], key=check["per_term"].get)
        print(f"  {'PASS' if check['ok'] else 'FAIL'}: max |diff| {check['max_abs_diff']:.2e} "
              f"over {check['n_states']} states (worst term {worst}); tol {check['tol']:g}")
        for name, d in check["per_term"].items():
            print(f"    {name:<20} {d:.2e}")
    check_text = ("skipped" if check is None else
                  f"{'PASS' if check['ok'] else 'FAIL'}, max |diff| {check['max_abs_diff']:.2e} "
                  f"over {check['n_states']} states (tol {check['tol']:g})")
    if args.check_obs:
        (out / "check_obs.json").write_text(json.dumps(check, indent=2))
        print(f"Wrote {out / 'check_obs.json'}")
        return 0 if check["ok"] else 1
    if course is not None:
        return course_main(inputs, course, course_label, args.speed, out, check, check_text, stamp)

    print(f"Tour '{args.tour}' in plain MuJoCo ({sum(t[0] for t in tour):.0f} s"
          + ("" if args.foot_timeconst is None else f", foot timeconst {_fmt_tc(args.foot_timeconst)} s")
          + ("" if args.floor_friction is None else f", floor friction {args.floor_friction:g}")
          + ") ...", flush=True)
    if delay_substeps:
        print(f"  command delay {args.action_delay_ms:g} ms = {delay_substeps} physics steps", flush=True)
    result = run_tour(inputs, tour=tour, foot_timeconst=args.foot_timeconst,
                      delay_substeps=delay_substeps, floor_friction=args.floor_friction)
    segments = result["segments"]
    onnx_vs_torch = None
    if inputs["checkpoint"] is not None:
        try:
            v = export.verify(inputs["onnx"], inputs["checkpoint"], obs=result["obs"], n=200,
                              config=config)
            onnx_vs_torch = f"max |diff| {v['max_abs_diff_real']:.2e} on {v['n_real']} observations"
        except export.ExportError as e:
            onnx_vs_torch = f"FAIL: {e}"
    falls = sum(s["falls"] for s in segments)
    trips = sum(len(s["trips"]) for s in segments)
    rating = segments[0]["knee_continuous_rating"] if segments else None
    meta = {"label": inputs["label"], "onnx": str(inputs["onnx"]),
            "checkpoint": None if inputs["checkpoint"] is None else str(inputs["checkpoint"]),
            "robot": robot.name, "mujoco": mujoco.__version__,
            "robot_config": None if args.robot_config is None else str(args.robot_config),
            "tour": args.tour, "foot_timeconst": args.foot_timeconst,
            "action_delay_ms": args.action_delay_ms or 0.0, "action_delay_substeps": delay_substeps,
            "floor_friction": result["floor_friction"],
            "floor_friction_nominal": result["floor_friction_nominal"],
            "floor_friction_set": args.floor_friction is not None,
            "trunk_mass_add": robot.trunk_mass_add, "trunk_com_dx": robot.trunk_com_dx,
            "control_hz": spec["timing"]["control_hz"], "physics_dt": spec["timing"]["physics_dt"],
            "actuator": robot.actuator.model, "power_limit_w": robot.actuator.power_limit_w,
            "check_obs": check_text,
            "onnx_vs_torch": onnx_vs_torch, "falls": falls, "trips": trips,
            "overruns": result["overruns"], "knee_rating": rating,
            "mean_compute_ms": result["mean_compute_ms"], "stamp": stamp,
            "source": spec["source"]}
    text = format_summary(meta, segments)
    (out / "summary.txt").write_text(text)
    (out / "summary.json").write_text(json.dumps(
        {"meta": meta, "segments": segments,
         "check_obs": None if check is None else {k: v for k, v in check.items() if k != "samples"}},
        indent=2))
    print()
    print(text)
    print(f"Wrote {out / 'summary.txt'} and summary.json")
    failed = (falls > 0 or trips > 0 or (check is not None and not check["ok"])
              or (onnx_vs_torch or "").startswith("FAIL"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
