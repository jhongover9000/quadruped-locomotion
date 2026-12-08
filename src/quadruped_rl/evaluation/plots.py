"""Plots.

Rollout diagnostics (``plot_rollout``): one robot's commanded vs actual velocity, joint
angles, torques against their limits, actions, and a foot-contact gait diagram, with
schedule segments and falls marked. Written by scripts/record.py and scripts/replay.py, and
by scripts/course.py --plots / --replot (``plot_recording``: course sections as segments).

Comparison plots (learning curves, Pareto fronts, per-terrain success, torque spectra):
TODO(phase 5).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

LEG_COLORS = {"hip": "tab:blue", "thigh": "tab:orange", "calf": "tab:green"}


def _joint_color(name: str) -> str:
    for key, color in LEG_COLORS.items():
        if key in name:
            return color
    return "tab:gray"


def plot_rollout(rollout: dict, meta: dict, robot: int, path: Path,
                 window: tuple[float, float] | None = None) -> None:
    """``window`` (start_s, end_s): plot only that time span (clipped to the rollout), on
    the rollout's own time axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dt = meta["dt"]
    T_all = rollout["qpos"].shape[0]
    i0, i1 = 0, T_all
    if window is not None:
        i0 = int(np.clip(np.floor(window[0] / dt + 1e-9), 0, T_all - 1))
        i1 = int(np.clip(np.ceil(window[1] / dt - 1e-9), i0 + 1, T_all))
    t = np.arange(i0, i1) * dt
    names = meta["joint_names"]
    cmd, v, w = (rollout["command"][i0:i1, robot], rollout["base_lin_vel_b"][i0:i1, robot],
                 rollout["base_ang_vel_b"][i0:i1, robot])
    falls = (np.flatnonzero(rollout["fell"][i0:i1, robot]) + i0) * dt

    fig, axes = plt.subplots(7, 1, figsize=(14, 18), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.4, 1.4, 1.4, 0.8]})
    for ax, (label, c, a) in zip(axes[:3], [("vx [m/s]", cmd[:, 0], v[:, 0]),
                                             ("vy [m/s]", cmd[:, 1], v[:, 1]),
                                             ("wz [rad/s]", cmd[:, 2], w[:, 2])]):
        ax.plot(t, c, color="tab:blue", lw=1.5, label="command")
        ax.plot(t, a, color="tab:cyan", lw=1.0, label="actual")
        ax.set_ylabel(label)
    axes[0].legend(loc="upper right", fontsize=8)

    for j, name in enumerate(names):
        col = _joint_color(name)
        axes[3].plot(t, rollout["joint_pos"][i0:i1, robot, j], color=col, lw=0.7)
        axes[4].plot(t, rollout["torques"][i0:i1, robot, j], color=col, lw=0.7)
        axes[5].plot(t, rollout["actions"][i0:i1, robot, j], color=col, lw=0.7)
    axes[3].set_ylabel("joint angle [rad]")
    axes[4].set_ylabel("torque [N m]")
    axes[5].set_ylabel("action")
    for lim in {abs(x) for x in meta.get("torque_limits") or [] if x}:
        axes[4].axhline(lim, color="red", ls="--", lw=0.6)
        axes[4].axhline(-lim, color="red", ls="--", lw=0.6)
    handles = [plt.Line2D([], [], color=c, label=k) for k, c in LEG_COLORS.items()]
    axes[3].legend(handles=handles, loc="upper right", fontsize=8, ncol=3)
    if meta.get("torque_limits"):
        axes[4].text(0.005, 0.92, "red dashed: actuator torque limits", transform=axes[4].transAxes,
                     fontsize=8, color="red")

    contact = rollout["foot_contact"][i0:i1, robot].astype(bool)
    for k, foot in enumerate(meta["foot_names"]):
        on = contact[:, k]
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            axes[6].broken_barh([((i0 + s) * dt, (e - s) * dt)], (k - 0.4, 0.8), color="black")
    axes[6].set_yticks(range(len(meta["foot_names"])), meta["foot_names"])
    axes[6].set_ylabel("contact")
    axes[6].set_xlabel("time [s]")

    t0, t1 = i0 * dt, i1 * dt
    for seg in meta.get("segments") or []:
        if seg["start_s"] >= t1 or seg.get("end_s", t1) <= t0:
            continue                                  # outside the window
        if seg["start_s"] >= t0:
            for ax in axes:
                ax.axvline(seg["start_s"], color="gray", lw=0.6, ls=":")
        axes[0].text(max(seg["start_s"], t0) + 0.05, 1.02, seg["label"],
                     transform=axes[0].get_xaxis_transform(), fontsize=7, rotation=20, va="bottom")
    for f in falls:
        for ax in axes:
            ax.axvline(f, color="red", lw=1.0)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xlim(t0, t1)

    title = f"{meta.get('run_name', 'no policy')}  {meta.get('checkpoint_name', '')}  robot {robot}"
    if window is not None:
        title += f"   t = {t0:.1f} to {t1:.1f} s"
    if len(falls):
        title += f"   ({len(falls)} falls, red lines)"
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---- recordings of scripts/course.py ----------------------------------------------------
# A course recording (recordings/<run>/[<ladder>/]seed<k>/) has the same rollout.npz as one
# from record.py, but no command schedule ("segments": []) and, if saved before course.py
# stored them, no torque limits. These helpers fill both in for plot_rollout.

def model_torque_limits(model) -> list[float | None]:
    """Per actuator, its force limit (N m), or None where the actuator is not force limited."""
    return [float(model.actuator_forcerange[i, 1]) if model.actuator_forcelimited[i] else None
            for i in range(model.nu)]


def course_segments(rollout: dict, meta: dict, robot: int) -> list[dict]:
    """The gauntlet sections ``robot`` entered, as plot_rollout segments: one per section,
    starting when the base first reaches the section's start x. Only steps up to the robot's
    first fall count (the course scores nothing after it). [] without section data (beacon,
    or a recording from record.py)."""
    sections = meta.get("course_sections") or []
    if not sections:
        return []
    dt = float(meta["dt"])
    T = rollout["qpos"].shape[0]
    falls = np.flatnonzero(rollout["fell"][:, robot])
    stop = int(falls[0]) + 1 if falls.size else T
    x = rollout["qpos"][:stop, robot, 0].astype(float) - float(meta.get("course_x0", 0.0))
    starts = []
    for s in sections:
        hit = np.flatnonzero(x >= float(s["x0"]))
        if hit.size:
            starts.append((int(hit[0]) * dt, str(s["label"])))
    starts.sort()
    return [{"label": label, "start_s": a, "end_s": starts[k + 1][0] if k + 1 < len(starts) else T * dt}
            for k, (a, label) in enumerate(starts)]


def course_plot_meta(rollout: dict, meta: dict, robot: int,
                     torque_limits: list[float | None] | None = None) -> dict:
    """A copy of a recording's meta ready for plot_rollout(..., robot, ...): course
    recordings get their sections as segments; ``torque_limits`` fills in missing limits.
    A record.py recording (it has segments) keeps its own."""
    out = dict(meta)
    if not out.get("segments"):
        out["segments"] = course_segments(rollout, meta, robot)
    if not out.get("torque_limits") and torque_limits:
        out["torque_limits"] = list(torque_limits)
    return out


def _recording_torque_limits(rec_dir: Path) -> list[float | None] | None:
    """Torque limits from a recording's saved model, or None if it cannot be read."""
    import gzip
    import tempfile

    try:
        import mujoco

        with tempfile.TemporaryDirectory() as tmp:
            mjb = Path(tmp) / "model.mjb"
            with gzip.open(Path(rec_dir) / "model.mjb.gz", "rb") as src:
                mjb.write_bytes(src.read())
            return model_torque_limits(mujoco.MjModel.from_binary_path(str(mjb)))
    except Exception:  # noqa: BLE001 - no model or no mujoco: plot without limit lines
        return None


END_BEFORE_S, END_AFTER_S, END_DEFAULT_S = 5.0, 15.0, 20.0
MOVE_AFTER_S, END_MAX_S = 5.0, 40.0       # end plot: after the last movement; longest span
# Moving: the furthest x reached grows by more than MOVE_M within MOVE_S. A robot stuck at
# an edge still twitches its base forward by 2 to 4 cm now and then (O3_rigid gauntlet).
MOVE_M, MOVE_S = 0.05, 1.0


def last_movement_s(rollout: dict, meta: dict, robot: int) -> float | None:
    """When ``robot`` last made forward progress: the end of the last MOVE_S window over
    which the furthest x its base had reached rose by more than MOVE_M, up to its first
    fall. None if it never did."""
    dt = float(meta["dt"])
    falls = np.flatnonzero(rollout["fell"][:, robot])
    stop = int(falls[0]) + 1 if falls.size else rollout["qpos"].shape[0]
    x = np.maximum.accumulate(rollout["qpos"][:stop, robot, 0].astype(float))
    w = max(1, int(round(MOVE_S / dt)))
    if x.size <= w:
        return None
    moving = np.flatnonzero(x[w:] - x[:-w] > MOVE_M)
    return float((moving[-1] + w) * dt) if moving.size else None


def end_window(rollout: dict, meta: dict, robot: int) -> tuple[float, float]:
    """The time span of the "end" plot, the approach to where ``robot`` got stuck or fell:
    from END_BEFORE_S before it entered the last course section it reached to END_AFTER_S
    after, or MOVE_AFTER_S after its last forward movement if that is later, clipped to the
    recording; at most END_MAX_S long (the start moves later). Without section
    data: the last END_DEFAULT_S."""
    T_s = rollout["qpos"].shape[0] * float(meta["dt"])
    segs = course_segments(rollout, meta, robot)
    if not segs:
        return max(0.0, T_s - END_DEFAULT_S), T_s
    entry = segs[-1]["start_s"]
    moved = last_movement_s(rollout, meta, robot)
    end = min(T_s, max(entry + END_AFTER_S, (moved if moved is not None else 0.0) + MOVE_AFTER_S))
    return max(0.0, entry - END_BEFORE_S, end - END_MAX_S), end


def plot_recording(rec_dir: Path, robots: list[int],
                   window: tuple[float, float] | None = None) -> list[Path]:
    """Write plots_robot<r>.png (the whole rollout) and plots_robot<r>_end.png (cropped to
    ``window``, default ``end_window``) into a saved recording for each of ``robots``;
    returns the paths. Needs no simulator unless the meta lacks torque limits (then the
    saved model is read with mujoco for them, if it can be)."""
    import json

    rec_dir = Path(rec_dir)
    with np.load(rec_dir / "rollout.npz") as f:
        rollout = {k: f[k] for k in f.files}
    meta = json.loads((rec_dir / "meta.json").read_text())
    limits = None if meta.get("torque_limits") else _recording_torque_limits(rec_dir)
    N = rollout["qpos"].shape[1]
    paths = []
    for r in robots:
        if not 0 <= r < N:
            raise ValueError(f"robot {r} not in the recording (it has robots 0..{N - 1})")
        m = course_plot_meta(rollout, meta, r, limits)
        path, end = rec_dir / f"plots_robot{r}.png", rec_dir / f"plots_robot{r}_end.png"
        plot_rollout(rollout, m, r, path)
        plot_rollout(rollout, m, r, end, window=window or end_window(rollout, meta, r))
        paths += [path, end]
    return paths
