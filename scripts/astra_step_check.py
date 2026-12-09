"""Step check and static hip probe for an Astra SuperMimic checkpoint (simulation only).

Plays every clip of the library from its first frame, one environment per clip and seed, and reports
per clip: survival, maximum foot lift of the robot and of the reference, trunk displacement and yaw
against the clip, maximum |hip| per leg, peak torque and peak joint speed. Then the static probe: a
perfect stand at the hold-still pose, zero velocities, hold-still goal; |hip action| must be < 2 deg.

    conda activate astra-sm
    python scripts/astra_step_check.py outputs/supermimic/motion_tracking/astra_v2_s0/ckpt_0016000.pt
    # robot-side protocol: randomization and observation noise on, 20 ms delay, 10 seeds
    python scripts/astra_step_check.py <ckpt> --dr --delay-substeps 4 --seeds 10

Writes eval_per_clip.csv (and step_check.txt) next to the checkpoint unless --out is given.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SM = ROOT / "third_party" / "supermimic"
sys.path.insert(0, str(SM / "src"))

LEGS = ("FR", "FL", "RR", "RL")


def yaw_of(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(np.asarray(q_wxyz, dtype=np.float64), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def reference_foot_lift(xml: str, npz: str, foot_geoms: list[str]) -> np.ndarray:
    """Per-foot maximum height of the foot sphere's bottom above z = 0 over the clip, by forward
    kinematics of the clip's root pose and joint angles (m), shape (4,)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    z = np.load(npz)
    names = [str(n) for n in z["joint_names"]]
    adr = [m.joint(n).qposadr[0] for n in names]
    gid = [m.geom(g).id for g in foot_geoms]
    out = np.full(len(gid), -np.inf)
    for t in range(z["joint_pos"].shape[0]):
        d.qpos[:3] = z["body_pos_w"][t, 0]
        d.qpos[3:7] = z["body_quat_w"][t, 0]
        d.qpos[adr] = z["joint_pos"][t]
        mujoco.mj_kinematics(m, d)
        h = np.array([d.geom_xpos[g][2] - m.geom_size[g][0] for g in gid])
        out = np.maximum(out, h)
    return out


@__import__("torch").no_grad()
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--npz-dir", type=Path, default=SM / "data" / "npz" / "astra")
    p.add_argument("--pattern", default=r".*\.npz", help="regex on clip file names (default: all)")
    p.add_argument("--seeds", type=int, default=1, help="environments per clip")
    p.add_argument("--dr", action="store_true", help="domain randomization, observation and reset noise on")
    p.add_argument("--clean-start", action="store_true", help="with --dr: no reset noise (start exactly on the clip)")
    p.add_argument("--delay-substeps", type=int, default=None, help="pin the command lag (5 ms steps); needs --dr")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, default=None, help="output directory (default: next to the checkpoint)")
    a = p.parse_args(argv)

    import torch

    from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env
    from supermimic.eval.benchmark import load_policy_from_checkpoint
    from supermimic.robots import get_robot_spec

    files = sorted(str(f) for f in a.npz_dir.glob("*.npz") if re.fullmatch(a.pattern, f.name))
    if not files:
        print(f"no clips in {a.npz_dir} matching {a.pattern}")
        return 1
    policy, cfg = load_policy_from_checkpoint(a.checkpoint, a.device)
    robot_name = cfg.get("robot", "astra")
    spec = get_robot_spec(robot_name)
    out_dir = a.out or a.checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = a.checkpoint.stem + ("_dr" if a.dr else "") + ("_clean" if a.dr and a.clean_start else "")

    n_clips = len(files)
    num_envs = n_clips * a.seeds
    env = make_env(SuperMimicEnvCfgArgs(
        npz_files=files, robot=robot_name, num_envs=num_envs, future_frames=cfg["env"]["future_frames"],
        episode_length_s=1.0e5, action_noise_std=0.0, obs_noise=a.dr, reset_noise=a.dr and not a.clean_start, domain_randomization=a.dr,
        sampling_mode="start", record_transitions=False, seed=0, anchor_obs=cfg["env"].get("anchor_obs", False),
    ), device=a.device)
    results = []
    try:
        cmd = env.command_manager.get_term("motion")
        lib = cmd.library
        robot = env.scene["robot"]
        mj = env.sim.mj_model
        import mujoco

        jn = list(robot.joint_names)
        hip = [jn.index(f"{leg}_hip_joint") for leg in LEGS]
        names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(mj.ngeom)]
        # scene names carry the entity prefix ("robot/FR_foot_collision"); the bare MJCF names are kept for FK
        gid = [next(i for i, n in enumerate(names) if n.split("/")[-1] == f"{leg}_foot_collision") for leg in LEGS]
        foot_geoms = [f"{leg}_foot_collision" for leg in LEGS]
        foot_gid = torch.tensor(gid, dtype=torch.long, device=a.device)
        foot_r = torch.tensor([float(mj.geom_size[g][0]) for g in gid], device=a.device)
        ctrl = torch.cat([act.global_ctrl_ids for act in robot.actuators])
        q0 = robot.data.default_joint_pos[0]
        scale = spec.action_scale
        scale_t = torch.tensor([float(next(v for k, v in scale.items() if re.fullmatch(k, n))) for n in jn], device=a.device) \
            if isinstance(scale, dict) else torch.full((len(jn),), float(scale), device=a.device)

        clip_of_env = torch.arange(num_envs, device=a.device) % n_clips
        cmd.forced_frame[:] = lib.clip_start[clip_of_env]
        obs, _ = env.reset()
        if a.delay_substeps is not None:
            lags = torch.full((num_envs,), int(a.delay_substeps), dtype=torch.long, device=a.device)
            for act in robot.actuators:
                if getattr(act, "_delay_buffer", None) is not None:
                    act.set_lags(lags, torch.arange(num_envs, device=a.device))
        start_pos = robot.data.root_link_pos_w[:, :3].clone()
        start_yaw = torch.tensor(yaw_of(robot.data.root_link_quat_w.cpu().numpy()), device=a.device)
        alive = torch.ones(num_envs, dtype=torch.bool, device=a.device)
        failed = torch.zeros_like(alive)
        steps = torch.zeros(num_envs, dtype=torch.long, device=a.device)
        lift = torch.full((num_envs, len(foot_geoms)), -1.0, device=a.device)
        max_hip = torch.zeros(num_envs, 4, device=a.device)
        peak_tau = torch.zeros(num_envs, device=a.device)
        peak_w = torch.zeros(num_envs, device=a.device)
        # The first SETTLE steps (0.5 s) are the response to the start (reset noise, the drop onto the ground):
        # also report lift and torque after them, and the share of steps above 25 N m.
        SETTLE = 25
        lift_late = torch.full_like(lift, -1.0)
        peak_tau_late = torch.zeros(num_envs, device=a.device)
        over25 = torch.zeros(num_envs, device=a.device)
        late_steps = torch.zeros(num_envs, device=a.device)
        end_pos = start_pos.clone()
        end_quat = robot.data.root_link_quat_w.clone()
        # Robot side's marks (9 Dec): thigh / knee error against the clip, rear-knee torque, trunk pitch, and the
        # pose over the last second (on chained clips: back at the hold pose after the motion ends).
        refs = [np.load(f)["joint_pos"] for f in files]
        Lmax = max(len(r) for r in refs)
        ref_q = torch.zeros(n_clips, Lmax, len(jn), device=a.device)
        for i, r in enumerate(refs):
            ref_q[i, :len(r)] = torch.as_tensor(r, dtype=torch.float32)
            ref_q[i, len(r):] = torch.as_tensor(r[-1], dtype=torch.float32)
        clip_len = torch.tensor([len(r) for r in refs], device=a.device)[clip_of_env]
        tk = [jn.index(f"{leg}_{j}_joint") for leg in LEGS for j in ("thigh", "calf")]
        act_joint = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, int(mj.actuator_trnid[c, 0])).split("/")[-1] for c in ctrl.tolist()]
        rear_knee = torch.tensor([act_joint.index(f"{leg}_calf_joint") for leg in ("RR", "RL")], device=a.device)
        err_tk = torch.zeros(num_envs, device=a.device)          # max |q - q_ref| over thighs and knees, after 0.5 s
        last_err = torch.zeros(num_envs, len(tk), device=a.device)  # running mean |q - q_ref| over the last 50 steps
        last_n = torch.zeros(num_envs, device=a.device)
        max_pitch = torch.zeros(num_envs, device=a.device)
        last_pitch = torch.zeros(num_envs, device=a.device)
        rk_hist: list[torch.Tensor] = []
        rk_mask: list[torch.Tensor] = []
        while alive.any():
            act = policy(obs["policy"], obs["goal"])
            obs, _, term, tout, _ = env.step(act)
            # quantities of the step just taken (before any auto-reset is visible below, the done envs are frozen)
            done = (term | tout) & alive
            live = alive & ~done
            h = env.sim.data.geom_xpos[:, foot_gid, 2] - foot_r
            lift = torch.where(live[:, None], torch.maximum(lift, h), lift)
            max_hip = torch.where(live[:, None], torch.maximum(max_hip, robot.data.joint_pos[:, hip].abs()), max_hip)
            peak_tau = torch.where(live, torch.maximum(peak_tau, env.sim.data.actuator_force[:, ctrl].abs().amax(-1)), peak_tau)
            peak_w = torch.where(live, torch.maximum(peak_w, robot.data.joint_vel.abs().amax(-1)), peak_w)
            late = live & (steps >= SETTLE)
            tau_now = env.sim.data.actuator_force[:, ctrl].abs().amax(-1)
            lift_late = torch.where(late[:, None], torch.maximum(lift_late, h), lift_late)
            peak_tau_late = torch.where(late, torch.maximum(peak_tau_late, tau_now), peak_tau_late)
            over25 += (late & (tau_now > 25.0)).float()
            late_steps += late.float()
            fr = torch.clamp(steps + 1, max=clip_len - 1)
            e_tk = (robot.data.joint_pos[:, tk] - ref_q[clip_of_env, fr][:, tk]).abs()
            err_tk = torch.where(late, torch.maximum(err_tk, e_tk.amax(-1)), err_tk)
            in_last = live & (steps + 1 >= clip_len - 50)
            last_err += torch.where(in_last[:, None], e_tk, torch.zeros_like(e_tk))
            last_n += in_last.float()
            g = robot.data.projected_gravity_b
            pitch = torch.asin(torch.clamp(g[:, 0], -1, 1)).abs()
            max_pitch = torch.where(late, torch.maximum(max_pitch, pitch), max_pitch)
            last_pitch = torch.where(in_last, torch.maximum(last_pitch, pitch), last_pitch)
            rk_hist.append(env.sim.data.actuator_force[:, ctrl][:, rear_knee].abs().amax(-1))
            rk_mask.append(late.clone())
            end_pos = torch.where(live[:, None], robot.data.root_link_pos_w[:, :3], end_pos)
            end_quat = torch.where(live[:, None], robot.data.root_link_quat_w, end_quat)
            steps += live.long()
            failed |= term & alive
            alive &= ~done

        # Static probe: perfect stand at the hold-still pose, zero velocities, hold goal.
        hold = [i for i, c in enumerate(lib.clips) if "hold" in c.name]
        probe = None
        if hold:
            ids = (clip_of_env == hold[0]).nonzero().squeeze(-1)[:1]
            cmd.forced_frame[:] = lib.clip_start[hold[0]]
            obs_p, _ = env.reset()  # the reset observation: history filled at the clip's first frame
            act_p = policy(obs_p["policy"], obs_p["goal"])[ids]
            probe = (act_p[0, hip] * scale_t[hip]).abs().rad2deg().cpu().numpy()

        rk = torch.stack(rk_hist, 1).cpu().numpy()
        rkm = torch.stack(rk_mask, 1).cpu().numpy()
        err_tk_np = err_tk.rad2deg().cpu().numpy()
        last_np = (last_err / last_n.clamp(min=1)[:, None]).rad2deg().cpu().numpy()
        pitch_np, lpitch_np = max_pitch.rad2deg().cpu().numpy(), last_pitch.rad2deg().cpu().numpy()
        dpos = (end_pos - start_pos)[:, :2].cpu().numpy()
        dyaw = wrap(yaw_of(end_quat.cpu().numpy()) - start_yaw.cpu().numpy())
        lift_np, hip_np = lift.cpu().numpy(), max_hip.rad2deg().cpu().numpy()
        lift_late_np, tau_late_np = lift_late.cpu().numpy(), peak_tau_late.cpu().numpy()
        over_np, late_np = over25.cpu().numpy(), late_steps.cpu().numpy()
        for ci, f in enumerate(files):
            e = np.arange(ci, num_envs, n_clips)
            z = np.load(f)
            L = int(z["joint_pos"].shape[0])
            n_ok = int((~failed[e]).sum())
            ref_lift = reference_foot_lift(str(spec_xml(robot_name)), f, foot_geoms) if foot_geoms else np.zeros(4)
            # the reference displacement and yaw over the frames the robot actually played (median env)
            k = int(min(int(steps[e].float().median()), L - 1))
            r0, r1 = z["body_pos_w"][0, 0], z["body_pos_w"][k, 0]
            ry = float(wrap(yaw_of(z["body_quat_w"][k, 0]) - yaw_of(z["body_quat_w"][0, 0])))
            results.append(dict(
                clip=Path(f).stem, seeds=len(e), survival=n_ok / len(e), frames=L,
                foot_lift_mm=1000 * float(np.median(lift_np[e].mean(-1))), ref_foot_lift_mm=1000 * float(ref_lift.mean()),
                disp_m=float(np.median(np.linalg.norm(dpos[e], axis=-1))), ref_disp_m=float(np.linalg.norm(r1[:2] - r0[:2])),
                yaw_deg=float(np.degrees(np.median(dyaw[e]))), ref_yaw_deg=float(np.degrees(ry)),
                **{f"max_hip_{leg}_deg": float(hip_np[e, i].max()) for i, leg in enumerate(LEGS)},
                peak_torque_nm=float(peak_tau[e].max()), peak_speed_rad_s=float(peak_w[e].max()),
                foot_lift_after_0p5s_mm=1000 * float(np.median(lift_late_np[e].mean(-1))),
                peak_torque_after_0p5s_nm=float(tau_late_np[e].max()),
                steps_over_25nm_after_0p5s=int(over_np[e].sum()), steps_after_0p5s=int(late_np[e].sum()),
                max_thigh_knee_err_after_0p5s_deg=float(np.median(err_tk_np[e])),
                last_1s_thigh_err_deg=float(np.median(last_np[e][:, 0::2].max(-1))),
                last_1s_knee_err_deg=float(np.median(last_np[e][:, 1::2].max(-1))),
                last_1s_max_pitch_deg=float(np.median(lpitch_np[e])),
                max_pitch_after_0p5s_deg=float(np.median(pitch_np[e])),
                rear_knee_peak_nm=float(rk[e][rkm[e]].max()) if rkm[e].any() else 0.0,
                rear_knee_p99_nm=float(np.percentile(rk[e][rkm[e]], 99)) if rkm[e].any() else 0.0,
            ))
    finally:
        env.close()

    csv_path = out_dir / f"eval_per_clip_{tag}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        for r in results:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

    lines = [f"{a.checkpoint} | {n_clips} clips x {a.seeds} seeds | DR {'on' if a.dr else 'off'}"
             + (f", delay {a.delay_substeps * spec.sim.timestep * 1000:.0f} ms" if a.delay_substeps is not None else "")
             + (", clean start" if a.dr and a.clean_start else "")]
    trot = [r for r in results if "hold" not in r["clip"]]
    holdr = [r for r in results if "hold" in r["clip"]]
    chains = [r for r in trot if "chain" in r["clip"]]
    trot = [r for r in trot if "chain" not in r["clip"]]
    if trot:
        lift = np.array([r["foot_lift_mm"] for r in trot]); rlift = np.array([r["ref_foot_lift_mm"] for r in trot])
        moving = [r for r in trot if r["ref_disp_m"] > 0.1]
        ratio = np.array([r["disp_m"] / r["ref_disp_m"] for r in moving]) if moving else np.array([np.nan])
        turning = [r for r in trot if abs(r["ref_yaw_deg"]) > 20]
        yratio = np.array([r["yaw_deg"] / r["ref_yaw_deg"] for r in turning]) if turning else np.array([np.nan])
        hipmax = max(max(r[f"max_hip_{leg}_deg"] for leg in LEGS) for r in trot)
        lines += [
            f"trot clips: survival {np.mean([r['survival'] for r in trot]):.3f}",
            f"  foot lift (mean over feet, median over clips): robot {np.median(lift):.1f} mm, reference {np.median(rlift):.1f} mm",
            f"  trunk travel / clip travel (clips moving > 0.1 m, n={len(moving)}): median {np.nanmedian(ratio):.2f}",
            f"  turn / clip turn (clips turning > 20 deg, n={len(turning)}): median {np.nanmedian(yratio):.2f}",
            f"  max |hip| {hipmax:.1f} deg (<= 22), peak torque {max(r['peak_torque_nm'] for r in trot):.1f} N m (< 25)",
            f"  after the first 0.5 s: foot lift {np.median([r['foot_lift_after_0p5s_mm'] for r in trot]):.1f} mm, "
            f"peak torque {max(r['peak_torque_after_0p5s_nm'] for r in trot):.1f} N m, steps above 25 N m "
            f"{100 * sum(r['steps_over_25nm_after_0p5s'] for r in trot) / max(1, sum(r['steps_after_0p5s'] for r in trot)):.2f}%, "
            f"clips whose worst seed exceeds 25 N m {sum(r['peak_torque_after_0p5s_nm'] > 25 for r in trot)}/{len(trot)}",
            f"STEP CHECK (lift > 15 mm and travel ratio > 0.5): {'PASS' if np.median(lift) > 15 and np.nanmedian(ratio) > 0.5 else 'FAIL'}",
        ]
    if trot:
        tm = [r for r in trot if "_gira_" in r["clip"] or "_avanti_" in r["clip"]]
        if tm:
            rkp = np.array([r["rear_knee_peak_nm"] for r in tm]); rk99 = np.array([r["rear_knee_p99_nm"] for r in tm])
            pit = np.array([r["max_pitch_after_0p5s_deg"] for r in tm])
            ok = rkp.max() <= 27 and rk99.max() <= 22 and pit.max() <= 6
            lines.append(f"turn / forward clips (n={len(tm)}, after 0.5 s): rear knee peak {rkp.max():.1f} N m (<= 27), "
                         f"p99 worst clip {rk99.max():.1f} N m (<= 22), |pitch| median {np.median(pit):.1f} worst {pit.max():.1f} deg (<= 6): "
                         f"{'PASS' if ok else 'FAIL'}")
        lines.append(f"  thigh / knee error after 0.5 s (max over the clip): median {np.median([r['max_thigh_knee_err_after_0p5s_deg'] for r in trot]):.1f} deg")
    if chains:
        th = np.array([r["last_1s_thigh_err_deg"] for r in chains]); kn = np.array([r["last_1s_knee_err_deg"] for r in chains])
        lp = np.array([r["last_1s_max_pitch_deg"] for r in chains]); sv = np.mean([r["survival"] for r in chains])
        ok = sv == 1 and max(th.max(), kn.max()) <= 5 and lp.max() < 3
        lines.append(f"chains hold->turn->hold->walk->hold (n={len(chains)}): survival {sv:.3f}; last 1 s (back at hold) worst leg "
                     f"thigh err median {np.median(th):.1f} worst {th.max():.1f}, knee median {np.median(kn):.1f} worst {kn.max():.1f} deg (<= 5), "
                     f"|pitch| worst {lp.max():.1f} deg (< 3): {'PASS' if ok else 'FAIL'}")
    for r in holdr:
        lines.append(f"hold-still pose, last 1 s, worst leg: thigh err {r['last_1s_thigh_err_deg']:.1f} deg, knee err {r['last_1s_knee_err_deg']:.1f} deg (<= 10): "
                     f"{'PASS' if max(r['last_1s_thigh_err_deg'], r['last_1s_knee_err_deg']) <= 10 else 'FAIL'}")
    for r in holdr:
        hipm = max(r[f"max_hip_{leg}_deg"] for leg in LEGS)
        lines.append(f"hold-still: survival {r['survival']:.2f}, foot lift {r['foot_lift_mm']:.1f} mm (< 10), max |hip| {hipm:.1f} deg (< 8): "
                     f"{'PASS' if r['foot_lift_mm'] < 10 and hipm < 8 and r['survival'] == 1 else 'FAIL'}"
                     f"; after the first 0.5 s: foot lift {r['foot_lift_after_0p5s_mm']:.1f} mm, peak torque {r['peak_torque_after_0p5s_nm']:.1f} N m")
    if probe is not None:
        lines.append("STATIC PROBE |hip action| deg " + " ".join(f"{leg} {v:.2f}" for leg, v in zip(LEGS, probe))
                     + f": {'PASS' if probe.max() < 2 else 'FAIL'} (< 2)")
    lines.append(f"per clip: {csv_path}")
    text = "\n".join(lines)
    print(text)
    (out_dir / f"step_check_{tag}.txt").write_text(text + "\n")
    return 0


def spec_xml(robot: str) -> Path:
    import importlib

    return Path(importlib.import_module(f"supermimic.robots.{robot}").XML)


if __name__ == "__main__":
    raise SystemExit(main())
