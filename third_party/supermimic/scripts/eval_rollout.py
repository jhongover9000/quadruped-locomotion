"""Closed-loop rollout screen of a checkpoint, the way the Astra team judges it before hardware.

DR on (friction, contact softness, encoder bias, CoM), a fixed action delay, observation noise on;
no reset kick and no action noise, so every episode starts still at the clip's first frame. One env
per seed. Per clip: falls, actual hip angle range (deg), max foot clearance per leg above the ground
(mm, after the first ``--skip-s``), max tilt (deg), peak simulated actuator force (N m, sampled at the
control rate: the last physics substep of each step), and root travel against the clip's.

  python scripts/eval_rollout.py --ckpt <ckpt.pt> --npz <clip.npz> ... --out eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

HIP = [0, 3, 6, 9]
LEGS = ["FR", "FL", "RR", "RL"]


def _recovery(rec_frame: torch.Tensor, end_ok: torch.Tensor, meta: dict, fps: float = 50.0) -> dict:
    """Seconds from the clip's last frame to the first control step in the hold pose (inf = never), per env."""
    t = torch.where(rec_frame >= 0, (rec_frame - meta["clip_end"]).float() / fps, torch.full_like(rec_frame, float("inf"), dtype=torch.float))
    return dict(
        recover_s_median=float(t.median()), recover_s_max=float(t.max()),
        recovered_within_2s_frac=float((t <= 2.0).float().mean()),
        in_hold_pose_at_end_frac=float(end_ok.float().mean()),
    )


@torch.no_grad()
def eval_clip(policy, npz, n_envs: int, delay_substeps: int, device: str, robot: str = "astra", skip_steps: int = 25, dr: bool = True) -> dict:
    import mujoco

    import supermimic.robots as R
    from supermimic.envs import SuperMimicEnvCfgArgs, make_env
    from supermimic.robots import get_robot_spec

    spec = get_robot_spec(robot)
    R._CACHE[robot] = replace(spec, dr=replace(spec.dr, action_delay_substeps=(delay_substeps, delay_substeps)))
    try:
        env = make_env(SuperMimicEnvCfgArgs(
            npz_files=[str(npz)], robot=robot, num_envs=n_envs, future_frames=10, episode_length_s=1.0e5,
            action_noise_std=0.0, obs_noise=dr, reset_noise=False, domain_randomization=dr,
            sampling_mode="start", record_transitions=False, seed=0,
        ), device=device)
    finally:
        R._CACHE.pop(robot, None)

    try:
        cmd = env.command_manager.get_term("motion")
        lib = cmd.library
        ent = env.scene["robot"]
        ids, names = ent.find_geoms(r"^(FR|FL|RR|RL)_foot_collision$")
        foot_ids = [ids[names.index(f"{leg}_foot_collision")] for leg in LEGS]
        mjm = mujoco.MjModel.from_xml_path(str(spec.xml_path))
        foot_r = float(mjm.geom_size[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "FR_foot_collision"), 0])

        cmd.forced_frame[:] = lib.clip_start[0]
        obs, _ = env.reset()
        cmd.forced_frame[:] = lib.clip_start[0]
        d = ent.data
        root0, ref0 = d.root_link_pos_w[:, :2].clone(), cmd.root_pos_w[:, :2].clone()

        n = n_envs
        alive = torch.ones(n, dtype=torch.bool, device=device)
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        hip_min = torch.full((n, 4), 1e9, device=device)
        hip_max = torch.full((n, 4), -1e9, device=device)
        foot_max = torch.full((n, 4), -1e9, device=device)
        tilt_max = torch.zeros(n, device=device)
        tau_max = torch.zeros(n, 12, device=device)
        root_end, ref_end = root0.clone(), ref0.clone()
        steps = torch.zeros(n, device=device)
        over_run = torch.zeros(n, 12, device=device)  # current run of control steps with |force| > 27 N m
        over_max = torch.zeros(n, 12, device=device)
        force_samples = []
        knee_samples = []  # rear knees (RR_calf, RL_calf)
        qerr_max = torch.zeros(n, 12, device=device)  # |q - clip q| per joint
        qd_max = torch.zeros(n, 12, device=device)  # peak |joint speed|, robot and clip (swing overshoot / kick-out)
        qd_ref_max = torch.zeros(n, 12, device=device)
        pitch_max = torch.zeros(n, device=device)
        # foot slip: horizontal motion of a foot while it is on the ground (centre within 3 mm of resting height)
        foot_xy_prev = d.geom_pos_w[:, foot_ids, :2].clone()
        foot_low_prev = torch.ones(n, 4, dtype=torch.bool, device=device)
        slip_m = torch.zeros(n, 4, device=device)
        sink_samples = []  # mm the foot sphere is below the ground, sampled whenever it is in contact
        pitch_sum = torch.zeros(n, device=device)  # signed, + = nose down (for the mean lean)
        pitch_n = torch.zeros(n, device=device)
        REAR_KNEE = [8, 11]
        # <clip>_then_hold.npz (scripts/data/then_hold_clips.py): time to get back to the hold pose after the clip ends
        meta_p = Path(npz).with_suffix(".json")
        hold_meta = json.loads(meta_p.read_text()) if meta_p.exists() else None
        rec_frame = torch.full((n,), -1, dtype=torch.long, device=device)
        end_ok = torch.zeros(n, dtype=torch.bool, device=device)
        end_err = torch.zeros(n, device=device)  # worst joint error (deg) and |pitch| at the last control step
        end_pitch = torch.zeros(n, device=device)
        clip_start = int(lib.clip_start[0])

        def _yaw(q):  # wxyz
            return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))

        def _wrap(a):
            return torch.atan2(torch.sin(a), torch.cos(a))

        yaw_prev, ref_yaw_prev = _yaw(d.root_link_quat_w), _yaw(cmd.body_quat_w[:, 0])
        yaw_acc, ref_yaw_acc = torch.zeros(n, device=device), torch.zeros(n, device=device)

        while alive.any():
            obs, _, term, tout, _ = env.step(policy(obs["policy"], obs["goal"]))
            done = (term | tout) & alive
            upd = alive & ~done & (steps >= skip_steps)
            steps += (alive & ~done).float()
            m = upd.unsqueeze(-1)
            hip = d.joint_pos[:, HIP] * 180 / math.pi
            g = d.projected_gravity_b
            tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
            hip_min = torch.where(m, torch.minimum(hip_min, hip), hip_min)
            hip_max = torch.where(m, torch.maximum(hip_max, hip), hip_max)
            foot_max = torch.where(m, torch.maximum(foot_max, d.geom_pos_w[:, foot_ids, 2]), foot_max)
            pen = (foot_r - d.geom_pos_w[:, foot_ids, 2]) * 1000
            if upd.any():
                sink_samples.append(pen[upd][pen[upd] > 0])
            fxy = d.geom_pos_w[:, foot_ids, :2]
            low = d.geom_pos_w[:, foot_ids, 2] < foot_r + 0.003
            step_xy = (fxy - foot_xy_prev).norm(dim=-1)
            slip_m = torch.where(m & low & foot_low_prev & (step_xy < 0.05), slip_m + step_xy, slip_m)
            foot_xy_prev, foot_low_prev = fxy.clone(), low
            f_abs = d.actuator_force.abs()
            tau_max = torch.where(m, torch.maximum(tau_max, f_abs), tau_max)
            over_run = torch.where(m & (f_abs > 27.0), over_run + 1, torch.zeros_like(over_run))
            over_max = torch.maximum(over_max, over_run)
            if upd.any():
                force_samples.append(f_abs[upd].flatten())
                knee_samples.append(f_abs[upd][:, REAR_KNEE].flatten())
            tilt_max = torch.where(upd, torch.maximum(tilt_max, tilt), tilt_max)
            qerr_max = torch.where(m, torch.maximum(qerr_max, (d.joint_pos - cmd.joint_pos).abs()), qerr_max)
            qd_max = torch.where(m, torch.maximum(qd_max, d.joint_vel.abs()), qd_max)
            qd_ref_max = torch.where(m, torch.maximum(qd_ref_max, cmd.joint_vel.abs()), qd_ref_max)
            pitch_signed = torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2]))  # trunk pitch from gravity in the body frame, + = nose down
            pitch = pitch_signed.abs()
            pitch_sum = torch.where(upd, pitch_sum + pitch_signed, pitch_sum)
            pitch_n += upd.float()
            pitch_max = torch.where(upd, torch.maximum(pitch_max, pitch), pitch_max)
            if hold_meta is not None:
                # hold pose = every joint within 5 deg of the hold goal and |pitch| < 3 deg (robot side, 9 Dec)
                err = torch.rad2deg((d.joint_pos - cmd.joint_pos).abs()).amax(-1)
                ok = (err <= 5.0) & (pitch < 3.0)
                end_err = torch.where(alive & ~done, err, end_err)
                end_pitch = torch.where(alive & ~done, pitch, end_pitch)
                in_hold = (cmd.frame - clip_start) >= hold_meta["hold_start"]
                live = alive & ~done
                rec_frame = torch.where((rec_frame < 0) & in_hold & ok & live, cmd.frame - clip_start, rec_frame)
                end_ok = torch.where(live, ok & in_hold, end_ok)
            root_end = torch.where(m, d.root_link_pos_w[:, :2], root_end)
            ref_end = torch.where(m, cmd.root_pos_w[:, :2], ref_end)
            y, ry = _yaw(d.root_link_quat_w), _yaw(cmd.body_quat_w[:, 0])
            live = alive & ~done  # unwrapped net heading change over the whole clip (skip window included)
            yaw_acc = torch.where(live, yaw_acc + _wrap(y - yaw_prev), yaw_acc)
            ref_yaw_acc = torch.where(live, ref_yaw_acc + _wrap(ry - ref_yaw_prev), ref_yaw_acc)
            yaw_prev, ref_yaw_prev = y, ry
            fell |= term & alive
            alive &= ~done

        lift = ((foot_max - foot_r).clamp(min=0) * 1000)
        return dict(
            clip=Path(npz).stem, frames=int(lib.clips[0].length), envs=n,
            falls=int(fell.sum()),
            hip_min_deg=hip_min.min(0).values.tolist(), hip_max_deg=hip_max.max(0).values.tolist(),
            max_abs_hip_deg=float(torch.maximum(hip_max.abs(), hip_min.abs()).max()),
            foot_lift_mm_max=lift.max(0).values.tolist(), foot_lift_mm_median=lift.median(0).values.tolist(),
            tilt_max_deg=float(tilt_max.max()),
            peak_actuator_force_Nm=float(tau_max.max()), peak_actuator_force_by_joint=tau_max.max(0).values.tolist(),
            p99_actuator_force_Nm=float(torch.quantile(torch.cat(force_samples), 0.99)) if force_samples else 0.0,
            max_over27_ms=float(over_max.max() * 20.0),  # longest continuous stretch any joint stays > 27 N m
            max_over27_ms_by_joint=(over_max.max(0).values * 20.0).tolist(),
            travel_m=float((root_end - root0).norm(dim=-1).median()), ref_travel_m=float((ref_end - ref0).norm(dim=-1).median()),
            yaw_deg=float(torch.rad2deg(yaw_acc).median()), ref_yaw_deg=float(torch.rad2deg(ref_yaw_acc).median()),
            joint_err_max_deg_by_joint=torch.rad2deg(qerr_max.max(0).values).tolist(),
            # distance each foot slides while on the ground, per leg (FR FL RR RL), median over envs
            stance_slip_m_by_foot=slip_m.median(0).values.tolist(),
            foot_sink_mm_median=float(torch.cat(sink_samples).median()) if sink_samples and torch.cat(sink_samples).numel() else 0.0,
            foot_sink_mm_p95=float(torch.quantile(torch.cat(sink_samples), 0.95)) if sink_samples and torch.cat(sink_samples).numel() else 0.0,
            # front thigh / knee (FR, FL): peak speed relative to the clip's peak (robot side measured 1.4-1.6 on T_mass_64k)
            front_speed_ratio=float((qd_max.median(0).values[[1, 2, 4, 5]] / qd_ref_max.max(0).values[[1, 2, 4, 5]].clamp(min=0.5)).max()),
            thigh_knee_err_max_deg=float(torch.rad2deg(qerr_max[:, [j for j in range(12) if j % 3 != 0]].max())),
            rear_knee_peak_Nm=float(tau_max[:, REAR_KNEE].max()),
            rear_knee_p99_Nm=float(torch.quantile(torch.cat(knee_samples), 0.99)) if knee_samples else 0.0,
            pitch_max_abs_deg=float(pitch_max.max()),
            pitch_mean_deg=float((pitch_sum / pitch_n.clamp(min=1)).mean()),  # signed lean over the episode, + = nose down
            **({} if hold_meta is None else dict(_recovery(rec_frame, end_ok, hold_meta),
                                                 hold_end_joint_err_deg=float(end_err.median()), hold_end_pitch_deg=float(end_pitch.median()))),
        )
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--npz", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--envs", type=int, default=10)
    p.add_argument("--delay-ms", type=float, default=20.0)
    p.add_argument("--skip-s", type=float, default=0.5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-dr", action="store_true", help="diagnostics: no domain randomisation and no observation noise")
    a = p.parse_args()

    from supermimic.eval.benchmark import load_policy_from_checkpoint

    policy, _ = load_policy_from_checkpoint(a.ckpt, device=a.device)
    policy.eval()
    res = []
    for npz in a.npz:
        r = eval_clip(policy, npz, a.envs, int(round(a.delay_ms / 5.0)), a.device, skip_steps=int(round(a.skip_s / 0.02)), dr=not a.no_dr)
        res.append(r)
        print(f"{r['clip'][:44]:44s} falls {r['falls']}/{r['envs']}  |hip| {r['max_abs_hip_deg']:5.1f}  "
              f"lift(mm) {[round(x) for x in r['foot_lift_mm_max']]}  tilt {r['tilt_max_deg']:4.1f}  "
              f"force {r['peak_actuator_force_Nm']:4.1f} p99 {r['p99_actuator_force_Nm']:4.1f} >27N {r['max_over27_ms']:.0f}ms  travel {r['travel_m']:.2f}/{r['ref_travel_m']:.2f} m  yaw {r['yaw_deg']:.0f}/{r['ref_yaw_deg']:.0f} deg  "
              f"qerr(thigh/knee) {r['thigh_knee_err_max_deg']:.1f}  rear knee {r['rear_knee_peak_Nm']:.1f} p99 {r['rear_knee_p99_Nm']:.1f}  pitch {r['pitch_max_abs_deg']:.1f} (mean {r['pitch_mean_deg']:+.1f})"
              + (f"  recover {r['recover_s_median']:.2f}s (<=2s {r['recovered_within_2s_frac']:.0%}, at end {r['in_hold_pose_at_end_frac']:.0%}; end err {r['hold_end_joint_err_deg']:.1f} pitch {r['hold_end_pitch_deg']:.1f})" if "recover_s_median" in r else ""),
              flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(ckpt=str(a.ckpt), delay_ms=a.delay_ms, envs=a.envs, results=res), indent=2))


if __name__ == "__main__":
    main()
