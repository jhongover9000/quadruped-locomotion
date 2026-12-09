"""Record SuperMimic rollouts on Astra clips for the browser viewer (scripts/astra_viewer_pack.py):

    python scripts/astra_record_rollouts.py <ckpt> --out <file.npz> [--dr --delay-substeps N] [--pattern REGEX]

Every clip is played once from its first frame (as in astra_step_check.py; with --dr the start is clean:
randomization and observation noise on, no reset noise). Per control step it saves the robot's qpos
(root pos, root quat wxyz, 12 joints), the reference qpos of the same frame, the actuator torques,
and the foot heights (bottom of the foot sphere above the ground). Arrays are padded with NaN after
a clip ends or the episode terminates.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SM = REPO / "third_party" / "supermimic"
LEGS = ("FR", "FL", "RR", "RL")
sys.path.insert(0, str(SM / "src"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--npz-dir", type=Path, default=SM / "data" / "npz" / "astra")
    p.add_argument("--pattern", default=r".*\.npz")
    p.add_argument("--dr", action="store_true", help="randomization and observation noise on (clean start)")
    p.add_argument("--delay-substeps", type=int, default=None, help="pin the command lag (5 ms steps); needs --dr")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args(argv)

    import torch

    from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env
    from supermimic.eval.benchmark import load_policy_from_checkpoint

    files = sorted(str(f) for f in a.npz_dir.glob("*.npz") if re.fullmatch(a.pattern, f.name))
    if not files:
        print(f"no clips in {a.npz_dir} matching {a.pattern}")
        return 1
    policy, cfg = load_policy_from_checkpoint(a.checkpoint, a.device)
    n = len(files)
    env = make_env(SuperMimicEnvCfgArgs(
        npz_files=files, robot=cfg.get("robot", "astra"), num_envs=n, future_frames=cfg["env"]["future_frames"],
        episode_length_s=1.0e5, action_noise_std=0.0, obs_noise=a.dr, reset_noise=False, domain_randomization=a.dr,
        sampling_mode="start", record_transitions=False, seed=a.seed, anchor_obs=cfg["env"].get("anchor_obs", False),
    ), device=a.device)
    with torch.no_grad():
        cmd = env.command_manager.get_term("motion")
        lib = cmd.library
        robot = env.scene["robot"]
        mj = env.sim.mj_model
        import mujoco

        names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(mj.ngeom)]
        gid = [next(i for i, nm in enumerate(names) if nm.split("/")[-1] == f"{leg}_foot_collision") for leg in LEGS]
        foot_gid = torch.tensor(gid, dtype=torch.long, device=a.device)
        foot_r = torch.tensor([float(mj.geom_size[g][0]) for g in gid], device=a.device)
        ctrl = torch.cat([act.global_ctrl_ids for act in robot.actuators])
        # actuator order is per actuator group: put the torques in joint order
        jname = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, int(mj.actuator_trnid[c, 0])).split("/")[-1] for c in ctrl.tolist()]
        ctrl = ctrl[[jname.index(j) for j in robot.joint_names]]
        print("actuator joints:", jname)
        env_ids = torch.arange(n, device=a.device)
        cmd.forced_frame[:] = lib.clip_start[env_ids]
        obs, _ = env.reset()
        if a.delay_substeps is not None:
            lags = torch.full((n,), int(a.delay_substeps), dtype=torch.long, device=a.device)
            for act in robot.actuators:
                if getattr(act, "_delay_buffer", None) is not None:
                    act.set_lags(lags, env_ids)
        lengths = (lib.clip_last[env_ids] - lib.clip_start[env_ids] + 1).cpu().numpy()
        T = int(lengths.max())
        nj = len(robot.joint_names)
        qpos = np.full((n, T, 7 + nj), np.nan, np.float32)
        ref = np.full((n, T, 7 + nj), np.nan, np.float32)
        tau = np.full((n, T, nj), np.nan, np.float32)
        feet = np.full((n, T, 4), np.nan, np.float32)

        def snap(t, live):
            q = torch.cat([robot.data.root_link_pos_w - env.scene.env_origins, robot.data.root_link_quat_w, robot.data.joint_pos], -1)
            frame = torch.minimum(lib.clip_start[env_ids] + t, lib.clip_last[env_ids])
            rq, _ = lib.ref_qpos_qvel(frame)
            h = env.sim.data.geom_xpos[:, foot_gid, 2] - foot_r
            m = live.cpu().numpy()
            qpos[m, t] = q.cpu().numpy()[m]
            ref[m, t] = rq.cpu().numpy()[m]
            feet[m, t] = h.cpu().numpy()[m]
            tau[m, t] = env.sim.data.actuator_force[:, ctrl].cpu().numpy()[m]

        alive = torch.ones(n, dtype=torch.bool, device=a.device)
        failed = torch.zeros_like(alive)
        snap(0, alive)
        t = 0
        while alive.any() and t + 1 < T:
            act = policy(obs["policy"], obs["goal"])
            obs, _, term, tout, _ = env.step(act)
            t += 1
            done = (term | tout) & alive
            live = alive & ~done
            snap(t, live)
            failed |= term & alive
            alive &= ~done
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, clips=np.array([Path(f).stem for f in files]), qpos=qpos, ref=ref, tau=tau, feet=feet,
                        lengths=lengths, failed=failed.cpu().numpy(), joint_names=np.array(list(robot.joint_names)),
                        dr=a.dr, delay_substeps=-1 if a.delay_substeps is None else a.delay_substeps, dt=0.02,
                        checkpoint=str(a.checkpoint))
    print(f"wrote {a.out}: {n} clips, {T} frames max, failed {int(failed.sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
