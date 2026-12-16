"""SuperMimic motion-tracking policy in plain MuJoCo, through the onboard code (sim2sim).

    python scripts/sim2sim_supermimic.py <export dir>                  # standing clip, 20 s
    python scripts/sim2sim_supermimic.py <export dir> --clip <clip.npz>  # a clip (SuperMimic .npz)
    python scripts/sim2sim_supermimic.py <export dir> --view --actuator training --start default
    python scripts/sim2sim_supermimic.py <export dir> --video          # one mp4 per run
    python scripts/sim2sim_supermimic.py <export dir> --check-env <checkpoint.pt>
    python scripts/sim2sim_supermimic.py <export dir> --friction 0.63 --foot-timeconst 0.05

<export dir> holds policy.onnx and policy_spec.json (scripts/export_supermimic.py). What runs
is what would run on the robot: the ONNX policy through deploy/policy_runner.py with
deploy/supermimic.py's observation (sensor history + reference window) and
deploy/safety.py, at 50 Hz, on envs/backends/mujoco_cpu.py (motor-angle convention, the
training scene's model on flat ground, no randomization, no sensor noise or delay).

``--check-env CHECKPOINT`` first runs SuperMimic's own training environment (its
tracking_env_cfg through mjlab, on the CPU, one robot, no noise or randomization) on the same
clip with the checkpoint's PyTorch policy, and compares at every tick the environment's
observation with deploy/supermimic.py's, built from the environment's state (must agree
within 1e-5), and reports how the robot stands there, to set beside the training-actuator
runs. It needs third_party/supermimic, mjlab and torch.

``--friction`` sets the feet's sliding friction (the scene's is 1.0; training randomized
0.3-1.5; the fitted indoor value is 0.63). ``--foot-timeconst`` softens the ground (contact
solref timeconst in seconds; the scene's 0.01 is rigid, a mat is around 0.05-0.1).

Runs (each combination of):

``--actuator``  training: MuJoCo's position actuator with the policy's kp / kd and +-30 N m,
                what SuperMimic trained with; robot: the robot YAML's motor model (dc_motor:
                PD in numpy every physics step, clipped to the torque-speed line and the power
                cap), as the PPO sim2sim runs.
``--start``     default: the reference's first frame (for the standing clip: the default pose,
                trunk level at the standing height, at rest; training starts episodes from a
                reference frame); noise: that plus U(-0.1, 0.1) rad on every joint (training's
                reset noise), feet put back on the ground; stance2: the pose run_robot.py
                stands up to for the PPO policies (configs/robots/astra_stance2.yaml), feet on
                the ground.

A run stops early at a fall (a trunk geom touches the ground, or the trunk is below 0.15 m)
or a safety trip. Per run: trunk height and tilt against the reference and the training's
terminations (|z - z_ref| > 0.16 m, |g_z - g_z,ref| > 0.5), drift, joint tracking error,
torque RMS and peak per joint group against the continuous rating, contact share and load
per foot, action size and rate, the largest one-tick target step, and inference time.
Statistics marked "steady" exclude the first 2 s.

Writes <out>/summary.txt, summary.json and log_<actuator>_<start>.npz; default <out>:
outputs/sim2sim_supermimic/<time>/. Exit code 1 on a fall or a trip.

A log has one row per 50 Hz tick. Row k is taken after the tick's physics steps, at
t = (k + 1) * dt. The policy computed tick k's command from row k - 1 (from the spawn state,
q_start, for k = 0), since there is no sensor noise or delay. Joints are in joint_names order
and in the policy's joint convention, not the motors'.

    commanded   action (raw policy output); q_target (rad, after the safety layer: what was
                sent); kp, kd (the gains sent with it)
    measured    q (rad); dq (rad/s); tau_mean (N m, signed, mean over the tick's physics
                steps); tau_rms; tau_peak
    IMU         gyro (rad/s, trunk frame); gravity (unit vector, trunk frame, [0, 0, -1] when
                level); quat (w, x, y, z, world from trunk); accel (m/s^2, trunk frame, what an
                accelerometer at the trunk origin reads, [0, 0, 9.81] at rest, from the last
                physics step); tilt_deg; gz (= gravity z)
    trunk       z (m); xy (m, from the start); yaw (deg, from the start)
    reference   q_ref, z_ref, gz_ref (the clip frame the robot should be at)
    contact     feet_n (N, normal force per foot: FR FL RR RL)
    other       t (s); dt (s); q_start (rad); joint_names
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

FALL_HEIGHT = 0.15     # m
SETTLE_S = 2.0         # steady-state statistics start here
CONTACT_N = 1.0        # N: a foot pressing harder than this is on the ground
CLEARANCE = 0.001      # m between the lowest foot and the ground at a grounded spawn
NOISE_RAD = 0.1        # training's joint reset noise half-width
ACTUATORS = ("training", "robot")
STARTS = ("default", "noise", "stance2")
GROUPS = ("hip", "thigh", "calf")
LEGS = ("FR", "FL", "RR", "RL")


def _yaw(quat) -> float:
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def specific_force(backend, quat) -> np.ndarray:
    """What an accelerometer at the trunk origin reads (m/s^2, trunk frame): the trunk's linear
    acceleration minus gravity, from the last physics step ([0, 0, 9.81] at rest)."""
    from quadruped_rl.deploy.obs_builder import quat_to_rotmat

    a_w = backend.data.qacc[backend.free_v:backend.free_v + 3]   # free joint: world frame
    return quat_to_rotmat(quat).T @ (a_w - backend.model.opt.gravity)


def robot_variant(robot, actuator: str):
    r = copy.deepcopy(robot)
    if actuator == "training":
        r.actuator.model = "ideal_pd"
    elif actuator != "robot":
        raise ValueError(actuator)
    return r


def foot_forces(backend) -> np.ndarray:
    """Normal contact force on each foot (N), robot.foot_geoms order."""
    import mujoco

    m, d = backend.model, backend.data
    idx = {g: i for i, g in enumerate(backend.foot_geom_ids)}
    f, c6 = np.zeros(len(idx)), np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        j = idx.get(c.geom1, idx.get(c.geom2))
        if j is not None:
            mujoco.mj_contactForce(m, d, i, c6)
            f[j] += c6[0]
    return f


def spawn(backend, motion, start: str, rng, stance2_q=None) -> None:
    """Put the robot at the start pose (see the module docstring)."""
    import mujoco

    from quadruped_rl.deploy.supermimic import quat_apply_inverse

    m, d = backend.model, backend.data
    backend.reset()
    fq, fv = backend.free_q, backend.free_v
    d.qpos[fq:fq + 3] = motion.root_pos_w[0]
    d.qpos[fq + 3:fq + 7] = motion.root_quat_w[0]
    d.qpos[backend.qadr] = motion.joint_pos[0]
    d.qvel[fv:fv + 3] = motion.root_lin_vel_w[0]
    d.qvel[fv + 3:fv + 6] = quat_apply_inverse(motion.root_quat_w[0], motion.root_ang_vel_w[0])
    d.qvel[backend.vadr] = motion.joint_vel[0]
    if start == "default":
        mujoco.mj_forward(m, d)
        return
    if start == "noise":
        d.qpos[backend.qadr] += rng.uniform(-NOISE_RAD, NOISE_RAD, len(backend.qadr))
    elif start == "stance2":
        d.qpos[fq + 3:fq + 7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[backend.qadr] = stance2_q
        d.qvel[:] = 0.0
    else:
        raise ValueError(start)
    mujoco.mj_forward(m, d)
    radius = m.geom_size[backend.foot_geom_ids, 0]
    lowest = min(d.geom_xpos[g][2] - r for g, r in zip(backend.foot_geom_ids, radius))
    d.qpos[fq + 2] += CLEARANCE - lowest
    mujoco.mj_forward(m, d)


class Recorder:
    """Video frames (mujoco.Renderer + imageio) or a live viewer, following the trunk."""

    def __init__(self, backend, mode: str | None, path: Path | None = None, label: str = "",
                 width: int = 960, height: int = 540):
        import mujoco

        self.mode, self.backend, self.label = mode, backend, label
        self.frames = 0
        if mode is None:
            return
        m = backend.model
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = backend.trunk_id
        cam.distance, cam.azimuth, cam.elevation = 1.6, 135.0, -15.0
        if mode == "video":
            import imageio.v2 as imageio

            self.renderer = mujoco.Renderer(m, height=height, width=width)
            self.cam = cam
            self.writer = imageio.get_writer(str(path), fps=50, codec="libx264", quality=7,
                                             macro_block_size=2)
        else:
            import mujoco.viewer as mj_viewer

            self.viewer = mj_viewer.launch_passive(m, backend.data)
            with self.viewer.lock():
                self.viewer.cam.type = cam.type
                self.viewer.cam.trackbodyid = cam.trackbodyid
                self.viewer.cam.distance = cam.distance
                self.viewer.cam.azimuth, self.viewer.cam.elevation = cam.azimuth, cam.elevation
            self.t_wall = time.perf_counter()

    def tick(self, t: float, text: str) -> bool:
        """After each control tick; False when the viewer window was closed."""
        if self.mode == "video":
            self.renderer.update_scene(self.backend.data, camera=self.cam)
            img = self.renderer.render()
            try:
                from PIL import Image, ImageDraw

                im = Image.fromarray(img)
                ImageDraw.Draw(im).text((12, 10), f"{self.label}   t {t:5.2f} s   {text}",
                                        fill=(255, 255, 255))
                img = np.asarray(im)
            except ImportError:
                pass
            self.writer.append_data(img)
            self.frames += 1
        elif self.mode == "view":
            if not self.viewer.is_running():
                return False
            self.viewer.sync()
            lag = t - (time.perf_counter() - self.t_wall)
            if lag > 0:
                time.sleep(lag)
        return True

    def close(self) -> None:
        if self.mode == "video":
            self.writer.close()
            self.renderer.close()
        elif self.mode == "view":
            self.viewer.close()


def run_one(spec, onnx, robot, task, motion, actuator: str, start: str, seconds: float,
            seed: int, stance2_q, record: str | None = None, video_path: Path | None = None,
            friction: float | None = None, foot_timeconst: float | None = None,
            delay_substeps: int = 0):
    from quadruped_rl.deploy.obs_builder import projected_gravity_from_quat
    from quadruped_rl.deploy.policy_runner import PolicyRunner
    from quadruped_rl.deploy.safety import SafetyLayer
    from quadruped_rl.deploy.supermimic import SuperMimicObservation
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend

    backend = MujocoCpuBackend(robot_variant(robot, actuator), task, convention="motor",
                               foot_timeconst=foot_timeconst, delay_substeps=delay_substeps)
    if friction is not None:
        backend.model.geom_friction[backend.foot_geom_ids, 0] = friction   # feet have priority
    if abs(backend.model.opt.timestep - spec["timing"]["physics_dt"]) > 1e-12 or \
            backend.decimation != spec["timing"]["decimation"]:
        raise ValueError("the scene's physics_dt / decimation differ from the policy's")
    builder = SuperMimicObservation(spec, motion)
    safety = SafetyLayer(spec)
    runner = PolicyRunner(onnx, spec, backend, safety, builder=builder)
    infer = []
    policy = runner.policy

    def timed(obs):
        t0 = time.perf_counter()
        a = policy(obs)
        infer.append(time.perf_counter() - t0)
        return a

    runner.policy = timed
    rng = np.random.default_rng(seed)
    spawn(backend, motion, start, rng, stance2_q)
    if backend.delay_substeps:
        # the commands already in flight hold the spawn pose (as the server holds the robot's
        # pose before the hand-over), not the robot YAML's default pose
        from collections import deque
        q_hold = backend.data.qpos[backend.qadr].copy()
        backend.pending = deque([(q_hold, backend.kp.copy(), backend.kd.copy())]
                                * backend.delay_substeps)
    builder.reset()
    safety.reset()
    runner.reset()
    x0, yaw0 = backend.base_pos()[:2].copy(), _yaw(backend.base_quat())
    q_start = backend.data.qpos[backend.qadr].copy()
    dt = runner.dt
    ref_grav = motion.features[:, 2 * motion.num_joints + 2]   # g_z of the reference trunk
    ref_z = motion.root_pos_w[:, 2]
    log = {k: [] for k in ("t", "z", "z_ref", "gz", "gz_ref", "tilt_deg", "xy", "yaw", "q",
                           "q_ref", "action", "q_target", "tau_rms", "tau_peak", "feet_n",
                           "dq", "tau_mean", "kp", "kd", "gyro", "gravity", "quat", "accel")}
    taus = []
    result = {"actuator": actuator, "start": start, "fell_at_s": None, "trip": None,
              "trip_at_s": None}
    rec = Recorder(backend, record, video_path, f"SuperMimic {motion.name} | {actuator} actuator "
                   f"| start {start}")
    steps = int(round(seconds / dt))
    try:
        for k in range(steps):
            n_tau = len(backend.torque_log)
            r = runner.step()
            t = (k + 1) * dt
            f = motion.frame(builder.last_frame)    # where the robot should be now (window start)
            quat = backend.base_quat()
            g = projected_gravity_from_quat(quat)
            q = backend.data.qpos[backend.qadr].copy()
            tau = np.asarray(backend.torque_log[n_tau:])
            taus.append(tau)
            z = backend.base_height()
            log["t"].append(t)
            log["z"].append(z)
            log["z_ref"].append(ref_z[f])
            log["gz"].append(g[2])
            log["gz_ref"].append(ref_grav[f])
            log["tilt_deg"].append(math.degrees(math.acos(float(np.clip(-g[2], -1, 1)))))
            log["xy"].append(backend.base_pos()[:2] - x0)
            log["yaw"].append(math.degrees(_yaw(quat) - yaw0))
            log["q"].append(q)
            log["q_ref"].append(motion.joint_pos[f])
            log["action"].append(np.asarray(r.action, dtype=np.float64))
            log["q_target"].append(np.asarray(r.safety.q_target, dtype=np.float64))
            log["tau_rms"].append(np.sqrt(np.mean(tau ** 2, axis=0)))
            log["tau_peak"].append(np.max(np.abs(tau), axis=0))
            log["feet_n"].append(foot_forces(backend))
            log["dq"].append(backend.data.qvel[backend.vadr].copy())
            log["tau_mean"].append(np.mean(tau, axis=0))
            log["kp"].append(np.asarray(r.safety.kp, dtype=np.float64))
            log["kd"].append(np.asarray(r.safety.kd, dtype=np.float64))
            log["gyro"].append(backend.base_ang_vel_b())
            log["gravity"].append(g)
            log["quat"].append(quat)
            log["accel"].append(specific_force(backend, quat))
            if not rec.tick(t, f"z {z:.3f} m  tilt {log['tilt_deg'][-1]:4.1f} deg"):
                break
            if r.safety.tripped:
                result["trip"], result["trip_at_s"] = r.safety.reason, t
                break
            if backend.base_contact() or z < FALL_HEIGHT:
                result["fell_at_s"] = t
                break
    finally:
        rec.close()
    arr = {k: np.asarray(v) for k, v in log.items()}
    arr["q_start"] = q_start
    arr["dt"] = np.float64(dt)
    arr["joint_names"] = np.asarray(spec["joints"]["names"])
    result.update(summarize(arr, np.concatenate(taus) if taus else np.zeros((0, 12)), spec,
                            infer, runner.stats, dt))
    result["seconds_run"] = float(arr["t"][-1]) if len(arr["t"]) else 0.0
    return result, arr


def summarize(a: dict, tau_all: np.ndarray, spec: dict, infer, stats, dt: float) -> dict:
    names = spec["joints"]["names"]
    grp = {g: [i for i, n in enumerate(names) if f"_{g}_" in n] for g in GROUPS}
    cont = spec["actuator"].get("continuous_torque")
    t = a["t"]
    steady = t >= SETTLE_S
    phys_steady = np.repeat(steady, spec["timing"]["decimation"])[:len(tau_all)]
    nan = float("nan")

    def by_group(per_joint, fn=np.max):
        return {g: float(fn(np.asarray(per_joint)[idx])) for g, idx in grp.items()}

    err = np.degrees(a["q"] - a["q_ref"]) if len(t) else np.zeros((0, len(names)))
    feet = a["feet_n"]
    out = {
        "z_ref": float(a["z_ref"][0]) if len(t) else nan,
        "z_steady_mean": float(a["z"][steady].mean()) if steady.any() else nan,
        "z_min": float(a["z"].min()) if len(t) else nan,
        "z_final": float(a["z"][-1]) if len(t) else nan,
        "max_abs_dz": float(np.max(np.abs(a["z"] - a["z_ref"]))) if len(t) else nan,
        "max_abs_dgz": float(np.max(np.abs(a["gz"] - a["gz_ref"]))) if len(t) else nan,
        "tilt_max_deg": float(a["tilt_deg"].max()) if len(t) else nan,
        "tilt_steady_mean_deg": float(a["tilt_deg"][steady].mean()) if steady.any() else nan,
        "drift_xy_m": float(np.linalg.norm(a["xy"][-1])) if len(t) else nan,
        "drift_yaw_deg": float(a["yaw"][-1]) if len(t) else nan,
        "joint_err_steady_rms_deg": by_group(np.sqrt(np.mean(err[steady] ** 2, axis=0)))
        if steady.any() else None,
        "joint_err_max_deg": by_group(np.max(np.abs(err), axis=0)) if len(t) else None,
        "torque_steady_rms": by_group(np.sqrt(np.mean(tau_all[phys_steady] ** 2, axis=0)))
        if phys_steady.any() else None,
        "torque_peak": by_group(np.max(np.abs(tau_all), axis=0)) if len(tau_all) else None,
        "torque_steady_rms_per_joint": np.sqrt(np.mean(tau_all[phys_steady] ** 2, axis=0)).tolist()
        if phys_steady.any() else None,
        "continuous_torque": None if cont is None else by_group(cont),
        "feet_contact_share_steady": {leg: float(np.mean(feet[steady, i] > CONTACT_N))
                                      for i, leg in enumerate(LEGS)} if steady.any() else None,
        "feet_load_share_steady": {leg: float(feet[steady, i].mean() / max(feet[steady].sum(1).mean(), 1e-9))
                                   for i, leg in enumerate(LEGS)} if steady.any() else None,
        "action_abs_mean_steady": float(np.abs(a["action"][steady]).mean()) if steady.any() else nan,
        "action_abs_max": float(np.abs(a["action"]).max()) if len(t) else nan,
        "action_rate_mean_steady": float(np.abs(np.diff(a["action"][steady], axis=0)).mean())
        if steady.sum() > 1 else nan,
        "target_step_max_deg": float(np.degrees(np.max(np.abs(np.diff(
            np.vstack([a["q_start"], a["q_target"]]), axis=0))))) if len(t) else nan,
        "inference_ms_mean": 1e3 * float(np.mean(infer)) if infer else nan,
        "inference_ms_max": 1e3 * float(np.max(infer)) if infer else nan,
        "overruns": stats.overruns,
        "training_would_terminate": bool(len(t) and (np.max(np.abs(a["z"] - a["z_ref"])) > 0.16
                                                     or np.max(np.abs(a["gz"] - a["gz_ref"])) > 0.5)),
    }
    return out


def write_standing_npz(path: Path, xml: Path, joint_names, motion) -> Path:
    """A constant-pose ``motion`` (ReferenceMotion.standing) in SuperMimic's clip format,
    every body's pose from forward kinematics of ``xml`` (velocities 0)."""
    import mujoco

    if np.any(motion.joint_vel) or np.any(motion.root_lin_vel_w) or np.any(motion.root_ang_vel_w) \
            or np.ptp(motion.joint_pos, axis=0).any():
        raise ValueError("write_standing_npz writes constant poses only")
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    a = m.jnt_qposadr[free]
    d.qpos[a:a + 3] = motion.root_pos_w[0]
    d.qpos[a + 3:a + 7] = motion.root_quat_w[0]
    d.qpos[[m.jnt_qposadr[m.joint(n).id] for n in joint_names]] = motion.joint_pos[0]
    mujoco.mj_kinematics(m, d)
    t = motion.num_frames
    pos = np.tile(d.xpos[1:][None], (t, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, joint_pos=motion.joint_pos, joint_vel=motion.joint_vel,
             body_names=np.array([m.body(i).name for i in range(1, m.nbody)]),
             body_pos_w=pos, body_quat_w=np.tile(d.xquat[1:][None], (t, 1, 1)),
             body_lin_vel_w=np.zeros_like(pos), body_ang_vel_w=np.zeros_like(pos),
             fps=np.array(50.0))
    return path


def check_training_env(spec: dict, checkpoint: Path, motion, clip_npz: Path | None,
                       seconds: float, workdir: Path, tol: float = 1e-5) -> dict:
    """SuperMimic's training environment against deploy/supermimic.py (see the module
    docstring): max |difference| of the observations, and the standing statistics there."""
    import mujoco
    import torch

    from quadruped_rl.algorithms.supermimic.backend import ensure_importable
    from quadruped_rl.deploy import supermimic_export as sx
    from quadruped_rl.deploy.supermimic import SuperMimicObservation

    ensure_importable()
    from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env
    from supermimic.robots import get_robot_spec

    rs = get_robot_spec(spec["robot"])
    if clip_npz is None:
        clip_npz = write_standing_npz(workdir / "env_check_clip" / f"{motion.name}.npz",
                                      Path(rs.xml_path), spec["joints"]["names"], motion)
    steps = min(int(round(seconds * 50)), motion.num_frames - 1)
    args = SuperMimicEnvCfgArgs(npz_files=[str(clip_npz)], robot=spec["robot"], num_envs=1,
                                action_noise_std=0.0, obs_noise=False, reset_noise=False,
                                domain_randomization=False, sampling_mode="start",
                                record_transitions=False, seed=0,
                                episode_length_s=steps / 50.0 + 1.0)
    env = make_env(args, device="cpu")
    try:
        robot = env.scene["robot"]
        if list(robot.joint_names) != spec["joints"]["names"]:
            raise ValueError(f"training env joint order {list(robot.joint_names)}")
        actor = sx.SuperMimicActor.from_checkpoint(sx.load_checkpoint(checkpoint))
        builder = SuperMimicObservation(spec, motion)
        obs, _ = env.reset()
        builder.reset()
        last = np.zeros(len(spec["joints"]["names"]))
        mm = env.sim.mj_model
        md = mujoco.MjData(mm)
        feet = [mm.geom(f"robot/{leg}_foot_collision").id for leg in LEGS]
        worst: dict[str, float] = {}
        z, loads, taus, n = [], [], [], 0
        for k in range(steps):
            o_env = torch.cat([obs["policy"], obs["goal"]], dim=-1)[0].cpu().numpy()
            data = robot.data
            o_dep = builder.build(data.root_link_ang_vel_b[0].cpu().numpy(), None, None,
                                  data.joint_pos[0].cpu().numpy(), data.joint_vel[0].cpu().numpy(),
                                  last, quat_wxyz=data.root_link_quat_w[0].cpu().numpy())
            pe, pd = builder.split(o_env), builder.split(o_dep)
            for key in pe:
                worst[key] = max(worst.get(key, 0.0), float(np.max(np.abs(pe[key] - pd[key]))))
            with torch.no_grad():
                a = actor(torch.as_tensor(o_env[None], dtype=torch.float32))
            last = a[0].numpy().astype(np.float64)
            obs, _, term, trunc, _ = env.step(a)
            if bool(term[0]) or bool(trunc[0]):
                break
            n = k + 1
            md.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
            md.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
            md.ctrl[:] = env.sim.data.ctrl[0].cpu().numpy()
            mujoco.mj_forward(mm, md)
            if (k + 1) / 50.0 >= SETTLE_S:
                f, c6 = np.zeros(len(feet)), np.zeros(6)
                for i in range(md.ncon):
                    c = md.contact[i]
                    for j, g in enumerate(feet):
                        if g in (c.geom1, c.geom2):
                            mujoco.mj_contactForce(mm, md, i, c6)
                            f[j] += c6[0]
                z.append(float(env.sim.data.qpos[0, 2]))
                loads.append(f)
                taus.append(env.sim.data.actuator_force[0].cpu().numpy().copy())
    finally:
        env.close()
    loads, taus = np.asarray(loads), np.asarray(taus)
    max_diff = max(worst.values()) if worst else float("nan")
    return {
        "ok": bool(n > 0 and max_diff < tol), "tol": tol, "steps_compared": n,
        "ended_early": n < steps - 1, "max_abs_diff": max_diff, "per_part": worst,
        "z_steady_mean": float(np.mean(z)) if z else float("nan"),
        "feet_load_share_steady": {leg: float(loads[:, i].mean() / loads.sum(1).mean())
                                   for i, leg in enumerate(LEGS)} if len(loads) else None,
        "torque_steady_rms_per_joint": np.sqrt(np.mean(taus ** 2, axis=0)).tolist()
        if len(taus) else None,
    }


def format_env_check(c: dict) -> list[str]:
    lines = [f"training-env check: {'PASS' if c['ok'] else 'FAIL'}: deployment observation vs "
             f"SuperMimic's training env over {c['steps_compared']} ticks, max |difference| "
             f"{c['max_abs_diff']:.2g} (tolerance {c['tol']:g})"
             + ("; the episode ended early there" if c["ended_early"] else "")]
    if c["feet_load_share_steady"]:
        ls, tr = c["feet_load_share_steady"], c["torque_steady_rms_per_joint"]
        lines.append(f"  standing there (training actuator, steady): trunk {c['z_steady_mean']:.3f} m; "
                     "load share " + ", ".join(f"{leg} {100 * ls[leg]:.0f}%" for leg in LEGS))
        lines.append("  torque RMS per joint (FR FL RR RL x hip thigh calf), N m: "
                     + " ".join(f"{v:.1f}" for v in tr))
    return lines + [""]


def format_summary(meta: dict, runs: list[dict], env_check: dict | None = None) -> str:
    lines = [f"SuperMimic sim2sim  {meta['time']}",
             f"policy: {meta['export']}  (run {meta['run_name']}, iteration {meta['iteration']})",
             f"clip: {meta['clip']} ({meta['clip_frames']} frames), {meta['seconds']} s per run, "
             f"seed {meta['seed']}",
             f"robot model: {meta['robot_config']}; feet friction "
             f"{meta['friction'] if meta['friction'] is not None else 'scene (1.0)'}; ground "
             f"{'timeconst %g s' % meta['foot_timeconst'] if meta['foot_timeconst'] else 'rigid'}"
             f"; command delay {meta.get('delay_ms', 0.0):g} ms",
             ""]
    if env_check is not None:
        lines += format_env_check(env_check)
    for r in runs:
        status = ("FELL at %.2f s" % r["fell_at_s"] if r["fell_at_s"] is not None else
                  "TRIP at %.2f s: %s" % (r["trip_at_s"], r["trip"]) if r["trip"] else
                  "ok (%.0f s)" % r["seconds_run"])
        lines.append(f"[{r['actuator']} actuator, start {r['start']}]  {status}")
        lines.append(f"  trunk height: steady mean {r['z_steady_mean']:.3f} m (reference "
                     f"{r['z_ref']:.3f}), min {r['z_min']:.3f}, final {r['z_final']:.3f}; max "
                     f"|z - z_ref| {r['max_abs_dz']:.3f} m (training ends an episode at 0.16)")
        lines.append(f"  tilt: max {r['tilt_max_deg']:.1f} deg, steady mean "
                     f"{r['tilt_steady_mean_deg']:.1f} deg; max |g_z - g_z,ref| "
                     f"{r['max_abs_dgz']:.3f} (training ends at 0.5)")
        lines.append(f"  drift: {r['drift_xy_m']:.3f} m, yaw {r['drift_yaw_deg']:+.1f} deg")
        if r["joint_err_steady_rms_deg"]:
            e, m = r["joint_err_steady_rms_deg"], r["joint_err_max_deg"]
            lines.append("  joint error vs reference, steady RMS (max over the run), deg: " +
                         ", ".join(f"{g} {e[g]:.2f} ({m[g]:.1f})" for g in GROUPS))
        if r["torque_steady_rms"]:
            tr, tp, c = r["torque_steady_rms"], r["torque_peak"], r["continuous_torque"] or {}
            lines.append("  torque, steady RMS / peak (continuous rating), N m: " +
                         ", ".join(f"{g} {tr[g]:.1f} / {tp[g]:.1f} ({c.get(g, float('nan')):g})"
                                   for g in GROUPS))
            over = [g for g in GROUPS if g in c and tr[g] > c[g]]
            if over:
                lines.append(f"  ! steady RMS above the continuous rating: {', '.join(over)} "
                             "(the most loaded joint of the group)")
        if r["feet_contact_share_steady"]:
            cs, ls = r["feet_contact_share_steady"], r["feet_load_share_steady"]
            lines.append("  feet, steady contact time / load share: " +
                         ", ".join(f"{leg} {100 * cs[leg]:.0f}% / {100 * ls[leg]:.0f}%"
                                   for leg in LEGS))
        lines.append(f"  action |a| steady mean {r['action_abs_mean_steady']:.3f}, max "
                     f"{r['action_abs_max']:.2f}; rate {r['action_rate_mean_steady']:.4f} per "
                     f"tick; largest target step {r['target_step_max_deg']:.1f} deg; inference "
                     f"{r['inference_ms_mean']:.2f} ms mean, {r['inference_ms_max']:.2f} max")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", type=Path, help="directory with policy.onnx and policy_spec.json")
    p.add_argument("--clip", default="stand", help="'stand' or a SuperMimic clip .npz")
    p.add_argument("--seconds", type=float, default=None,
                   help="per run (default: 20 for stand, the clip's length otherwise)")
    p.add_argument("--actuator", choices=(*ACTUATORS, "both"), default="both")
    p.add_argument("--start", choices=(*STARTS, "all"), default="all")
    p.add_argument("--robot-config", default=None,
                   help="robot YAML to simulate (default configs/robots/<spec robot>.yaml)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--friction", type=float, default=None, help="feet sliding friction")
    p.add_argument("--delay-ms", type=float, default=0.0,
                   help="fixed command delay, ms, in whole physics steps (training randomizes "
                        "0-40 ms; the robot's chain is about 10-15 ms)")
    p.add_argument("--foot-timeconst", type=float, default=None,
                   help="ground contact timeconst, s (soft ground)")
    p.add_argument("--check-env", type=Path, default=None, metavar="CHECKPOINT",
                   help="first compare with SuperMimic's training env (needs the checkpoint)")
    p.add_argument("--out", type=Path, default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--view", action="store_true", help="watch the first run in a window")
    g.add_argument("--video", action="store_true", help="write an mp4 per run")
    args = p.parse_args(argv)

    from quadruped_rl.deploy.supermimic import ReferenceMotion
    from quadruped_rl.robots.config import load_robot, robot_from_dict
    from quadruped_rl.utils.config import load_config, load_group

    spec = json.loads((args.export / "policy_spec.json").read_text())
    onnx = args.export / spec["onnx"]["file"]
    if args.robot_config:
        rc = Path(args.robot_config)
        robot = robot_from_dict(load_config(rc.resolve()) if rc.exists() else load_group("robots", str(rc)))
    else:
        robot = load_robot(spec["robot"])
    if list(robot.joint_names) != spec["joints"]["names"]:
        raise SystemExit("robot joint names differ from the policy's")
    q0 = np.asarray(spec["joints"]["default_joint_pos"])
    if not np.allclose(robot.default_joint_pos, q0):
        print("note: the robot YAML's default pose differs from the policy's; the policy's is used")
    task = load_group("tasks", "flat_velocity")      # the scene and its solver settings only
    stance2_q = np.asarray(load_group("robots", "astra_stance2")["default_joint_pos"], dtype=float)
    if args.clip == "stand":
        height = float(spec["observation"]["goal"]["standing_height"])
        seconds = 20.0 if args.seconds is None else args.seconds
        motion = ReferenceMotion.standing(q0, height, int(round(seconds * 50)) + 1)
    else:
        motion = ReferenceMotion.from_npz(args.clip, q0)
        seconds = motion.duration_s() if args.seconds is None else args.seconds
    delay_substeps = int(round(args.delay_ms / 1000.0 / spec["timing"]["physics_dt"]))
    actuators = ACTUATORS if args.actuator == "both" else (args.actuator,)
    starts = STARTS if args.start == "all" else (args.start,)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or REPO / "outputs" / "sim2sim_supermimic" / stamp
    out.mkdir(parents=True, exist_ok=True)
    env_check = None
    if args.check_env is not None:
        # mjlab prints tables with non-ASCII characters; a Windows console codepage cannot
        sys.stdout.reconfigure(errors="replace")
        print("training-env check ...", flush=True)
        env_check = check_training_env(spec, args.check_env, motion,
                                       None if args.clip == "stand" else Path(args.clip),
                                       min(seconds, 10.0), out)
        print("\n".join(format_env_check(env_check)), flush=True)
    runs = []
    for i, act in enumerate(actuators):
        for st in starts:
            record = "view" if (args.view and not runs) else "video" if args.video else None
            if args.view and runs:
                break
            video = out / f"{motion.name}_{act}_{st}.mp4" if args.video else None
            print(f"run: {act} actuator, start {st} ...", flush=True)
            res, log = run_one(spec, onnx, robot, task, motion, act, st, seconds, args.seed + i,
                               stance2_q, record, video, args.friction, args.foot_timeconst,
                               delay_substeps)
            runs.append(res)
            np.savez_compressed(out / f"log_{act}_{st}.npz", **log)
            if video is not None:
                res["video"] = str(video)
    meta = {"time": stamp, "export": str(args.export), "run_name": spec["source"].get("run_name"),
            "iteration": spec["source"].get("iteration"), "clip": motion.name,
            "clip_frames": motion.num_frames, "seconds": seconds, "seed": args.seed,
            "robot_config": args.robot_config or f"configs/robots/{spec['robot']}.yaml",
            "friction": args.friction, "foot_timeconst": args.foot_timeconst,
            "delay_ms": delay_substeps * spec["timing"]["physics_dt"] * 1000.0}
    text = format_summary(meta, runs, env_check)
    (out / "summary.txt").write_text(text + "\n")
    (out / "summary.json").write_text(json.dumps({"meta": meta, "env_check": env_check,
                                                  "runs": runs}, indent=2) + "\n")
    print(text)
    print(f"wrote {out}")
    bad = any(r["fell_at_s"] is not None or r["trip"] for r in runs)
    return 1 if bad or (env_check is not None and not env_check["ok"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
