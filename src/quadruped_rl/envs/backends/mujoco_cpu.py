"""Plain MuJoCo backend (CPU, one robot): the robot on flat ground stepped with
``mujoco.mj_step``, not MuJoCo Warp, exposed as a deploy ``HardwareInterface`` so the
onboard code (deploy/policy_runner.py) runs on it unchanged. Used by scripts/sim2sim.py.

The model. ``build_mj_model`` compiles the same mjlab scene the training builds (envs/builder.py
with a flat terrain), on the CPU and without MuJoCo Warp: same MJCF, collision settings,
joint armature and friction, actuators and solver options (``MujocoCfg.apply``). No domain
randomization: nominal masses, gains, friction, and no action delay (unless asked for, see
``MujocoCpuBackend``'s ``delay_substeps``). With ``course`` the
terrain is one lane of an evaluation course (envs/courses.py through mjlab's terrain
generator, as scripts/course.py builds it) instead of the plane; the builder then uses its
generator-terrain solver settings (ccd_iterations 500, as in the rough-terrain training).

The actuators. With ``actuator.model: dc_motor`` mjlab's actuator is *explicit*: its PD law
and DC-motor clip run in torch every physics step (mjlab DcMotorActuator.control_law) and
the torque goes to a MuJoCo ``<motor>`` (ctrlrange +-torque_limit). This backend does the
same in numpy at physics_dt, the way the moteus runs its PD loop on the robot:

    tau = kp * (q_target - q) - kd * dq                  (velocity target 0)
    tau = clip(tau, lo(dq), hi(dq))                      DC-motor torque-speed line:
    hi = min(torque_limit, saturation_effort * (1 - dq / no_load_speed))
    lo = max(-torque_limit, saturation_effort * (-1 - dq / no_load_speed))
    (dq clipped to +-no_load_speed * (1 + torque_limit / saturation_effort) first)
    with actuator.power_limit_w, then, while motoring (tau * dq > 0):
    |tau| <= efficiency * power_limit_w / max(|dq|, eps)   (envs/actuators.py)

With ``ideal_pd`` (mjlab BuiltinPositionActuator, a native MuJoCo position actuator) the
model's actuators do the PD themselves: ctrl = q_target, and kp/kd from send_targets must
equal the model's (a damping request, kp = 0, is then emulated by targeting the current q).

Sensors: q and dq from qpos/qvel; the gyro is the free joint's angular velocity (MuJoCo
gives it in the trunk frame); the orientation is the free joint's quaternion (w, x, y, z).
No sensor noise or latency.
"""

from __future__ import annotations

import copy
import math
from collections import deque

import mujoco
import numpy as np

from quadruped_rl.deploy.policy_runner import State


def flat_task(task: dict) -> dict:
    """The run's task on a flat plane, heading commands and the command ramp off (the
    observation self-check writes commands directly), no height scan sensor."""
    task = copy.deepcopy(task)
    task["terrain"] = {"type": "flat"}
    if "commands" in task:
        task["commands"]["heading_fraction"] = 0.0
        for key in ("ramp_lin_acc", "ramp_ang_acc"):       # envs/commands.py RAMP_KEYS
            task["commands"][key] = None
    obs = task["observations"]
    obs["critic"] = [t for t in obs["critic"] if t != "height_scan"]   # needs generated terrain
    return task


def nominal_robot(robot):
    """The robot config without domain randomization."""
    robot = copy.deepcopy(robot)
    robot.domain_randomization = {}
    return robot


def course_cpu_task(task: dict, course: dict) -> dict:
    """``flat_task`` with an evaluation course (envs/courses.py, a ``kind: gauntlet`` course
    dict) as its terrain, one lane: the same terrain entry evaluation/courses.course_task
    gives the GPU evaluation. Heading commands stay off and the height scan stays out of
    the critic (the actor is blind)."""
    if course.get("kind") != "gauntlet":
        raise ValueError(f"the CPU backend runs gauntlet courses (a ladder expanded with "
                         f"courses.ladder_course), got kind {course.get('kind')!r}")
    task = flat_task(task)
    task["terrain"] = {"type": "course", "course": copy.deepcopy(course), "lanes": 1}
    return task


def build_mj_model(robot, task: dict, course: dict | None = None) -> mujoco.MjModel:
    """The training scene's MjModel on flat ground, or on ``course`` (one gauntlet lane,
    see ``course_cpu_task``), compiled on the CPU (no Warp)."""
    from mjlab.scene import Scene

    from quadruped_rl.envs.builder import make_env_cfg

    task = flat_task(task) if course is None else course_cpu_task(task, course)
    cfg = make_env_cfg(nominal_robot(robot), task, num_envs=1, play=True)
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    return model


POWER_EPS = 1e-6   # rad/s, floor on |dq| in the power cap (envs/actuators.py POWER_EPS)


def dc_motor_clip(tau, dq, torque_limit, saturation_effort, no_load_speed,
                  power_limit_w=None, efficiency=1.0):
    """numpy port of mjlab.actuator.dc_actuator.dc_motor_clip, plus, when power_limit_w is
    given, the motoring power cap of envs/actuators.py power_cap_clip."""
    v_lim = no_load_speed * (1.0 + torque_limit / saturation_effort)
    v = np.clip(dq, -v_lim, v_lim)
    hi = np.minimum(saturation_effort * (1.0 - v / no_load_speed), torque_limit)
    lo = np.maximum(saturation_effort * (-1.0 - v / no_load_speed), -torque_limit)
    tau = np.clip(tau, lo, hi)
    if power_limit_w is None:
        return tau
    cap = efficiency * np.asarray(power_limit_w) / np.maximum(np.abs(dq), POWER_EPS)
    return np.where(tau * dq > 0, np.clip(tau, -cap, cap), tau)


class MujocoCpuBackend:
    """One robot in plain MuJoCo, as a HardwareInterface (deploy/policy_runner.py).

    ``convention`` "motor" (default) makes read_state / send_targets use motor angles
    (q_motor = offset + sign * q), so the runner's conversion is exercised as on the robot.
    ``foot_timeconst`` (s, one value or one per foot in robot.foot_geoms order) sets the
    foot geoms' contact solref timeconst (soft ground; the
    training scene's is 0.01, rigid). Feet have contact priority, so their solref is the
    foot-ground contact's. It is written into ``model`` (also a model passed in).
    ``course`` (a gauntlet course dict) builds the model on that course instead of the flat
    plane; ``reset(pos, quat)`` then places the robot (scripts/sim2sim.py --course).
    ``delay_substeps`` (physics steps, >= 0) delays every command (targets and gains, one
    packet) by that many physics steps, fixed: the target sent before physics step t is
    applied from step t + delay_substeps on (training's actuator delay, at one lag). After a
    reset the pending commands are the spawn pose's.
    """

    def __init__(self, robot, task: dict, model: mujoco.MjModel | None = None,
                 convention: str = "motor", foot_timeconst: float | None = None,
                 course: dict | None = None, delay_substeps: int = 0):
        self.robot = robot
        self.task = task
        self.course = course
        self.delay_substeps = int(delay_substeps)
        if self.delay_substeps < 0:
            raise ValueError(f"delay_substeps must be >= 0, got {delay_substeps}")
        self.model = model if model is not None else build_mj_model(robot, task, course)
        self.foot_geom_ids = [self.model.geom(_geom_name(self.model, g)).id for g in robot.foot_geoms]
        if foot_timeconst is not None:
            tc = np.broadcast_to(np.asarray(foot_timeconst, dtype=np.float64),
                                 (len(self.foot_geom_ids),))     # one value, or one per foot
            if not np.all(tc > 0):
                raise ValueError(f"foot_timeconst must be positive, got {foot_timeconst}")
            self.model.geom_solref[self.foot_geom_ids, 0] = tc
        self.data = mujoco.MjData(self.model)
        self.convention = convention
        sim = task["sim"]
        self.decimation = int(sim["decimation"])
        if abs(self.model.opt.timestep - float(sim["physics_dt"])) > 1e-12:
            raise ValueError("model timestep differs from the task's physics_dt")
        m = self.model
        names = robot.joint_names
        n = len(names)
        jids = [m.joint(f"robot/{j}").id if _has_joint(m, f"robot/{j}") else m.joint(j).id
                for j in names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jids])
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ValueError(f"expected one free joint, found {len(free)}")
        self.free_q, self.free_v = m.jnt_qposadr[free[0]], m.jnt_dofadr[free[0]]
        # actuator i drives joint jids[k]: ctrl index for each joint in joint_names order
        act_for_joint = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        self.ctrl_idx = np.array([act_for_joint[j] for j in jids])
        act = robot.actuator
        self.explicit = act.model == "dc_motor"
        self.kp_model = np.asarray(act.kp, dtype=np.float64)
        self.kd_model = np.asarray(act.kd, dtype=np.float64)
        self.torque_limit = np.asarray(act.torque_limit, dtype=np.float64)
        if self.explicit:
            self.sat = np.asarray(act.params["saturation_effort"], dtype=np.float64)
            self.v0 = np.asarray(act.params["no_load_speed"], dtype=np.float64)
            self.power_limit = (None if act.power_limit_w is None
                                else np.asarray(act.power_limit_w, dtype=np.float64))
            self.efficiency = float(act.efficiency)
        sign = (robot.hardware or {}).get("sign")
        offset = (robot.hardware or {}).get("offset")
        self.sign = np.ones(n) if sign is None else np.asarray(sign, dtype=np.float64)
        self.offset = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
        trunk = m.body(f"robot/{robot.base_body}") if _has_body(m, f"robot/{robot.base_body}") \
            else m.body(robot.base_body)
        self.trunk_id = trunk.id
        self.trunk_geoms = {m.geom(_geom_name(m, g)).id for g in robot.base_contact_geoms}
        self.foot_geom_ids = [m.geom(_geom_name(m, g)).id for g in robot.foot_geoms]
        self.reset()

    # ---- state ----------------------------------------------------------------------

    def reset(self, pos=None, quat=None) -> None:
        """Spawn pose: trunk at base_height_nominal over the origin, level, facing +x,
        default joints. ``pos`` (world, m) and ``quat`` (w, x, y, z) place the trunk
        elsewhere (on a course)."""
        mujoco.mj_resetData(self.model, self.data)
        d = self.data
        d.qpos[self.free_q:self.free_q + 3] = ((0.0, 0.0, self.robot.base_height_nominal)
                                               if pos is None else pos)
        d.qpos[self.free_q + 3:self.free_q + 7] = (1.0, 0.0, 0.0, 0.0) if quat is None else quat
        d.qpos[self.qadr] = self.robot.default_joint_pos
        d.qvel[:] = 0.0
        mujoco.mj_forward(self.model, d)
        self.q_target = np.asarray(self.robot.default_joint_pos, dtype=np.float64)
        self.kp, self.kd = self.kp_model.copy(), self.kd_model.copy()
        # commands in flight (delay_substeps): the oldest is applied at the next physics step
        self.pending = deque([(self.q_target, self.kp, self.kd)] * self.delay_substeps)
        self.torque_log: list[np.ndarray] = []     # applied joint torques, every physics step

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    # ---- HardwareInterface ----------------------------------------------------------

    def now(self) -> float:
        return float(self.data.time)

    def read_state(self) -> State:
        d = self.data
        q = d.qpos[self.qadr].copy()
        dq = d.qvel[self.vadr].copy()
        if self.convention == "motor":
            q, dq = self.offset + self.sign * q, self.sign * dq
        return State(q=q, dq=dq, gyro=d.qvel[self.free_v + 3:self.free_v + 6].copy(),
                     t=float(d.time), quat=d.qpos[self.free_q + 3:self.free_q + 7].copy())

    def send_targets(self, q_target, kp, kd) -> None:
        """Hold the targets and gains for one control period: decimation physics steps."""
        q_target = np.asarray(q_target, dtype=np.float64)
        if self.convention == "motor":
            q_target = self.sign * (q_target - self.offset)
        self.q_target = q_target
        self.kp, self.kd = np.asarray(kp, dtype=np.float64), np.asarray(kd, dtype=np.float64)
        for _ in range(self.decimation):
            self.physics_step()

    def physics_step(self) -> None:
        d = self.data
        q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
        q_target, kp, kd = self.q_target, self.kp, self.kd
        if self.delay_substeps:
            self.pending.append((q_target.copy(), kp.copy(), kd.copy()))
            q_target, kp, kd = self.pending.popleft()
        if self.explicit:
            tau = kp * (q_target - q) - kd * dq
            tau = dc_motor_clip(tau, dq, self.torque_limit, self.sat, self.v0,
                                self.power_limit, self.efficiency)
            d.ctrl[self.ctrl_idx] = tau
        else:
            damping = kp == 0.0
            d.ctrl[self.ctrl_idx] = np.where(damping, q, q_target)
        mujoco.mj_step(self.model, d)
        self.torque_log.append(d.actuator_force[self.ctrl_idx].copy())

    # ---- measurements for sim2sim ---------------------------------------------------

    def base_quat(self) -> np.ndarray:
        return self.data.qpos[self.free_q + 3:self.free_q + 7].copy()

    def base_pos(self) -> np.ndarray:
        """Trunk position, world frame."""
        return self.data.qpos[self.free_q:self.free_q + 3].copy()

    def foot_positions(self) -> np.ndarray:
        """[n_feet, 3] foot collision geom centres, world frame (robot.foot_geoms order)."""
        return self.data.geom_xpos[self.foot_geom_ids].copy()

    def base_lin_vel_b(self) -> np.ndarray:
        """Trunk linear velocity in the trunk frame (free joint: world frame in qvel)."""
        from quadruped_rl.deploy.obs_builder import quat_to_rotmat

        v_w = self.data.qvel[self.free_v:self.free_v + 3]
        return quat_to_rotmat(self.base_quat()).T @ v_w

    def base_ang_vel_b(self) -> np.ndarray:
        return self.data.qvel[self.free_v + 3:self.free_v + 6].copy()

    def base_height(self) -> float:
        return float(self.data.qpos[self.free_q + 2])

    def base_contact(self) -> bool:
        """A trunk collision geom touches anything (the training's base_contact termination)."""
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in self.trunk_geoms or c.geom2 in self.trunk_geoms:
                return True
        return False


class CourseLane:
    """The one gauntlet lane of a ``MujocoCpuBackend(course=...)`` in world coordinates.

    mjlab's terrain generator centres the course on the world origin
    (courses.course_frame: the course starts at x0 = -length / 2, the lane's centre line is
    y = 0); its flat border is at z = 0. Course coordinate x = world x - x0. Ground heights
    come from the course's numpy geometry (courses.lane_primitives), which the compiled
    geoms match (tests/test_courses.py).
    """

    def __init__(self, course: dict, backend: MujocoCpuBackend):
        from quadruped_rl.envs import courses as C

        self._C = C
        self.course = course
        self.sections = C.gauntlet_sections(course)
        self._ends = np.array([s.x1 for s in self.sections])
        frame = C.course_frame(course, 1)
        self.x0, self.lane_y = float(frame["x0"]), float(frame["lane_y"][0])
        self.length = float(self.sections[-1].x1)
        self.finish_x = self.length - float(course.get("finish_margin_m", 1.0))
        self.spawn_x = float(course.get("spawn_x_m", 1.0))
        self.prims = C.lane_primitives(course)
        # foot geom centres in the trunk frame at the default joint pose, and their radii
        backend.reset()
        m, d = backend.model, backend.data
        rot = d.xmat[backend.trunk_id].reshape(3, 3)
        self.feet_b = np.array([rot.T @ (d.geom_xpos[g] - d.xpos[backend.trunk_id])
                                for g in backend.foot_geom_ids])
        sphere = mujoco.mjtGeom.mjGEOM_SPHERE
        self.foot_radius = np.array([m.geom_size[g][0] if m.geom_type[g] == sphere else 0.0
                                     for g in backend.foot_geom_ids])

    def course_x(self, pos_w) -> float:
        return float(pos_w[0]) - self.x0

    def section_at(self, x: float) -> int:
        """Index of the section at course coordinate x (clipped to the course)."""
        return int(np.clip(np.searchsorted(self._ends, x, side="right"), 0, len(self.sections) - 1))

    def ground(self, x_w, y_w) -> np.ndarray:
        """Ground height under world points; the border (z = 0) outside the lane."""
        z = self._C.surface_height(self.prims, np.asarray(x_w, float) - self.x0,
                                   np.asarray(y_w, float) - self.lane_y)
        return np.where(np.isnan(z), 0.0, z)

    def spawn_pose(self, x: float, yaw: float = 0.0,
                   clearance: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
        """World trunk pose (pos, quat w x y z) at course coordinate x on the lane's centre
        line, facing ``yaw``, default joint pose: on a ramp the trunk is tilted with the
        slope, elsewhere level; the trunk is as low as it can be with the bottom of every foot
        (centre - radius) at least ``clearance`` above the ground under the foot's centre."""
        s = self.sections[self.section_at(x)]
        slope = math.radians(float(s.params["angle_deg"])) if s.type == "ramp" else 0.0
        q_yaw = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        q_tilt = np.array([math.cos(-slope / 2), 0.0, math.sin(-slope / 2), 0.0])  # nose up
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, q_tilt, q_yaw)
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, quat)
        feet = self.feet_b @ rot.reshape(3, 3).T              # trunk -> world offsets
        xy = np.array([self.x0 + x, self.lane_y])
        ground = self.ground(xy[0] + feet[:, 0], xy[1] + feet[:, 1])
        z = float(np.max(ground - feet[:, 2] + self.foot_radius)) + clearance
        return np.array([xy[0], xy[1], z]), quat


def _has_joint(m, name) -> bool:
    try:
        m.joint(name)
        return True
    except KeyError:
        return False


def _has_body(m, name) -> bool:
    try:
        m.body(name)
        return True
    except KeyError:
        return False


def _geom_name(m, name) -> str:
    try:
        m.geom(f"robot/{name}")
        return f"robot/{name}"
    except KeyError:
        return name


# ---- observation self-check -------------------------------------------------------

def check_observations(robot, task: dict, spec: dict, n_states: int = 8, seed: int = 0,
                       tol: float = 1e-5) -> dict:
    """The deployment observation against the training environment's, at sampled states.

    Builds the training environment (mjlab, CPU, 1 robot, flat, no randomization, play
    mode so no observation noise) and this backend from the same scene. For each sampled
    state (random trunk tilt up to 0.6 rad and any yaw, trunk velocities, joint angles
    around the standing pose, joint velocities, a command and a previous action) the state
    is written into both; the training side's actor observation comes from mjlab's
    observation manager, the deployment side from ``read_state`` (motor convention) ->
    motor_to_joint -> ObservationBuilder (orientation from the quaternion, as from an IMU).
    State i is observed at episode step counter 7 i on both sides (the training env's
    episode_length_buf, the builder's clock_step): 0 first, then other gait clock phases.
    Returns per-term max |difference| and ``ok`` (all below ``tol``).
    """
    import torch

    from quadruped_rl.deploy.obs_builder import ObservationBuilder
    from quadruped_rl.envs.builder import make_env
    from quadruped_rl.envs.commands import COMMAND_NAME

    env = make_env(nominal_robot(robot), flat_task(task), num_envs=1, device="cpu", play=True)
    try:
        backend = MujocoCpuBackend(robot, task, convention="motor")
        builder = ObservationBuilder(spec)
        em = env.sim.mj_model
        if em.nq != backend.model.nq or em.nv != backend.model.nv:
            raise ValueError("training env and CPU backend have different state sizes")
        env.reset()
        term = env.command_manager.get_term(COMMAND_NAME)
        rng = np.random.default_rng(seed)
        cmd_cfg = task.get("commands") or {}
        ranges = [cmd_cfg.get(k, [-1.0, 1.0]) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]
        n = len(robot.joint_names)
        diffs = {t["name"]: 0.0 for t in builder.terms}
        samples = []
        for i in range(n_states):
            counter = 7 * i                     # gait clock: counter 0 first (after a reset)
            qpos = np.zeros(backend.model.nq)
            qvel = np.zeros(backend.model.nv)
            axis = rng.normal(size=3)
            axis[2] = 0.0
            axis /= np.linalg.norm(axis)
            tilt, yaw = rng.uniform(0.0, 0.6), rng.uniform(-np.pi, np.pi)
            q_tilt = np.r_[np.cos(tilt / 2), np.sin(tilt / 2) * axis]
            q_yaw = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
            quat = np.empty(4)
            mujoco.mju_mulQuat(quat, q_yaw, q_tilt)
            fq, fv = backend.free_q, backend.free_v
            qpos[fq:fq + 3] = (rng.uniform(-1, 1), rng.uniform(-1, 1), robot.base_height_nominal + 0.2)
            qpos[fq + 3:fq + 7] = quat
            qpos[backend.qadr] = np.asarray(robot.default_joint_pos) + rng.uniform(-0.3, 0.3, n)
            qvel[fv:fv + 3] = rng.uniform(-1.0, 1.0, 3)
            qvel[fv + 3:fv + 6] = rng.uniform(-2.0, 2.0, 3)
            qvel[backend.vadr] = rng.uniform(-8.0, 8.0, n)
            command = np.array([rng.uniform(*r) for r in ranges])
            action = rng.normal(size=n)

            # training side
            env.sim.data.qpos[:] = torch.as_tensor(qpos[None], dtype=env.sim.data.qpos.dtype)
            env.sim.data.qvel[:] = torch.as_tensor(qvel[None], dtype=env.sim.data.qvel.dtype)
            env.sim.forward()
            term.vel_command_b[:] = torch.as_tensor(command[None], dtype=torch.float32)
            env.action_manager.process_action(torch.as_tensor(action[None], dtype=torch.float32))
            env.episode_length_buf[:] = counter
            # compute(update_history=True) as env.step() does; the default returns the cache
            obs_train = env.observation_manager.compute(update_history=True)["actor"][0]
            obs_train = obs_train.cpu().numpy()

            # deployment side
            backend.set_state(qpos, qvel)
            s = backend.read_state()
            obs_dep = builder.build(s.gyro, None, command, builder.motor_to_joint(s.q),
                                    builder.motor_vel_to_joint(s.dq), action, quat_wxyz=s.quat,
                                    clock_step=counter)
            if obs_train.shape != obs_dep.shape:
                raise ValueError(f"observation sizes differ: training {obs_train.shape}, "
                                 f"deployment {obs_dep.shape}")
            for t in builder.terms:
                d = float(np.max(np.abs(obs_train[t["start"]:t["end"]] - obs_dep[t["start"]:t["end"]])))
                diffs[t["name"]] = max(diffs[t["name"]], d)
            samples.append({"train": obs_train.tolist(), "deploy": obs_dep.tolist()})
    finally:
        env.close()
    worst = max(diffs.values()) if diffs else 0.0
    return {"ok": bool(worst < tol), "tol": tol, "n_states": n_states, "max_abs_diff": worst,
            "per_term": diffs, "samples": samples}
