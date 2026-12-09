"""Domain randomization: resets, pushes, and per-environment physics variation.

Ranges come from the robot YAML (domain_randomization). Physics parameters are
sampled once per environment at startup; with thousands of environments, the policy
trains across the whole range at once. Pushes happen at random intervals during
episodes. Any key left out of the YAML (or set to null, which robots/config.py drops,
so a child YAML can turn off its parent's entry) is simply not randomized.

Keys beyond mjlab's own randomizers (all optional):

    frictionloss_range       [[lo, hi] hip, thigh, calf] N m: joint dry friction drawn
                             uniformly per env and joint, absolute (exclusive with
                             frictionloss_scale)
    imu_attitude_bias_deg    deg: constant roll and pitch offset of the IMU per env, uniform
                             in +-value; only the actor's projected_gravity sees it
                             (observations.py), as encoder_bias only reaches joint_pos_rel
    foot_solref_timeconst    [lo, hi] s: foot contact solref timeconst per env, log-uniform
    foot_solref_foot_scale   [lo, hi]: per-foot log-uniform factor on that timeconst
                             (uneven ground, e.g. worn patches of a foam mat), clamped to
                             foot_solref_timeconst; default [1, 1] (uniform ground)
    foot_solref_dampratio    [lo, hi]: foot contact solref damping ratio per env, uniform;
                             one draw per env for all four feet. All redrawn at every reset. Feet have
                             contact priority 1 (builder.py), so their solref is the
                             foot-ground contact's: 0.01 s is rigid (MuJoCo clamps timeconst
                             to >= 2 physics steps), larger is softer ground
    foot_solref_resample     episode | step (default episode): with step, a foot's timeconst
                             is also redrawn at every step while it is in the air (the
                             feet_contact sensor), as the episode's ground timeconst times
                             a new foot_solref_foot_scale factor: every touchdown lands on
                             a slightly different softness around the episode's mean, and
                             no foot stays the soft one. Needs foot_solref_timeconst
    reset_drop_height        [lo, hi] m: after the base and joint resets the robot is placed
                             so its lowest foot is lo..hi above the ground at the env origin
                             (a set-down from a few cm with uneven feet)
    action_delay_substeps    [lo, hi] physics steps of command latency (5 ms each at the
                             tasks' physics_dt), instead of action_delay_steps in control
                             steps (exclusive with it); both go to mjlab's actuator delay,
                             a lag drawn uniformly in [lo, hi] at every physics step

base_com_offset is one [lo, hi] (m) for all three axes, or three, [[x], [y], [z]]. It and
added_base_mass randomize around the model's trunk, after trunk_mass_add / trunk_com_dx
(robot keys, envs/builder.py) moved its nominal.
"""

from __future__ import annotations

import math
import re

import torch
from mjlab.envs import mdp as mjlab_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

from quadruped_rl.robots.config import base_com_ranges, frictionloss_ranges


def make_events(robot, play: bool = False, fixed_reset: bool = False) -> dict[str, EventTermCfg]:
    """``fixed_reset`` (evaluation courses): every reset puts the robot exactly at its
    env origin, facing +x, in the default joint pose."""
    rand = robot.domain_randomization
    events: dict[str, EventTermCfg] = {
        # Spawn at a random position and heading.
        "reset_base": EventTermCfg(
            func=mjlab_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {} if fixed_reset else {
                    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.02),
                    "yaw": (-math.pi, math.pi)},
                "velocity_range": {},
            },
        ),
        # Start each episode near, not exactly at, the default pose.
        "reset_joints": EventTermCfg(
            func=mjlab_mdp.reset_joints_by_offset,
            mode="reset",
            # Half-width from domain_randomization.reset_joint_pos (rad), default 0.05;
            # mjlab clamps the result to the soft joint limits.
            params={"position_range": (0.0, 0.0) if fixed_reset else
                    (-float(rand.get("reset_joint_pos", 0.05)),
                     float(rand.get("reset_joint_pos", 0.05))),
                    "velocity_range": (0.0, 0.0),
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
    }
    if "reset_drop_height" in rand and not fixed_reset:
        # After reset_base and reset_joints (events of one mode run in insertion order).
        events["reset_drop"] = EventTermCfg(
            func=reset_drop,
            mode="reset",
            params={"height_range": tuple(float(v) for v in rand["reset_drop_height"]),
                    "foot_geoms": tuple(robot.foot_geoms)},
        )

    if "push_velocity" in rand and not play:
        v = float(rand["push_velocity"])
        events["push"] = EventTermCfg(
            func=mjlab_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=tuple(rand.get("push_interval_s", (5.0, 10.0))),
            params={"velocity_range": {"x": (-v, v), "y": (-v, v)}},
        )
    if "friction" in rand:
        events["foot_friction"] = EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", geom_names=tuple(robot.foot_geoms)),
                    "operation": "abs", "axes": [0], "ranges": tuple(rand["friction"]),
                    "shared_random": True},
        )
    if "added_base_mass" in rand:
        events["base_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=(robot.base_body,)),
                    "operation": "add", "ranges": tuple(rand["added_base_mass"])},
        )
    if "base_com_offset" in rand:
        events["base_com"] = EventTermCfg(
            func=dr.body_com_offset,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=(robot.base_body,)),
                    "operation": "add",
                    "ranges": base_com_ranges(rand["base_com_offset"], robot.name)},
        )
    if "kp_scale" in rand or "kd_scale" in rand:
        events["pd_gains"] = EventTermCfg(
            func=dr.pd_gains,
            mode="startup",
            params={"kp_range": tuple(rand.get("kp_scale", (1.0, 1.0))),
                    "kd_range": tuple(rand.get("kd_scale", (1.0, 1.0))),
                    "operation": "scale"},
        )
    if "motor_strength" in rand:
        events["motor_strength"] = EventTermCfg(
            func=dr.effort_limits,
            mode="startup",
            params={"effort_limit_range": tuple(rand["motor_strength"]), "operation": "scale"},
        )
    # Joint dry friction and reflected rotor inertia: one draw per env and per joint,
    # multiplying the configured value (actuator.frictionloss / armature, else the model's).
    joints = SceneEntityCfg("robot", joint_names=(".*",))
    if "frictionloss_scale" in rand:
        events["joint_frictionloss"] = EventTermCfg(
            func=dr.joint_friction,
            mode="startup",
            params={"asset_cfg": joints, "operation": "scale",
                    "ranges": tuple(rand["frictionloss_scale"])},
        )
    if "frictionloss_range" in rand:
        # Absolute N m, one uniform draw per env and per joint within that joint's range
        # (mjlab resolves each name pattern and randomizes those joints).
        ranges = frictionloss_ranges(rand["frictionloss_range"], robot.num_joints, robot.name)
        events["joint_frictionloss"] = EventTermCfg(
            func=dr.joint_friction,
            mode="startup",
            params={"asset_cfg": joints, "operation": "abs",
                    "ranges": {re.escape(n): r for n, r in zip(robot.joint_names, ranges)}},
        )
    if "foot_solref_timeconst" in rand or "foot_solref_dampratio" in rand:
        events["foot_solref"] = EventTermCfg(
            func=foot_solref,
            mode="reset",                   # a new ground (and per-foot patches) every episode
            params={"foot_geoms": tuple(robot.foot_geoms),
                    "timeconst_range": tuple(rand.get("foot_solref_timeconst", (0.01, 0.01))),
                    "dampratio_range": tuple(rand.get("foot_solref_dampratio", (1.0, 1.0))),
                    "foot_scale_range": tuple(rand.get("foot_solref_foot_scale", (1.0, 1.0)))},
        )
        if rand.get("foot_solref_resample", "episode") == "step":
            # every step: airborne feet get a new softness around the episode's ground
            # (the builder adds the sensor named here)
            events["foot_solref_step"] = EventTermCfg(
                func=foot_solref_step,
                mode="step",
                params={"foot_geoms": tuple(robot.foot_geoms),
                        "timeconst_range": tuple(rand["foot_solref_timeconst"]),
                        "foot_scale_range": tuple(rand.get("foot_solref_foot_scale", (1.0, 1.0))),
                        "sensor_name": FOOT_CONTACT_SENSOR},
            )
    if "armature_scale" in rand:
        events["joint_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="startup",
            params={"asset_cfg": joints, "operation": "scale",
                    "ranges": tuple(rand["armature_scale"])},
        )
    if "encoder_bias" in rand:
        b = float(rand["encoder_bias"])
        events["encoder_bias"] = EventTermCfg(
            func=dr.encoder_bias, mode="startup", params={"bias_range": (-b, b)},
        )
    if "imu_attitude_bias_deg" in rand:
        b = math.radians(float(rand["imu_attitude_bias_deg"]))
        events["imu_attitude_bias"] = EventTermCfg(
            func=imu_attitude_bias, mode="startup", params={"bias_range": (-b, b)},
        )
    return events


# ---- our own event terms ----------------------------------------------------------

def _log_uniform(lo: float, hi: float, shape: tuple[int, ...], device) -> torch.Tensor:
    return torch.exp(sample_uniform(math.log(lo), math.log(hi), shape, device))


def sample_foot_timeconst(n: int, num_feet: int, timeconst_range: tuple[float, float],
                          foot_scale_range: tuple[float, float], device) -> torch.Tensor:
    """[n, num_feet] foot solref timeconsts: a ground timeconst per env, log-uniform in
    timeconst_range, times an independent log-uniform foot_scale_range factor per foot
    (uneven ground: a worn or softer patch under one foot), clamped to timeconst_range."""
    return sample_foot_timeconst_and_base(n, num_feet, timeconst_range, foot_scale_range,
                                          device)[0]


def sample_foot_timeconst_and_base(n: int, num_feet: int, timeconst_range: tuple[float, float],
                                   foot_scale_range: tuple[float, float], device
                                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """(timeconsts [n, num_feet], ground timeconst [n, 1]) of sample_foot_timeconst."""
    lo, hi = float(timeconst_range[0]), float(timeconst_range[1])
    base = _log_uniform(lo, hi, (n, 1), device)
    return _scaled_timeconst(base, num_feet, lo, hi, foot_scale_range), base


def _scaled_timeconst(base: torch.Tensor, num_feet: int, lo: float, hi: float,
                      foot_scale_range: tuple[float, float]) -> torch.Tensor:
    """[n, num_feet] clamp(base x a log-uniform foot_scale_range factor per foot, lo, hi)."""
    scale = _log_uniform(float(foot_scale_range[0]), float(foot_scale_range[1]),
                         (base.shape[0], num_feet), base.device)
    return torch.clamp(base * scale, min=lo, max=hi)


def resample_airborne_timeconst(tc: torch.Tensor, base: torch.Tensor, airborne: torch.Tensor,
                                timeconst_range: tuple[float, float],
                                foot_scale_range: tuple[float, float]) -> torch.Tensor:
    """tc [n, F] with its airborne [n, F] entries redrawn as clamp(base [n, 1] x a new
    log-uniform foot_scale_range factor, timeconst_range); grounded entries unchanged.
    Returns a new tensor."""
    lo, hi = float(timeconst_range[0]), float(timeconst_range[1])
    new = _scaled_timeconst(base, tc.shape[1], lo, hi, foot_scale_range)
    return torch.where(airborne, new.to(tc.dtype), tc)


FOOT_CONTACT_SENSOR = "feet_contact"            # builder.py's foot contact sensor
FOOT_TC_BASE_ATTR = "_foot_timeconst_base"      # env attribute: [num_envs, 1] ground timeconst


def foot_timeconst_base(env) -> torch.Tensor:
    """[num_envs, 1] each env's ground timeconst of this episode (drawn by foot_solref at
    reset; NaN until the env's first reset), kept on the env for foot_solref_step."""
    base = env.__dict__.get(FOOT_TC_BASE_ATTR)
    if base is None:
        base = torch.full((env.num_envs, 1), float("nan"), device=env.device)
        env.__dict__[FOOT_TC_BASE_ATTR] = base
    return base


@requires_model_fields("geom_solref")
def foot_solref(env, env_ids: torch.Tensor | None, timeconst_range: tuple[float, float],
                dampratio_range: tuple[float, float], foot_geoms: tuple[str, ...],
                foot_scale_range: tuple[float, float] = (1.0, 1.0)) -> None:
    """Foot contact softness, redrawn at every reset: solref = (timeconst, dampratio) on
    each foot geom. timeconst: sample_foot_timeconst (ground per env x a factor per foot);
    dampratio: uniform, one per env for all feet.

    ``requires_model_fields`` makes mjlab give geom_solref one row per world, and MuJoCo
    Warp reads it per world in collision (``geom_solref[worldid % nworld]``), so each env
    really has its own ground. The solref belongs to the foot, not to a place on the
    ground: a soft patch moves with its foot while walking (a fair model of standing on a
    worn mat, the failure case; for walking it acts as uneven ground noise)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return
    ids, _ = _foot_geoms(env, foot_geoms)
    n, f = len(env_ids), len(ids)
    tc, base = sample_foot_timeconst_and_base(n, f, timeconst_range, foot_scale_range, env.device)
    damp = sample_uniform(float(dampratio_range[0]), float(dampratio_range[1]), (n, 1),
                          env.device).expand(n, f)
    field = env.sim.model.geom_solref
    rows, cols = torch.meshgrid(env_ids, ids, indexing="ij")
    field[rows, cols, 0] = tc.to(field.dtype)
    field[rows, cols, 1] = damp.to(field.dtype)
    foot_timeconst_base(env)[env_ids] = base       # the episode's mean, for foot_solref_step


@requires_model_fields("geom_solref")
def foot_solref_step(env, env_ids: torch.Tensor | None, timeconst_range: tuple[float, float],
                     foot_scale_range: tuple[float, float], foot_geoms: tuple[str, ...],
                     sensor_name: str = FOOT_CONTACT_SENSOR) -> None:
    """Step event (every env, every step; domain_randomization.foot_solref_resample: step):
    each foot that is not in contact (contact sensor ``found`` == 0) gets a new solref
    timeconst, the env's ground timeconst of this episode (foot_solref) times a new
    log-uniform foot_scale_range factor, clamped to timeconst_range. A foot in the air
    is redrawn at every step, so the value it lands with is a fresh draw; on the ground
    it keeps it. dampratio is unchanged. Does nothing before the first reset."""
    base = env.__dict__.get(FOOT_TC_BASE_ATTR)
    if base is None:
        return
    ids, _ = _foot_geoms(env, foot_geoms)
    sensor = env.scene[sensor_name]
    cols, num_primary = _sensor_foot_columns(env, sensor, sensor_name, foot_geoms)
    found = sensor.data.found                                        # [N, P * num_slots]
    contact = (found > 0).view(found.shape[0], num_primary, -1).any(dim=-1)[:, cols]
    airborne = ~contact & torch.isfinite(base)                       # [N, F]; NaN: not reset yet
    field = env.sim.model.geom_solref
    field[:, ids, 0] = resample_airborne_timeconst(field[:, ids, 0], base, airborne,
                                                   timeconst_range, foot_scale_range)


def _sensor_foot_columns(env, sensor, sensor_name: str,
                         foot_geoms: tuple[str, ...]) -> tuple[torch.Tensor, int]:
    """(column of each of foot_geoms in the contact sensor's per-primary data, number of
    primaries), cached on the env. The sensor orders its primaries as the model does, which
    may differ from the robot YAML's foot_geoms order."""
    cache = env.__dict__.setdefault("_dr_cache", {})
    key = ("sensor_feet", sensor_name, tuple(foot_geoms))
    if key not in cache:
        names = list(sensor.primary_names)
        missing = [g for g in foot_geoms if g not in names]
        if missing:
            raise ValueError(f"foot_solref_step: foot geoms {missing} are not primaries of the "
                             f"'{sensor_name}' sensor (primaries: {names})")
        cols = torch.tensor([names.index(g) for g in foot_geoms], dtype=torch.long,
                            device=env.device)
        cache[key] = (cols, len(names))
    return cache[key]


IMU_BIAS_ATTR = "imu_attitude_bias"   # env attribute: [num_envs, 2] roll, pitch bias (rad)


def imu_attitude_bias(env, env_ids: torch.Tensor | None, bias_range: tuple[float, float]) -> None:
    """Constant IMU roll and pitch offsets per env (rad), uniform in bias_range; kept on the
    env as ``env.imu_attitude_bias`` [num_envs, 2] and read by observations.projected_gravity
    (actor only, as mjlab's encoder_bias is read by joint_pos_rel)."""
    bias = getattr(env, IMU_BIAS_ATTR, None)
    if bias is None:
        bias = torch.zeros(env.num_envs, 2, device=env.device)
        setattr(env, IMU_BIAS_ATTR, bias)
    ids = slice(None) if env_ids is None else env_ids.to(env.device, dtype=torch.long)
    n = env.num_envs if env_ids is None else len(env_ids)
    bias[ids] = sample_uniform(float(bias_range[0]), float(bias_range[1]), (n, 2), env.device)


def _foot_geoms(env, names: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """(global geom ids, radii) of the foot geoms, cached on the env."""
    cache = env.__dict__.setdefault("_dr_cache", {})
    key = ("feet", tuple(names))
    if key not in cache:
        entity = env.scene["robot"]
        local, _ = entity.find_geoms([re.escape(n) for n in names], preserve_order=True)
        ids = entity.indexing.geom_ids[local].cpu().numpy()
        radius = env.sim.mj_model.geom_size[ids, 0]
        cache[key] = (torch.as_tensor(ids, dtype=torch.long, device=env.device),
                      torch.as_tensor(radius, dtype=torch.float, device=env.device))
    return cache[key]


def lowest_foot_shift(foot_low_z: torch.Tensor, ground_z: torch.Tensor,
                      clearance: torch.Tensor) -> torch.Tensor:
    """[N] vertical shift that puts the lowest of each row of ``foot_low_z`` [N, F] at
    ground_z + clearance."""
    return ground_z + clearance - foot_low_z.min(dim=1).values


def reset_drop(env, env_ids: torch.Tensor | None, height_range: tuple[float, float],
               foot_geoms: tuple[str, ...]) -> None:
    """Set-down start: move each reset robot vertically so its lowest foot is a uniform
    height_range above the ground at its env origin (env_origins z).

    Runs after reset_base and reset_joints, which write qpos directly; MuJoCo Warp's
    forward kinematics (all worlds; step() runs a full forward right after the resets)
    then gives the foot positions in the reset pose. A foot's lowest point is its geom
    centre minus size[0] (the sphere radius), as in rewards.py."""
    import mujoco_warp as mjwarp
    import warp as wp

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    if len(env_ids) == 0:
        return
    sim = env.sim
    with wp.ScopedDevice(sim.wp_device):
        mjwarp.kinematics(sim.wp_model, sim.wp_data)
    ids, radius = _foot_geoms(env, foot_geoms)
    foot_z = sim.data.geom_xpos[env_ids][:, ids, 2] - radius            # [n, F]
    clearance = sample_uniform(float(height_range[0]), float(height_range[1]), (len(env_ids),),
                               env.device)
    shift = lowest_foot_shift(foot_z, env.scene.env_origins[env_ids, 2], clearance)
    z_adr = int(env.scene["robot"].indexing.free_joint_q_adr[2])
    sim.data.qpos[env_ids, z_adr] = sim.data.qpos[env_ids, z_adr] + shift


def action_delay_lag(robot, decimation: int) -> tuple[int, int]:
    """Command latency in physics steps: action_delay_substeps as given, or
    action_delay_steps (control steps) times decimation."""
    rand = robot.domain_randomization
    if "action_delay_substeps" in rand:
        lo, hi = rand["action_delay_substeps"]
        return int(lo), int(hi)
    lo, hi = rand.get("action_delay_steps", (0, 0))
    return int(lo) * decimation, int(hi) * decimation
