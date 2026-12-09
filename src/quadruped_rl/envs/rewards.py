"""Reward terms. Each returns an unweighted [num_envs] tensor; the task YAML gives weights.

Total reward per control step (mjlab multiplies by dt so totals don't depend on the
control rate):

    r_t = dt * sum_i  w_i * r_i

Tracking terms are positive and bounded in (0, 1]. Penalty terms return a magnitude
(always >= 0) and get a negative weight in the YAML, so the sign convention is visible
in one place.

    track_lin_vel_xy    exp(-||v*_xy - v_xy||^2 / sigma)       follow the velocity command
    track_ang_vel_z     exp(-(w*_z - w_z)^2 / sigma)           follow the turn-rate command
                        (sigma: reward_params.ang_tracking_sigma, else tracking_sigma)
    lin_vel_z           v_z^2                                   bouncing
    ang_vel_xy          ||w_xy||^2                              rolling / pitching
    flat_orientation    ||g_b,xy||^2                            body tilt
    torques             ||tau||^2                               effort (heat, battery)
    joint_acc           ||qdd||^2                               jerky joint motion
    action_rate         ||a_t - a_{t-1}||^2                     jittery commands
    joint_pos_limits    distance past the soft joint limits
    feet_air_time       sum_feet (t_air - T) at touchdown        take real steps
                        (each touchdown's term capped at air_time_max_bonus if set)
    undesired_contacts  number of thigh/calf contacts
    base_height         (h - h*)^2                              hold a body height

Gait-shaping terms (all off by default; see configs/experiments/ for the presets):

    foot_clearance      exp(-sum_feet (h_f - H)^2 tanh(k |v_f,xy|) / std)   lift swing feet
                        h_f = foot's lowest point above where it last touched down
                        (terrain-agnostic); 0 while the command is ~zero
    feet_slip           sum_feet contact_f * |v_f,xy|           sliding stance feet
    feet_stumble        1 if any foot has |F_xy| > ratio * |F_z|  kicking obstacles
    base_height_band    (max(0, lo - h) + max(0, h - hi))^2      body height in a band,
                        h = base z - mean lowest z of the feet in contact (all feet if none)
    knee_bend           sum_calf max(0, b - |q_calf|)           straight-legged walking
    knee_overbend       sum over feet in contact of max(0, |q_calf| - b) for that leg's calf
                        (swing legs never pay; standing too)    a crouched, knee-forward stance
    torques_rated       sum_j (tau_j / tau_ref,j)^2             effort against each motor's
                        continuous (thermal) rating, else its torque limit
    torque_rate         sum_j ((tau_j,t - tau_j,t-1) / tau_ref,j)^2   torque jitter, in
                        the same units as torques_rated; 0 on the first step of an episode
    torque_budget       sum_j (max(0, |tau_j| - B) / B)^2, B = torque_budget_nm (22)
                        torque above a budget only: free below it, so it leaves
                        holding and walking alone and costs peaks near the 30 N m cap
    feet_impact         sum_feet (max(0, |F_z| - k m g / 4) / (m g))^2   hard footfalls,
                        m = the robot's total mass
    stand_still         sum_j |q_j - q_default,j|, only while ||v*_xy|| and |w*_z| are
                        both below min_command                 hold the default pose
    stand_feet_load     mean_feet clamp(|F_z| / (0.5 m g / 4), 0, 1), only while standing
                        (as stand_still)                       stand on all four feet: a
                        foot gets full credit at half its share of the weight
    low_support         1 if fewer than support_min_feet feet are in contact, only while
                        moving (as feet_air_time)              2: flight phases (hopping,
                        bounding; a trot keeps 2 down); 3: also two-leg support (a walk)
    gait_sync           sync(FL,RR) sync(FR,RL) async(FL,FR) async(RR,RL) async(FL,RL)
                        async(FR,RR), only while moving (as feet_air_time)   a diagonal trot
                        (Isaac Lab's Spot GaitReward):
                        sync(a,b)  = exp(-(se(air_a, air_b) + se(con_a, con_b)) / std)
                        async(a,b) = exp(-(se(air_a, con_b) + se(con_a, air_b)) / std)
                        air / con = the current swing / stance duration of each foot (s),
                        se(x, y) = min((x - y)^2, max_err^2)
    air_time_variance   var_feet(min(air, T)) + var_feet(min(con, T)), only while moving
                        (as feet_air_time); air = max(last air time, current air time),
                        con likewise, so a leg held up counts   even swings and stances
                        (Isaac Lab's Spot air_time_variance_penalty)
    long_swing          sum_feet max(0, t_air - max_air), t_air = current air time, only
                        while moving (as feet_air_time)        a leg held up too long
    swing_height        sum over feet touching down of max(0, 1 - peak / target), only while
                        moving (as feet_air_time); peak = the highest the foot's lowest point
                        got above its last contact height during the swing   lift the feet

min_command (reward_params.min_command, default 0.1) is the standing / moving threshold of
stand_still, stand_feet_load, feet_air_time and foot_clearance; feet_air_time, low_support, gait_sync, air_time_variance,
long_swing and swing_height use reward_params.air_time_min_command instead when it is set.

Foot positions and velocities come from the foot collision geoms (the sphere centres),
ordered as the feet_contact sensor orders them; a foot's lowest point is its centre
minus the geom's size[0] (the sphere radius).

Reward weight ramps (task key ``reward_ramps``) scale a term's weight linearly from
``start_scale`` to 1 between env steps ``start_steps`` and ``end_steps``; see
``reward_weight_ramp`` below.
"""

from __future__ import annotations

import re

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

ROBOT = SceneEntityCfg("robot")


def _robot(env, asset_cfg: SceneEntityCfg = ROBOT):
    return env.scene[asset_cfg.name].data


def _cached(env, key, build):
    """Per-environment cache for lookups that never change (ids, constant tensors)."""
    cache = env.__dict__.setdefault("_reward_term_cache", {})
    if key not in cache:
        cache[key] = build()
    return cache[key]


def _feet(env, sensor_name: str):
    """(contact sensor, foot geom ids in the robot entity, foot radii), ordered like the
    sensor's primaries so per-foot tensors line up with ``sensor.data.found``."""
    sensor = env.scene[sensor_name]

    def build():
        entity = env.scene[ROBOT.name]
        local, _ = entity.find_geoms([re.escape(n) for n in sensor.primary_names],
                                     preserve_order=True)
        global_ids = entity.indexing.geom_ids[local].cpu().numpy()
        radius = env.sim.mj_model.geom_size[global_ids, 0]
        return (torch.tensor(local, dtype=torch.long, device=env.device),
                torch.tensor(radius, dtype=torch.float, device=env.device))

    ids, radius = _cached(env, ("feet", sensor_name), build)
    return sensor, ids, radius


def _foot_low_z(env, ids: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """[N, F] world z of each foot's lowest point."""
    return _robot(env).geom_pos_w[:, ids, 2] - radius


def _foot_speed_xy(env, ids: torch.Tensor) -> torch.Tensor:
    """[N, F] horizontal speed of each foot."""
    return torch.norm(_robot(env).geom_lin_vel_w[:, ids, :2], dim=-1)


def _moving(env, command_name: str, min_command: float) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (torch.norm(cmd[:, :2], dim=1) > min_command).float()


# ---- task ---------------------------------------------------------------------------

def track_lin_vel_xy(env, sigma: float, command_name: str = "twist") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    v = _robot(env).root_link_lin_vel_b
    error = torch.sum(torch.square(cmd[:, :2] - v[:, :2]), dim=1)
    return torch.exp(-error / sigma)


def track_ang_vel_z(env, sigma: float, command_name: str = "twist") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    w = _robot(env).root_link_ang_vel_b
    error = torch.square(cmd[:, 2] - w[:, 2])
    return torch.exp(-error / sigma)


# ---- base motion --------------------------------------------------------------------

def lin_vel_z(env) -> torch.Tensor:
    return torch.square(_robot(env).root_link_lin_vel_b[:, 2])


def ang_vel_xy(env) -> torch.Tensor:
    return torch.sum(torch.square(_robot(env).root_link_ang_vel_b[:, :2]), dim=1)


def flat_orientation(env) -> torch.Tensor:
    return torch.sum(torch.square(_robot(env).projected_gravity_b[:, :2]), dim=1)


def base_height(env, target: float) -> torch.Tensor:
    return torch.square(_robot(env).root_link_pos_w[:, 2] - target)


def band_penalty(h: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """(max(0, low - h) + max(0, h - high))^2: zero inside [low, high]."""
    return torch.square((low - h).clamp(min=0.0) + (h - high).clamp(min=0.0))


def height_above_feet(base_z: torch.Tensor, foot_z: torch.Tensor,
                      contact: torch.Tensor) -> torch.Tensor:
    """base z minus the mean lowest z of the feet in contact (all feet when none are)."""
    c = contact.float()
    n = c.sum(dim=1)
    in_contact = (foot_z * c).sum(dim=1) / n.clamp(min=1.0)
    ground = torch.where(n > 0, in_contact, foot_z.mean(dim=1))
    return base_z - ground


def base_height_band(env, low: float, high: float,
                     sensor_name: str = "feet_contact") -> torch.Tensor:
    sensor, ids, radius = _feet(env, sensor_name)
    h = height_above_feet(_robot(env).root_link_pos_w[:, 2], _foot_low_z(env, ids, radius),
                          sensor.data.found > 0)
    return band_penalty(h, low, high)


# ---- joints and actions -------------------------------------------------------------

def torques(env) -> torch.Tensor:
    return torch.sum(torch.square(_robot(env).actuator_force), dim=1)


def rated_torque(robot) -> list[float]:
    """Per-joint reference torque for torques_rated: the continuous (thermal) rating if the
    robot config gives one, otherwise the torque limit."""
    act = robot.actuator
    return list(act.continuous_torque if act.continuous_torque is not None else act.torque_limit)


def torques_rated_tau_ref(robot, ref=None) -> list[float]:
    """tau_ref for torques_rated from reward_params.torques_rated_ref: null gives
    rated_torque(robot); 3 values are [hip, thigh, calf], tiled over the legs in joint_names
    order; one value per joint is kept as it is. Any other length raises ValueError."""
    if ref is None:
        return rated_torque(robot)
    values = [float(v) for v in ref]
    n = len(robot.joint_names)
    if len(values) == 3 and n % 3 == 0:
        return values * (n // 3)
    if len(values) == n:
        return values
    raise ValueError(f"reward_params.torques_rated_ref needs 3 values [hip, thigh, calf] or {n}, "
                     f"got {len(values)}")


def torques_rated(env, tau_ref: list[float]) -> torch.Tensor:
    tau = _robot(env).actuator_force
    ref = _cached(env, ("tau_ref", tuple(tau_ref), str(tau.device)),
                  lambda: torch.tensor(tau_ref, dtype=tau.dtype, device=tau.device))
    return torch.sum(torch.square(tau / ref), dim=1)


def torque_budget_kernel(tau: torch.Tensor, budget: float) -> torch.Tensor:
    """sum_j (max(0, |tau_j| - budget) / budget)^2 over the last axis."""
    return torch.sum(torch.square(torch.relu(tau.abs() - budget) / budget), dim=-1)


def torque_budget(env, budget: float) -> torch.Tensor:
    """Actuator torque above ``budget`` N m on any joint (reward_params.torque_budget_nm;
    actuator_force, as torques_rated). At |tau| 30 on one joint and budget 22: 0.13."""
    return torque_budget_kernel(_robot(env).actuator_force, budget)


class torque_rate:
    """Change in actuator torque between policy steps, relative to each joint's reference
    torque (as torques_rated). Keeps the last torque per env; after an episode reset the
    first step compares against itself, so it gives 0 rather than a spike."""

    def __init__(self, cfg, env):
        self._last: torch.Tensor | None = None
        self._fresh: torch.Tensor | None = None     # [N] bool: no previous torque yet

    def reset(self, env_ids=None) -> None:
        if self._fresh is not None:
            self._fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, tau_ref: list[float]) -> torch.Tensor:
        tau = _robot(env).actuator_force
        ref = _cached(env, ("tau_ref", tuple(tau_ref), str(tau.device)),
                      lambda: torch.tensor(tau_ref, dtype=tau.dtype, device=tau.device))
        if self._last is None:
            self._last = tau.clone()
            self._fresh = torch.ones(tau.shape[0], dtype=torch.bool, device=tau.device)
        last = torch.where(self._fresh[:, None], tau, self._last)
        value = torch.sum(torch.square((tau - last) / ref), dim=1)
        self._last = tau.clone()
        self._fresh[:] = False
        return value


def calf_joint_ids(joint_names) -> list[int]:
    """Indices of the knee (calf) joints, found by name."""
    ids = [i for i, n in enumerate(joint_names) if "calf" in n]
    if not ids:
        raise ValueError(f"knee_bend: no joint name contains 'calf' in {list(joint_names)}")
    return ids


def knee_bend(env, joint_ids: list[int], min_bend: float) -> torch.Tensor:
    """Hinge on knee flexion: penalize calves bent less than min_bend (|q_calf| < b)."""
    q = _robot(env).joint_pos[:, joint_ids]
    return torch.sum((min_bend - torch.abs(q)).clamp(min=0.0), dim=1)


def calf_joint_ids_by_leg(joint_names) -> list[int]:
    """Indices of the calf joints in LEGS order (FL, FR, RL, RR), matched by leg name."""
    calves = calf_joint_ids(joint_names)
    legs = leg_index([joint_names[i] for i in calves])
    return [calves[legs[leg]] for leg in LEGS]


def knee_overbend_kernel(q_calf: torch.Tensor, contact: torch.Tensor,
                         max_bend: float) -> torch.Tensor:
    """sum over legs of contact * max(0, |q_calf| - max_bend). [N, 4] each, same leg order."""
    return torch.sum(contact * (torch.abs(q_calf) - max_bend).clamp(min=0.0), dim=1)


def knee_overbend(env, joint_ids: list[int], max_bend: float,
                  sensor_name: str = "feet_contact") -> torch.Tensor:
    """Hinge on knee flexion of the stance legs: penalize calves of feet in contact bent past
    max_bend (|q_calf| > b). joint_ids: the calves in LEGS order (calf_joint_ids_by_leg); the
    sensor's feet are matched to legs by name, so the two orders never need to agree."""
    sensor = env.scene[sensor_name]

    def build():
        legs = leg_index(sensor.primary_names)
        return torch.tensor([legs[leg] for leg in LEGS], dtype=torch.long, device=env.device)

    feet = _cached(env, ("legs_order", sensor_name), build)
    contact = (sensor.data.found[:, feet] > 0).float()
    return knee_overbend_kernel(_robot(env).joint_pos[:, joint_ids], contact, max_bend)


def _standing(env, command_name: str, min_command: float) -> torch.Tensor:
    """[N] float: 1 while told to stand (||v*_xy|| and |w*_z| both below min_command)."""
    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) < min_command) & (torch.abs(cmd[:, 2]) < min_command)
    return standing.float()


def stand_still(env, command_name: str = "twist", min_command: float = 0.1) -> torch.Tensor:
    """L1 distance from the default joint pose, while told to stand (a command with only
    |wz*| > min_command counts as moving)."""
    data = _robot(env)
    return (torch.sum(torch.abs(data.joint_pos - data.default_joint_pos), dim=1)
            * _standing(env, command_name, min_command))


def joint_acc(env) -> torch.Tensor:
    return torch.sum(torch.square(_robot(env).joint_acc), dim=1)


def action_rate(env) -> torch.Tensor:
    am = env.action_manager
    return torch.sum(torch.square(am.action - am.prev_action), dim=1)


def joint_pos_limits(env) -> torch.Tensor:
    data = _robot(env)
    lower = data.soft_joint_pos_limits[..., 0]
    upper = data.soft_joint_pos_limits[..., 1]
    below = (lower - data.joint_pos).clamp(min=0.0)
    above = (data.joint_pos - upper).clamp(min=0.0)
    return torch.sum(below + above, dim=1)


# ---- feet and contacts --------------------------------------------------------------

def feet_air_time(env, target: float, command_name: str = "twist",
                  sensor_name: str = "feet_contact", min_command: float = 0.1,
                  max_bonus: float | None = None) -> torch.Tensor:
    """At each touchdown, reward (air time - target), capped at ``max_bonus`` per touchdown
    when it is given (None: no cap, so longer swings always pay more). Only while asked to
    move."""
    sensor = env.scene[sensor_name]
    touchdown = sensor.compute_first_contact(env.step_dt)            # [N, 4] bool
    air_time = sensor.data.last_air_time                             # [N, 4] s
    gain = air_time - target
    if max_bonus is not None:
        gain = gain.clamp(max=max_bonus)
    reward = torch.sum(gain * touchdown.float(), dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = torch.norm(cmd[:, :2], dim=1) > min_command
    return reward * moving.float()


def undesired_contacts(env, sensor_name: str = "undesired_contact") -> torch.Tensor:
    return torch.sum((env.scene[sensor_name].data.found > 0).float(), dim=1)


def clearance_kernel(h: torch.Tensor, speed_xy: torch.Tensor, target: float, std: float,
                     tanh_mult: float) -> torch.Tensor:
    """exp(-sum_feet (h - target)^2 * tanh(tanh_mult * speed) / std), Isaac Lab's Spot form."""
    err = torch.square(h - target) * torch.tanh(tanh_mult * speed_xy)
    return torch.exp(-torch.sum(err, dim=1) / std)


class foot_clearance:
    """Lift swing feet to ``target`` m above where they last touched down.

    Keeps a per-env, per-foot touchdown height, refreshed every step the foot is in
    contact and cleared on episode reset (the first evaluation after a reset takes the
    foot's current height), so the clearance is measured from the local ground on any
    terrain. Feet that move slowly (stance) barely count: tanh(k |v_xy|) ~ 0.
    """

    def __init__(self, cfg, env):
        self._touchdown_z: torch.Tensor | None = None

    def reset(self, env_ids=None) -> None:
        if self._touchdown_z is not None:
            self._touchdown_z[slice(None) if env_ids is None else env_ids] = float("nan")

    def __call__(self, env, target: float, std: float, tanh_mult: float,
                 command_name: str = "twist", sensor_name: str = "feet_contact",
                 min_command: float = 0.1) -> torch.Tensor:
        sensor, ids, radius = _feet(env, sensor_name)
        z = _foot_low_z(env, ids, radius)
        if self._touchdown_z is None:
            self._touchdown_z = torch.full_like(z, float("nan"))
        refresh = (sensor.data.found > 0) | torch.isnan(self._touchdown_z)
        self._touchdown_z = torch.where(refresh, z, self._touchdown_z)
        reward = clearance_kernel(z - self._touchdown_z, _foot_speed_xy(env, ids),
                                  target, std, tanh_mult)
        return reward * _moving(env, command_name, min_command)


def feet_slip(env, sensor_name: str = "feet_contact") -> torch.Tensor:
    sensor, ids, _ = _feet(env, sensor_name)
    contact = (sensor.data.found > 0).float()
    return torch.sum(contact * _foot_speed_xy(env, ids), dim=1)


def stumble(force: torch.Tensor, ratio: float) -> torch.Tensor:
    """1 where any foot's horizontal force exceeds ratio x its vertical force. [N, F, 3]."""
    horizontal = torch.norm(force[..., :2], dim=-1)
    return torch.any(horizontal > ratio * torch.abs(force[..., 2]), dim=1).float()


def feet_stumble(env, ratio: float = 2.0, sensor_name: str = "feet_contact") -> torch.Tensor:
    # feet_contact reduces with "netforce", so force is the net contact force per foot in
    # the world frame (zero when the foot is off the ground).
    return stumble(env.scene[sensor_name].data.force, ratio)


def impact(force_z: torch.Tensor, weight: float, k: float) -> torch.Tensor:
    """sum_feet (max(0, |F_z| - k * weight / 4) / weight)^2, weight = m g. [N, F]."""
    excess = (torch.abs(force_z) - k * weight / 4.0).clamp(min=0.0)
    return torch.sum(torch.square(excess / weight), dim=1)


def _robot_weight(env) -> float:
    """m g of the whole robot (subtree mass of its root body), from the model."""
    def build():
        entity = env.scene[ROBOT.name]
        root = int(entity.indexing.root_body_id)
        model = env.sim.mj_model
        return float(model.body_subtreemass[root]) * float(-model.opt.gravity[2])
    return _cached(env, "robot_weight", build)


def feet_impact(env, k: float = 1.5, sensor_name: str = "feet_contact") -> torch.Tensor:
    # |F_z|: the sign of the netforce z component depends on mjlab's primary/secondary
    # convention, and only the magnitude of the vertical load matters here.
    return impact(env.scene[sensor_name].data.force[..., 2], _robot_weight(env), k)


def feet_load(force_z: torch.Tensor, weight: float) -> torch.Tensor:
    """mean_feet clamp(|F_z| / (0.5 * weight / F), 0, 1) over the F feet. [N, F] -> [N]."""
    share = 0.5 * weight / force_z.shape[1]
    return torch.clamp(torch.abs(force_z) / share, 0.0, 1.0).mean(dim=1)


def stand_feet_load(env, command_name: str = "twist", sensor_name: str = "feet_contact",
                    min_command: float = 0.1) -> torch.Tensor:
    """While told to stand: how evenly the feet carry the robot (feet_load). A foot that
    carries at least half its share of the weight (m g / 4) counts fully, one that only
    touches barely counts, so lifting a leg or standing on a diagonal loses up to 1/4 per
    unloaded foot. 0 while moving."""
    force_z = env.scene[sensor_name].data.force[..., 2]
    return feet_load(force_z, _robot_weight(env)) * _standing(env, command_name, min_command)


def low_support(env, min_feet: int = 2, command_name: str = "twist",
                sensor_name: str = "feet_contact", min_command: float = 0.1) -> torch.Tensor:
    """1 on each step with fewer than ``min_feet`` feet in contact while asked to move, else
    0. min_feet 2: only flight phases pay (a trot always has 2 feet down); 3: two-leg
    support pays too, which pushes towards a walk with three feet down."""
    found = env.scene[sensor_name].data.found                        # [N, 4]
    low = (found > 0).sum(dim=1) < min_feet
    return low.float() * _moving(env, command_name, min_command)


LEGS = ("FL", "FR", "RL", "RR")


def leg_index(names) -> dict[str, int]:
    """{"FL": i, "FR": j, "RL": k, "RR": l}: the position of each leg's foot in ``names``
    (foot geom names such as "FR_foot_collision" or "robot/FR_foot"), found by name."""
    out = {}
    for leg in LEGS:
        hits = [i for i, n in enumerate(names) if re.search(rf"(^|[^A-Za-z]){leg}([^A-Za-z]|$)", n)]
        if len(hits) != 1:
            raise ValueError(f"expected one foot named {leg} in {list(names)}, found {len(hits)}")
        out[leg] = hits[0]
    return out


def _clipped_se(x: torch.Tensor, y: torch.Tensor, max_err: float) -> torch.Tensor:
    return torch.square(x - y).clamp(max=max_err ** 2)


def gait_sync_kernel(air: torch.Tensor, contact: torch.Tensor, legs: dict[str, int],
                     std: float, max_err: float) -> torch.Tensor:
    """[N, F] current air / contact times -> [N] in (0, 1]: ~1 for a diagonal trot (FL+RR in
    phase, FR+RL in phase, the two pairs alternating), small for a pronk or a pace."""
    def sync(a, b):
        a, b = legs[a], legs[b]
        return torch.exp(-(_clipped_se(air[:, a], air[:, b], max_err)
                           + _clipped_se(contact[:, a], contact[:, b], max_err)) / std)

    def anti(a, b):
        a, b = legs[a], legs[b]
        return torch.exp(-(_clipped_se(air[:, a], contact[:, b], max_err)
                           + _clipped_se(contact[:, a], air[:, b], max_err)) / std)

    return (sync("FL", "RR") * sync("FR", "RL")
            * anti("FL", "FR") * anti("RR", "RL") * anti("FL", "RL") * anti("FR", "RR"))


def gait_sync(env, std: float, max_err: float, command_name: str = "twist",
              sensor_name: str = "feet_contact", min_command: float = 0.1) -> torch.Tensor:
    """Diagonal-trot reward (gait_sync_kernel) on the feet_contact sensor's current air and
    contact times, only while asked to move. Feet are matched to legs by name."""
    sensor = env.scene[sensor_name]
    legs = _cached(env, ("legs", sensor_name), lambda: leg_index(sensor.primary_names))
    d = sensor.data
    reward = gait_sync_kernel(d.current_air_time, d.current_contact_time, legs, std, max_err)
    return reward * _moving(env, command_name, min_command)


def air_time_variance_kernel(last_air: torch.Tensor, air: torch.Tensor, last_contact: torch.Tensor,
                             contact: torch.Tensor, max_time: float) -> torch.Tensor:
    """var over feet of min(max(last, current) air time, max_time), plus the same for contact
    time. [N, F] each -> [N]; 0 when every foot has the same times."""
    a = torch.maximum(last_air, air).clamp(max=max_time)
    c = torch.maximum(last_contact, contact).clamp(max=max_time)
    return torch.var(a, dim=1) + torch.var(c, dim=1)


def air_time_variance(env, max_time: float, command_name: str = "twist",
                      sensor_name: str = "feet_contact", min_command: float = 0.1) -> torch.Tensor:
    """Uneven swings or stances across the feet (air_time_variance_kernel), only while asked
    to move. A leg held up keeps a growing current air time, so it counts before landing."""
    d = env.scene[sensor_name].data
    value = air_time_variance_kernel(d.last_air_time, d.current_air_time, d.last_contact_time,
                                     d.current_contact_time, max_time)
    return value * _moving(env, command_name, min_command)


def long_swing(env, max_air: float, command_name: str = "twist", sensor_name: str = "feet_contact",
               min_command: float = 0.1) -> torch.Tensor:
    """Sum over feet of the current air time beyond ``max_air`` (s), on every step while asked
    to move: grows while a leg is held up, before it lands (feet_air_time pays only at
    touchdown)."""
    air = env.scene[sensor_name].data.current_air_time                # [N, 4] s
    return torch.sum((air - max_air).clamp(min=0.0), dim=1) * _moving(env, command_name, min_command)


class swing_height:
    """Each step's swing height against ``target`` m, scored at touchdown: a foot that lands
    costs max(0, 1 - peak / target), peak = the highest its lowest point got above its last
    contact height during the swing (terrain-agnostic, as foot_clearance). Unitless; summed
    over the feet touching down on this step, only while asked to move.

    Keeps per foot the last contact height (refreshed every step in contact) and the swing's
    peak (reset at touchdown). Cleared on episode reset: the first touchdown after a reset
    has no reference height and costs nothing.
    """

    def __init__(self, cfg, env):
        self._ref_z: torch.Tensor | None = None     # [N, F] last contact height, nan: none yet
        self._peak: torch.Tensor | None = None      # [N, F] swing peak above _ref_z

    def reset(self, env_ids=None) -> None:
        if self._ref_z is not None:
            ids = slice(None) if env_ids is None else env_ids
            self._ref_z[ids] = float("nan")
            self._peak[ids] = 0.0

    def update(self, z: torch.Tensor, contact: torch.Tensor, touchdown: torch.Tensor,
               target: float) -> torch.Tensor:
        """One step: [N, F] lowest-point z, contact and touchdown booleans -> [N] cost."""
        if self._ref_z is None:
            self._ref_z = torch.full_like(z, float("nan"))
            self._peak = torch.zeros_like(z)
        known = ~torch.isnan(self._ref_z)
        airborne = ~contact & known
        self._peak = torch.where(airborne, torch.maximum(self._peak, z - self._ref_z), self._peak)
        landed = touchdown & known
        cost = torch.sum((1.0 - self._peak / target).clamp(min=0.0) * landed.float(), dim=1)
        self._ref_z = torch.where(contact, z, self._ref_z)
        self._peak = torch.where(contact, torch.zeros_like(self._peak), self._peak)
        return cost

    def __call__(self, env, target: float, command_name: str = "twist",
                 sensor_name: str = "feet_contact", min_command: float = 0.1) -> torch.Tensor:
        sensor, ids, radius = _feet(env, sensor_name)
        cost = self.update(_foot_low_z(env, ids, radius), sensor.data.found > 0,
                           sensor.compute_first_contact(env.step_dt), target)
        return cost * _moving(env, command_name, min_command)


# Terms that need a sensor in the scene; the builder adds the sensor when one is used.
NEEDS_SENSOR = {
    "feet_air_time": "feet_contact",
    "undesired_contacts": "undesired_contact",
    "foot_clearance": "feet_contact",
    "feet_slip": "feet_contact",
    "feet_stumble": "feet_contact",
    "base_height_band": "feet_contact",
    "feet_impact": "feet_contact",
    "stand_feet_load": "feet_contact",
    "low_support": "feet_contact",
    "gait_sync": "feet_contact",
    "air_time_variance": "feet_contact",
    "long_swing": "feet_contact",
    "swing_height": "feet_contact",
    "knee_overbend": "feet_contact",
}


# ---- reward weight ramps (curriculum terms, not rewards) ---------------------------

def ramp_scale(step: int, start_steps: int, end_steps: int, start_scale: float = 0.0) -> float:
    """start_scale before start_steps, 1 after end_steps, linear in between."""
    if step <= start_steps:
        return float(start_scale)
    if step >= end_steps:
        return 1.0
    frac = (step - start_steps) / float(end_steps - start_steps)
    return float(start_scale + (1.0 - start_scale) * frac)


class reward_weight_ramp:
    """mjlab curriculum term: weight = full weight * ramp_scale(env.common_step_counter).

    Same mechanism as mjlab's ``reward_curriculum`` (which only supports step changes):
    mjlab evaluates curriculum terms whenever environments reset, so the weight follows
    the counter at every reset event (several per step with thousands of envs).
    """

    def __init__(self, cfg, env):
        self._term_cfg = env.reward_manager.get_term_cfg(cfg.params["reward_name"])
        self._weight = float(self._term_cfg.weight)
        if int(cfg.params["end_steps"]) < int(cfg.params["start_steps"]):
            raise ValueError(f"reward_ramps.{cfg.params['reward_name']}: end_steps < start_steps")

    def __call__(self, env, env_ids, reward_name: str, start_steps: int, end_steps: int,
                 start_scale: float = 0.0) -> dict[str, torch.Tensor]:
        scale = ramp_scale(int(env.common_step_counter), int(start_steps), int(end_steps),
                           float(start_scale))
        self._term_cfg.weight = self._weight * scale
        return {"scale": torch.tensor(scale), "weight": torch.tensor(self._term_cfg.weight)}
