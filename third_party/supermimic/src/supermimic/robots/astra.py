"""astra (12-DoF quadruped) spec.

GENERATED 2026-12-09 by quadruped-locomotion scripts/import_robot.py from
configs/robots/astra.yaml. Do not edit: change that YAML and run
``python scripts/import_robot.py --sync astra`` there, so PPO and SuperMimic keep training
the same robot. The model under ``assets/astra/`` is a copy of that project's MJCF.

Where the numbers come from:

* **[yaml]**    configs/robots/astra.yaml: standing pose, PD gains, torque limits, armature,
  joint friction, randomisation ranges;
* **[scaled]**  the Go1 spec (``go1.py``) scaled by standing height, 0.389 m vs 0.288 m:
  lengths x 1.35, velocities x 1.16 (dynamic similarity, the rule ``go1.py`` uses);
* **[paper]**   SuperMimic Tables A.1 / A.3, unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

from supermimic.robots.spec import DomainRandomization, ObsNoise, ResetNoise, RobotSpec, SimSettings, StateScales, TorqueModelSpec

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "astra"
XML = ASSET_DIR / "astra.xml"

LEGS: tuple[str, ...] = ("FR", "FL", "RR", "RL")  # the MJCF's order
JOINT_NAMES: tuple[str, ...] = tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf"))

HOME: dict[str, float] = {
    "FR_hip_joint": 0, "FR_thigh_joint": 0.7854, "FR_calf_joint": -1.5708,
    "FL_hip_joint": 0, "FL_thigh_joint": 0.7854, "FL_calf_joint": -1.5708,
    "RR_hip_joint": 0, "RR_thigh_joint": 0.7854, "RR_calf_joint": -1.5708,
    "RL_hip_joint": 0, "RL_thigh_joint": 0.7854, "RL_calf_joint": -1.5708,
}  # [yaml] default_joint_pos
STAND_Z = 0.3886  # trunk height in HOME with the feet on the floor (FK)

ROOT_BODY = "trunk"
# Feet are spheres on the calf bodies: trunk, thighs and calves fix every foot.
TRACKED_BODIES: tuple[str, ...] = (ROOT_BODY,) + tuple(f"{leg}_{p}" for p in ("thigh", "calf") for leg in LEGS)
FOOT_GEOM_REGEX = r"^(FR|FL|RR|RL)_foot_collision$"
_COLLISION_REGEX = r".*_collision\d*"

# [yaml] actuator
KP: dict[str, float] = {
    "FR_hip_joint": 50, "FR_thigh_joint": 50, "FR_calf_joint": 80,
    "FL_hip_joint": 50, "FL_thigh_joint": 50, "FL_calf_joint": 80,
    "RR_hip_joint": 50, "RR_thigh_joint": 50, "RR_calf_joint": 80,
    "RL_hip_joint": 50, "RL_thigh_joint": 50, "RL_calf_joint": 80,
}
KD: dict[str, float] = {
    "FR_hip_joint": 2, "FR_thigh_joint": 2, "FR_calf_joint": 3.2,
    "FL_hip_joint": 2, "FL_thigh_joint": 2, "FL_calf_joint": 3.2,
    "RR_hip_joint": 2, "RR_thigh_joint": 2, "RR_calf_joint": 3.2,
    "RL_hip_joint": 2, "RL_thigh_joint": 2, "RL_calf_joint": 3.2,
}
EFFORT: dict[str, float] = {
    "FR_hip_joint": 30, "FR_thigh_joint": 30, "FR_calf_joint": 30,
    "FL_hip_joint": 30, "FL_thigh_joint": 30, "FL_calf_joint": 30,
    "RR_hip_joint": 30, "RR_thigh_joint": 30, "RR_calf_joint": 30,
    "RL_hip_joint": 30, "RL_thigh_joint": 30, "RL_calf_joint": 30,
}
ARMATURE: dict[str, float] = {
    "FR_hip_joint": 0.014, "FR_thigh_joint": 0.012, "FR_calf_joint": 0.001,
    "FL_hip_joint": 0.014, "FL_thigh_joint": 0.012, "FL_calf_joint": 0.001,
    "RR_hip_joint": 0.014, "RR_thigh_joint": 0.012, "RR_calf_joint": 0.001,
    "RL_hip_joint": 0.014, "RL_thigh_joint": 0.012, "RL_calf_joint": 0.001,
}
FRICTIONLOSS: dict[str, float] | None = {
    "FR_hip_joint": 0.75, "FR_thigh_joint": 0.42, "FR_calf_joint": 2.5,
    "FL_hip_joint": 0.75, "FL_thigh_joint": 0.42, "FL_calf_joint": 2.5,
    "RR_hip_joint": 0.75, "RR_thigh_joint": 0.42, "RR_calf_joint": 2.5,
    "RL_hip_joint": 0.75, "RL_thigh_joint": 0.42, "RL_calf_joint": 2.5,
}
VISCOUS_DAMPING: dict[str, float] | None = {
    "FR_hip_joint": 0.1, "FR_thigh_joint": 0.14, "FR_calf_joint": 0,
    "FL_hip_joint": 0.1, "FL_thigh_joint": 0.14, "FL_calf_joint": 0,
    "RR_hip_joint": 0.1, "RR_thigh_joint": 0.14, "RR_calf_joint": 0,
    "RL_hip_joint": 0.1, "RL_thigh_joint": 0.14, "RL_calf_joint": 0,
}
ACTION_SCALE: dict[str, float] = {
    "FR_hip_joint": 0.15, "FR_thigh_joint": 0.15, "FR_calf_joint": 0.09375,
    "FL_hip_joint": 0.15, "FL_thigh_joint": 0.15, "FL_calf_joint": 0.09375,
    "RR_hip_joint": 0.15, "RR_thigh_joint": 0.15, "RR_calf_joint": 0.09375,
    "RL_hip_joint": 0.15, "RL_thigh_joint": 0.15, "RL_calf_joint": 0.09375,
}  # rad per unit action, as in the velocity tasks
ACTION_DELAY_SUBSTEPS: tuple[int, int] = (1, 8)  # physics substeps of command lag, drawn per episode
SOFT_LIMIT_FACTOR = 0.846  # joint_limit penalty and reference clipping inside this fraction of the range


# [yaml] supermimic.real_mass: kg added to the trunk (inertia scaled in proportion) and trunk COM shift
# along x (m), built into the model so every run and evaluation uses them. 0 = the MJCF as delivered.
TRUNK_MASS_ADD = 2.05
TRUNK_COM_DX = -0.06


def get_spec():
    import mujoco

    spec = mujoco.MjSpec.from_file(str(XML))
    if TRUNK_MASS_ADD or TRUNK_COM_DX:
        b = spec.body(ROOT_BODY)
        if TRUNK_MASS_ADD:
            k = (b.mass + TRUNK_MASS_ADD) / b.mass
            b.mass = b.mass * k
            if b.fullinertia is not None and any(b.fullinertia):
                b.fullinertia = [x * k for x in b.fullinertia]
            else:
                b.inertia = [x * k for x in b.inertia]
        if TRUNK_COM_DX:
            b.ipos = [b.ipos[0] + TRUNK_COM_DX, b.ipos[1], b.ipos[2]]
    return spec


def _collision_cfg():
    """Every collision geom collides; feet with condim 6 and friction, the rest frictionless
    (mjlab's Go1 FULL_COLLISION, and what quadruped-locomotion's envs/builder.py sets)."""
    from mjlab.utils.spec_config import CollisionCfg

    return CollisionCfg(
        geom_names_expr=(_COLLISION_REGEX,),
        contype=1,
        conaffinity=1,
        solref=(0.01, 1),
        condim={FOOT_GEOM_REGEX: 6, _COLLISION_REGEX: 1},
        priority={FOOT_GEOM_REGEX: 1, ".*": 0},
        friction={FOOT_GEOM_REGEX: (1, 5e-3, 5e-4)},
    )


def get_entity_cfg(domain_randomization: bool = True, stiffness_scale: float = 1.0):
    """Fresh EntityCfg: one position actuator per joint with the YAML's gains.
    ``stiffness_scale`` multiplies every kp and keeps the damping ratio (kd x sqrt(scale));
    it is 1 except for the open-loop feasibility screen."""
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    # With randomisation on, the delay buffer holds one lag per episode (events.action_delay sets it).
    lag = ACTION_DELAY_SUBSTEPS[1] if domain_randomization else 0
    k, d = stiffness_scale, stiffness_scale**0.5
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(re.escape(j),),
            stiffness=KP[j] * k,
            damping=KD[j] * d,
            effort_limit=EFFORT[j],
            armature=ARMATURE[j],
            frictionloss=None if FRICTIONLOSS is None else FRICTIONLOSS[j],
            viscous_damping=None if VISCOUS_DAMPING is None else VISCOUS_DAMPING[j],
            delay_min_lag=0,
            delay_max_lag=lag,
            delay_hold_prob=1.0 if lag > 0 else 0.0,
        )
        for j in JOINT_NAMES
    )
    # Soft limit factor 1.0 as on the Rover: the clips are cut to the model's hard range.
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, STAND_Z + 0.01), joint_pos=dict(HOME), joint_vel={".*": 0.0}),
        collisions=(_collision_cfg(),),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=SOFT_LIMIT_FACTOR),
    )


# Mirror plane x-z: FR <-> FL, RR <-> RL; the hip (axis x) negates, thigh and calf (axis y)
# keep their sign.
_PAIR = {"FR": "FL", "FL": "FR", "RR": "RL", "RL": "RR"}
MIRROR_JOINT_PERM: tuple[int, ...] = tuple(3 * LEGS.index(_PAIR[leg]) + k for leg in LEGS for k in range(3))
MIRROR_JOINT_SIGN: tuple[float, ...] = (-1.0, 1.0, 1.0) * 4


def _mirror_body_map() -> dict[str, str]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(XML))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    out = {}
    for n in names:
        leg = n[:2]
        partner = _PAIR[leg] + n[2:] if leg in _PAIR and n[2:3] == "_" else n
        assert partner in names, (n, partner)
        out[n] = partner
    return out


SPEC = RobotSpec(
    name="astra",
    xml_path=XML,
    joint_names=JOINT_NAMES,
    root_body=ROOT_BODY,
    anchor_body=ROOT_BODY,
    tracked_bodies=TRACKED_BODIES,
    foot_geom_regex=FOOT_GEOM_REGEX,
    com_body=ROOT_BODY,
    action_scale=dict(ACTION_SCALE),
    entity_cfg_fn=get_entity_cfg,
    # Terminations. Height: 0.4 x standing height (Go1 0.12 / 0.288, Rover 0.15 / 0.391).
    # Tilt: 1 - cos(60 deg).
    root_height_threshold=0.16,
    root_tilt_threshold=0.5,
    # World-model normalisation: measured (supermimic: in the robot YAML).
    state_scales=StateScales(
        err_scale=(0.007, 0.05, 0.08, 0.55, 0.04, 1.6),
        out_scale=(0.08, 0.55, 1.6, 0.0006, 0.004, 0.012),
        in_scale=(0.4, 1.0, 0.33, 1.0, 0.95, 1.7),
        xi_friction=(1.4, 1.1),  # centre / half-width of the friction range
        xi_bias=(0.0, 0.02),
        xi_com=(0.0, 0.066),
        xi_delay=(4.5, 3.5),
        xi_joint_friction=(2.5, 1.0),
    ),
    obs_noise=ObsNoise(joint_pos=0.01, joint_vel=0.5, ang_vel=0.2, gravity=0.05),  # [paper] Table A.1
    dr=DomainRandomization(
        friction_range=(0.3, 2.5),  # [yaml] domain_randomization.friction
        encoder_bias=0.02,  # [yaml]
        # [yaml] base_com_offset on x; y and z narrowed to 0.8 of it as on the Go1.
        # x: [yaml] supermimic.real_mass.com_dr_x when set (around the shifted trunk COM), else base_com_offset.
        com_offset=((-0.066, 0.066), (-0.028, 0.028), (-0.028, 0.028)),
        trunk_mass_add_range=(-1.905, 1.905),  # [yaml] supermimic.real_mass.mass_dr: point mass at the trunk COM (kg)
        action_delay_substeps=ACTION_DELAY_SUBSTEPS,  # [yaml] supermimic.action_delay_substeps: one lag per episode, a world-model input
        joint_friction=('.*_calf_joint', (1.5, 3.5)),  # [yaml] supermimic.joint_friction
        kp_scale=(0.85, 1.1),  # [yaml] supermimic.kp_scale (unobserved)
        kd_scale=(0.85, 1.15),  # [yaml] supermimic.kd_scale (unobserved)
        armature_scale=(0.7, 1.4),  # [yaml] supermimic.armature_scale (unobserved)
        eval_friction=1.0,
    ),
    reset_noise=ResetNoise(  # [scaled]
        pose_range={"x": (-0.0243, 0.0243), "y": (-0.0243, 0.0243), "z": (0.0, 0.01), "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        velocity_range={"x": (-0.348, 0.348), "y": (-0.348, 0.348), "z": (-0.151, 0.151), "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78)},
        joint_position_range=(-0.1, 0.1),
    ),
    # Reward kernel stds: positions and linear velocity [scaled]; orientations and angular
    # velocity as on the Go1.
    reward_std_body_pos=0.15,
    reward_std_body_ori=0.4,
    reward_std_body_lin_vel=0.5,
    reward_std_body_ang_vel=3.14,
    reward_std_root_pos=0.2,
    reward_std_root_ori=0.4,
    reward_w_action_rate=-0.1,
    reward_w_joint_limit=-2.0,
    obs_term_scale=(1.0, 5.0, 2.0, 1.0, 1.0),
    goal_term_scale=(1.0, 5.0, 1.0, 2.0, 1.0, 2.6),  # root height x this -> O(1)
    # dt 0.005, decimation 4: the quadruped-locomotion tasks' 50 Hz control.
    sim=SimSettings(timestep=0.005, decimation=4, nconmax=35, njmax=250, iterations=10, ls_iterations=20),
    reward_w_joint_pos=1.0,  # [yaml] supermimic.reward
    reward_std_joint_pos=0.15,  # [yaml] supermimic.reward
    reward_w_hip_pos=1.0,  # [yaml] supermimic.reward
    reward_std_hip_pos=0.05,  # [yaml] supermimic.reward
    reward_w_hip_target=-5.0,  # [yaml] supermimic.reward
    hip_target_limit=0.384,  # [yaml] supermimic.reward
    hip_target_stop=0.454,  # [yaml] supermimic.reward
    reward_w_foot_contact=-20.0,  # [yaml] supermimic.reward
    foot_geoms=('FR_foot_collision', 'FL_foot_collision', 'RR_foot_collision', 'RL_foot_collision'),  # [yaml] supermimic.reward
    stance_height=0.015,  # [yaml] supermimic.reward
    reward_w_torque_headroom=-0.1,  # [yaml] supermimic.torque_penalty
    torque_threshold=22.0,  # [yaml] supermimic.torque_penalty: N m
    # PD twin for the imagination side: per-joint gains, clipped at the effort limit only
    # (the torque-speed limit above stays on the simulator side).
    torque_model=TorqueModelSpec(kp=tuple(KP.items()), kd=tuple(KD.items()), effort_limit=max(EFFORT.values()),
                                 plateau_torque=max(EFFORT.values()), corner_speed=1e3, decay_speed=1.0, cutoff_speed=1e4),
    torque_speed=(250.0, 26.4, (('.*_hip_joint', 425.0), ('.*_thigh_joint', 425.0), ('.*_calf_joint', 765.0))),  # [yaml] supermimic.torque_speed: stall N m, no-load rad/s, power W while motoring
    stand_height=STAND_Z,
    viewer_distance=1.8,
    # Get-up pushes [scaled].
    push_speed=(2.8, 4.2),
    push_ang_speed=3.0,
    push_down_speed=(1.0, 2.1),
    lie_height=(0.081, 0.2),
    mirror_joint_perm=MIRROR_JOINT_PERM,
    mirror_joint_sign=MIRROR_JOINT_SIGN,
    mirror_body_map=None,  # filled by astra_spec() (needs the compiled model)
)


def astra_spec(stiffness: float | None = None) -> RobotSpec:
    """The spec. ``stiffness`` (``robots.set_robot_overrides``, used by the feasibility screen)
    is the hip kp; every other kp keeps its ratio to it and every kd its damping ratio."""
    from dataclasses import replace
    from functools import partial

    spec = replace(SPEC, mirror_body_map=_mirror_body_map())
    if stiffness is not None:
        scale = float(stiffness) / KP["FR_hip_joint"]
        spec = replace(spec, entity_cfg_fn=partial(get_entity_cfg, stiffness_scale=scale))
    return spec
