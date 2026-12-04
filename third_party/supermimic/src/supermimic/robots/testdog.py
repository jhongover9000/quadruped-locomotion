"""testdog (12-DoF quadruped) spec.

GENERATED 2026-11-16 by quadruped-locomotion scripts/import_robot.py from
configs/robots/testdog.yaml. Do not edit: change that YAML and run
``python scripts/import_robot.py --sync testdog`` there, so PPO and SuperMimic keep training
the same robot. The model under ``assets/testdog/`` is a copy of that project's MJCF.

Where the numbers come from:

* **[yaml]**    configs/robots/testdog.yaml: standing pose, PD gains, torque limits, armature,
  joint friction, randomisation ranges;
* **[scaled]**  the Go1 spec (``go1.py``) scaled by standing height, 0.274 m vs 0.288 m:
  lengths x 0.95, velocities x 0.98 (dynamic similarity, the rule ``go1.py`` uses);
* **[paper]**   SuperMimic Tables A.1 / A.3, unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

from supermimic.robots.spec import DomainRandomization, ObsNoise, ResetNoise, RobotSpec, SimSettings, StateScales

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "testdog"
XML = ASSET_DIR / "testdog.xml"

LEGS: tuple[str, ...] = ("FR", "FL", "RR", "RL")  # the MJCF's order
JOINT_NAMES: tuple[str, ...] = tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf"))

HOME: dict[str, float] = {
    "FR_hip_joint": 0, "FR_thigh_joint": 0.93331, "FR_calf_joint": -1.8049,
    "FL_hip_joint": 0, "FL_thigh_joint": 0.93331, "FL_calf_joint": -1.8049,
    "RR_hip_joint": 0, "RR_thigh_joint": 0.93331, "RR_calf_joint": -1.8049,
    "RL_hip_joint": 0, "RL_thigh_joint": 0.93331, "RL_calf_joint": -1.8049,
}  # [yaml] default_joint_pos
STAND_Z = 0.2742  # trunk height in HOME with the feet on the floor (FK)

ROOT_BODY = "trunk"
# Feet are spheres on the calf bodies: trunk, thighs and calves fix every foot.
TRACKED_BODIES: tuple[str, ...] = (ROOT_BODY,) + tuple(f"{leg}_{p}" for p in ("thigh", "calf") for leg in LEGS)
FOOT_GEOM_REGEX = r"^(FR|FL|RR|RL)_foot_collision$"
_COLLISION_REGEX = r".*_collision\d*"

# [yaml] actuator
KP: dict[str, float] = {
    "FR_hip_joint": 15.633, "FR_thigh_joint": 15.633, "FR_calf_joint": 35.175,
    "FL_hip_joint": 15.633, "FL_thigh_joint": 15.633, "FL_calf_joint": 35.175,
    "RR_hip_joint": 15.633, "RR_thigh_joint": 15.633, "RR_calf_joint": 35.175,
    "RL_hip_joint": 15.633, "RL_thigh_joint": 15.633, "RL_calf_joint": 35.175,
}
KD: dict[str, float] = {
    "FR_hip_joint": 0.99526, "FR_thigh_joint": 0.99526, "FR_calf_joint": 2.2393,
    "FL_hip_joint": 0.99526, "FL_thigh_joint": 0.99526, "FL_calf_joint": 2.2393,
    "RR_hip_joint": 0.99526, "RR_thigh_joint": 0.99526, "RR_calf_joint": 2.2393,
    "RL_hip_joint": 0.99526, "RL_thigh_joint": 0.99526, "RL_calf_joint": 2.2393,
}
EFFORT: dict[str, float] = {
    "FR_hip_joint": 25, "FR_thigh_joint": 25, "FR_calf_joint": 25,
    "FL_hip_joint": 25, "FL_thigh_joint": 25, "FL_calf_joint": 25,
    "RR_hip_joint": 25, "RR_thigh_joint": 25, "RR_calf_joint": 25,
    "RL_hip_joint": 25, "RL_thigh_joint": 25, "RL_calf_joint": 25,
}
ARMATURE: dict[str, float] = {
    "FR_hip_joint": 0.00396, "FR_thigh_joint": 0.00396, "FR_calf_joint": 0.00891,
    "FL_hip_joint": 0.00396, "FL_thigh_joint": 0.00396, "FL_calf_joint": 0.00891,
    "RR_hip_joint": 0.00396, "RR_thigh_joint": 0.00396, "RR_calf_joint": 0.00891,
    "RL_hip_joint": 0.00396, "RL_thigh_joint": 0.00396, "RL_calf_joint": 0.00891,
}
FRICTIONLOSS: dict[str, float] | None = {
    "FR_hip_joint": 0.15, "FR_thigh_joint": 0.15, "FR_calf_joint": 0.2,
    "FL_hip_joint": 0.15, "FL_thigh_joint": 0.15, "FL_calf_joint": 0.2,
    "RR_hip_joint": 0.15, "RR_thigh_joint": 0.15, "RR_calf_joint": 0.2,
    "RL_hip_joint": 0.15, "RL_thigh_joint": 0.15, "RL_calf_joint": 0.2,
}
VISCOUS_DAMPING: dict[str, float] | None = {
    "FR_hip_joint": 0.03, "FR_thigh_joint": 0.03, "FR_calf_joint": 0.03,
    "FL_hip_joint": 0.03, "FL_thigh_joint": 0.03, "FL_calf_joint": 0.03,
    "RR_hip_joint": 0.03, "RR_thigh_joint": 0.03, "RR_calf_joint": 0.03,
    "RL_hip_joint": 0.03, "RL_thigh_joint": 0.03, "RL_calf_joint": 0.03,
}
ACTION_SCALE: dict[str, float] = {
    "FR_hip_joint": 0.399795, "FR_thigh_joint": 0.399795, "FR_calf_joint": 0.177683,
    "FL_hip_joint": 0.399795, "FL_thigh_joint": 0.399795, "FL_calf_joint": 0.177683,
    "RR_hip_joint": 0.399795, "RR_thigh_joint": 0.399795, "RR_calf_joint": 0.177683,
    "RL_hip_joint": 0.399795, "RL_thigh_joint": 0.399795, "RL_calf_joint": 0.177683,
}  # rad per unit action, as in the velocity tasks


def get_spec():
    import mujoco

    return mujoco.MjSpec.from_file(str(XML))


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

    del domain_randomization  # no action delay yet (spec.dr.action_delay_substeps)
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
        )
        for j in JOINT_NAMES
    )
    # Soft limit factor 1.0 as on the Rover: the clips are cut to the model's hard range.
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, STAND_Z + 0.01), joint_pos=dict(HOME), joint_vel={".*": 0.0}),
        collisions=(_collision_cfg(),),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=1.0),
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
    name="testdog",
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
    root_height_threshold=0.11,
    root_tilt_threshold=0.5,
    # World-model normalisation: SCALED FROM THE GO1 BY STANDING HEIGHT, not measured: run scripts/calibrate_scales.py
    # --robot testdog once the motion library is built and put the result under supermimic: in the robot YAML.
    state_scales=StateScales(
        err_scale=(0.00952, 0.05, 0.0878, 1.0, 0.07, 2.5),
        out_scale=(0.0878, 1.0, 2.5, 0.000666, 0.006, 0.015),
        in_scale=(0.248, 1.0, 0.293, 1.0, 1.2, 2.0),
        xi_friction=(0.8, 0.32),  # centre / half-width of the friction range
        xi_bias=(0.0, 0.015),
        xi_com=(0.0, 0.025),
    ),
    obs_noise=ObsNoise(joint_pos=0.01, joint_vel=0.5, ang_vel=0.2, gravity=0.05),  # [paper] Table A.1
    dr=DomainRandomization(
        friction_range=(0.48, 1.12),  # [yaml] domain_randomization.friction
        encoder_bias=0.015,  # [yaml]
        # [yaml] base_com_offset on x; y and z narrowed to 0.8 of it as on the Go1.
        com_offset=((-0.025, 0.025), (-0.02, 0.02), (-0.02, 0.02)),
        action_delay_substeps=(0, 0),  # off, as on the Go1 and the Rover
        eval_friction=1.0,
    ),
    reset_noise=ResetNoise(  # [scaled]
        pose_range={"x": (-0.0171, 0.0171), "y": (-0.0171, 0.0171), "z": (-0.00381, 0.00381), "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        velocity_range={"x": (-0.293, 0.293), "y": (-0.293, 0.293), "z": (-0.127, 0.127), "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78)},
        joint_position_range=(-0.1, 0.1),
    ),
    # Reward kernel stds: positions and linear velocity [scaled]; orientations and angular
    # velocity as on the Go1.
    reward_std_body_pos=0.1,
    reward_std_body_ori=0.4,
    reward_std_body_lin_vel=0.42,
    reward_std_body_ang_vel=3.14,
    reward_std_root_pos=0.14,
    reward_std_root_ori=0.4,
    reward_w_action_rate=-0.1,
    reward_w_joint_limit=-2.0,
    obs_term_scale=(1.0, 5.0, 2.0, 1.0, 1.0),
    goal_term_scale=(1.0, 5.0, 1.0, 2.0, 1.0, 3.6),  # root height x this -> O(1)
    # dt 0.005, decimation 4: the quadruped-locomotion tasks' 50 Hz control.
    sim=SimSettings(timestep=0.005, decimation=4, nconmax=35, njmax=250, iterations=10, ls_iterations=20),
    stand_height=STAND_Z,
    viewer_distance=1.2,
    # Get-up pushes [scaled].
    push_speed=(2.3, 3.5),
    push_ang_speed=3.0,
    push_down_speed=(0.84, 1.8),
    lie_height=(0.057, 0.14),
    mirror_joint_perm=MIRROR_JOINT_PERM,
    mirror_joint_sign=MIRROR_JOINT_SIGN,
    mirror_body_map=None,  # filled by testdog_spec() (needs the compiled model)
)


def testdog_spec(stiffness: float | None = None) -> RobotSpec:
    """The spec. ``stiffness`` (``robots.set_robot_overrides``, used by the feasibility screen)
    is the hip kp; every other kp keeps its ratio to it and every kd its damping ratio."""
    from dataclasses import replace
    from functools import partial

    spec = replace(SPEC, mirror_body_map=_mirror_body_map())
    if stiffness is not None:
        scale = float(stiffness) / KP["FR_hip_joint"]
        spec = replace(spec, entity_cfg_fn=partial(get_entity_cfg, stiffness_scale=scale))
    return spec
