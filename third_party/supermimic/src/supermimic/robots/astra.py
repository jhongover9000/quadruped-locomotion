"""astra (12-DoF quadruped) spec.

GENERATED 2026-12-01 by quadruped-locomotion scripts/import_robot.py from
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
from functools import partial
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
    "FR_hip_joint": 0.015, "FR_thigh_joint": 0.015, "FR_calf_joint": 0.015,
    "FL_hip_joint": 0.015, "FL_thigh_joint": 0.015, "FL_calf_joint": 0.015,
    "RR_hip_joint": 0.015, "RR_thigh_joint": 0.015, "RR_calf_joint": 0.015,
    "RL_hip_joint": 0.015, "RL_thigh_joint": 0.015, "RL_calf_joint": 0.015,
}
FRICTIONLOSS: dict[str, float] | None = {
    "FR_hip_joint": 0.2, "FR_thigh_joint": 0.2, "FR_calf_joint": 2,
    "FL_hip_joint": 0.2, "FL_thigh_joint": 0.2, "FL_calf_joint": 2,
    "RR_hip_joint": 0.2, "RR_thigh_joint": 0.2, "RR_calf_joint": 2,
    "RL_hip_joint": 0.2, "RL_thigh_joint": 0.2, "RL_calf_joint": 2,
}
VISCOUS_DAMPING: dict[str, float] | None = None

# PACE actuator identification (Luca Macesanu, branch pace-sysid / supermimic-astra-pace, 8 Dec 2026):
# chirp 0.1-8 Hz at the policy gains, one leg per run, one value per joint type. Held-out joint RMS error
# 0.31 / 0.24 / 0.48 deg (hip / thigh / knee) against 0.78 / 1.22 / 1.32 deg for the values above.
# Opt-in per run: SM_SPEC_OVERRIDES='{"actuator": "pace"}'.
_PACE_TYPE = {"hip": (0.014, 0.75, 0.10), "thigh": (0.012, 0.42, 0.14), "calf": (0.001, 2.5, 0.0)}  # armature, friction, viscous
PACE_ARMATURE = {j: _PACE_TYPE[j.split("_")[1]][0] for j in KP}
PACE_FRICTIONLOSS = {j: _PACE_TYPE[j.split("_")[1]][1] for j in KP}
PACE_VISCOUS_DAMPING = {j: _PACE_TYPE[j.split("_")[1]][2] for j in KP}
ACTION_SCALE: dict[str, float] = {
    "FR_hip_joint": 0.15, "FR_thigh_joint": 0.15, "FR_calf_joint": 0.09375,
    "FL_hip_joint": 0.15, "FL_thigh_joint": 0.15, "FL_calf_joint": 0.09375,
    "RR_hip_joint": 0.15, "RR_thigh_joint": 0.15, "RR_calf_joint": 0.09375,
    "RL_hip_joint": 0.15, "RL_thigh_joint": 0.15, "RL_calf_joint": 0.09375,
}  # rad per unit action, as in the velocity tasks


def get_spec(trunk_mass_add: float = 0.0, trunk_com_dx: float = 0.0):
    """The MJCF. ``trunk_mass_add`` (kg) is added to the trunk with its inertia scaled in proportion;
    ``trunk_com_dx`` (m) moves the trunk COM along x. Both 0 = the MJCF as delivered (17.0 kg)."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(XML))
    if trunk_mass_add or trunk_com_dx:
        b = spec.body(ROOT_BODY)
        if trunk_mass_add:
            k = (b.mass + trunk_mass_add) / b.mass
            b.mass = b.mass * k
            if b.fullinertia is not None and any(b.fullinertia):
                b.fullinertia = [x * k for x in b.fullinertia]
            else:
                b.inertia = [x * k for x in b.inertia]
        if trunk_com_dx:
            b.ipos = [b.ipos[0] + trunk_com_dx, b.ipos[1], b.ipos[2]]
    return spec


# Robot side, 9 Dec 2026: the real Astra weighs 19.05 kg (MJCF 17.0) and its whole-body COM is ~40 mm
# behind the hip centre (MJCF -13 mm). Putting the 2.05 kg in the trunk, a trunk COM shift of -62.4 mm
# gives -40 mm; the measured -10...-70 mm spread is +3.6...-128.5 mm of trunk COM shift (DR around -62.4).
# Opt-in per run: SM_SPEC_OVERRIDES='{"real_mass": true}'.
REAL_TRUNK_MASS_ADD = 2.05
REAL_TRUNK_COM_DX = -0.0624
REAL_COM_DR_X = (-0.066, 0.066)
REAL_MASS_DR = (-1.905, 1.905)  # +-10 % of 19.05 kg, as a point mass at the trunk COM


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


def get_entity_cfg(domain_randomization: bool = True, stiffness_scale: float = 1.0, actuator: str = "default", real_mass: bool = False,
                   max_lag: int = 4):
    """Fresh EntityCfg: one position actuator per joint with the YAML's gains.
    ``stiffness_scale`` multiplies every kp and keeps the damping ratio (kd x sqrt(scale));
    it is 1 except for the open-loop feasibility screen. ``actuator="pace"`` swaps in the PACE-fitted
    armature, joint friction and viscous damping (gains and effort limit unchanged)."""
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    if actuator == "pace":
        armature, friction, viscous = PACE_ARMATURE, PACE_FRICTIONLOSS, PACE_VISCOUS_DAMPING
    elif actuator == "pace_knee":
        # PACE with the knee armature fixed (robot side, 9 Dec): 0.001 is ~15x below default and ~37x below
        # the fitted rotor inertia of the series-elastic knee; 0.015 nominal (DR 0.01-0.04 via dr.knee_armature_range)
        armature = {j: (0.015 if "calf" in j else a) for j, a in PACE_ARMATURE.items()}
        friction, viscous = PACE_FRICTIONLOSS, PACE_VISCOUS_DAMPING
    elif actuator == "default":
        armature, friction, viscous = ARMATURE, FRICTIONLOSS, VISCOUS_DAMPING
    else:
        raise ValueError(f"unknown actuator model {actuator!r}")
    k, d = stiffness_scale, stiffness_scale**0.5
    # Delay buffer in physics substeps (5 ms each): 4 = up to 20 ms; astra_spec raises it to the DR range's maximum.
    delay_kwargs = {"delay_max_lag": max(4, int(max_lag)), "delay_hold_prob": 1.0} if domain_randomization else {}
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(re.escape(j),),
            stiffness=KP[j] * k,
            damping=KD[j] * d,
            effort_limit=EFFORT[j],
            armature=armature[j],
            frictionloss=None if friction is None else friction[j],
            viscous_damping=None if viscous is None else viscous[j],
            **delay_kwargs,
        )
        for j in JOINT_NAMES
    )
    # Soft limit factor 1.0 as on the Rover: the clips are cut to the model's hard range.
    return EntityCfg(
        # joint_pos here is also q0 (obs / goal / action offset): keep HOME. Episodes start from the clip's frame.
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, STAND_Z + 0.01), joint_pos=dict(HOME), joint_vel={".*": 0.0}),
        collisions=(_collision_cfg(),),
        spec_fn=partial(get_spec, REAL_TRUNK_MASS_ADD, REAL_TRUNK_COM_DX) if real_mass else get_spec,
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
    # World-model normalisation: measured 2026-12-01 by calibrate_scales.py --robot astra --npz-dir data/npz/astra
    state_scales=StateScales(
        err_scale=(0.00400, 0.01346, 0.04327, 0.254, 0.02797, 0.735),
        out_scale=(0.04327, 0.254, 0.735, 0.000329, 0.00191, 0.00634),
        in_scale=(0.394, 1.0, 0.200, 0.676, 0.964, 1.386),
        xi_friction=(1.4, 1.1),  # centre / half-width of [0.3, 2.5]
        xi_bias=(0.0, 0.015),
        xi_com=(0.0, 0.035),
    ),
    obs_noise=ObsNoise(joint_pos=0.01, joint_vel=0.5, ang_vel=0.2, gravity=0.05),  # [paper] Table A.1
    dr=DomainRandomization(
        friction_range=(0.3, 2.5),  # widened from [0.3, 1.5] to cover rubber/carpet
        encoder_bias=0.015,  # [yaml]
        # [yaml] base_com_offset on x; y and z narrowed to 0.8 of it as on the Go1.
        com_offset=((-0.035, 0.035), (-0.028, 0.028), (-0.028, 0.028)),
        action_delay_substeps=(0, 4),  # 0-20 ms uniform (5 ms/substep)
        # hard floor only (9 Dec): every robot test is on hard ground (< 1 mm sink); 0.08 (gym mat) sank the
        # feet 24-64 mm in sim, 0.02 still ~14 mm at p95; 0.005 gives 0.7 mm median
        contact_solref_range=(0.005, 0.01),
        eval_friction=1.0,
    ),
    reset_noise=ResetNoise(  # [scaled]
        pose_range={"x": (-0.0243, 0.0243), "y": (-0.0243, 0.0243), "z": (-0.0054, 0.0054), "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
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
    # Against the 3-leg / hip-splay gait: hips track the clip (std 0.2 rad), PD targets past +-22 deg cost
    # 100 x excess^2 per hip (a 5 deg excess ~ 0.13 of a full step reward), and a foot more than 25 mm up
    # while the clip has it in stance costs 10 per metre (a 150 mm lift ~ 0.2 of a full step reward).
    # 25 mm, not 15: FL rests ~10 mm higher than the other feet in the hardware clips.
    reward_w_hip_pos=1.0,
    reward_std_hip_pos=0.2,
    reward_w_hip_target=-100.0,
    hip_target_limit=0.384,
    reward_w_foot_contact=-10.0,
    foot_stance_height=0.025,
    # Analytic PD torque for the optional torque_headroom term (off until reward_w_torque_headroom and
    # torque_threshold are set). Torque-speed: 250 (1 - |w| / 26.4) N m reaches the 30 N m cap at 23.2 rad/s;
    # the exponential below approximates the line above that. Clip joint speeds stay under ~4 rad/s.
    torque_model=TorqueModelSpec(kp=dict(KP), kd=dict(KD), effort_limit=30.0, plateau_torque=30.0,
                                 corner_speed=23.2, decay_speed=1.5, cutoff_speed=26.4),
    obs_term_scale=(1.0, 5.0, 2.0, 1.0, 1.0),
    goal_term_scale=(1.0, 5.0, 1.0, 2.0, 1.0, 2.6),  # root height x this -> O(1)
    # dt 0.005, decimation 4: the quadruped-locomotion tasks' 50 Hz control.
    sim=SimSettings(timestep=0.005, decimation=4, nconmax=35, njmax=250, iterations=10, ls_iterations=20),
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

    import json
    import os

    spec = replace(SPEC, mirror_body_map=_mirror_body_map())
    # Per-run reward overrides for ablation queues, e.g. SM_SPEC_OVERRIDES='{"reward_w_foot_contact": 0.0}'.
    # Two non-field keys: "actuator" ("default" / "pace") and "dr" (fields of DomainRandomization, lists as tuples).
    overrides = json.loads(os.environ.get("SM_SPEC_OVERRIDES", "{}"))
    actuator = overrides.pop("actuator", "default")
    real_mass = bool(overrides.pop("real_mass", False))
    dr = overrides.pop("dr", None)
    if real_mass:
        # nominal mass / COM go into the model (so DR-off evaluation uses them too); DR around them
        c = spec.dr.com_offset
        spec = replace(spec, dr=replace(spec.dr, com_offset=(REAL_COM_DR_X, c[1], c[2]), trunk_mass_add_range=REAL_MASS_DR))
    if dr:
        spec = replace(spec, dr=replace(spec.dr, **{k: tuple(v) if isinstance(v, list) else v for k, v in dr.items()}))
    if overrides:
        spec = replace(spec, **overrides)
    scale = 1.0 if stiffness is None else float(stiffness) / KP["FR_hip_joint"]
    max_lag = int(spec.dr.action_delay_substeps[1])
    if stiffness is not None or actuator != "default" or real_mass or max_lag > 4:
        spec = replace(spec, entity_cfg_fn=partial(get_entity_cfg, stiffness_scale=scale, actuator=actuator, real_mass=real_mass, max_lag=max_lag))
    return spec
