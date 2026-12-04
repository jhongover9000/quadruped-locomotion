"""Unitree Go1 (12-DoF quadruped) spec: mjlab's Go1 model, ported from ``rover.py``.

The MJCF is the one shipped with mjlab (``asset_zoo/robots/unitree_go1``), the model the Go1
motion library is retargeted on (``configs/robots/go1.yaml``) and the one the
quadruped-locomotion project trains its PPO baselines on. Every tuning number says where it
comes from:

* **[mjlab go1]** ``mjlab/asset_zoo/robots/unitree_go1/go1_constants.py`` (actuators,
  collisions); the quadruped-locomotion project's ``configs/robots/go1.yaml`` uses the same
  gains, torque limits and armature, so SuperMimic and PPO policies run the same servos;
* **[rover]**    the Rover X1 value (``rover.py``), itself scaled from the G1 / paper;
* **[scaled]**   a Rover value scaled by standing height, 0.288 m vs 0.391 m: lengths x 0.74,
  velocities x sqrt(0.74) ~ 0.86 under dynamic similarity (the rule ``rover.py`` uses from the G1);
* **[paper]**    SuperMimic Tables A.1 / A.3 (dimensionless or per-joint quantities, unchanged);
* **[measured]** read off the library or the simulator by ``scripts/calibrate_scales.py``.
"""

from __future__ import annotations

from supermimic.robots.spec import (
    DomainRandomization,
    ObsNoise,
    ResetNoise,
    RobotSpec,
    SimSettings,
    StateScales,
)


def _go1_xml():
    from mjlab.asset_zoo.robots.unitree_go1.go1_constants import GO1_XML

    return GO1_XML


LEGS: tuple[str, ...] = ("FR", "FL", "RR", "RL")  # the MJCF's order
JOINT_NAMES: tuple[str, ...] = tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf"))

# The library's nominal stance (configs/robots/go1.yaml stance [0.9, -1.8], abduction 0), which
# is also mjlab's INIT_STATE without its +-0.1 rad hip splay.
HOME: dict[str, float] = {}
for _leg in LEGS:
    HOME[f"{_leg}_hip_joint"] = 0.0
    HOME[f"{_leg}_thigh_joint"] = 0.9
    HOME[f"{_leg}_calf_joint"] = -1.8
STAND_Z = 0.288  # trunk height in HOME: feet 0.265 m below the trunk + foot radius 0.023 (FK)
_S = STAND_Z / 0.391  # [scaled] length ratio to the Rover X1
_V = _S**0.5  # [scaled] velocity ratio

ROOT_BODY = "trunk"
# Feet are spheres on the calf bodies (as on the Rover): trunk, thighs and calves fix every foot.
TRACKED_BODIES: tuple[str, ...] = (ROOT_BODY,) + tuple(f"{leg}_{p}" for p in ("thigh", "calf") for leg in LEGS)
FOOT_GEOM_REGEX = r"^(FR|FL|RR|RL)_foot_collision$"


def _actuator_constants():
    """[mjlab go1] kp = I_reflected (10 Hz)^2, kd at damping ratio 2, torque limits 23.7 / 35.55 N m."""
    from mjlab.asset_zoo.robots.unitree_go1 import go1_constants as c

    return c


def get_go1_entity_cfg(domain_randomization: bool = True, stiffness_scale: float = 1.0):
    """Fresh EntityCfg: mjlab's Go1 position actuators (with reflected-inertia armature) and
    FULL_COLLISION. ``stiffness_scale`` multiplies every kp and keeps the damping ratio
    (kd x sqrt(scale)); it is 1 except for the open-loop feasibility screen."""
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    del domain_randomization  # no action delay yet (spec.dr.action_delay_substeps)
    c = _actuator_constants()
    k, d = stiffness_scale, stiffness_scale**0.5
    hip = BuiltinPositionActuatorCfg(target_names_expr=(r".*_hip_joint", r".*_thigh_joint"),
                                     stiffness=c.STIFFNESS_HIP * k, damping=c.DAMPING_HIP * d,
                                     effort_limit=c.HIP_ACTUATOR.effort_limit, armature=c.HIP_ACTUATOR.reflected_inertia)
    knee = BuiltinPositionActuatorCfg(target_names_expr=(r".*_calf_joint",),
                                      stiffness=c.STIFFNESS_KNEE * k, damping=c.DAMPING_KNEE * d,
                                      effort_limit=c.KNEE_ACTUATOR.effort_limit, armature=c.KNEE_ACTUATOR.reflected_inertia)
    # Soft limit factor 1.0 as on the Rover: the clips are cut to the model's hard range.
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, STAND_Z + 0.01), joint_pos=dict(HOME), joint_vel={".*": 0.0}),
        collisions=(c.FULL_COLLISION,),
        spec_fn=c.get_spec,
        articulation=EntityArticulationInfoCfg(actuators=(hip, knee), soft_joint_pos_limit_factor=1.0),
    )


# ---------------------------------------------------------------- mirror map
# Mirror plane x-z: FR <-> FL, RR <-> RL; the hip (abduction, axis x) negates, thigh and calf
# (axis y) keep their sign (pseudovector rule), as on the Rover. tests/test_go1_spec.py checks
# it against the model's axes and by FK.
_PAIR = {"FR": "FL", "FL": "FR", "RR": "RL", "RL": "RR"}
MIRROR_JOINT_PERM: tuple[int, ...] = tuple(3 * LEGS.index(_PAIR[leg]) + k for leg in LEGS for k in range(3))
MIRROR_JOINT_SIGN: tuple[float, ...] = (-1.0, 1.0, 1.0) * 4


def _mirror_body_map() -> dict[str, str]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(_go1_xml()))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    out = {}
    for n in names:
        leg = n[:2]
        partner = _PAIR[leg] + n[2:] if leg in _PAIR and n[2:3] == "_" else n
        assert partner in names, (n, partner)
        out[n] = partner
    return out


GO1_SPEC = RobotSpec(
    name="go1",
    xml_path=None,  # filled by go1_spec() (lives in the installed mjlab package)
    joint_names=JOINT_NAMES,
    root_body=ROOT_BODY,
    anchor_body=ROOT_BODY,
    tracked_bodies=TRACKED_BODIES,
    foot_geom_regex=FOOT_GEOM_REGEX,
    com_body=ROOT_BODY,
    action_scale={},  # [mjlab go1] GO1_ACTION_SCALE (0.25 effort / kp per joint group), per joint, filled by go1_spec()
    entity_cfg_fn=get_go1_entity_cfg,
    # Terminations. Height: [scaled] Rover 0.15 m x 0.74 = 0.11, rounded up to 0.12 (the Rover
    # rounded toward trackerlab's Go2 0.16 m the same way). Tilt: [rover] 1 - cos(60 deg).
    root_height_threshold=0.12,
    root_tilt_threshold=0.5,
    # World-model normalisation. [measured] by scripts/calibrate_scales.py (RTX 4080 Laptop,
    # 2026-11-15: 256 envs x 300 steps, all 520 Go1 library clips, mjlab Go1 gains), p95 of the
    # per-step quantities as reference replay / random policy:
    #   per-step change   root pos 0.0086/0.0079 m, rotvec 0.031/0.030 rad, lin vel 0.071/0.101 m/s,
    #                     ang vel 0.48/1.91 rad/s, q 0.048/0.051 rad, qd 1.23/3.66 rad/s
    #   integration resid dp 0.00053/0.00075 m, dth 0.0035/0.0102 rad, dq 0.0097/0.022 rad
    #   state rms         root_z 0.266/0.240 m, lin vel 0.19/0.18 m/s, ang vel 0.70/0.77 rad/s,
    #                     q 1.16/1.22, qd 1.08/1.44
    # Chosen as in rover.py: each scale at about the p95 of its quantity (the geometric mean of the
    # two regimes where they differ; rotvec kept at the Rover's 0.05), the inputs at about their rms.
    state_scales=StateScales(
        err_scale=(0.01, 0.05, 0.09, 1.0, 0.07, 2.5),
        out_scale=(0.09, 1.0, 2.5, 0.0007, 0.006, 0.015),
        in_scale=(0.26, 1.0, 0.3, 1.0, 1.2, 2.0),
        xi_friction=(0.75, 0.45),  # centre / half-width of the friction range below
        xi_bias=(0.0, 0.01),
        xi_com=(0.0, 0.025),
    ),
    obs_noise=ObsNoise(joint_pos=0.01, joint_vel=0.5, ang_vel=0.2, gravity=0.05),  # [paper] Table A.1
    dr=DomainRandomization(
        friction_range=(0.3, 1.2),  # [paper] Table A.3
        encoder_bias=0.01,  # [paper]
        # quadruped-locomotion configs/robots/go1.yaml: base_com_offset +-0.025 m on each axis
        # (trunk box 0.38 x 0.09 x 0.11 m); y and z narrowed to +-0.02 as on the Rover.
        com_offset=((-0.025, 0.025), (-0.02, 0.02), (-0.02, 0.02)),
        action_delay_substeps=(0, 0),  # off for now; the PPO baseline randomises 0-1 control steps
        eval_friction=1.0,
    ),
    reset_noise=ResetNoise(  # [scaled] Rover ranges: positions x 0.74, linear velocities x 0.86
        pose_range={"x": (-0.018, 0.018), "y": (-0.018, 0.018), "z": (-0.004, 0.004), "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        velocity_range={"x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (-0.13, 0.13), "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78)},
        joint_position_range=(-0.1, 0.1),
    ),
    # Reward kernel stds: [scaled] Rover position 0.15 -> 0.11 m, root position 0.2 -> 0.15 m,
    # linear velocity 0.5 -> 0.43 m/s; orientations and angular velocity [rover] / [paper].
    reward_std_body_pos=0.11,
    reward_std_body_ori=0.4,
    reward_std_body_lin_vel=0.43,
    reward_std_body_ang_vel=3.14,
    reward_std_root_pos=0.15,
    reward_std_root_ori=0.4,
    reward_w_action_rate=-0.1,
    reward_w_joint_limit=-2.0,
    obs_term_scale=(1.0, 5.0, 2.0, 1.0, 1.0),
    goal_term_scale=(1.0, 5.0, 1.0, 2.0, 1.0, 3.5),  # root height ~0.29 m x 3.5 -> O(1)
    # dt 0.005, decimation 4: the quadruped-locomotion tasks' 50 Hz control.
    sim=SimSettings(timestep=0.005, decimation=4, nconmax=35, njmax=250, iterations=10, ls_iterations=20),
    stand_height=STAND_Z,
    viewer_distance=1.3,
    # Get-up pushes (D22) [scaled]: Rover speeds x 0.86, lying heights x 0.74.
    push_speed=(2.4, 3.6),
    push_ang_speed=3.0,
    push_down_speed=(0.86, 1.8),
    lie_height=(0.06, 0.15),
    mirror_joint_perm=MIRROR_JOINT_PERM,
    mirror_joint_sign=MIRROR_JOINT_SIGN,
    mirror_body_map=None,  # filled by go1_spec() (needs the compiled model)
)


def go1_spec(stiffness: float | None = None) -> RobotSpec:
    """The Go1 spec. ``stiffness`` (``robots.set_robot_overrides``, used by the feasibility
    screen) is the hip / thigh kp; the calf kp keeps mjlab's ratio to it and every kd keeps
    its damping ratio."""
    import re
    from dataclasses import replace
    from functools import partial

    from mjlab.asset_zoo.robots.unitree_go1.go1_constants import GO1_ACTION_SCALE

    # Expanded from mjlab's per-group patterns to one entry per joint name: some consumers
    # (scripts/calibrate_scales.py, the open-loop screen) look joints up by name.
    scale = {j: next(v for pat, v in GO1_ACTION_SCALE.items() if re.fullmatch(pat, j)) for j in JOINT_NAMES}
    spec = replace(GO1_SPEC, xml_path=_go1_xml(), action_scale=scale, mirror_body_map=_mirror_body_map())
    if stiffness is not None:
        scale = float(stiffness) / _actuator_constants().STIFFNESS_HIP
        spec = replace(spec, entity_cfg_fn=partial(get_go1_entity_cfg, stiffness_scale=scale))
    return spec
