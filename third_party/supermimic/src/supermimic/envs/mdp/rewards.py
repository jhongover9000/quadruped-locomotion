"""Analytic BeyondMimic tracking reward in torch (plan D4/D7), plus optional joint-space terms.

One differentiable implementation shared by the simulator side (tests / logging)
and the imagination side (world-model reward head). Mirrors mjlab's
``tasks/tracking/mdp/rewards.py`` term by term, including the re-anchoring of the
reference bodies to the robot anchor in xy + yaw only
(``MotionCommand.update_relative_body_poses``).

Inputs are world-frame link quantities of the *tracked* bodies (same ordering as
the robot spec's ``tracked_bodies``), the anchor being one of them (``anchor_index``).
Rewards are returned already weighted and multiplied by ``dt`` like mjlab's reward
manager (``scale_rewards_by_dt=True``).

Joint-space tracking (``motion_joint_pos`` / ``motion_joint_vel``, optional):
``exp(-mean_sq_error / std^2)`` over all joints; weight 0 on the G1 (paper recipe) and the Rover.
Useful on robots with many joints, where many configurations put the tracked bodies in nearly
the same poses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_box_minus, quat_inv, quat_mul, yaw_quat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class TrackingRewardCfg:
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin_vel: float = 1.0
    std_body_ang_vel: float = 3.14
    std_root_pos: float = 0.3
    std_root_ori: float = 0.4
    std_joint_pos: float = 1.0
    std_joint_vel: float = 1.0
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_lin_vel: float = 1.0
    w_body_ang_vel: float = 1.0
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_joint_pos: float = 0.0
    w_joint_vel: float = 0.0
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    w_torque_headroom: float = 0.0  # optional: weight on sum_j relu(|tau_j| - threshold)^2; 0 = term off
    torque_threshold: float = 0.0  # N*m, the actuator's continuous rating
    # Optional quadruped terms (0 = off): hip joint tracking, hip PD-target limit, foot stance match.
    w_hip_pos: float = 0.0
    std_hip_pos: float = 0.2
    w_hip_target: float = 0.0
    hip_target_limit: float = 0.384
    w_foot_contact: float = 0.0
    stance_height: float = 0.025
    stance_max_speed: float = 0.0  # > 0: clip foot must also move slower than this (m/s) to count as stance in foot_contact/foot_swing
    w_foot_swing: float = 0.0  # per metre a foot is below the clip's foot while the clip has it in swing
    # < 0: a stance foot costs its height above ``stance_height`` (the first version). >= 0: it costs its height
    # above the robot's lowest foot, plus the clip's offset of that foot above the clip's lowest foot, plus this
    # margin (m): no free zone, and independent of how far the feet sink into a soft contact.
    foot_contact_margin: float = -1.0
    w_foot_stance_vel: float = 0.0  # per m/s of summed foot speed while the clip stands still (sinking-proof)
    w_foot_slip: float = 0.0  # per m/s of horizontal foot speed while the clip has that foot in stance, walking included
    w_base_stance_vel: float = 0.0  # per m/s of trunk horizontal speed while the clip stands still (hold-still drift)
    w_base_stance_tilt: float = 0.0  # per rad of trunk tilt off the clip's while the clip stands still (hold-still lean)
    w_base_stance_pose: float = 0.0  # per rad of mean joint error while the clip stands still (hold-pose posture)
    w_base_stance_height: float = 0.0  # per m of trunk height error while the clip stands still (standing tall / crouched)
    hip_idx: tuple[int, ...] = ()
    hip_q0: tuple[float, ...] = ()
    hip_scale: tuple[float, ...] = ()
    foot_body_idx: tuple[int, ...] = ()  # tracked-body index of each foot's parent body
    foot_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # foot geom position in that body
    foot_radius: float = 0.0
    dt: float = 0.02

    @staticmethod
    def from_robot(spec, dt: float = 0.02) -> "TrackingRewardCfg":
        geo = _quadruped_geometry(spec) if (spec.reward_w_hip_pos or spec.reward_w_hip_target or spec.reward_w_foot_contact or spec.reward_w_foot_swing or spec.reward_w_foot_stance_vel or spec.reward_w_base_stance_vel or spec.reward_w_base_stance_tilt
                                          or spec.reward_w_base_stance_pose or spec.reward_w_base_stance_height
                                          or getattr(spec, "reward_w_foot_slip", 0.0)) else {}
        return TrackingRewardCfg(
            w_foot_swing=spec.reward_w_foot_swing,
            w_foot_slip=getattr(spec, "reward_w_foot_slip", 0.0),
            foot_contact_margin=spec.foot_contact_margin,
            w_foot_stance_vel=spec.reward_w_foot_stance_vel,
            w_base_stance_vel=spec.reward_w_base_stance_vel,
            w_base_stance_tilt=spec.reward_w_base_stance_tilt,
            w_base_stance_pose=spec.reward_w_base_stance_pose,
            w_base_stance_height=spec.reward_w_base_stance_height,
            w_hip_pos=spec.reward_w_hip_pos,
            std_hip_pos=spec.reward_std_hip_pos,
            w_hip_target=spec.reward_w_hip_target,
            hip_target_limit=spec.hip_target_limit,
            w_foot_contact=spec.reward_w_foot_contact,
            stance_height=spec.foot_stance_height,
            stance_max_speed=getattr(spec, "foot_stance_max_speed", 0.0),
            **geo,
            w_torque_headroom=spec.reward_w_torque_headroom,
            torque_threshold=spec.torque_threshold,
            std_body_pos=spec.reward_std_body_pos,
            std_body_ori=spec.reward_std_body_ori,
            std_body_lin_vel=spec.reward_std_body_lin_vel,
            std_body_ang_vel=spec.reward_std_body_ang_vel,
            std_root_pos=spec.reward_std_root_pos,
            std_root_ori=spec.reward_std_root_ori,
            std_joint_pos=spec.reward_std_joint_pos,
            std_joint_vel=spec.reward_std_joint_vel,
            w_joint_pos=spec.reward_w_joint_pos,
            w_joint_vel=spec.reward_w_joint_vel,
            w_action_rate=spec.reward_w_action_rate,
            w_joint_limit=spec.reward_w_joint_limit,
            dt=dt,
        )

    @property
    def max_step_reward(self) -> float:
        return self.dt * (self.w_body_pos + self.w_body_ori + self.w_body_lin_vel + self.w_body_ang_vel + self.w_root_pos + self.w_root_ori + self.w_joint_pos + self.w_joint_vel + self.w_hip_pos)

    @property
    def term_names(self) -> tuple[str, ...]:
        names = ["motion_global_root_pos", "motion_global_root_ori", "motion_body_pos", "motion_body_ori", "motion_body_lin_vel", "motion_body_ang_vel"]
        if self.w_joint_pos != 0.0:
            names.append("motion_joint_pos")
        if self.w_joint_vel != 0.0:
            names.append("motion_joint_vel")
        if self.w_hip_pos != 0.0:
            names.append("motion_hip_pos")
        names += ["action_rate_l2", "joint_limit"]
        if self.w_torque_headroom != 0.0:
            names.append("torque_headroom")
        if self.w_hip_target != 0.0:
            names.append("hip_target")
        if self.w_foot_contact != 0.0:
            names.append("foot_contact")
        if self.w_foot_swing != 0.0:
            names.append("foot_swing")
        if self.w_foot_stance_vel != 0.0:
            names.append("foot_stance_vel")
        if self.w_foot_slip != 0.0:
            names.append("foot_slip")
        if self.w_base_stance_vel != 0.0:
            names.append("base_stance_vel")
        if self.w_base_stance_tilt != 0.0:
            names.append("base_stance_tilt")
        if self.w_base_stance_pose != 0.0:
            names.append("base_stance_pose")
        if self.w_base_stance_height != 0.0:
            names.append("base_stance_height")
        return tuple(names)


def _quadruped_geometry(spec) -> dict:
    """Hip joint indices, their q0 and action scale, and each foot geom's parent body (as an index into
    the tracked bodies) and offset, read from the spec and its MJCF."""
    import re

    import mujoco

    hip_idx = tuple(i for i, n in enumerate(spec.joint_names) if "hip" in n)
    scale = spec.action_scale_dict()
    init = spec.entity_cfg_fn(False).init_state.joint_pos
    q0 = [float(next((v for k, v in init.items() if re.fullmatch(k, n)), 0.0)) for n in spec.joint_names]
    m = spec.load_model()
    rx = re.compile(spec.foot_geom_regex)
    feet = [g for g in range(m.ngeom) if rx.match(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
    parents = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in feet]
    return dict(
        hip_idx=hip_idx,
        hip_q0=tuple(float(q0[i]) for i in hip_idx),
        hip_scale=tuple(float(scale[spec.joint_names[i]]) for i in hip_idx),
        foot_body_idx=tuple(spec.tracked_bodies.index(p) for p in parents),
        foot_offset=tuple(float(x) for x in m.geom_pos[feet[0]]),
        foot_radius=float(m.geom_size[feet[0], 0]),
    )


def foot_clearance(body_pos_w: torch.Tensor, body_quat_w: torch.Tensor, cfg: "TrackingRewardCfg") -> torch.Tensor:
    """Height of each foot's lowest point above z = 0 (N, n_feet)."""
    idx = list(cfg.foot_body_idx)
    p, q = body_pos_w[..., idx, :], body_quat_w[..., idx, :]
    off = torch.tensor(cfg.foot_offset, device=p.device, dtype=p.dtype).expand_as(p)
    return (p + quat_apply(q, off))[..., 2] - cfg.foot_radius


def foot_velocity(body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, cfg: "TrackingRewardCfg") -> torch.Tensor:
    """World velocity of each foot sphere's centre (N, n_feet, 3): v_body + w x r."""
    idx = list(cfg.foot_body_idx)
    q = body_quat_w[..., idx, :]
    off = torch.tensor(cfg.foot_offset, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 3)
    r = quat_apply(q, off)
    return body_lin_vel_w[..., idx, :] + torch.cross(body_ang_vel_w[..., idx, :], r, dim=-1)


def quadruped_terms(joint_pos, ref_joint_pos, action, body_pos_w, body_quat_w, ref_body_pos_w, ref_body_quat_w, cfg: "TrackingRewardCfg",
                    body_lin_vel_w=None, body_ang_vel_w=None, ref_joint_vel=None,
                    ref_body_lin_vel_w=None, ref_body_ang_vel_w=None) -> dict[str, torch.Tensor]:
    """Unweighted hip-tracking kernel, hip-target excess cost and foot-stance mismatch costs (N,) each."""
    out = {}
    hip = list(cfg.hip_idx)
    if cfg.w_hip_pos != 0.0:
        e = ((ref_joint_pos[..., hip] - joint_pos[..., hip]) ** 2).mean(-1)
        out["motion_hip_pos"] = torch.exp(-e / cfg.std_hip_pos**2)
    if cfg.w_hip_target != 0.0:
        q0 = torch.tensor(cfg.hip_q0, device=action.device, dtype=action.dtype)
        sc = torch.tensor(cfg.hip_scale, device=action.device, dtype=action.dtype)
        target = q0 + sc * action[..., hip]
        out["hip_target"] = ((target.abs() - cfg.hip_target_limit).clamp(min=0.0) ** 2).sum(-1)
    if cfg.w_foot_slip != 0.0:
        # Skating: in sim a dragged foot slides forward and still counts as travel; on the robot it grips.
        # Only foot speed BEYOND the clip's own foot speed counts: the clips' feet are low (median 1-17 mm) and
        # moving (0.2 m/s) in most frames under the stance height, so raw foot speed there punished stepping.
        assert ref_body_lin_vel_w is not None, "foot_slip needs the reference body velocities"
        in_stance = (foot_clearance(ref_body_pos_w, ref_body_quat_w, cfg) < cfg.stance_height).to(body_pos_w.dtype)
        v = foot_velocity(body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, cfg)[..., :2].norm(dim=-1)
        v_ref = foot_velocity(ref_body_pos_w, ref_body_quat_w, ref_body_lin_vel_w, ref_body_ang_vel_w, cfg)[..., :2].norm(dim=-1)
        out["foot_slip"] = (in_stance * (v - v_ref - 0.05).clamp(min=0.0)).sum(-1)
    if (cfg.w_foot_stance_vel != 0.0 or cfg.w_base_stance_vel != 0.0 or cfg.w_base_stance_tilt != 0.0
            or cfg.w_base_stance_pose != 0.0 or cfg.w_base_stance_height != 0.0):
        # Only while the clip stands still (all feet down, every reference joint slower than 0.2 rad/s):
        # hold-still and the standing ends of the trot clips. Foot speed is unaffected by soft-contact sinking.
        all_down = (foot_clearance(ref_body_pos_w, ref_body_quat_w, cfg) < cfg.stance_height).all(-1)
        static = (all_down & (ref_joint_vel.abs().amax(-1) < 0.2)).to(body_pos_w.dtype)
        if cfg.w_foot_stance_vel != 0.0:
            v = foot_velocity(body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, cfg)
            out["foot_stance_vel"] = static * v.norm(dim=-1).sum(-1)
        if cfg.w_base_stance_vel != 0.0:
            # tracked body 0 is the root (trunk): its horizontal speed is the hold-still drift
            out["base_stance_vel"] = static * body_lin_vel_w[..., 0, :2].norm(dim=-1)
        if cfg.w_base_stance_tilt != 0.0:
            # Gravity direction in the trunk frame, robot against clip: its x / y parts are sin(pitch) / sin(roll),
            # so the norm of the difference is the tilt error in rad (small angles). Linear, so it keeps pulling
            # towards level (an exp kernel with std 0.4 rad, as on the root orientation, barely notices 8 deg).
            down = torch.zeros_like(body_pos_w[..., 0, :])
            down[..., 2] = -1.0
            g = quat_apply(quat_inv(body_quat_w[..., 0, :]), down)[..., :2]
            g_ref = quat_apply(quat_inv(ref_body_quat_w[..., 0, :]), down)[..., :2]
            out["base_stance_tilt"] = static * (g - g_ref).norm(dim=-1)
        if cfg.w_base_stance_pose != 0.0:
            # The leg pose, not only the trunk: a level trunk can be bought by straightening the knees (ssoftb2,
            # 9 Dec). Linear in the mean joint error so it keeps pulling into the hold pose.
            out["base_stance_pose"] = static * (joint_pos - ref_joint_pos).abs().mean(-1)
        if cfg.w_base_stance_height != 0.0:
            # tracked body 0 is the trunk; world z is absolute here (foot_clearance relies on it too)
            out["base_stance_height"] = static * (body_pos_w[..., 0, 2] - ref_body_pos_w[..., 0, 2]).abs()
    if cfg.w_foot_contact != 0.0 or cfg.w_foot_swing != 0.0:
        ref_c = foot_clearance(ref_body_pos_w, ref_body_quat_w, cfg)
        rob_c = foot_clearance(body_pos_w, body_quat_w, cfg)
        stance = ref_c < cfg.stance_height
        if cfg.stance_max_speed > 0.0:
            # The robot clips' swings stay under stance_height for ~70% of the swing (peaks 46-63 mm), so a
            # height-only label calls most of each swing "stance" and foot_contact (one-sided) then charges any
            # timing lag of a full-height step but nothing for a lowered one: steps shrank to ~25 mm (11 Dec).
            assert ref_body_lin_vel_w is not None, "stance_max_speed needs the reference body velocities"
            v_ref = foot_velocity(ref_body_pos_w, ref_body_quat_w, ref_body_lin_vel_w, ref_body_ang_vel_w, cfg)[..., :2].norm(dim=-1)
            stance = stance & (v_ref < cfg.stance_max_speed)
        stance = stance.to(body_pos_w.dtype)
        if cfg.w_foot_contact != 0.0:
            if cfg.foot_contact_margin >= 0.0:
                # Relative to the robot's lowest foot (cancels sinking into soft contacts, 10-25 mm under the
                # contact randomisation) plus the clip's own offset of this foot above its lowest foot.
                ref_rel = ref_c - ref_c.amin(-1, keepdim=True)
                allowed = rob_c.amin(-1, keepdim=True) + ref_rel + cfg.foot_contact_margin
            else:
                allowed = torch.full_like(rob_c, cfg.stance_height)
            out["foot_contact"] = (stance * (rob_c - allowed).clamp(min=0.0)).sum(-1)
        if cfg.w_foot_swing != 0.0:
            out["foot_swing"] = ((1.0 - stance) * (ref_c - rob_c).clamp(min=0.0)).sum(-1)
    return out


# ---------------------------------------------------------------- torque headroom (optional)


@dataclass
class TorqueModel:
    """Analytic actuator torque for the imagination side: a PD servo clipped to its torque–speed
    curve, as tensors (for robots whose spec sets ``torque_model``; none of the shipped ones does)."""

    kp: torch.Tensor  # (nj,)
    kd: torch.Tensor  # (nj,)
    action_scale: torch.Tensor  # (nj,) or scalar
    default_joint_pos: torch.Tensor  # (nj,)
    effort_limit: float
    plateau_torque: float
    corner_speed: float
    decay_speed: float
    cutoff_speed: float


# Kept out of torch.compile (as on supermimic-astra-pace, d17c952): inside the compiled imagination step it
# died with "CUDA error: illegal memory access" on the RTX PRO 6000 (torch 2.11), 9 Dec.
@torch.compiler.disable
def analytic_actuator_torque(joint_pos: torch.Tensor, joint_vel: torch.Tensor, action: torch.Tensor, tm: TorqueModel, encoder_bias: torch.Tensor | None = None) -> torch.Tensor:
    """tau = clip(kp (q0 + scale a - bias - q) - kd qd, +-min(curve(qd), effort_limit)), (N, nj).

    The simulator evaluates the same law at every physics substep on the *delayed* target and the
    state at that substep; this proxy uses the step's clean action and the end-of-step state (the
    quantities the world model predicts). ``encoder_bias`` (xi) is subtracted from the target like
    mjlab's action term does; without it the proxy is off by at most kp * bias (0.1 N*m here)."""
    target = tm.default_joint_pos + tm.action_scale * action
    if encoder_bias is not None:
        target = target - encoder_bias
    torque = tm.kp * (target - joint_pos) - tm.kd * joint_vel
    w = joint_vel.abs()
    limit = tm.plateau_torque * torch.exp(-(w - tm.corner_speed).clamp(min=0.0) / tm.decay_speed)
    limit = torch.where(w >= tm.cutoff_speed, torch.zeros_like(limit), limit).clamp(max=tm.effort_limit)
    return torch.clamp(torque, -limit, limit)


def torque_headroom(torque: torch.Tensor, threshold: float) -> torch.Tensor:
    """sum_j relu(|tau_j| - threshold)^2 (N,): zero below the continuous rating, quadratic above."""
    return ((torque.abs() - threshold).clamp(min=0.0) ** 2).sum(-1)


def reanchor_reference(
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_anchor_pos_w: torch.Tensor,
    ref_anchor_quat_w: torch.Tensor,
    robot_anchor_pos_w: torch.Tensor,
    robot_anchor_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Express the reference bodies in a frame that shares the robot anchor's xy position and yaw.

    Exactly mjlab's ``update_relative_body_poses``: z, roll and pitch stay those of the reference.
    Shapes: bodies (N, B, ·), anchors (N, ·).
    """
    nb = ref_body_pos_w.shape[-2]
    delta_pos = robot_anchor_pos_w.clone()
    delta_pos = torch.cat([delta_pos[..., :2], ref_anchor_pos_w[..., 2:3]], dim=-1)  # (N,3)
    delta_ori = yaw_quat(quat_mul(robot_anchor_quat_w, quat_inv(ref_anchor_quat_w)))  # (N,4)
    delta_ori_b = delta_ori[..., None, :].expand(*delta_ori.shape[:-1], nb, 4)
    rel_quat = quat_mul(delta_ori_b, ref_body_quat_w)
    rel_pos = delta_pos[..., None, :] + quat_apply(delta_ori_b, ref_body_pos_w - ref_anchor_pos_w[..., None, :])
    return rel_pos, rel_quat


def _sq_quat_err(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Squared geodesic angle between quaternions, smooth at zero (== quat_error_magnitude**2)."""
    v = quat_box_minus(q1, q2)
    return (v * v).sum(-1)


def tracking_reward_terms(
    *,
    robot_body_pos_w: torch.Tensor,
    robot_body_quat_w: torch.Tensor,
    robot_body_lin_vel_w: torch.Tensor,
    robot_body_ang_vel_w: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_body_lin_vel_w: torch.Tensor,
    ref_body_ang_vel_w: torch.Tensor,
    anchor_index: int,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    joint_pos: torch.Tensor,
    soft_limits: torch.Tensor,  # (nj, 2) or (N, nj, 2)
    cfg: TrackingRewardCfg,
    joint_vel: torch.Tensor | None = None,
    ref_joint_pos: torch.Tensor | None = None,
    ref_joint_vel: torch.Tensor | None = None,
    torque: torch.Tensor | None = None,  # (N, nj) actuator torque of the step, for the torque_headroom term
) -> dict[str, torch.Tensor]:
    """Per-term weighted, dt-scaled rewards (N,) plus 'total'."""
    ra_pos = robot_body_pos_w[..., anchor_index, :]
    ra_quat = robot_body_quat_w[..., anchor_index, :]
    ma_pos = ref_body_pos_w[..., anchor_index, :]
    ma_quat = ref_body_quat_w[..., anchor_index, :]
    rel_pos, rel_quat = reanchor_reference(ref_body_pos_w, ref_body_quat_w, ma_pos, ma_quat, ra_pos, ra_quat)

    e_root_pos = ((ma_pos - ra_pos) ** 2).sum(-1)
    e_root_ori = _sq_quat_err(ma_quat, ra_quat)
    e_body_pos = ((rel_pos - robot_body_pos_w) ** 2).sum(-1).mean(-1)
    e_body_ori = _sq_quat_err(rel_quat, robot_body_quat_w).mean(-1)
    e_body_lin = ((ref_body_lin_vel_w - robot_body_lin_vel_w) ** 2).sum(-1).mean(-1)
    e_body_ang = ((ref_body_ang_vel_w - robot_body_ang_vel_w) ** 2).sum(-1).mean(-1)

    lo = soft_limits[..., 0]
    hi = soft_limits[..., 1]
    out = (-(joint_pos - lo)).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)
    joint_limit = out.sum(-1)
    action_rate = ((action - prev_action) ** 2).sum(-1)

    dt = cfg.dt
    terms = {
        "motion_global_root_pos": dt * cfg.w_root_pos * torch.exp(-e_root_pos / cfg.std_root_pos**2),
        "motion_global_root_ori": dt * cfg.w_root_ori * torch.exp(-e_root_ori / cfg.std_root_ori**2),
        "motion_body_pos": dt * cfg.w_body_pos * torch.exp(-e_body_pos / cfg.std_body_pos**2),
        "motion_body_ori": dt * cfg.w_body_ori * torch.exp(-e_body_ori / cfg.std_body_ori**2),
        "motion_body_lin_vel": dt * cfg.w_body_lin_vel * torch.exp(-e_body_lin / cfg.std_body_lin_vel**2),
        "motion_body_ang_vel": dt * cfg.w_body_ang_vel * torch.exp(-e_body_ang / cfg.std_body_ang_vel**2),
    }
    if cfg.w_joint_pos != 0.0:
        assert ref_joint_pos is not None, "joint-space reward needs the reference joint positions"
        e_q = ((ref_joint_pos - joint_pos) ** 2).mean(-1)
        terms["motion_joint_pos"] = dt * cfg.w_joint_pos * torch.exp(-e_q / cfg.std_joint_pos**2)
    if cfg.w_joint_vel != 0.0:
        assert ref_joint_vel is not None and joint_vel is not None, "joint-space reward needs the joint velocities"
        e_qd = ((ref_joint_vel - joint_vel) ** 2).mean(-1)
        terms["motion_joint_vel"] = dt * cfg.w_joint_vel * torch.exp(-e_qd / cfg.std_joint_vel**2)
    quad = quadruped_terms(joint_pos, ref_joint_pos, action, robot_body_pos_w, robot_body_quat_w, ref_body_pos_w, ref_body_quat_w, cfg,
                           robot_body_lin_vel_w, robot_body_ang_vel_w, ref_joint_vel, ref_body_lin_vel_w, ref_body_ang_vel_w)
    if "motion_hip_pos" in quad:
        terms["motion_hip_pos"] = dt * cfg.w_hip_pos * quad["motion_hip_pos"]
    terms["action_rate_l2"] = dt * cfg.w_action_rate * action_rate
    terms["joint_limit"] = dt * cfg.w_joint_limit * joint_limit
    if cfg.w_torque_headroom != 0.0:
        assert torque is not None, "torque_headroom reward needs the actuator torque"
        terms["torque_headroom"] = dt * cfg.w_torque_headroom * torque_headroom(torque, cfg.torque_threshold)
    if "hip_target" in quad:
        terms["hip_target"] = dt * cfg.w_hip_target * quad["hip_target"]
    if "foot_contact" in quad:
        terms["foot_contact"] = dt * cfg.w_foot_contact * quad["foot_contact"]
    if "foot_swing" in quad:
        terms["foot_swing"] = dt * cfg.w_foot_swing * quad["foot_swing"]
    if "foot_stance_vel" in quad:
        terms["foot_stance_vel"] = dt * cfg.w_foot_stance_vel * quad["foot_stance_vel"]
    if "foot_slip" in quad:
        terms["foot_slip"] = dt * cfg.w_foot_slip * quad["foot_slip"]
    if "base_stance_vel" in quad:
        terms["base_stance_vel"] = dt * cfg.w_base_stance_vel * quad["base_stance_vel"]
    if "base_stance_tilt" in quad:
        terms["base_stance_tilt"] = dt * cfg.w_base_stance_tilt * quad["base_stance_tilt"]
    if "base_stance_pose" in quad:
        terms["base_stance_pose"] = dt * cfg.w_base_stance_pose * quad["base_stance_pose"]
    if "base_stance_height" in quad:
        terms["base_stance_height"] = dt * cfg.w_base_stance_height * quad["base_stance_height"]
    total = terms["motion_global_root_pos"]
    for k, v in terms.items():
        if k != "motion_global_root_pos":
            total = total + v
    terms["total"] = total
    return terms


# ---------------------------------------------------------------- mjlab reward terms (simulator side)


def torque_model_for(spec, entity, device) -> TorqueModel | None:
    """Analytic twin of the robot's PD + torque-curve actuator (None when the term is off): gains and
    curve from the spec, q0 from the entity, the per-joint action scale from the spec's scale rule."""
    import re

    tm = spec.torque_model
    if tm is None or spec.reward_w_torque_headroom == 0.0:
        return None
    q0 = entity.data.default_joint_pos[0].clone()

    def per_joint(v):  # scalar, or {joint-name regex: value} -> (nj,) tensor in entity joint order
        if isinstance(v, dict):
            return torch.tensor([float(next(x for k, x in v.items() if re.fullmatch(k, n))) for n in entity.joint_names], device=device)
        return torch.full_like(q0, float(v))

    return TorqueModel(kp=per_joint(tm.kp), kd=per_joint(tm.kd), action_scale=per_joint(spec.action_scale), default_joint_pos=q0, effort_limit=tm.effort_limit,
                       plateau_torque=tm.plateau_torque, corner_speed=tm.corner_speed, decay_speed=tm.decay_speed, cutoff_speed=tm.cutoff_speed)


def torque_headroom_cost(env: "ManagerBasedRlEnv", asset_cfg, threshold: float, robot: str, action_name: str = "joint_pos") -> torch.Tensor:
    """Torque-headroom cost sum_j relu(|tau_j| - threshold)^2 (optional, needs ``spec.torque_model``).

    The torque is the *analytic* servo law on the end-of-step state, the executed (noisy) raw action
    and the entity's encoder bias — the same function the imagination side evaluates on the predicted
    state and the clean action (``AnalyticHeads.reward``), so the two sides agree by construction.
    It is not mjlab's ``actuator_force``: that is the PD output of the *last physics substep* (one
    substep older than the state the reward sees, and a stiff servo's standing jitter at its PD
    frequency can move it by up to ~0.8 N*m within a substep), which no state-based reward can reproduce.
    ``scripts/eval_torque_budget.py`` reports the physical ``actuator_force`` budget separately."""
    from supermimic.robots import get_robot_spec

    cache = env.__dict__.setdefault("_sm_torque_models", {})
    tm = cache.get(asset_cfg.name)
    if tm is None:
        tm = cache[asset_cfg.name] = torque_model_for(get_robot_spec(robot), env.scene[asset_cfg.name], env.device)
    asset = env.scene[asset_cfg.name]
    a_exec = env.action_manager.get_term(action_name).executed_raw
    tau = analytic_actuator_torque(asset.data.joint_pos, asset.data.joint_vel, a_exec, tm, asset.data.encoder_bias)
    return torque_headroom(tau, threshold)


def motion_joint_pos_error_exp(env: "ManagerBasedRlEnv", command_name: str, std: float) -> torch.Tensor:
    """Joint-space position tracking, ``exp(-mean_sq / std^2)`` (optional term)."""
    cmd = env.command_manager.get_term(command_name)
    error = torch.square(cmd.joint_pos - cmd.robot_joint_pos)
    return torch.exp(-error.mean(dim=-1) / std**2)


def quadruped_term(env: "ManagerBasedRlEnv", command_name: str, term: str, cfg: TrackingRewardCfg, action_name: str = "joint_pos") -> torch.Tensor:
    """Simulator side of ``quadruped_terms`` (same function as the imagination side); ``term`` picks one."""
    cmd = env.command_manager.get_term(command_name)
    action = env.action_manager.get_term(action_name).raw_action
    out = quadruped_terms(cmd.robot_joint_pos, cmd.joint_pos, action, cmd.robot_body_pos_w, cmd.robot_body_quat_w, cmd.body_pos_w, cmd.body_quat_w, cfg,
                          cmd.robot_body_lin_vel_w, cmd.robot_body_ang_vel_w, cmd.joint_vel, cmd.body_lin_vel_w, cmd.body_ang_vel_w)
    return out[term]


def motion_joint_vel_error_exp(env: "ManagerBasedRlEnv", command_name: str, std: float) -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    error = torch.square(cmd.joint_vel - cmd.robot_joint_vel)
    return torch.exp(-error.mean(dim=-1) / std**2)
