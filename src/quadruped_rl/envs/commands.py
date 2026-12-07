"""Velocity commands: what the policy is asked to do.

Each environment samples (vx*, vy*, wz*) uniformly from the task YAML ranges, holds it
for resample_interval_s, then samples again. A fraction of environments is told to
stand still so the policy also learns a stable stance.

Heading commands (``heading_fraction`` > 0, as in legged_gym): that share of environments
also samples a target heading in [-pi, pi], and mjlab replaces their wz* every step with
heading_stiffness * heading error (clipped to the ang_vel_z range), so the robot turns to
the heading and then walks straight. The other environments keep their sampled wz*.
Evaluation turns heading commands off (evaluation/rollout.py ``eval_task``).

Command ramp (``ramp_lin_acc`` m/s^2, ``ramp_ang_acc`` rad/s^2; null or absent: off), as
the robot's server ramps its commands: the command the policy observes and the rewards use
(``term.command``) moves towards the target above (sampled, standing, heading-derived wz*)
by at most ramp_lin_acc * dt on the planar (vx, vy) vector and ramp_ang_acc * dt on wz each
env step, starting from zero at every episode start. The target stays in mjlab's
``vel_command_b``. Evaluation turns the ramp off too (``eval_task``), because the scripted
schedules write ``vel_command_b`` directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

COMMAND_NAME = "twist"
RAMP_KEYS = ("ramp_lin_acc", "ramp_ang_acc")


def ramp_step(current: torch.Tensor, target: torch.Tensor, max_lin, max_ang) -> torch.Tensor:
    """[N, 3] (vx, vy, wz) moved from ``current`` towards ``target`` by at most ``max_lin``
    on the planar vector and ``max_ang`` on wz (floats, or [N] tensors; None: jump to the
    target)."""
    out = target.clone()
    if max_lin is not None:
        lim = torch.as_tensor(max_lin, dtype=current.dtype, device=current.device)
        lim = lim[:, None] if lim.ndim == 1 else lim
        delta = target[:, :2] - current[:, :2]
        norm = torch.norm(delta, dim=1, keepdim=True)
        scale = torch.clamp(lim / norm.clamp(min=1e-12), max=1.0)
        out[:, :2] = current[:, :2] + delta * scale
    if max_ang is not None:
        lim = torch.as_tensor(max_ang, dtype=current.dtype, device=current.device)
        delta = target[:, 2] - current[:, 2]
        out[:, 2] = current[:, 2] + torch.maximum(torch.minimum(delta, lim), -lim)
    return out


class RampedVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand whose observed command is rate-limited towards the target."""

    cfg: RampedVelocityCommandCfg

    def __init__(self, cfg: RampedVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.ramped_command = torch.zeros(self.num_envs, 3, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.ramped_command

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        self.ramped_command[env_ids] = 0.0
        return extras

    def compute(self, dt, env_ids=None) -> None:
        # dt: a float, or a per-env tensor with env_ids None (0 for envs reset this step,
        # so a fresh episode starts at zero command).
        super().compute(dt, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        step = dt.to(self.device) if isinstance(dt, torch.Tensor) else float(dt)
        lin = None if self.cfg.ramp_lin_acc is None else self.cfg.ramp_lin_acc * step
        ang = None if self.cfg.ramp_ang_acc is None else self.cfg.ramp_ang_acc * step
        self.ramped_command[ids] = ramp_step(self.ramped_command[ids], self.vel_command_b[ids],
                                             lin, ang)

    def _update_metrics(self) -> None:
        # mjlab's metrics, against the command the policy actually sees
        max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
        cmd, data = self.ramped_command, self.robot.data
        self.metrics["error_vel_xy"] += (
            torch.norm(cmd[:, :2] - data.root_link_lin_vel_b[:, :2], dim=-1) / max_command_step)
        self.metrics["error_vel_yaw"] += (
            torch.abs(cmd[:, 2] - data.root_link_ang_vel_b[:, 2]) / max_command_step)


@dataclass(kw_only=True)
class RampedVelocityCommandCfg(UniformVelocityCommandCfg):
    ramp_lin_acc: float | None = None
    """m/s^2 on the planar command vector; None: no ramp."""
    ramp_ang_acc: float | None = None
    """rad/s^2 on wz; None: no ramp."""

    def build(self, env) -> RampedVelocityCommand:
        return RampedVelocityCommand(self, env)


def _ramp_value(cmd_cfg: dict, key: str) -> float | None:
    value = cmd_cfg.get(key)
    if value is None:
        return None
    if not float(value) > 0:
        raise ValueError(f"commands.{key} must be positive (or null for no ramp), got {value}")
    return float(value)


def make_velocity_command(cmd_cfg: dict) -> UniformVelocityCommandCfg:
    interval = float(cmd_cfg.get("resample_interval_s", 10.0))
    heading_fraction = float(cmd_cfg.get("heading_fraction", 0.0))
    if heading_fraction > 0.0:
        heading = {"heading_command": True, "rel_heading_envs": heading_fraction,
                   "heading_control_stiffness": float(cmd_cfg.get("heading_stiffness", 1.0))}
    else:
        heading = {"heading_command": False, "rel_heading_envs": 0.0}
    ramp = {k: _ramp_value(cmd_cfg, k) for k in RAMP_KEYS}
    ramped = any(v is not None for v in ramp.values())
    cls = RampedVelocityCommandCfg if ramped else UniformVelocityCommandCfg
    return cls(
        entity_name="robot",
        resampling_time_range=(interval, interval),
        rel_standing_envs=float(cmd_cfg.get("standing_fraction", 0.0)),
        debug_vis=True,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=tuple(cmd_cfg["lin_vel_x"]),
            lin_vel_y=tuple(cmd_cfg["lin_vel_y"]),
            ang_vel_z=tuple(cmd_cfg["ang_vel_z"]),
            heading=(-math.pi, math.pi) if heading_fraction > 0.0 else None,
        ),
        **heading,
        **(ramp if ramped else {}),
    )
