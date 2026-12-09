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

Slow command mix (``slow_fraction`` in [0, 1], default 0: off; ``slow_ranges``: {lin_vel_x,
lin_vel_y, ang_vel_z}, each [low, high] inside the full range): at every resample each env
independently, with probability slow_fraction, draws its (vx*, vy*, wz*) from slow_ranges
instead of the full ranges, so a share of training happens at deployment speeds while the
maximum stays. Standing envs still stand and heading envs still get their wz* from the
heading controller (clipped to the full ang_vel_z range). Works with or without the ramp.

Minimum moving command (``min_moving_speed`` m/s, default 0: off): at every resample, after
the slow mix and before the ramp, a non-standing env whose new command has |v*_xy| and |w*_z|
both below min_moving_speed gets its (vx*, vy*) scaled up to |v*_xy| = min_moving_speed in
the same direction (+x if it is zero), so a "move" command is never so slow that standing
still wins it. Heading envs (whose wz* comes from the heading controller each step): the
rule looks at |v*_xy| only. Standing envs are left alone (they stand); forward-only envs are
already at |vx*| >= 0.3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

COMMAND_NAME = "twist"
RAMP_KEYS = ("ramp_lin_acc", "ramp_ang_acc")
SLOW_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")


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


class MixedVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand where a share of each resample is drawn from slower ranges."""

    cfg: MixedVelocityCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # mjlab draws the full-range command and the standing / heading / world / forward
        # flags; the standing and heading behaviour is applied per step in _update_command,
        # on top of whatever vel_command_b holds, so it carries over to the slow draws.
        super()._resample_command(env_ids)
        if len(env_ids) == 0:
            return
        if self.cfg.slow_fraction > 0.0:
            self._slow_mix(env_ids)
        if self.cfg.min_moving_speed > 0.0:
            self._min_moving(env_ids)

    def _slow_mix(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        slow = r.uniform_(0.0, 1.0) < self.cfg.slow_fraction
        slow &= ~self.is_forward_env[env_ids]          # forward-only envs keep mjlab's rule
        slow_ids = env_ids[slow]
        if len(slow_ids) == 0:
            return
        s = torch.empty(len(slow_ids), device=self.device)
        for axis, key in enumerate(SLOW_AXES):
            self.vel_command_b[slow_ids, axis] = s.uniform_(*self.cfg.slow_ranges[key])
        self.vel_command_w[slow_ids] = self.vel_command_b[slow_ids]

    def _min_moving(self, env_ids: torch.Tensor) -> None:
        """Scale tiny moving commands' v*_xy up to min_moving_speed (see the module doc)."""
        vmin = self.cfg.min_moving_speed
        cmd = self.vel_command_b[env_ids]
        speed = torch.norm(cmd[:, :2], dim=1)
        tiny = (speed < vmin) & ~self.is_standing_env[env_ids]
        tiny &= self.is_heading_env[env_ids] | (cmd[:, 2].abs() < vmin)
        ids = env_ids[tiny]
        if len(ids) == 0:
            return
        v, s = self.vel_command_b[ids, :2], speed[tiny][:, None]
        plus_x = torch.tensor([1.0, 0.0], device=self.device, dtype=v.dtype).expand_as(v)
        direction = torch.where(s > 1e-9, v / s.clamp(min=1e-9), plus_x)
        self.vel_command_b[ids, :2] = direction * vmin
        self.vel_command_w[ids] = self.vel_command_b[ids]


@dataclass(kw_only=True)
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
    slow_fraction: float = 0.0
    """Probability that an env's resample draws from slow_ranges; 0: off."""
    slow_ranges: dict | None = None
    """{lin_vel_x, lin_vel_y, ang_vel_z}: (low, high) for the slow draws."""
    min_moving_speed: float = 0.0
    """m/s: non-standing commands with |v_xy| and |wz| below it get |v_xy| = it; 0: off."""

    def build(self, env) -> MixedVelocityCommand:
        return MixedVelocityCommand(self, env)


class RampedVelocityCommand(MixedVelocityCommand):
    """UniformVelocityCommand whose observed command is rate-limited towards the target
    (and, with slow_fraction > 0, the slow command mix of MixedVelocityCommand)."""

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
class RampedVelocityCommandCfg(MixedVelocityCommandCfg):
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


def _slow_mix(cmd_cfg: dict) -> dict:
    """{} when slow_fraction is 0 / absent, else the validated slow_fraction and slow_ranges."""
    fraction = float(cmd_cfg.get("slow_fraction") or 0.0)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"commands.slow_fraction must be in [0, 1], got {fraction}")
    if fraction == 0.0:
        return {}
    given = cmd_cfg.get("slow_ranges")
    if given is None:
        raise ValueError("commands.slow_ranges {lin_vel_x, lin_vel_y, ang_vel_z} is required "
                         "when slow_fraction > 0")
    if not isinstance(given, dict):
        raise TypeError(f"commands.slow_ranges must map lin_vel_x, lin_vel_y, ang_vel_z to "
                        f"[low, high], got {given!r}")
    ranges = {}
    for key in SLOW_AXES:
        value = given.get(key)
        if value is None or len(value) != 2:
            raise ValueError(f"commands.slow_ranges.{key} must be [low, high], got {value!r}")
        low, high = float(value[0]), float(value[1])
        full_low, full_high = (float(v) for v in cmd_cfg[key])
        if not (full_low <= low <= high <= full_high):
            raise ValueError(f"commands.slow_ranges.{key} {[low, high]} must be an ordered range "
                             f"inside commands.{key} {[full_low, full_high]}")
        ranges[key] = (low, high)
    unknown = set(given) - set(SLOW_AXES)
    if unknown:
        raise ValueError(f"commands.slow_ranges: unknown keys {sorted(unknown)}")
    return {"slow_fraction": fraction, "slow_ranges": ranges}


def _min_moving(cmd_cfg: dict) -> dict:
    """{} when min_moving_speed is 0 / absent, else the validated value."""
    value = float(cmd_cfg.get("min_moving_speed") or 0.0)
    if value < 0.0:
        raise ValueError(f"commands.min_moving_speed must be >= 0 (0: off), got {value}")
    return {"min_moving_speed": value} if value > 0.0 else {}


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
    slow = _slow_mix(cmd_cfg)
    min_moving = _min_moving(cmd_cfg)
    if ramped:
        cls = RampedVelocityCommandCfg
    else:
        cls = MixedVelocityCommandCfg if slow or min_moving else UniformVelocityCommandCfg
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
        **slow,
        **min_moving,
    )
