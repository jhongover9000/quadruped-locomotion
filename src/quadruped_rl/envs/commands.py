"""Velocity commands: what the policy is asked to do.

Each environment samples (vx*, vy*, wz*) uniformly from the task YAML ranges, holds it
for resample_interval_s, then samples again. A fraction of environments is told to
stand still so the policy also learns a stable stance.

Heading commands (``heading_fraction`` > 0, as in legged_gym): that share of environments
also samples a target heading in [-pi, pi], and mjlab replaces their wz* every step with
heading_stiffness * heading error (clipped to the ang_vel_z range), so the robot turns to
the heading and then walks straight. The other environments keep their sampled wz*.
Evaluation turns heading commands off (evaluation/rollout.py ``eval_task``).
"""

from __future__ import annotations

import math

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

COMMAND_NAME = "twist"


def make_velocity_command(cmd_cfg: dict) -> UniformVelocityCommandCfg:
    interval = float(cmd_cfg.get("resample_interval_s", 10.0))
    heading_fraction = float(cmd_cfg.get("heading_fraction", 0.0))
    if heading_fraction > 0.0:
        heading = {"heading_command": True, "rel_heading_envs": heading_fraction,
                   "heading_control_stiffness": float(cmd_cfg.get("heading_stiffness", 1.0))}
    else:
        heading = {"heading_command": False, "rel_heading_envs": 0.0}
    return UniformVelocityCommandCfg(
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
    )
