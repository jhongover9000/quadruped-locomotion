"""Velocity command config (envs/commands.py): heading commands on and off."""

import math

import pytest

pytest.importorskip("mjlab")

from quadruped_rl.envs.commands import make_velocity_command
from quadruped_rl.utils.config import load_group

BASE = {"resample_interval_s": 10.0, "standing_fraction": 0.1, "lin_vel_x": [-1.0, 1.0],
        "lin_vel_y": [-0.5, 0.5], "ang_vel_z": [-1.0, 1.0]}


def test_no_heading_by_default():
    for cfg in (BASE, {**BASE, "heading_fraction": 0.0, "heading_stiffness": 2.0}):
        c = make_velocity_command(cfg)
        assert c.heading_command is False and c.rel_heading_envs == 0.0
        assert c.ranges.heading is None
        assert c.heading_control_stiffness == 1.0          # mjlab's default, untouched
        assert c.rel_standing_envs == 0.1 and c.ranges.ang_vel_z == (-1.0, 1.0)
    assert load_group("tasks", "flat_velocity")["commands"]["heading_fraction"] == 0.0


def test_heading_fraction_turns_heading_commands_on():
    c = make_velocity_command({**BASE, "heading_fraction": 0.7})
    assert c.heading_command is True and c.rel_heading_envs == 0.7
    assert c.ranges.heading == (-math.pi, math.pi)
    assert c.heading_control_stiffness == 1.0
    c = make_velocity_command({**BASE, "heading_fraction": 0.7, "heading_stiffness": 0.5})
    assert c.heading_control_stiffness == 0.5
    assert c.ranges.ang_vel_z == (-1.0, 1.0)               # wz stays clipped to the range
