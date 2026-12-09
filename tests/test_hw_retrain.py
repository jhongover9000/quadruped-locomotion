"""The 12-06 hardware-feedback retrain (astra_stance3, astra_O_hw): absolute joint-friction
ranges, IMU attitude bias, foot solref (ground softness), set-down resets, command ramp,
the min_command threshold, stand_feet_load, the commanded-path curriculum rule, the slow
sim2sim tour and the ground-softness calibration helpers.

Unit tests use tensors and stand-in env objects; the ``sim`` test builds a small CPU
environment (``pytest -m sim``).
"""

import copy
import importlib.util
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from quadruped_rl.envs import observations as O  # noqa: E402
from quadruped_rl.envs import rewards as R  # noqa: E402
from quadruped_rl.envs import terrain as T  # noqa: E402
from quadruped_rl.robots.config import frictionloss_ranges, load_robot, robot_from_dict  # noqa: E402
from quadruped_rl.utils.config import apply_dotted, load_group, load_preset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def o_hw_task() -> dict:
    preset = load_preset("astra_O_hw")
    return apply_dotted(load_group("tasks", preset["task_name"]), preset["task"])


# ---- robot config -------------------------------------------------------------------

def test_astra_stance3_config():
    robot = load_robot("astra_stance3")
    assert robot.default_joint_pos == [0.0, 0.7679, -1.2566] * 4
    assert robot.base_height_nominal == pytest.approx(0.4357)
    # analytic standing height: thigh and calf 0.25 m, foot sphere 0.035 m, +0.1 mm
    q_t, q_c = 0.7679, -1.2566
    assert 0.25 * math.cos(q_t) + 0.25 * math.cos(q_t + q_c) + 0.035 + 0.0001 == pytest.approx(
        robot.base_height_nominal, abs=5e-5)
    assert robot.actuator.frictionloss == [0.5, 0.2, 2.0] * 4
    stance2 = load_robot("astra_stance2")
    for key in ("kp", "kd", "torque_limit", "power_limit_w", "continuous_torque", "params"):
        assert getattr(robot.actuator, key) == getattr(stance2.actuator, key), key
    rand = robot.domain_randomization
    assert "frictionloss_scale" not in rand
    assert frictionloss_ranges(rand["frictionloss_range"], 12)[:3] == [(0.0, 1.0), (0.0, 1.0),
                                                                       (1.5, 3.5)]
    assert rand["imu_attitude_bias_deg"] == 2.0 and rand["reset_drop_height"] == [0.02, 0.05]
    assert rand["foot_solref_timeconst"][0] == 0.01 and rand["foot_solref_dampratio"] == [0.8, 2.0]
    for key in ("friction", "reset_joint_pos", "push_velocity", "action_delay_steps", "kp_scale"):
        assert rand[key] == stance2.domain_randomization[key], key


@pytest.mark.parametrize("key, value, match", [
    ("frictionloss_scale", [1.0, 1.25], "mutually exclusive"),
    ("frictionloss_range", [[0.0, 1.0], [0.0, 1.0]], "3 \\[lo, hi\\] pairs"),
    ("frictionloss_range", [[0.0, 1.0], [0.5, 0.2], [1.5, 3.5]], "0 <= lo <= hi"),
    ("frictionloss_range", [[-0.1, 1.0], [0.0, 1.0], [1.5, 3.5]], "0 <= lo <= hi"),
    ("imu_attitude_bias_deg", -1.0, "imu_attitude_bias_deg"),
    ("reset_drop_height", [0.05, 0.02], "reset_drop_height"),
    ("foot_solref_timeconst", [0.0, 0.1], "foot_solref_timeconst"),
    ("foot_solref_dampratio", [2.0, 0.8], "foot_solref_dampratio"),
    ("foot_solref_foot_scale", [1.3, 0.7], "foot_solref_foot_scale"),
    ("foot_solref_resample", "footstep", "foot_solref_resample"),
])
def test_stance3_config_validation(key, value, match):
    raw = copy.deepcopy(load_group("robots", "astra_stance3"))
    raw["domain_randomization"][key] = value
    with pytest.raises(ValueError, match=match):
        robot_from_dict(raw)


def test_astra_stance3_stepsoft_config():
    robot = load_robot("astra_stance3_stepsoft")
    base = load_robot("astra_stance3")
    assert robot.name == base.name                     # inherits everything else, name included
    rand = robot.domain_randomization
    assert rand["foot_solref_resample"] == "step" and rand["foot_solref_foot_scale"] == [0.75, 1.33]
    others = {k: v for k, v in rand.items() if k not in ("foot_solref_resample", "foot_solref_foot_scale")}
    assert others == {k: v for k, v in base.domain_randomization.items()
                      if k != "foot_solref_foot_scale"}
    assert robot.default_joint_pos == base.default_joint_pos and robot.actuator == base.actuator
    assert "foot_solref_resample" not in base.domain_randomization       # default: episode
    raw = copy.deepcopy(load_group("robots", "astra_stance3_stepsoft"))
    del raw["domain_randomization"]["foot_solref_timeconst"]
    with pytest.raises(ValueError, match="needs foot_solref_timeconst"):
        robot_from_dict(raw)
    raw["domain_randomization"]["foot_solref_resample"] = "episode"     # fine without it
    robot_from_dict(raw)


def test_frictionloss_ranges_per_joint():
    twelve = [[0.1 * i, 0.1 * i + 0.5] for i in range(12)]
    assert frictionloss_ranges(twelve, 12) == [pytest.approx((0.1 * i, 0.1 * i + 0.5)) for i in range(12)]
    assert len(frictionloss_ranges([[0, 1], [0, 1], [2, 3]], 12)) == 12


# ---- domain randomization events ----------------------------------------------------

def test_make_events_for_stance3():
    from mjlab.envs.mdp import dr

    from quadruped_rl.envs import domain_randomization as D

    robot = load_robot("astra_stance3")
    events = D.make_events(robot)
    fr = events["joint_frictionloss"]
    assert fr.func is dr.joint_friction and fr.params["operation"] == "abs"
    ranges = fr.params["ranges"]
    assert list(ranges) == [re.escape(n) for n in robot.joint_names]
    assert ranges[re.escape("FL_calf_joint")] == (1.5, 3.5)
    assert ranges[re.escape("RR_hip_joint")] == (0.0, 1.0)
    sol = events["foot_solref"]
    assert sol.func is D.foot_solref and sol.mode == "reset"
    assert "geom_solref" in D.foot_solref.model_fields          # expanded per world by mjlab
    assert sol.params["timeconst_range"] == tuple(robot.domain_randomization["foot_solref_timeconst"])
    assert sol.params["dampratio_range"] == (0.8, 2.0)
    assert sol.params["foot_scale_range"] == (1.0, 1.0)            # uniform ground (12-07)
    assert sol.params["foot_geoms"] == tuple(robot.foot_geoms)
    b = math.radians(2.0)
    assert events["imu_attitude_bias"].params["bias_range"] == pytest.approx((-b, b))
    names = list(events)
    assert names.index("reset_drop") == names.index("reset_joints") + 1
    assert events["reset_drop"].params == {"height_range": (0.02, 0.05),
                                           "foot_geoms": tuple(robot.foot_geoms)}
    assert "reset_drop" not in D.make_events(robot, fixed_reset=True)   # courses stay exact

    old = D.make_events(load_robot("astra_stance2"))                    # no new keys: as before
    assert old["joint_frictionloss"].params["operation"] == "scale"
    assert not {"foot_solref", "imu_attitude_bias", "reset_drop"} & set(old)


def _solref_stand_in(num_envs=3, primaries=("FL_foot", "FR_foot", "RL_foot", "RR_foot")):
    """Stand-in env for foot_solref / foot_solref_step: 10 geoms with solref (0.05, 1.5), the
    feet (YAML order FR, FL, RR, RL) at geom ids 5, 2, 7, 3, a contact sensor whose primaries
    come in ``primaries`` order (the model's)."""
    feet = ("FR_foot", "FL_foot", "RR_foot", "RL_foot")
    ids = torch.tensor([5, 2, 7, 3])
    field = torch.empty(num_envs, 10, 2)
    field[..., 0], field[..., 1] = 0.05, 1.5
    sensor = SimpleNamespace(primary_names=list(primaries),
                             data=SimpleNamespace(found=torch.zeros(num_envs, len(primaries), dtype=torch.int32)))
    env = SimpleNamespace(num_envs=num_envs, device="cpu",
                          sim=SimpleNamespace(model=SimpleNamespace(geom_solref=field)),
                          scene={"feet_contact": sensor},
                          _dr_cache={("feet", feet): (ids, torch.full((4,), 0.035))})
    return env, feet, ids, field, sensor


def test_foot_solref_step_redraws_airborne_feet():
    from quadruped_rl.envs import domain_randomization as D

    assert "geom_solref" in D.foot_solref_step.model_fields
    tc_range, scale = (0.01, 0.08), (0.75, 1.33)
    env, feet, ids, field, sensor = _solref_stand_in()
    before = field.clone()
    D.foot_solref_step(env, None, tc_range, scale, feet)              # no reset yet: nothing
    assert torch.equal(field, before) and D.FOOT_TC_BASE_ATTR not in env.__dict__

    base = D.foot_timeconst_base(env)                                  # env 2 never reset (NaN)
    base[0], base[1] = 0.02, 0.04
    # sensor order FL, FR, RL, RR: env 0 has FL and RR down -> in YAML order FR, RL airborne
    sensor.data.found[0] = torch.tensor([1, 0, 0, 2], dtype=torch.int32)
    torch.manual_seed(0)
    D.foot_solref_step(env, None, tc_range, scale, feet)
    tc = field[:, ids, 0]                                              # [3, 4] in YAML order
    assert tc[0, 1] == 0.05 and tc[0, 2] == 0.05                       # grounded: kept
    for j in (0, 3):
        assert 0.02 * 0.75 - 1e-7 <= tc[0, j] <= 0.02 * 1.33 + 1e-7    # airborne: redrawn
    assert torch.all(tc[1] >= 0.04 * 0.75 - 1e-7) and torch.all(tc[1] <= 0.04 * 1.33 + 1e-7)
    assert torch.all(tc[2] == 0.05)                                    # not reset: kept
    others = [g for g in range(10) if g not in ids.tolist()]
    assert torch.all(field[:, others, 0] == 0.05)                      # not a foot
    assert torch.all(field[..., 1] == 1.5)                             # dampratio unchanged

    env, feet, *_ = _solref_stand_in(primaries=("FL_foot", "FR_foot", "RL_foot"))
    D.foot_timeconst_base(env)[:] = 0.02
    with pytest.raises(ValueError, match="not primaries"):
        D.foot_solref_step(env, None, tc_range, scale, feet)


def test_foot_solref_reset_keeps_the_ground_timeconst():
    from quadruped_rl.envs import domain_randomization as D

    env, feet, ids, field, _ = _solref_stand_in(num_envs=4)
    torch.manual_seed(0)
    D.foot_solref(env, torch.tensor([0, 2]), (0.01, 0.08), (0.8, 2.0), feet, (0.75, 1.33))
    base = env._foot_timeconst_base
    assert base.shape == (4, 1)
    assert torch.isnan(base[1]).all() and torch.isnan(base[3]).all()
    for e in (0, 2):
        b = float(base[e])
        assert 0.01 <= b <= 0.08
        tc = field[e, ids, 0]
        assert torch.all(tc >= max(0.01, b * 0.75) - 1e-7) and torch.all(tc <= min(0.08, b * 1.33) + 1e-7)
    assert torch.all(field[1, :, 0] == 0.05) and torch.all(field[3, :, 0] == 0.05)


def test_imu_attitude_bias_event():
    from quadruped_rl.envs.domain_randomization import imu_attitude_bias

    env = SimpleNamespace(num_envs=2000, device="cpu")
    b = math.radians(2.0)
    imu_attitude_bias(env, None, (-b, b))
    bias = env.imu_attitude_bias
    assert bias.shape == (2000, 2) and bias.abs().max() <= b
    assert bias.min() < -0.9 * b and bias.max() > 0.9 * b
    before = bias.clone()
    imu_attitude_bias(env, torch.tensor([0, 1]), (0.5, 0.5))           # only those envs
    assert torch.all(bias[:2] == 0.5) and torch.equal(bias[2:], before[2:])


def test_tilt_gravity():
    g = torch.tensor([[0.0, 0.0, -1.0]] * 3)
    roll = torch.tensor([0.0, 0.03, 0.0])
    pitch = torch.tensor([0.0, 0.0, 0.03])
    out = O.tilt_gravity(g, roll, pitch)
    s, c = math.sin(0.03), math.cos(0.03)
    torch.testing.assert_close(out, torch.tensor([[0.0, 0.0, -1.0], [0.0, -s, -c], [s, 0.0, -c]]))
    gen = torch.Generator().manual_seed(0)
    g = torch.nn.functional.normalize(torch.randn(50, 3, generator=gen), dim=1)
    r, p = (torch.rand(50, generator=gen) - 0.5) * 0.1, (torch.rand(50, generator=gen) - 0.5) * 0.1
    out = O.tilt_gravity(g, r, p)
    torch.testing.assert_close(out.norm(dim=1), torch.ones(50))          # a rotation
    # the inverse rotation (Ry(-p) after Rx(-r)) undoes it
    back = O.tilt_gravity(O.tilt_gravity(out, torch.zeros(50), -p), -r, torch.zeros(50))
    torch.testing.assert_close(back, g, atol=1e-6, rtol=0)


def test_projected_gravity_bias_only_when_asked():
    g = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=g))})
    assert O.projected_gravity(env, biased=True) is g                   # no bias drawn yet
    env.imu_attitude_bias = torch.tensor([[0.02, 0.0], [0.0, -0.02]])
    assert O.projected_gravity(env) is g                                 # critic / unbiased
    out = O.projected_gravity(env, biased=True)
    torch.testing.assert_close(out, O.tilt_gravity(g, env.imu_attitude_bias[:, 0],
                                                   env.imu_attitude_bias[:, 1]))
    assert not torch.allclose(out, g)


def test_builder_biases_the_actor_gravity_only():
    from quadruped_rl.envs.builder import make_observations

    obs_cfg = load_group("tasks", "flat_velocity")["observations"]
    groups = make_observations(obs_cfg, load_robot("astra_stance3"))
    actor, critic = groups["actor"].terms, groups["critic"].terms
    assert actor["projected_gravity"].params == {"biased": True}
    assert actor["joint_pos_rel"].params == {"biased": True}
    assert critic["projected_gravity"].params == {} and critic["joint_pos_rel"].params == {}
    groups = make_observations(obs_cfg, load_robot("astra_stance2"))     # no imu key
    assert groups["actor"].terms["projected_gravity"].params == {}
    assert groups["actor"].terms["joint_pos_rel"].params == {"biased": True}


def test_lowest_foot_shift():
    from quadruped_rl.envs.domain_randomization import lowest_foot_shift

    foot = torch.tensor([[0.10, 0.12, 0.08, 0.30], [-0.05, 0.0, 0.01, 0.02]])
    shift = lowest_foot_shift(foot, torch.tensor([0.0, 0.2]), torch.tensor([0.03, 0.02]))
    torch.testing.assert_close(shift, torch.tensor([0.03 - 0.08, 0.2 + 0.02 + 0.05]))
    lowest = (foot + shift[:, None]).min(dim=1).values
    torch.testing.assert_close(lowest, torch.tensor([0.03, 0.22]))


# ---- commands -----------------------------------------------------------------------

def test_ramp_step_limits_the_rate():
    from quadruped_rl.envs.commands import ramp_step

    cur = torch.zeros(3, 3)
    target = torch.tensor([[0.3, 0.0, 0.5], [0.3, 0.4, -0.5], [0.001, 0.0, 0.001]])
    out = ramp_step(cur, target, 0.4 * 0.02, 1.0 * 0.02)
    torch.testing.assert_close(out, torch.tensor([[0.008, 0.0, 0.02],
                                                  [0.008 * 0.6, 0.008 * 0.8, -0.02],   # planar vector
                                                  [0.001, 0.0, 0.001]]))               # close: reached
    torch.testing.assert_close(ramp_step(cur, target, None, None), target)        # no ramp: a jump
    out = ramp_step(cur, target, None, 0.02)
    torch.testing.assert_close(out[:, :2], target[:, :2])
    # per-env limits (a tensor dt: freshly reset envs get 0 and stay at zero)
    out = ramp_step(cur, target, torch.tensor([0.0, 0.008, 0.008]), torch.tensor([0.0, 0.02, 0.02]))
    assert torch.all(out[0] == 0.0) and out[1, 2].item() == pytest.approx(-0.02)
    # reaches 0.3 m/s after 0.3 / 0.008 = 37.5 steps, never overshoots
    c = torch.zeros(1, 3)
    for k in range(40):
        c = ramp_step(c, target[:1], 0.008, 0.02)
        assert c[0, 0].item() <= 0.3 + 1e-6
        if k == 36:
            assert c[0, 0].item() < 0.299
    assert c[0, 0].item() == pytest.approx(0.3)


def test_make_velocity_command_ramp_config():
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

    from quadruped_rl.envs.commands import RampedVelocityCommandCfg, make_velocity_command

    base = {"lin_vel_x": [-0.2, 0.3], "lin_vel_y": [-0.15, 0.15], "ang_vel_z": [-0.5, 0.5]}
    assert type(make_velocity_command(base)) is UniformVelocityCommandCfg
    assert type(make_velocity_command({**base, "ramp_lin_acc": None})) is UniformVelocityCommandCfg
    c = make_velocity_command({**base, "ramp_lin_acc": 0.4, "ramp_ang_acc": 1.0})
    assert isinstance(c, RampedVelocityCommandCfg)
    assert c.ramp_lin_acc == 0.4 and c.ramp_ang_acc == 1.0 and c.ranges.lin_vel_x == (-0.2, 0.3)
    c = make_velocity_command({**base, "ramp_ang_acc": 1.0})
    assert c.ramp_lin_acc is None and c.ramp_ang_acc == 1.0
    with pytest.raises(ValueError, match="ramp_lin_acc"):
        make_velocity_command({**base, "ramp_lin_acc": -0.4})
    flat = load_group("tasks", "flat_velocity")["commands"]
    assert flat["ramp_lin_acc"] is None and flat["ramp_ang_acc"] is None


SLOW = {"lin_vel_x": [-0.2, 0.3], "lin_vel_y": [-0.15, 0.15], "ang_vel_z": [-0.5, 0.5]}
FULL = {"lin_vel_x": [-0.3, 0.6], "lin_vel_y": [-0.25, 0.25], "ang_vel_z": [-0.8, 0.8]}


def test_make_velocity_command_slow_mix_config():
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

    from quadruped_rl.envs.commands import (
        MixedVelocityCommandCfg,
        RampedVelocityCommandCfg,
        make_velocity_command,
    )

    # off (absent, 0, or 0 with ranges): today's classes, no extra fields set
    for cfg in (FULL, {**FULL, "slow_fraction": 0.0}, {**FULL, "slow_fraction": 0, "slow_ranges": SLOW},
                {**FULL, "slow_fraction": None, "slow_ranges": None}):
        assert type(make_velocity_command(cfg)) is UniformVelocityCommandCfg
    ramped = make_velocity_command({**FULL, "ramp_lin_acc": 0.4, "slow_fraction": 0.0})
    assert type(ramped) is RampedVelocityCommandCfg and ramped.slow_fraction == 0.0
    # on: alone, and with the ramp
    c = make_velocity_command({**FULL, "slow_fraction": 0.5, "slow_ranges": SLOW})
    assert type(c) is MixedVelocityCommandCfg
    assert c.slow_fraction == 0.5 and c.ranges.lin_vel_x == (-0.3, 0.6)
    assert c.slow_ranges == {"lin_vel_x": (-0.2, 0.3), "lin_vel_y": (-0.15, 0.15), "ang_vel_z": (-0.5, 0.5)}
    c = make_velocity_command({**FULL, "slow_fraction": 0.5, "slow_ranges": SLOW, "ramp_lin_acc": 0.4})
    assert type(c) is RampedVelocityCommandCfg and c.slow_fraction == 0.5 and c.ramp_lin_acc == 0.4
    assert make_velocity_command({**FULL, "slow_fraction": 1.0, "slow_ranges": SLOW}).slow_fraction == 1.0
    # validation
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match=r"slow_fraction must be in \[0, 1\]"):
            make_velocity_command({**FULL, "slow_fraction": bad, "slow_ranges": SLOW})
    with pytest.raises(ValueError, match="slow_ranges .* is required"):
        make_velocity_command({**FULL, "slow_fraction": 0.5})
    with pytest.raises(TypeError, match="slow_ranges must map"):
        make_velocity_command({**FULL, "slow_fraction": 0.5, "slow_ranges": [[-0.2, 0.3]]})
    with pytest.raises(ValueError, match="slow_ranges.ang_vel_z must be"):
        make_velocity_command({**FULL, "slow_fraction": 0.5,
                               "slow_ranges": {k: v for k, v in SLOW.items() if k != "ang_vel_z"}})
    with pytest.raises(ValueError, match="slow_ranges.lin_vel_x .* inside commands.lin_vel_x"):
        make_velocity_command({**FULL, "slow_fraction": 0.5, "slow_ranges": {**SLOW, "lin_vel_x": [-0.4, 0.3]}})
    with pytest.raises(ValueError, match="slow_ranges.lin_vel_y .* inside"):
        make_velocity_command({**FULL, "slow_fraction": 0.5, "slow_ranges": {**SLOW, "lin_vel_y": [0.1, -0.1]}})
    with pytest.raises(ValueError, match="unknown keys"):
        make_velocity_command({**FULL, "slow_fraction": 0.5, "slow_ranges": {**SLOW, "heading": [0, 1]}})
    flat = load_group("tasks", "flat_velocity")["commands"]
    assert flat["slow_fraction"] == 0.0 and flat["slow_ranges"] is None


def _command_term(cmd_cfg: dict, num_envs: int):
    """The command term built from ``make_velocity_command`` on a CPU stand-in env."""
    from quadruped_rl.envs.commands import make_velocity_command

    data = SimpleNamespace(heading_w=torch.zeros(num_envs))
    env = SimpleNamespace(num_envs=num_envs, device="cpu", step_dt=0.02,
                          scene={"robot": SimpleNamespace(data=data)})
    return make_velocity_command(cmd_cfg).build(env)


def _inside(cmd: torch.Tensor, ranges: dict) -> torch.Tensor:
    ok = torch.ones(cmd.shape[0], dtype=torch.bool)
    for axis, key in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
        lo, hi = ranges[key]
        ok &= (cmd[:, axis] >= lo) & (cmd[:, axis] <= hi)
    return ok


def test_slow_mix_resample():
    torch.manual_seed(0)
    n, rounds = 400, 25
    ids = torch.arange(n)
    # slow_fraction 0.5: P(inside the slow box) = 0.5 + 0.5 * (0.5/0.9) (0.3/0.5) (1.0/1.6)
    term = _command_term({**FULL, "slow_fraction": 0.5, "slow_ranges": SLOW}, n)
    expected = 0.5 + 0.5 * (0.5 / 0.9) * (0.3 / 0.5) * (1.0 / 1.6)
    inside = []
    for _ in range(rounds):
        term._resample_command(ids)
        cmd = term.vel_command_b
        assert _inside(cmd, FULL).all()
        inside.append(_inside(cmd, SLOW).float().mean().item())
    assert sum(inside) / rounds == pytest.approx(expected, abs=0.02)
    # slow_fraction 1: every draw from the slow ranges; 0: the full ranges (as mjlab's class)
    every = _command_term({**FULL, "slow_fraction": 1.0, "slow_ranges": SLOW}, n)
    every._resample_command(ids)
    assert _inside(every.vel_command_b, SLOW).all()
    off = _command_term({**FULL, "slow_fraction": 0.0, "slow_ranges": SLOW, "ramp_lin_acc": 0.4}, n)
    off._resample_command(ids)
    full_only = 1.0 - (0.5 / 0.9) * (0.3 / 0.5) * (1.0 / 1.6)       # P(outside the slow box)
    outside = (~_inside(off.vel_command_b, SLOW)).float().mean().item()
    assert outside == pytest.approx(full_only, abs=0.06)
    # the same random stream gives the same commands as mjlab's class when off
    from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
    torch.manual_seed(1)
    off._resample_command(ids)
    a = off.vel_command_b.clone()
    torch.manual_seed(1)
    UniformVelocityCommand._resample_command(off, ids)
    torch.testing.assert_close(off.vel_command_b, a)


def test_slow_mix_keeps_standing_and_heading_envs():
    torch.manual_seed(0)
    n = 400
    ids = torch.arange(n)
    term = _command_term({**FULL, "slow_fraction": 0.5, "slow_ranges": SLOW, "standing_fraction": 0.3,
                          "heading_fraction": 0.5, "heading_stiffness": 1.0}, n)
    for _ in range(10):
        term._resample_command(ids)
        stand, heading = term.is_standing_env.clone(), term.is_heading_env.clone()
        assert 0.2 < stand.float().mean() < 0.4 and 0.4 < heading.float().mean() < 0.6
        term._update_command(None)
        cmd = term.vel_command_b
        assert torch.all(cmd[stand] == 0.0)                              # standing envs stand
        # heading envs: wz = stiffness * heading error, clipped to the FULL ang_vel_z range
        h = heading & ~stand
        err = torch.remainder(term.heading_target[h] + math.pi, 2 * math.pi) - math.pi
        torch.testing.assert_close(cmd[h, 2], err.clamp(-0.8, 0.8))
        assert (cmd[h, 2].abs() > 0.5).any()                             # not the slow wz range
        assert _inside(cmd[~stand], FULL).all()


def test_evaluation_turns_the_ramp_off():
    from quadruped_rl.envs.backends.mujoco_cpu import flat_task
    from quadruped_rl.evaluation.rollout import eval_task

    task = o_hw_task()
    out = eval_task(task)
    assert out["commands"]["ramp_lin_acc"] is None and out["commands"]["ramp_ang_acc"] is None
    assert out["commands"]["heading_fraction"] == 0.0
    assert task["commands"]["ramp_lin_acc"] == 0.4                    # input left alone
    ramp_only = {"commands": {"lin_vel_x": [0, 1], "ramp_ang_acc": 1.0}}
    assert eval_task(ramp_only)["commands"]["ramp_ang_acc"] is None
    assert flat_task(task)["commands"]["ramp_lin_acc"] is None


# ---- rewards ------------------------------------------------------------------------

def test_min_command_reaches_every_standing_test():
    from quadruped_rl.envs.builder import make_rewards

    robot = load_robot("astra_stance3")
    task = load_group("tasks", "flat_velocity")
    for name in ("stand_still", "stand_feet_load", "foot_clearance"):
        task["rewards"][name] = 0.5
    terms = ("feet_air_time", "stand_still", "stand_feet_load", "foot_clearance")
    rewards = make_rewards(task, robot)
    assert all(rewards[n].params["min_command"] == 0.1 for n in terms)    # default: unchanged
    task["reward_params"]["min_command"] = 0.03
    rewards = make_rewards(task, robot)
    assert all(rewards[n].params["min_command"] == 0.03 for n in terms)
    assert rewards["feet_air_time"].params["target"] == 0.5
    del task["reward_params"]["min_command"]
    assert make_rewards(task, robot)["stand_still"].params["min_command"] == 0.1
    task["reward_params"]["min_command"] = None
    with pytest.raises(ValueError, match="null"):
        make_rewards(task, robot)


def test_feet_load_kernel():
    w = 170.0                                       # m g; half a foot's share = 21.25 N
    fz = torch.tensor([[42.5, 42.5, 42.5, 42.5],    # even load: full credit
                       [85.0, 0.0, 0.0, 85.0],      # on a diagonal: half
                       [21.25, 10.625, 0.0, -21.25],  # sign ignored; 1 + 0.5 + 0 + 1
                       [56.7, 56.7, 56.7, 0.0]])    # one leg lifted
    torch.testing.assert_close(R.feet_load(fz, w), torch.tensor([1.0, 0.5, 0.625, 0.75]))


def test_stand_feet_load_only_when_told_to_stand():
    force = torch.zeros(3, 4, 3)
    force[..., 2] = torch.tensor([42.5, 42.5, 0.0, 0.0])
    cmd = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.02], [0.2, 0.0, 0.0]])
    env = SimpleNamespace(scene={"feet_contact": SimpleNamespace(data=SimpleNamespace(force=force))},
                          command_manager=SimpleNamespace(get_command=lambda name: cmd),
                          _reward_term_cache={"robot_weight": 170.0})
    torch.testing.assert_close(R.stand_feet_load(env, min_command=0.03), torch.tensor([0.5, 0.5, 0.0]))
    torch.testing.assert_close(R.stand_feet_load(env, min_command=0.01), torch.tensor([0.5, 0.0, 0.0]))
    assert R.NEEDS_SENSOR["stand_feet_load"] == "feet_contact"
    assert load_group("tasks", "flat_velocity")["rewards"]["stand_feet_load"] == 0.0


# ---- curriculum ---------------------------------------------------------------------

def test_commanded_path_moves():
    distance = torch.tensor([2.0, 0.6, 0.2, 3.0, 0.1, 0.5])
    path = torch.tensor([3.0, 2.0, 2.0, 3.0, 0.5, 0.9])
    timed_out = torch.tensor([True, True, True, False, True, True])
    terminated = torch.tensor([False, False, False, True, False, False])
    up, down = T.commanded_path_moves(distance, path, timed_out, terminated)
    # 0: 2 >= 1.5 up; 1: 0.6 in [0.5, 1.0): stays; 2: 0.2 < 0.5 down; 3: fell; 4, 5: L < 1 m
    assert up.tolist() == [True, False, False, False, False, False]
    assert down.tolist() == [False, False, True, True, False, False]


def _path_env(walked_m, time_outs, terminated, path_m, step=100):
    n = len(walked_m)
    calls = []

    class Scene(dict):
        pass

    terrain = SimpleNamespace(
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=(8.0, 8.0), sub_terrains={"flat": None})),
        update_env_origins=lambda ids, up, down: calls.append((ids.clone(), up.clone(), down.clone())),
        terrain_levels=torch.full((n,), 3), terrain_types=torch.zeros(n, dtype=torch.long),
        terrain_origins=torch.zeros(10, 1, 3))
    pos = torch.zeros(n, 3)
    pos[:, 0] = torch.tensor(walked_m)
    scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos)))
    scene.terrain, scene.env_origins = terrain, torch.zeros(n, 3)
    env = SimpleNamespace(scene=scene, common_step_counter=step, num_envs=n, device="cpu", step_dt=0.02,
                          termination_manager=SimpleNamespace(time_outs=torch.tensor(time_outs),
                                                              terminated=torch.tensor(terminated)),
                          command_manager=SimpleNamespace(get_command=lambda name: torch.tensor(
                              [[0.3, 0.4, 0.0]] * n)))
    env._commanded_path_m = torch.tensor(path_m)
    return env, calls


def test_commanded_path_curriculum_term():
    env, calls = _path_env([2.0, 0.2, 2.0, 0.0], [True, True, False, True],
                           [False, False, True, False], [3.0, 2.0, 3.0, 9.0])
    out = T.terrain_levels_vel(env, torch.tensor([0, 1, 2]), "twist", promote_rule="commanded_path")
    _, up, down = calls[-1]
    assert up.tolist() == [True, False, False] and down.tolist() == [False, True, True]
    assert env._commanded_path_m.tolist() == [0.0, 0.0, 0.0, 9.0]       # ended episodes restart
    assert float(out["commanded_path_m"]) == pytest.approx(8.0 / 3)
    T.accumulate_commanded_path(env, None)                              # |(0.3, 0.4)| * 0.02
    torch.testing.assert_close(env._commanded_path_m, torch.tensor([0.01, 0.01, 0.01, 9.01]))

    env, calls = _path_env([5.0], [True], [False], [5.0], step=0)        # first reset: frozen
    T.terrain_levels_vel(env, torch.tensor([0]), "twist", promote_rule="commanded_path")
    assert calls[-1][1].tolist() == [False] and calls[-1][2].tolist() == [False]
    with pytest.raises(ValueError, match="promote_rule"):
        T.terrain_levels_vel(env, torch.tensor([0]), "twist", promote_rule="nope")


def test_builder_wires_the_commanded_path_rule():
    from quadruped_rl.envs.builder import make_env_cfg

    robot = load_robot("go1")
    task = load_group("tasks", "rough_velocity")
    cfg = make_env_cfg(robot, task, num_envs=2)
    assert cfg.curriculum["terrain_levels"].params["promote_rule"] == "distance"
    assert "commanded_path" not in cfg.events
    task["curriculum"]["promote_rule"] = "commanded_path"
    cfg = make_env_cfg(robot, task, num_envs=2)
    assert cfg.curriculum["terrain_levels"].params["promote_rule"] == "commanded_path"
    ev = cfg.events["commanded_path"]
    assert ev.func is T.accumulate_commanded_path and ev.mode == "step"
    assert "commanded_path" not in make_env_cfg(robot, task, num_envs=2, play=True).events
    task["curriculum"]["promote_rule"] = "far"
    with pytest.raises(ValueError, match="promote_rule"):
        make_env_cfg(robot, task, num_envs=2)


# ---- the preset ---------------------------------------------------------------------

def test_astra_o_hw_preset():
    from quadruped_rl.envs.builder import make_env_cfg, make_rewards
    from quadruped_rl.envs.commands import RampedVelocityCommandCfg

    preset = load_preset("astra_O_hw")
    assert preset["robot"] == "astra_stance3" and preset["algo"] == "ppo"
    assert preset["algo_set"]["max_iterations"] == 3000
    task = o_hw_task()
    c = task["commands"]
    assert (c["lin_vel_x"], c["lin_vel_y"], c["ang_vel_z"]) == ([-0.2, 0.3], [-0.15, 0.15], [-0.5, 0.5])
    assert (c["standing_fraction"], c["resample_interval_s"], c["heading_fraction"]) == (0.2, 5.0, 0.7)
    assert (c["ramp_lin_acc"], c["ramp_ang_acc"]) == (0.4, 1.0)
    rp = task["reward_params"]
    assert rp["tracking_sigma"] == 0.05 and rp["min_command"] == 0.03
    robot = load_robot("astra_stance3")
    lo, hi = rp["base_height_band"]
    assert lo == pytest.approx(robot.base_height_nominal - 0.02, abs=1e-4)
    assert hi == pytest.approx(robot.base_height_nominal + 0.015, abs=1e-4)
    assert task["curriculum"]["promote_rule"] == "commanded_path"
    # interface unchanged (R10): the 45-term actor observation, absolute 0.25 rad actions
    assert task["observations"]["actor"] == ["base_ang_vel", "projected_gravity", "velocity_command",
                                             "joint_pos_rel", "joint_vel", "last_action"]
    assert task["action"]["scale_mode"] == "absolute" and task["action"]["scale"] == 0.25
    rewards = make_rewards(task, robot)
    assert rewards["stand_feet_load"].weight == 0.5 and rewards["stand_still"].weight == -0.5
    cfg = make_env_cfg(robot, task, num_envs=2)
    assert isinstance(cfg.commands["twist"], RampedVelocityCommandCfg)
    assert {"commanded_path", "foot_solref", "imu_attitude_bias", "reset_drop",
            "joint_frictionloss"} <= set(cfg.events)


def _preset_env_cfg(name: str):
    from quadruped_rl.envs.builder import make_env_cfg

    preset = load_preset(name)
    task = apply_dotted(load_group("tasks", preset["task_name"]), preset["task"])
    robot = load_robot(preset["robot"])
    return preset, task, robot, make_env_cfg(robot, task, num_envs=2)


def test_astra_o2_presets():
    from quadruped_rl.envs import domain_randomization as D

    _, task_u, robot_u, uni = _preset_env_cfg("astra_O2_uniform")
    preset, task_s, robot_s, step = _preset_env_cfg("astra_O2_step")
    assert preset["robot"] == "astra_stance3_stepsoft" and task_s == task_u   # only the robot differs

    # O2_uniform rewards (12-07): smoothness costs and the feet_air_time fix
    r = uni.rewards
    assert r["torque_rate"].weight == -0.01
    assert r["feet_impact"].weight == -2.0 and r["feet_impact"].params["k"] == 3.0
    assert r["feet_air_time"].params["target"] == 0.25
    assert r["feet_air_time"].params["min_command"] == 0.1
    assert r["stand_still"].params["min_command"] == 0.03
    assert {n: (t.weight, t.params) for n, t in step.rewards.items()} == \
        {n: (t.weight, t.params) for n, t in r.items()}

    # softness: one draw per episode (uniform) vs redrawn at every footstep (step)
    assert "foot_solref_step" not in uni.events
    assert uni.events["foot_solref"].params["foot_scale_range"] == (1.0, 1.0)
    ev = step.events["foot_solref_step"]
    assert ev.func is D.foot_solref_step and ev.mode == "step"
    assert ev.params == {"foot_geoms": tuple(robot_s.foot_geoms), "timeconst_range": (0.01, 0.08),
                         "foot_scale_range": (0.75, 1.33), "sensor_name": "feet_contact"}
    sol = step.events["foot_solref"]                                  # the reset draw stays
    assert sol.mode == "reset" and sol.params["foot_scale_range"] == (0.75, 1.33)
    assert sol.params["timeconst_range"] == (0.01, 0.08)
    assert "feet_contact" in {s.name for s in step.scene.sensors}


def test_astra_o3_presets():
    _, task_u, robot_u, uni = _preset_env_cfg("astra_O2_uniform")

    # O3_rigid: O2_uniform's task on astra_stance3 without the foot softness randomization
    preset, task_r, robot_r, rigid = _preset_env_cfg("astra_O3_rigid")
    assert preset["robot"] == "astra_stance3_rigid" and task_r == task_u
    assert preset["algo_set"]["max_iterations"] == 1500
    rand = robot_r.domain_randomization
    assert not any(k.startswith("foot_solref") for k in rand)
    assert rand == {k: v for k, v in robot_u.domain_randomization.items()
                    if not k.startswith("foot_solref")}                 # the rest unchanged
    assert robot_r.default_joint_pos == robot_u.default_joint_pos and robot_r.actuator == robot_u.actuator
    assert not {"foot_solref", "foot_solref_step"} & set(rigid.events)  # nominal contact solref
    assert {"joint_frictionloss", "imu_attitude_bias", "reset_drop"} <= set(rigid.events)
    assert {n: (t.weight, t.params) for n, t in rigid.rewards.items()} == \
        {n: (t.weight, t.params) for n, t in uni.rewards.items()}

    # O3_nohop: O2_uniform's robot, feet_air_time capped at the target, low_support -0.5 below 3 feet
    preset, task_n, robot_n, nohop = _preset_env_cfg("astra_O3_nohop")
    assert preset["robot"] == "astra_stance3" and preset["algo_set"]["max_iterations"] == 1500
    assert robot_n.domain_randomization == robot_u.domain_randomization
    r = nohop.rewards
    assert r["feet_air_time"].params == {"target": 0.25, "min_command": 0.1, "max_bonus": 0.0}
    assert r["low_support"].weight == -0.5
    assert r["low_support"].params == {"min_feet": 3, "min_command": 0.1}
    others = {n: (t.weight, t.params) for n, t in r.items() if n not in ("feet_air_time", "low_support")}
    assert others == {n: (t.weight, t.params) for n, t in uni.rewards.items() if n != "feet_air_time"}
    assert "feet_contact" in {s.name for s in nohop.scene.sensors}
    assert "foot_solref" in nohop.events


def test_astra_o4_trot_preset():
    _, task_g, robot_g, rigid = _preset_env_cfg("astra_O3_rigid")
    preset, task_t, robot_t, trot = _preset_env_cfg("astra_O4_trot")
    # rigid base: O3_rigid's robot, no ground-softness randomization
    assert preset["robot"] == "astra_stance3_rigid" and preset["algo_set"]["max_iterations"] == 1500
    assert robot_t.domain_randomization == robot_g.domain_randomization
    assert not {"foot_solref", "foot_solref_step"} & set(trot.events)
    assert set(trot.events) == set(rigid.events)
    # interface unchanged: no gait clock, the 45-term actor observation
    assert task_t["observations"] == task_g["observations"] and task_t["action"] == task_g["action"]
    r = trot.rewards
    assert r["gait_sync"].weight == 1.0
    assert r["gait_sync"].params == {"std": 0.1, "max_err": 0.2, "min_command": 0.1}
    assert r["air_time_variance"].weight == -1.0
    assert r["air_time_variance"].params == {"max_time": 0.5, "min_command": 0.1}
    assert r["long_swing"].weight == -1.0
    assert r["long_swing"].params == {"max_air": 0.5, "min_command": 0.1}
    assert r["low_support"].weight == -1.0
    assert r["low_support"].params == {"min_feet": 2, "min_command": 0.1}
    assert "foot_clearance" not in r                                    # revision 2: swing_height
    assert r["swing_height"].weight == -2.0
    assert r["swing_height"].params == {"target": 0.08, "min_command": 0.1}
    assert r["feet_air_time"].params == {"target": 0.25, "min_command": 0.1, "max_bonus": 0.0}
    new = ("feet_air_time", "gait_sync", "air_time_variance", "long_swing", "low_support",
           "swing_height")
    assert {n: (t.weight, t.params) for n, t in r.items() if n not in new} == \
        {n: (t.weight, t.params) for n, t in rigid.rewards.items() if n != "feet_air_time"}
    ramp = {"start_steps": 2400, "end_steps": 12000, "start_scale": 0.25}
    for name in ("air_time_variance", "low_support", "long_swing", "swing_height", "torque_rate"):
        assert trot.curriculum[f"ramp_{name}"].params == {"reward_name": name, **ramp}
    assert not {"ramp_gait_sync", "ramp_foot_clearance"} & set(trot.curriculum)   # not ramped
    # the O2 and O3 presets do not pick up the new terms
    for name in ("astra_O2_uniform", "astra_O2_step", "astra_O3_nohop", "astra_O3_rigid"):
        cfg = rigid if name == "astra_O3_rigid" else _preset_env_cfg(name)[3]
        assert not {"gait_sync", "air_time_variance", "long_swing", "swing_height",
                    "foot_clearance"} & set(cfg.rewards), name


def test_astra_o5_tall_preset():
    preset_t, task_t, robot_t, trot = _preset_env_cfg("astra_O4_trot")
    preset, task, robot, tall = _preset_env_cfg("astra_O5_tall")
    # robot: astra_stance3_rigid with the taller default pose
    assert preset["robot"] == "astra_stance4" and robot.name == "astra_stance4"
    assert robot.default_joint_pos == [0.0, 0.65, -1.10] * 4
    assert robot.base_height_nominal == pytest.approx(0.4592, abs=1e-4)
    assert not any(k.startswith("foot_solref") for k in robot.domain_randomization)
    assert robot.domain_randomization == robot_t.domain_randomization
    assert robot.actuator == robot_t.actuator
    assert not {"foot_solref", "foot_solref_step"} & set(tall.events)
    assert set(tall.events) == set(trot.events)
    # algo: O4's iterations, checkpoints every 50
    assert preset["algo_set"] == {"max_iterations": 1500, "save_interval": 50}
    # task: band around the new nominal, wider commands, interface unchanged
    lo, hi = task["reward_params"]["base_height_band"]
    assert lo == pytest.approx(robot.base_height_nominal - 0.02, abs=1e-4)
    assert hi == pytest.approx(robot.base_height_nominal + 0.015, abs=1e-4)
    c = task["commands"]
    assert (c["lin_vel_x"], c["lin_vel_y"], c["ang_vel_z"]) == ([-0.3, 0.6], [-0.25, 0.25], [-0.8, 0.8])
    assert {k: v for k, v in c.items() if k not in ("lin_vel_x", "lin_vel_y", "ang_vel_z")} == \
        {k: v for k, v in task_t["commands"].items() if k not in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}
    assert task["observations"] == task_t["observations"] and task["action"] == task_t["action"]
    # torques_rated: 5 N m on every joint (J's knee penalty); torque_rate keeps the rated 13 on the calves
    r = tall.rewards
    assert r["torques_rated"].params["tau_ref"] == [5.0] * 12
    assert r["torque_rate"].params["tau_ref"] == [5.0, 5.0, 13.0] * 4
    assert r["torque_rate"].params == trot.rewards["torque_rate"].params
    assert r["base_height_band"].params == {"low": lo, "high": hi}
    # every other term, the gait terms included, and every ramp as O4's
    others = ("torques_rated", "base_height_band")
    assert {n: (t.weight, t.params) for n, t in r.items() if n not in others} == \
        {n: (t.weight, t.params) for n, t in trot.rewards.items() if n not in others}
    assert r["torques_rated"].weight == trot.rewards["torques_rated"].weight
    assert {n: t.params for n, t in tall.curriculum.items()} == \
        {n: t.params for n, t in trot.curriculum.items()}


def test_astra_o6_posture_preset():
    preset_5, task_5, _, tall = _preset_env_cfg("astra_O5_tall")
    preset, task, _, post = _preset_env_cfg("astra_O6_posture")
    assert preset["robot"] == preset_5["robot"] == "astra_stance4"
    assert preset["algo_set"] == preset_5["algo_set"] == {"max_iterations": 1500, "save_interval": 50}
    assert set(post.events) == set(tall.events)
    # rewards: the stance over-bend cost, a stronger tilt cost, the stumble cost
    r = post.rewards
    assert r["knee_overbend"].weight == -0.5
    assert r["knee_overbend"].params["max_bend"] == 1.35
    assert task["reward_params"]["knee_max_bend"] == 1.35
    # calves in FL FR RL RR order (astra joints: FR, FL, RR, RL)
    assert r["knee_overbend"].params["joint_ids"] == [5, 2, 11, 8]
    assert r["flat_orientation"].weight == -2.5 and tall.rewards["flat_orientation"].weight == -0.2
    assert r["feet_stumble"].weight == -0.5 and r["feet_stumble"].params == {"ratio": 2.0}
    assert "knee_overbend" not in tall.rewards and "feet_stumble" not in tall.rewards
    new = ("knee_overbend", "flat_orientation", "feet_stumble")
    assert {n: (t.weight, t.params) for n, t in r.items() if n not in new} == \
        {n: (t.weight, t.params) for n, t in tall.rewards.items() if n not in new}
    assert {k: v for k, v in task["reward_params"].items() if k != "knee_max_bend"} == \
        {k: v for k, v in task_5["reward_params"].items() if k != "knee_max_bend"}
    # ramps: knee_overbend and feet_stumble as O4's penalties, flat_orientation not ramped
    ramp = {"start_steps": 2400, "end_steps": 12000, "start_scale": 0.25}
    assert task["reward_ramps"]["knee_overbend"] == task["reward_ramps"]["feet_stumble"] == ramp
    assert "flat_orientation" not in task["reward_ramps"]
    assert {n: t.params for n, t in post.curriculum.items()
            if n not in ("ramp_knee_overbend", "ramp_feet_stumble")} == \
        {n: t.params for n, t in tall.curriculum.items()}
    assert post.curriculum["ramp_knee_overbend"].params["reward_name"] == "knee_overbend"
    assert post.curriculum["ramp_feet_stumble"].params["reward_name"] == "feet_stumble"
    # commands: O5's full ranges, half of each resample from the team's slow range
    c = task["commands"]
    assert (c["lin_vel_x"], c["lin_vel_y"], c["ang_vel_z"]) == ([-0.3, 0.6], [-0.25, 0.25], [-0.8, 0.8])
    assert c["slow_fraction"] == 0.5
    assert c["slow_ranges"] == {"lin_vel_x": [-0.2, 0.3], "lin_vel_y": [-0.15, 0.15], "ang_vel_z": [-0.5, 0.5]}
    mix = ("slow_fraction", "slow_ranges")
    assert {k: v for k, v in c.items() if k not in mix} == \
        {k: v for k, v in task_5["commands"].items() if k not in mix}
    twist = post.commands["twist"]
    assert twist.slow_fraction == 0.5 and twist.ramp_lin_acc == tall.commands["twist"].ramp_lin_acc
    assert twist.ranges == tall.commands["twist"].ranges
    # everything else is O5's
    others = ("rewards", "reward_params", "reward_ramps", "commands")
    assert {k: v for k, v in task.items() if k not in others} == \
        {k: v for k, v in task_5.items() if k not in others}


# ---- phase P: stance ablation from J (docs/specs/p_stance_ablation.md) ---------------

J_SAVED = ROOT / "outputs" / "ppo" / "rough_velocity" / "astra_J_rough_s0" / "config.yaml"
POSE_KEYS = ("name", "default_joint_pos", "base_height_nominal")
# Task keys added since J's run (11-26), at values that leave J's behaviour as it was
# (heading_stiffness is unused at heading_fraction 0).
P1_NEUTRAL_NEW = {
    "commands.heading_fraction": 0.0, "commands.heading_stiffness": 1.0,
    "commands.ramp_lin_acc": None, "commands.ramp_ang_acc": None,
    "commands.slow_fraction": 0.0, "commands.slow_ranges": None,
    "curriculum.promote_rule": "distance",
    "reward_params.min_command": 0.1, "reward_params.air_time_min_command": None,
    "reward_params.air_time_max_bonus": None, "reward_params.torques_rated_ref": None,
    "commands.min_moving_speed": 0.0, "reward_params.ang_tracking_sigma": None,
}
# New reward_params read only by a new term (the value), which must have weight 0
P1_ZERO_TERM_PARAMS = {
    "reward_params.knee_max_bend": "knee_overbend",
    "reward_params.gait_sync_std": "gait_sync", "reward_params.gait_sync_max_err": "gait_sync",
    "reward_params.air_time_variance_max": "air_time_variance",
    "reward_params.long_swing_max_air": "long_swing",
    "reward_params.support_min_feet": "low_support",
    "reward_params.swing_height_target": "swing_height",
    "reward_params.torque_budget_nm": "torque_budget",
}
# Algorithm keys added since J's run, at values that leave its training as it was
P1_ALGO_NEUTRAL_NEW = {"clipped_stop": None}
P3_KEYS = {
    "reward_params.tracking_sigma": 0.05,
    "reward_params.min_command": 0.03,
    "reward_params.air_time_min_command": 0.1,
    "rewards.stand_still": -0.5,
    "rewards.stand_feet_load": 0.5,
    "commands.standing_fraction": 0.2,
    "commands.slow_fraction": 0.5,
    "commands.slow_ranges": {"lin_vel_x": [-0.2, 0.3], "lin_vel_y": [-0.15, 0.15], "ang_vel_z": [-0.5, 0.5]},
}


def _j_saved() -> dict:
    from quadruped_rl.utils.config import parse_yaml

    if not J_SAVED.exists():
        pytest.skip(f"{J_SAVED.relative_to(ROOT)} is absent: J's saved config is the reference "
                    "for phase P (the run is not on this machine)")
    return parse_yaml(J_SAVED.read_text())


def _flatten(d: dict, prefix: str = "") -> dict:
    """{"a": {"b": 1}} -> {"a.b": 1}; empty dicts and non-dicts are leaves."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _preset_algo_task(name: str) -> tuple[dict, dict, dict]:
    preset = load_preset(name)
    algo = apply_dotted(load_group("algorithms", preset["algo"]), preset.get("algo_set"))
    return preset, algo, apply_dotted(load_group("tasks", preset["task_name"]), preset["task"])


def test_astra_stance4_j_is_js_robot():
    saved = _j_saved()["robot"]
    robot = load_group("robots", "astra_stance4_j")
    # J's robot as its run saved it, field by field, apart from the name and the pose
    assert {k: v for k, v in robot.items() if k not in POSE_KEYS} == \
        {k: v for k, v in saved.items() if k not in POSE_KEYS}
    assert saved["name"] == "astra_stance2" and robot["name"] == "astra_stance4_j"
    stance4 = load_group("robots", "astra_stance4")
    assert robot["default_joint_pos"] == stance4["default_joint_pos"] == [0.0, 0.65, -1.10] * 4
    assert robot["base_height_nominal"] == stance4["base_height_nominal"] == pytest.approx(0.4592)
    r = load_robot("astra_stance4_j")
    assert r.actuator.power_limit_w is None and r.actuator.continuous_torque == [5.0] * 12
    assert r.actuator.params["no_load_speed"] == [22.6] * 12
    assert not {"reset_joint_pos", "reset_drop_height", "imu_attitude_bias_deg"} & set(r.domain_randomization)
    assert not any(k.startswith("foot_solref") for k in r.domain_randomization)


def test_astra_p1_stance_preset_is_j():
    j = _j_saved()
    preset, algo, task = _preset_algo_task("astra_P1_stance")
    assert preset["robot"] == "astra_stance4_j" and preset["algo"] == "ppo"
    assert preset["task_name"] == j["task"]["name"] == "rough_velocity"
    # algo: J's, apart from 1500 iterations and checkpoints every 50
    assert preset["algo_set"] == {"max_iterations": 1500, "save_interval": 50}
    others = ("max_iterations", "save_interval")
    assert {k: v for k, v in algo.items() if k not in others and k in j["algo"]} == \
        {k: v for k, v in j["algo"].items() if k not in others}
    for key in set(algo) - set(j["algo"]):                  # new since J's run: must be off
        assert key in P1_ALGO_NEUTRAL_NEW, f"new algo key {key} = {algo[key]!r}: not known to be neutral"
        assert algo[key] == P1_ALGO_NEUTRAL_NEW[key], key
    # task: J's, apart from the band (shifted by the nominal difference) and new neutral keys
    saved, now = _flatten(j["task"]), _flatten(task)
    band_j, band = saved.pop("reward_params.base_height_band"), now.pop("reward_params.base_height_band")
    shift = load_robot("astra_stance4_j").base_height_nominal - j["robot"]["base_height_nominal"]
    assert band == [0.4084, 0.4484]
    assert band == pytest.approx([b + shift for b in band_j], abs=1e-4)
    assert set(saved) <= set(now), f"keys gone since J's run: {sorted(set(saved) - set(now))}"
    drifted = {k: (saved[k], now[k]) for k in saved if now[k] != saved[k]}
    assert not drifted, f"drifted from J's saved config (J, now): {drifted}; pin them in astra_P1_stance"
    for key in set(now) - set(saved):
        if key.startswith("rewards."):
            assert now[key] == 0, f"new term {key} has weight {now[key]}"
        elif key in P1_ZERO_TERM_PARAMS:
            assert now[f"rewards.{P1_ZERO_TERM_PARAMS[key]}"] == 0, key
        else:
            assert key in P1_NEUTRAL_NEW, f"new key {key} = {now[key]!r}: not known to be neutral"
            assert now[key] == P1_NEUTRAL_NEW[key], key


def test_astra_p2_robot_preset():
    p1, algo1, task1 = _preset_algo_task("astra_P1_stance")
    p2, algo2, task2 = _preset_algo_task("astra_P2_robot")
    assert p2["robot"] == "astra_stance4" and p1["robot"] == "astra_stance4_j"
    assert (p2["algo"], p2["task_name"], algo2) == (p1["algo"], p1["task_name"], algo1)
    f1, f2 = _flatten(task1), _flatten(task2)
    assert f1.pop("reward_params.torques_rated_ref") is None
    assert f2.pop("reward_params.torques_rated_ref") == [5, 5, 5]
    assert f2 == f1
    # same pose and nominal, so P1's band still fits
    r4, r4j = load_robot("astra_stance4"), load_robot("astra_stance4_j")
    assert r4.default_joint_pos == r4j.default_joint_pos
    assert r4.base_height_nominal == r4j.base_height_nominal
    # torques_rated divides by 5 N m on every joint in both (J's knee penalty)
    _, _, _, cfg1 = _preset_env_cfg("astra_P1_stance")
    _, _, _, cfg2 = _preset_env_cfg("astra_P2_robot")
    assert cfg1.rewards["torques_rated"].params["tau_ref"] == [5.0] * 12
    assert cfg2.rewards["torques_rated"].params["tau_ref"] == [5.0] * 12
    assert cfg2.rewards["torques_rated"].weight == cfg1.rewards["torques_rated"].weight


def test_astra_p3_slow_preset():
    p2, algo2, task2 = _preset_algo_task("astra_P2_robot")
    p3, algo3, task3 = _preset_algo_task("astra_P3_slow")
    assert (p3["robot"], p3["algo"], p3["task_name"], algo3) == \
        (p2["robot"], p2["algo"], p2["task_name"], algo2)
    # P2 plus exactly the listed keys
    assert set(p3["task"]) - set(p2["task"]) == set(P3_KEYS)
    assert task3 == apply_dotted(task2, P3_KEYS)
    # the slow range sits inside J's full ranges, which are kept
    c = task3["commands"]
    assert (c["lin_vel_x"], c["lin_vel_y"], c["ang_vel_z"]) == ([-1.0, 1.0], [-0.5, 0.5], [-1.0, 1.0])
    for k, (lo, hi) in c["slow_ranges"].items():
        assert c[k][0] <= lo < hi <= c[k][1], k
    _, _, _, cfg = _preset_env_cfg("astra_P3_slow")
    r = cfg.rewards
    assert r["stand_still"].weight == -0.5 and r["stand_feet_load"].weight == 0.5
    assert r["stand_still"].params["min_command"] == 0.03
    assert r["feet_air_time"].params["min_command"] == 0.1        # J's air-time gate
    assert r["track_lin_vel_xy"].params["sigma"] == 0.05
    assert cfg.commands["twist"].slow_fraction == 0.5


def test_torques_rated_tau_ref():
    robot = load_robot("astra_stance3")
    assert R.torques_rated_tau_ref(robot, None) == R.rated_torque(robot) == [5.0, 5.0, 13.0] * 4
    assert R.torques_rated_tau_ref(robot) == R.rated_torque(robot)
    assert R.torques_rated_tau_ref(robot, [5, 6, 7]) == [5.0, 6.0, 7.0] * 4
    per_joint = [float(i + 1) for i in range(12)]
    assert R.torques_rated_tau_ref(robot, per_joint) == per_joint
    with pytest.raises(ValueError, match="torques_rated_ref"):
        R.torques_rated_tau_ref(robot, [1, 2, 3, 4, 5])


def test_sim2sim_gait_pattern_stats():
    import numpy as np

    sim2sim = _load_script("scripts/sim2sim.py")
    legs = R.leg_index(["FR_foot_collision", "FL_foot_collision", "RR_foot_collision",
                        "RL_foot_collision"])
    # FR FL RR RL: a trot (FL+RR, then FR+RL), one pace step, then four feet down
    mask = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], bool)
    diag, duty = sim2sim.gait_pattern_stats(mask, legs)
    assert diag == pytest.approx(80.0) and duty == pytest.approx(0.4)   # RL down 2 of 5
    held = np.array([[0, 1, 1, 1]] * 9 + [[1, 1, 1, 1]], bool)          # FR held up
    assert sim2sim.gait_pattern_stats(held, legs)[1] == pytest.approx(0.1)
    assert all(math.isnan(v) for v in sim2sim.gait_pattern_stats([], legs))


def test_builder_adds_the_foot_sensor_for_step_softness():
    from quadruped_rl.envs.builder import make_env_cfg

    task = load_group("tasks", "flat_velocity")
    for name in R.NEEDS_SENSOR:                                        # no term needs feet_contact
        task["rewards"][name] = 0.0
    task["observations"]["critic"] = [n for n in task["observations"]["critic"] if n != "foot_contacts"]
    names = lambda cfg: {s.name for s in cfg.scene.sensors}            # noqa: E731
    assert "feet_contact" not in names(make_env_cfg(load_robot("astra_stance3"), task, num_envs=2))
    cfg = make_env_cfg(load_robot("astra_stance3_stepsoft"), task, num_envs=2)
    assert "feet_contact" in names(cfg) and cfg.events["foot_solref_step"].mode == "step"
    play = make_env_cfg(load_robot("astra_stance3_stepsoft"), task, num_envs=2, play=True)
    assert "foot_solref_step" in play.events                           # evaluation too, as the reset draw


# ---- sim2sim tour, CPU backend, calibration helpers --------------------------------

def test_sim2sim_slow_tour():
    sim2sim = _load_script("scripts/sim2sim.py")
    assert sim2sim.TOURS["default"] is sim2sim.TOUR
    slow = sim2sim.TOURS["slow"]
    assert slow[0][1:4] == (0.0, 0.0, 0.0) and slow[-1][1:4] == (0.0, 0.0, 0.0)
    assert [s[1] for s in slow if s[1] > 0] == [0.05, 0.15, 0.25]
    assert {s[2] for s in slow} == {0.0, 0.1, -0.1} and {s[3] for s in slow} == {0.0, 0.3, -0.3}


def test_cpu_backend_foot_timeconst():
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend, _geom_name

    robot, task = load_robot("astra_stance3"), load_group("tasks", "flat_velocity")
    backend = MujocoCpuBackend(robot, task, foot_timeconst=0.05)
    m = backend.model
    assert len(backend.foot_geom_ids) == 4
    assert all(float(m.geom_solref[g, 0]) == pytest.approx(0.05) for g in backend.foot_geom_ids)
    trunk = m.geom(_geom_name(m, "trunk_collision")).id                       # not a foot: rigid
    assert float(m.geom_solref[trunk, 0]) == pytest.approx(0.01)
    assert backend.base_height() == pytest.approx(robot.base_height_nominal)
    with pytest.raises(ValueError, match="foot_timeconst"):
        MujocoCpuBackend(robot, task, model=m, foot_timeconst=0.0)


def test_ground_softness_interpolation():
    gs = _load_script("scripts/dev/ground_softness.py")
    rows = [{"timeconst": t, "dampratio": 1.0, "pen_mm": [p] * 4}
            for t, p in ((0.01, 0.1), (0.05, 5.0), (0.1, 20.0), (0.2, 80.0))]
    rows.append({"timeconst": 0.3, "dampratio": 2.0, "pen_mm": [20.0] * 4})   # ignored
    assert gs.timeconst_for(rows, 20.0) == pytest.approx(0.1)
    t = gs.timeconst_for(rows, 10.0)
    assert 0.05 < t < 0.1 and t == pytest.approx(math.exp(math.log(0.05) + (5 / 15) * math.log(2)))
    assert gs.timeconst_for(rows, 100.0) is None


# ---- in simulation ------------------------------------------------------------------

@pytest.mark.sim
def test_stance3_env_solref_reset_drop_imu_bias_and_ramp():
    """One small CPU env of astra_stance3 with the O_hw commands: per-env foot solref (and its
    effect on how far the feet sink), the set-down reset, the actor's IMU bias wiring and the
    command ramp."""
    from quadruped_rl.envs.builder import make_env

    robot = load_robot("astra_stance3")
    task = load_group("tasks", "flat_velocity")
    task["commands"].update(o_hw_task()["commands"], heading_fraction=0.0, standing_fraction=0.0)
    n = 8
    env = make_env(robot, task, num_envs=n, device="cpu", seed=0, play=True)   # play: no obs noise
    try:
        ent = env.scene["robot"]
        local, _ = ent.find_geoms([re.escape(g) for g in robot.foot_geoms], preserve_order=True)
        feet = ent.indexing.geom_ids[local].to(env.device).long()
        radius = torch.as_tensor(env.sim.mj_model.geom_size[feet.cpu().numpy(), 0], device=env.device)

        # C: per-world foot solref (a reset event): a ground per env, a factor per foot
        env.reset()
        assert "geom_solref" in env.sim.expanded_fields
        sol = env.sim.model.geom_solref[:, feet].cpu()                    # [n, 4, 2]
        tc_lo, tc_hi = robot.domain_randomization["foot_solref_timeconst"]
        assert sol.shape == (n, 4, 2)
        assert torch.all(sol[:, :, 0] >= tc_lo - 1e-7) and torch.all(sol[:, :, 0] <= tc_hi + 1e-7)
        assert torch.all(sol[:, :, 1] >= 0.8 - 1e-6) and torch.all(sol[:, :, 1] <= 2.0 + 1e-6)
        assert torch.all(sol[:, :, 1] == sol[:, :1, 1])                   # dampratio per env
        assert robot.domain_randomization["foot_solref_foot_scale"] == [1.0, 1.0]
        assert torch.all(sol[:, :, 0] == sol[:, :1, 0])                   # uniform: feet share it
        # (per-foot factors: test_sample_foot_timeconst)
        assert sol[:, 0, 0].max() - sol[:, 0, 0].min() > 1e-3             # envs differ

        # D: after a reset the lowest foot is 2-5 cm above the ground, feet uneven
        env.reset()
        z = env.sim.data.geom_xpos[:, feet, 2] - radius
        low = z.min(dim=1).values
        assert torch.all(low >= 0.02 - 1e-4) and torch.all(low <= 0.05 + 1e-4), low
        assert torch.all(z.max(dim=1).values - low > 1e-3)

        # B: the actor's projected gravity is the critic's tilted by the env's IMU bias
        bias = env.imu_attitude_bias
        assert bias.shape == (n, 2) and bias.abs().max() <= math.radians(2.0) + 1e-7
        obs = env.observation_manager.compute()
        g_actor, g_critic = obs["actor"][:, 3:6], obs["critic"][:, 6:9]
        torch.testing.assert_close(g_actor, O.tilt_gravity(g_critic, bias[:, 0], bias[:, 1]),
                                   atol=1e-5, rtol=0)

        # E: the observed command starts at zero and moves at most 0.4 m/s^2, 1 rad/s^2
        term = env.command_manager.get_term("twist")
        assert torch.all(term.command == 0.0)
        dt = env.step_dt
        zeros = torch.zeros(n, env.action_manager.total_action_dim)
        prev = term.command.clone()
        for _ in range(10):
            env.step(zeros)
            cmd = term.command
            assert torch.all(torch.norm(cmd[:, :2] - prev[:, :2], dim=1) <= 0.4 * dt + 1e-6)
            assert torch.all((cmd[:, 2] - prev[:, 2]).abs() <= 1.0 * dt + 1e-6)
            prev = cmd.clone()
        assert torch.norm(prev[:, :2], dim=1).max() > 0.0

        # C, physically: rigid vs soft ground in two worlds changes how far the feet sink
        env.reset()                                   # (redraws solref: set the two worlds after it)
        env.sim.model.geom_solref[0, feet] = torch.tensor([0.01, 1.0], device=env.device)
        env.sim.model.geom_solref[1, feet] = torch.tensor([tc_hi, 1.0], device=env.device)
        term.vel_command_b[:] = 0.0
        term.is_standing_env[:] = True
        for _ in range(100):                                              # 2 s standing
            env.step(zeros)
        z = env.sim.data.geom_xpos[:, feet, 2] - radius
        sink = (-z.min(dim=1).values).cpu()
        assert sink[1] > sink[0] + 0.002, sink
        assert torch.isfinite(env.sim.data.qpos).all()
    finally:
        env.close()


def test_sample_foot_timeconst():
    from quadruped_rl.envs.domain_randomization import sample_foot_timeconst

    torch.manual_seed(0)
    tc = sample_foot_timeconst(4000, 4, (0.01, 0.08), (0.75, 1.33), "cpu")
    assert tc.shape == (4000, 4)
    assert torch.all(tc >= 0.01) and torch.all(tc <= 0.08)
    ratio = tc.max(dim=1).values / tc.min(dim=1).values
    assert torch.all(ratio <= 1.33 / 0.75 + 1e-5) and ratio.mean() > 1.1
    assert (tc == 0.01).any() and (tc == 0.08).any()        # clamped at both ends sometimes
    uniform = sample_foot_timeconst(100, 4, (0.01, 0.08), (1.0, 1.0), "cpu")
    assert torch.all(uniform == uniform[:, :1])             # default: the feet share the ground


def test_resample_airborne_timeconst():
    from quadruped_rl.envs.domain_randomization import (resample_airborne_timeconst,
                                                        sample_foot_timeconst_and_base)

    lo, hi, s_lo, s_hi = 0.01, 0.08, 0.75, 1.33
    torch.manual_seed(0)
    n = 2000
    base = torch.exp(torch.empty(n, 1).uniform_(math.log(lo), math.log(hi)))
    tc = torch.full((n, 4), 0.05)
    airborne = torch.zeros(n, 4, dtype=torch.bool)
    airborne[:, 1] = True
    airborne[::2, 3] = True
    out = resample_airborne_timeconst(tc, base, airborne, (lo, hi), (s_lo, s_hi))
    assert out.shape == (n, 4) and torch.all(tc == 0.05)               # input left alone
    assert torch.equal(out[~airborne], tc[~airborne])                  # grounded: unchanged
    b = base.expand(n, 4)[airborne]
    air = out[airborne]
    assert torch.all(air >= lo) and torch.all(air <= hi)
    assert torch.all(air >= torch.clamp(b * s_lo, lo, hi) - 1e-7)
    assert torch.all(air <= torch.clamp(b * s_hi, lo, hi) + 1e-7)
    assert air.unique().numel() > 0.9 * air.numel()                    # fresh draws, not one value
    # a mid-range base never clamps: the factor alone sets the spread
    mid = resample_airborne_timeconst(tc, torch.full((n, 1), 0.03), torch.ones(n, 4, dtype=torch.bool),
                                      (lo, hi), (s_lo, s_hi))
    assert mid.min() >= 0.03 * s_lo - 1e-7 and mid.max() <= 0.03 * s_hi + 1e-7
    assert mid.min() < 0.03 * 0.8 and mid.max() > 0.03 * 1.25
    # the reset draw exposes its ground timeconst: tc = clamp(base x factor)
    tc, base = sample_foot_timeconst_and_base(1000, 4, (lo, hi), (s_lo, s_hi), "cpu")
    assert tc.shape == (1000, 4) and base.shape == (1000, 1)
    assert torch.all(base >= lo) and torch.all(base <= hi)
    assert torch.all(tc >= torch.clamp(base * s_lo, lo, hi) - 1e-7)
    assert torch.all(tc <= torch.clamp(base * s_hi, lo, hi) + 1e-7)


@pytest.mark.sim
def test_stepsoft_env_redraws_airborne_feet_only():
    """A small CPU env of astra_stance3_stepsoft: after the set-down reset every foot is in the
    air and gets a new softness; once down, a foot keeps its value; all values stay within
    the episode's ground timeconst x [0.75, 1.33], clamped to the range."""
    from quadruped_rl.envs import domain_randomization as D
    from quadruped_rl.envs.builder import make_env

    robot = load_robot("astra_stance3_stepsoft")
    rand = robot.domain_randomization
    lo, hi = rand["foot_solref_timeconst"]
    s_lo, s_hi = rand["foot_solref_foot_scale"]
    n = 4
    env = make_env(robot, load_group("tasks", "flat_velocity"), num_envs=n, device="cpu", seed=0,
                   play=True)
    try:
        ent = env.scene["robot"]
        local, _ = ent.find_geoms([re.escape(g) for g in robot.foot_geoms], preserve_order=True)
        feet = ent.indexing.geom_ids[local].to(env.device).long()
        env.reset()
        base = env._foot_timeconst_base.clone()
        assert base.shape == (n, 1) and torch.all(base >= lo - 1e-7) and torch.all(base <= hi + 1e-7)

        def solref():
            sol = env.sim.model.geom_solref[:, feet].clone()             # [n, 4, 2]
            tc = sol[:, :, 0]
            assert torch.all(tc >= lo - 1e-7) and torch.all(tc <= hi + 1e-7)
            assert torch.all(tc >= torch.clamp(base * s_lo, lo, hi) - 1e-6)
            assert torch.all(tc <= torch.clamp(base * s_hi, lo, hi) + 1e-6)
            return sol

        sol0 = solref()
        zeros = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
        env.step(zeros)                     # set-down from 2-5 cm: all feet still airborne
        sol1 = solref()
        assert (sol1[:, :, 0] != sol0[:, :, 0]).any()
        assert torch.equal(sol1[:, :, 1], sol0[:, :, 1])                # dampratio unchanged

        sensor = env.scene["feet_contact"]
        cols, _ = D._sensor_foot_columns(env, sensor, "feet_contact", tuple(robot.foot_geoms))
        prev, landed = sol1, False
        for _ in range(30):
            env.step(zeros)
            sol = solref()
            contact = (sensor.data.found > 0)[:, cols]                  # [n, 4], YAML foot order
            landed |= bool(contact.any())
            assert torch.equal(sol[:, :, 0][contact], prev[:, :, 0][contact])   # down: kept
            assert torch.equal(sol[:, :, 1], sol0[:, :, 1])
            prev = sol
        assert landed
        torch.testing.assert_close(env._foot_timeconst_base, base)     # the mean is per episode
    finally:
        env.close()
