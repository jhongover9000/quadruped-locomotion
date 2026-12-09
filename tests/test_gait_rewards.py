"""Gait-shaping reward terms, reward weight ramps, experiment presets and YAML floats.

The term tests use hand-built states (a stand-in env object holding tensors); the last
test builds a real environment with every new term on (``pytest -m sim``).
"""

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from quadruped_rl.envs import rewards as R
from quadruped_rl.robots import load_robot
from quadruped_rl.utils.config import (
    apply_dotted,
    apply_overrides,
    available,
    load_group,
    load_preset,
    parse_yaml,
)

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ["astra_D", "astra_E", "astra_F", "astra_G"]


def fake_env(**data):
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(**data))})


# ---- terms ----------------------------------------------------------------------------

def test_knee_bend_hinge():
    # calves at indices 2, 5, 8, 11; knee bends negative in the sim convention
    q = torch.zeros(3, 12)
    q[0, [2, 5, 8, 11]] = -1.1                 # bent past min_bend: no cost
    q[1, [2, 5, 8, 11]] = -0.5                 # 0.4 short on each leg
    q[2, [2, 5, 8, 11]] = torch.tensor([0.0, -0.9, -0.3, -2.0])
    q[:, [0, 1, 3, 4]] = -3.0                  # other joints are ignored
    ids = R.calf_joint_ids(load_robot("astra_stance2").joint_names)
    assert ids == [2, 5, 8, 11]
    out = R.knee_bend(fake_env(joint_pos=q), ids, 0.9)
    assert torch.allclose(out, torch.tensor([0.0, 1.6, 0.9 + 0.0 + 0.6 + 0.0]))


def test_knee_overbend_kernel():
    q = torch.tensor([[-1.1, -1.35, -1.66, -2.0], [-1.66, -1.66, -1.66, -1.66]])
    contact = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
    out = R.knee_overbend_kernel(q, contact, 1.35)
    torch.testing.assert_close(out, torch.tensor([0.31 + 0.65, 0.31]))


def test_calf_joint_ids_by_leg():
    names = load_robot("astra_stance4").joint_names               # FR, FL, RR, RL
    assert R.calf_joint_ids_by_leg(names) == [5, 2, 11, 8]        # FL FR RL RR
    shuffled = ["RL_calf_joint", "FR_hip_joint", "FL_calf_joint", "RR_calf_joint", "FR_calf_joint"]
    assert R.calf_joint_ids_by_leg(shuffled) == [2, 4, 0, 3]
    with pytest.raises(ValueError, match="FL"):
        R.calf_joint_ids_by_leg(["FR_calf_joint", "RR_calf_joint", "RL_calf_joint", "left_calf_joint"])


def _overbend_env(q, found, joint_names, foot_names):
    sensor = SimpleNamespace(data=SimpleNamespace(found=found), primary_names=foot_names)
    return SimpleNamespace(device="cpu", scene={
        "robot": SimpleNamespace(data=SimpleNamespace(joint_pos=q)), "feet_contact": sensor})


@pytest.mark.parametrize("foot_names", [
    ["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
    ["robot/RR_foot", "robot/FL_foot", "robot/RL_foot", "robot/FR_foot"],
])
def test_knee_overbend_maps_calves_to_feet_by_leg(foot_names):
    # joints in the astra order FR FL RR RL; calf bend per leg (rad), only FL past 1.35
    joint_names = load_robot("astra_stance4").joint_names
    bend = {"FL": 1.66, "FR": 1.20, "RL": 1.30, "RR": 1.50}
    q = torch.zeros(3, 12)
    for leg, b in bend.items():
        q[:, joint_names.index(f"{leg}_calf_joint")] = -b
    q[:, [0, 1, 3, 4]] = -3.0                                   # other joints are ignored

    def found(*legs):                                           # contact mask in the sensor's order
        return torch.tensor([[1 if any(leg in n for leg in legs) else 0 for n in foot_names]])

    ids = R.calf_joint_ids_by_leg(joint_names)
    cases = [(found("FL", "FR", "RL", "RR"), 0.31 + 0.15),      # all four down
             (found("FL"), 0.31),                               # only the bent front-left in stance
             (found("FR", "RL"), 0.0),                          # both under the limit
             (found("RR"), 0.15),
             (found(), 0.0)]                                    # all in swing: never charged
    for mask, expected in cases:
        env = _overbend_env(q[:1], mask, joint_names, foot_names)
        out = R.knee_overbend(env, ids, 1.35)
        assert out.shape == (1,) and out.item() == pytest.approx(expected, abs=1e-5), (mask, expected)
    assert R.NEEDS_SENSOR["knee_overbend"] == "feet_contact"


def test_band_penalty():
    h = torch.tensor([0.40, 0.43, 0.45, 0.47, 0.50])
    out = R.band_penalty(h, 0.43, 0.47)
    assert torch.allclose(out, torch.tensor([0.03 ** 2, 0.0, 0.0, 0.0, 0.03 ** 2]), atol=1e-7)


def test_height_above_feet_uses_feet_in_contact():
    base = torch.tensor([0.5, 0.5])
    feet = torch.tensor([[0.0, 0.0, 0.1, 0.1], [0.02, 0.04, 0.06, 0.08]])
    contact = torch.tensor([[True, True, False, False], [False, False, False, False]])
    h = R.height_above_feet(base, feet, contact)
    assert torch.allclose(h, torch.tensor([0.5, 0.5 - 0.05]))   # no contact: all feet


def test_torques_rated_with_and_without_continuous_torque():
    astra = load_robot("astra_stance2")
    assert R.rated_torque(astra) == [5.0, 5.0, 13.0] * 4         # continuous_torque (knee: C4)
    go1 = load_robot("go1")
    assert go1.actuator.continuous_torque is None
    assert R.rated_torque(go1) == go1.actuator.torque_limit      # falls back to the limit

    tau = torch.zeros(2, 12)
    tau[0, 0] = 5.0                     # hip at its rating: 1
    tau[1, :] = 10.0                    # 8 hip/thigh at (10/5)^2, 4 knees at (10/13)^2
    assert torch.allclose(R.torques_rated(fake_env(actuator_force=tau), R.rated_torque(astra)),
                          torch.tensor([1.0, 8 * 4.0 + 4 * (10.0 / 13.0) ** 2]))
    ref = R.rated_torque(go1)
    out = R.torques_rated(fake_env(actuator_force=tau), ref)
    assert torch.allclose(out[1], sum((10.0 / r) ** 2 for r in ref) * torch.ones(()))


def test_clearance_kernel():
    h = torch.tensor([[0.07, 0.07, 0.0, 0.0]])
    fast = torch.tensor([[1.0, 1.0, 0.0, 0.0]])      # stance feet (speed 0) do not count
    assert torch.allclose(R.clearance_kernel(h, fast, 0.07, 0.05, 2.0), torch.ones(1))
    low = torch.zeros(1, 4)
    expected = torch.exp(-torch.tensor(2 * 0.07 ** 2 * torch.tanh(torch.tensor(2.0)).item() / 0.05))
    assert torch.allclose(R.clearance_kernel(low, fast, 0.07, 0.05, 2.0), expected)


def test_stumble():
    f = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 10.0], [0, 0, 0], [0, 0, 0]],   # fine
                      [[30.0, 0.0, 10.0], [0, 0, 5.0], [0, 0, 0], [0, 0, 0]]])     # 30 > 2 x 10
    assert torch.equal(R.stumble(f, 2.0), torch.tensor([0.0, 1.0]))


def test_torque_rate_is_zero_after_reset():
    ref = [5.0] * 12
    data = SimpleNamespace(actuator_force=torch.zeros(2, 12))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    term = R.torque_rate(None, env)
    assert torch.equal(term(env, ref), torch.zeros(2))          # first call: no history
    data.actuator_force = torch.zeros(2, 12)
    data.actuator_force[:, 0] = 10.0
    assert torch.allclose(term(env, ref), torch.tensor([4.0, 4.0]))   # (10 / 5)^2
    term.reset(torch.tensor([1]))
    data.actuator_force = torch.full((2, 12), 5.0)
    out = term(env, ref)
    assert out[1] == 0.0                                            # reset env: no spike
    assert out[0] == pytest.approx(1.0 * 11 + ((5.0 - 10.0) / 5.0) ** 2)
    assert torch.allclose(term(env, ref), torch.zeros(2))           # steady torque: 0


def test_feet_impact_threshold():
    weight = 17.0 * 9.81
    quarter = weight / 4.0
    fz = torch.tensor([[quarter, 1.5 * quarter, 0.0, 0.0],              # at/below k mg/4: 0
                       [-(1.5 * quarter + weight), 0.0, 0.0, 0.0]])    # sign ignored: 1 mg over
    out = R.impact(fz, weight, 1.5)
    assert out[0] == 0.0
    assert out[1] == pytest.approx(1.0)


def _contact_env(cmd, found=None, air_time=None, touchdown=None):
    """Stand-in env with a feet_contact sensor and a twist command, for feet_air_time and
    low_support."""
    data = SimpleNamespace(found=found, last_air_time=air_time)
    sensor = SimpleNamespace(data=data, compute_first_contact=lambda dt: touchdown)
    return SimpleNamespace(scene={"feet_contact": sensor}, step_dt=0.02,
                           command_manager=SimpleNamespace(get_command=lambda name: cmd))


def test_feet_air_time_cap():
    # one foot touches down after 0.6 s (env 0) or 0.1 s (env 1); target 0.25, moving
    air = torch.tensor([[0.6, 0.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]])
    touchdown = torch.tensor([[True, False, False, False], [True, False, False, False]])
    env = _contact_env(torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]]), air_time=air,
                       touchdown=touchdown)
    capped = R.feet_air_time(env, 0.25, min_command=0.1, max_bonus=0.0)
    assert torch.allclose(capped, torch.tensor([0.0, -0.15]))
    uncapped = R.feet_air_time(env, 0.25, min_command=0.1, max_bonus=None)
    assert torch.allclose(uncapped, torch.tensor([0.35, -0.15]))
    assert torch.equal(uncapped, R.feet_air_time(env, 0.25, min_command=0.1))   # default: no cap


def test_low_support():
    found = torch.tensor([[1, 1, 1, 0],       # 3 feet down, moving
                          [1, 1, 0, 0],       # 2 feet (a diagonal pair), moving
                          [1, 0, 0, 0],       # 1 foot, moving
                          [0, 0, 0, 0],       # airborne, moving
                          [0, 0, 0, 0],       # airborne, zero command
                          [1, 1, 0, 0]])      # 2 feet, zero command
    cmd = torch.tensor([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0],
                        [0.2, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    env = _contact_env(cmd, found=found)
    assert torch.equal(R.low_support(env, min_feet=2, min_command=0.1),
                       torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 0.0]))
    assert torch.equal(R.low_support(env, min_feet=3, min_command=0.1),
                       torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 0.0]))
    assert torch.equal(R.low_support(env, min_command=0.1), R.low_support(env, 2, min_command=0.1))
    assert torch.equal(R.low_support(env, min_feet=3, min_command=0.5), torch.zeros(6))  # "standing"
    assert R.NEEDS_SENSOR["low_support"] == "feet_contact"


def test_builder_wires_the_air_time_cap_and_low_support():
    from quadruped_rl.envs.builder import make_rewards

    task = load_group("tasks", "flat_velocity")
    rp = task["reward_params"]
    assert rp["air_time_max_bonus"] is None and rp["support_min_feet"] == 2
    assert task["rewards"]["low_support"] == 0.0
    rewards = make_rewards(task, load_robot("astra_stance3"))
    assert "low_support" not in rewards
    assert "max_bonus" not in rewards["feet_air_time"].params           # null: as before
    rp.update(air_time_max_bonus=0.0, air_time_min_command=0.15, support_min_feet=3)
    task["rewards"]["low_support"] = -0.5
    rewards = make_rewards(task, load_robot("astra_stance3"))
    assert rewards["feet_air_time"].params["max_bonus"] == 0.0
    assert rewards["low_support"].weight == -0.5
    assert rewards["low_support"].params == {"min_feet": 3, "min_command": 0.15}  # moving as in feet_air_time
    assert rewards["feet_air_time"].params["min_command"] == 0.15


# gait_sync / air_time_variance: feet in the sensor's order FR, FL, RR, RL (as the Astra YAMLs)
FEET = ["FR_foot_collision", "FL_foot_collision", "RR_foot_collision", "RL_foot_collision"]


def _times(**legs):
    """[1, 4] tensors (air, contact) in FEET order from leg=(air, contact) keywords."""
    order = ["FR", "FL", "RR", "RL"]
    air = torch.tensor([[legs[k][0] for k in order]])
    contact = torch.tensor([[legs[k][1] for k in order]])
    return air, contact


def _timed_env(cmd, air, contact, last_air=None, last_contact=None):
    data = SimpleNamespace(current_air_time=air, current_contact_time=contact,
                           last_air_time=torch.zeros_like(air) if last_air is None else last_air,
                           last_contact_time=(torch.zeros_like(air) if last_contact is None
                                              else last_contact))
    sensor = SimpleNamespace(data=data, primary_names=FEET)
    return SimpleNamespace(scene={"feet_contact": sensor},
                           command_manager=SimpleNamespace(get_command=lambda name: cmd))


def test_leg_index_by_name():
    assert R.leg_index(FEET) == {"FL": 1, "FR": 0, "RL": 3, "RR": 2}
    assert R.leg_index(["robot/RL_foot", "robot/RR_foot", "robot/FL_foot", "robot/FR_foot"]) == \
        {"FL": 2, "FR": 3, "RL": 0, "RR": 1}
    with pytest.raises(ValueError, match="FL"):
        R.leg_index(["FR_foot", "RR_foot", "RL_foot", "left_foot"])


def test_gait_sync_patterns():
    legs = R.leg_index(FEET)
    up, down = (0.2, 0.0), (0.0, 0.2)          # (air, contact) s: mid-swing / mid-stance
    kernel = lambda air, con: R.gait_sync_kernel(air, con, legs, 0.1, 0.2).item()  # noqa: E731
    trot = kernel(*_times(FL=up, RR=up, FR=down, RL=down))
    pronk = kernel(*_times(FL=up, RR=up, FR=up, RL=up))
    pace = kernel(*_times(FL=up, RL=up, FR=down, RR=down))
    bound = kernel(*_times(FL=up, FR=up, RL=down, RR=down))
    assert trot == pytest.approx(1.0)
    assert pronk < 0.05 and pace < 0.05 and bound < 0.05
    # the error cap: each squared error counts at most max_err^2, so the floor is not 0
    assert pronk == pytest.approx(math.exp(-2 * 0.04 / 0.1) ** 4, rel=1e-4)
    # a slightly unequal trot is still close to 1
    assert kernel(*_times(FL=(0.2, 0.0), RR=(0.18, 0.0), FR=(0.0, 0.2), RL=(0.0, 0.21))) > 0.9


def test_gait_sync_term_and_command():
    air, con = _times(FL=(0.2, 0.0), RR=(0.2, 0.0), FR=(0.0, 0.2), RL=(0.0, 0.2))
    air, con = air.repeat(3, 1), con.repeat(3, 1)
    cmd = torch.tensor([[0.3, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.5]])  # move, stand, slow
    out = R.gait_sync(_timed_env(cmd, air, con), std=0.1, max_err=0.2, min_command=0.1)
    assert out[0] == pytest.approx(1.0) and out[1] == 0.0 and out[2] == 0.0
    assert R.NEEDS_SENSOR["gait_sync"] == "feet_contact"


def test_air_time_variance():
    k = R.air_time_variance_kernel
    same = torch.full((1, 4), 0.3)
    zero = torch.zeros(1, 4)
    assert k(same, zero, same, zero, 0.5).item() == pytest.approx(0.0)
    # one foot held up 0.8 s and counting, never landed: its current air time counts (capped)
    air = torch.tensor([[0.8, 0.0, 0.0, 0.0]])
    held = k(same, air, same, zero, 0.5).item()
    assert held > 0.0
    assert held == pytest.approx(torch.var(torch.tensor([0.5, 0.3, 0.3, 0.3])).item())
    cmd = torch.tensor([[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    env = _timed_env(cmd, air.repeat(2, 1), zero.repeat(2, 1), last_air=same.repeat(2, 1),
                     last_contact=same.repeat(2, 1))
    out = R.air_time_variance(env, max_time=0.5, min_command=0.1)
    assert out[0] == pytest.approx(held) and out[1] == 0.0
    assert R.NEEDS_SENSOR["air_time_variance"] == "feet_contact"


def test_long_swing():
    zero = torch.zeros(1, 4)
    under = torch.tensor([[0.0, 0.3, 0.5, 0.49]])                      # all at or under 0.5 s
    held = torch.tensor([[0.8, 0.2, 0.0, 0.0]])                        # FR 0.8 s in the air
    move, stand = torch.tensor([[0.3, 0.0, 0.0]]), torch.zeros(1, 3)
    term = lambda air, cmd: R.long_swing(_timed_env(cmd, air, zero), max_air=0.5,  # noqa: E731
                                         min_command=0.1).item()
    assert term(under, move) == 0.0
    assert term(held, move) == pytest.approx(0.3)
    assert term(held, stand) == 0.0
    assert R.NEEDS_SENSOR["long_swing"] == "feet_contact"


def test_swing_height():
    T = 0.08
    term = R.swing_height(None, None)
    down, up = torch.ones(2, 4, dtype=torch.bool), torch.zeros(2, 4, dtype=torch.bool)
    none = torch.zeros(2, 4, dtype=torch.bool)
    z0 = torch.zeros(2, 4)
    assert torch.equal(term.update(z0, down, none, T), torch.zeros(2))     # stance: reference set
    # FR swings: env 0 peaks at 0.08 m, env 1 at 0.02 m (sampled over several steps)
    swing = down.clone()
    swing[:, 0] = False
    for h0, h1 in ((0.01, 0.01), (0.08, 0.02), (0.03, 0.005)):
        z = z0.clone()
        z[0, 0], z[1, 0] = h0, h1
        assert torch.equal(term.update(z, swing, none, T), torch.zeros(2))   # cost only at touchdown
    land = none.clone()
    land[:, 0] = True
    cost = term.update(z0, down, land, T)
    assert cost[0].item() == pytest.approx(0.0) and cost[1].item() == pytest.approx(0.75)
    # the peak resets at touchdown: an immediate second touchdown has peak 0 -> cost 1 per foot
    assert term.update(z0, down, land, T)[0].item() == pytest.approx(1.0)
    # episode reset: no reference height, so the first touchdown after it costs nothing
    term.reset(torch.tensor([1]))
    assert torch.isnan(term._ref_z[1]).all() and not torch.isnan(term._ref_z[0]).any()
    term.update(z0, up, none, T)
    assert term.update(z0, down, torch.ones(2, 4, dtype=torch.bool), T)[1].item() == 0.0


def test_swing_height_command_gate():
    """__call__ reads the feet from the sensor and the robot, and is 0 without a command."""
    feet = SimpleNamespace(found=torch.ones(2, 4))
    sensor = SimpleNamespace(data=feet, primary_names=FEET,
                             compute_first_contact=lambda dt: torch.zeros(2, 4, dtype=torch.bool))
    pos = torch.zeros(2, 4, 3)
    cmd = torch.tensor([[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    env = SimpleNamespace(scene={"feet_contact": sensor,
                                 "robot": SimpleNamespace(data=SimpleNamespace(geom_pos_w=pos))},
                          step_dt=0.02, command_manager=SimpleNamespace(get_command=lambda n: cmd))
    env._reward_term_cache = {("feet", "feet_contact"): (torch.arange(4), torch.full((4,), 0.02))}
    term = R.swing_height(None, env)
    assert torch.equal(term(env, target=0.08, min_command=0.1), torch.zeros(2))  # stance
    feet.found = torch.zeros(2, 4)                                               # all lift 5 cm
    pos[:, :, 2] = 0.05
    term(env, target=0.08, min_command=0.1)
    feet.found = torch.ones(2, 4)
    pos[:, :, 2] = 0.0
    sensor.compute_first_contact = lambda dt: torch.ones(2, 4, dtype=torch.bool)
    out = term(env, target=0.08, min_command=0.1)
    assert out[0].item() == pytest.approx(4 * (1 - 0.05 / 0.08)) and out[1].item() == 0.0
    assert R.NEEDS_SENSOR["swing_height"] == "feet_contact"


def test_builder_wires_gait_sync_and_air_time_variance():
    from quadruped_rl.envs.builder import make_rewards

    task = load_group("tasks", "flat_velocity")
    rp = task["reward_params"]
    assert task["rewards"]["gait_sync"] == 0.0 and task["rewards"]["air_time_variance"] == 0.0
    assert (rp["gait_sync_std"], rp["gait_sync_max_err"], rp["air_time_variance_max"]) == (0.1, 0.2, 0.5)
    rewards = make_rewards(task, load_robot("astra_stance3"))
    assert not {"gait_sync", "air_time_variance"} & set(rewards)
    rp["air_time_min_command"] = 0.15
    task["rewards"].update(gait_sync=0.5, air_time_variance=-1.0)
    rewards = make_rewards(task, load_robot("astra_stance3"))
    assert rewards["gait_sync"].params == {"std": 0.1, "max_err": 0.2, "min_command": 0.15}
    assert rewards["air_time_variance"].params == {"max_time": 0.5, "min_command": 0.15}
    assert (rewards["gait_sync"].weight, rewards["air_time_variance"].weight) == (0.5, -1.0)
    assert task["rewards"]["long_swing"] == 0.0 and rp["long_swing_max_air"] == 0.5
    task["rewards"]["long_swing"] = -1.0
    assert make_rewards(task, load_robot("astra_stance3"))["long_swing"].params == \
        {"max_air": 0.5, "min_command": 0.15}
    assert task["rewards"]["swing_height"] == 0.0 and rp["swing_height_target"] == 0.08
    task["rewards"]["swing_height"] = -1.0
    assert make_rewards(task, load_robot("astra_stance3"))["swing_height"].params == \
        {"target": 0.08, "min_command": 0.15}


def test_clipped_fraction():
    from quadruped_rl.envs.base import CLIPPED_FRACTION_KEY, clipped_fraction

    assert clipped_fraction(torch.tensor([-0.1, 0.0, 0.2, -3.0])).item() == pytest.approx(0.5)
    assert clipped_fraction(torch.zeros(8)).item() == 0.0              # exactly 0 is not clipped
    assert clipped_fraction(-torch.ones(3)).item() == 1.0              # a run stuck at return 0
    assert CLIPPED_FRACTION_KEY.startswith("Train/")


# ---- ramps ----------------------------------------------------------------------------

def test_stand_still_only_when_told_to_stand():
    q0 = torch.zeros(4, 12)
    q = q0.clone()
    q[:, 0], q[:, 5] = 0.1, -0.2                           # L1 deviation 0.3 in every env
    cmd = torch.tensor([[0.0, 0.0, 0.0],                   # stand
                        [0.05, 0.05, 0.05],                # below min_command: stand
                        [0.5, 0.0, 0.0],                   # walk
                        [0.0, 0.0, 0.5]])                  # turn on the spot: moving
    env = fake_env(joint_pos=q, default_joint_pos=q0)
    env.command_manager = SimpleNamespace(get_command=lambda name: cmd)
    assert torch.allclose(R.stand_still(env), torch.tensor([0.3, 0.3, 0.0, 0.0]))
    assert torch.allclose(R.stand_still(env, min_command=0.6), torch.full((4,), 0.3))


def test_ramp_schedule():
    s = lambda step: R.ramp_scale(step, 7200, 24000, 0.0)
    assert s(0) == 0.0 and s(7200) == 0.0
    assert s(15600) == pytest.approx(0.5)
    assert s(24000) == 1.0 and s(10 ** 7) == 1.0
    assert R.ramp_scale(100, 0, 200, 0.2) == pytest.approx(0.6)


def test_ramp_curriculum_term_scales_the_live_weight():
    term = SimpleNamespace(weight=-0.01)
    env = SimpleNamespace(common_step_counter=0,
                          reward_manager=SimpleNamespace(get_term_cfg=lambda name: term))
    params = {"reward_name": "torques_rated", "start_steps": 100, "end_steps": 300,
              "start_scale": 0.0}
    ramp = R.reward_weight_ramp(SimpleNamespace(params=params), env)
    ramp(env, None, **params)
    assert term.weight == 0.0
    env.common_step_counter = 200
    ramp(env, None, **params)
    assert term.weight == pytest.approx(-0.005)
    env.common_step_counter = 1000
    ramp(env, None, **params)
    assert term.weight == pytest.approx(-0.01)


def test_builder_registers_ramps_only_for_enabled_terms():
    from quadruped_rl.envs.builder import make_reward_ramps, make_rewards

    preset = load_preset("astra_E")["task"]
    task = apply_dotted(load_group("tasks", "flat_velocity"), preset)
    rewards = make_rewards(task, load_robot("astra_stance2"))
    assert "torques" not in rewards
    assert rewards["torques_rated"].weight == preset["rewards.torques_rated"]
    ramps = make_reward_ramps(task, rewards)
    assert ramps["ramp_torques_rated"].params == {
        "reward_name": "torques_rated", "start_steps": 7200, "end_steps": 24000,
        "start_scale": 0.0}
    task["rewards"]["torques_rated"] = 0.0
    assert make_reward_ramps(task, make_rewards(task, load_robot("astra_stance2"))) == {}


def test_default_tasks_keep_the_old_reward_terms():
    from quadruped_rl.envs.builder import make_rewards

    old = {"track_lin_vel_xy", "track_ang_vel_z", "lin_vel_z", "ang_vel_xy", "flat_orientation",
           "torques", "joint_acc", "action_rate", "joint_pos_limits", "feet_air_time",
           "undesired_contacts"}
    for task in ("flat_velocity", "rough_velocity"):
        for robot in ("go1", "astra_stance2"):
            assert set(make_rewards(load_group("tasks", task), load_robot(robot))) == old


# ---- YAML floats, presets -------------------------------------------------------------

def test_yaml_exponent_floats():
    assert parse_yaml("-1e-3") == -0.001 and isinstance(parse_yaml("1e-3"), float)
    assert parse_yaml("2E4") == 20000.0 and parse_yaml("1.0e3") == 1000.0
    assert parse_yaml("10") == 10 and isinstance(parse_yaml("10"), int)
    assert parse_yaml("abc") == "abc" and parse_yaml("1e") == "1e"
    cfg = apply_overrides({}, ["rewards.torques=-1e-3", "x=[1e-3, 2]"])
    assert cfg["rewards"]["torques"] == -0.001
    assert cfg["x"] == [0.001, 2]


def test_presets_load_and_chain():
    assert set(PRESETS) <= set(available("experiments"))
    d, e, f, g = (load_preset(n) for n in PRESETS)
    assert d["robot"] == "astra_stance2"
    assert d["task"]["reward_params.base_height_band"] == [0.43, 0.47]
    assert e["task"]["rewards.foot_clearance"] == d["task"]["rewards.foot_clearance"]   # E = D + ...
    assert e["task"]["rewards.torques"] == 0.0
    assert f["task"]["action.scale_mode"] == "absolute" and "rewards.torques_rated" in f["task"]
    assert g["task_name"] == "rough_velocity" and g["task"] == f["task"]
    for preset in (d, e, f, g):
        assert preset["task"]["reward_params.foot_clearance_std"] == 0.01
        for value in preset["task"].values():
            assert not isinstance(value, str) or value == "absolute"


def test_preset_then_set_precedence():
    preset = load_preset("astra_G")
    task = apply_dotted(load_group("tasks", preset["task_name"]), preset["task"])
    task = apply_overrides(task, ["rewards.feet_slip=-1e-3"])
    assert task["rewards"]["feet_slip"] == -0.001                       # --set wins
    assert task["rewards"]["knee_bend"] == preset["task"]["rewards.knee_bend"]
    assert task["rewards"]["flat_orientation"] == -0.2                   # rough's own change
    assert task["action"]["scale_mode"] == "absolute"


def test_train_dry_run_with_preset():
    out = subprocess.run(
        [sys.executable, "scripts/train.py", "--algo", "ppo", "--preset", "astra_G", "--dry-run",
         "--set", "rewards.feet_slip=-1e-3"],
        cwd=ROOT, capture_output=True, text=True, timeout=300, check=True).stdout
    resolved = parse_yaml(out)
    assert resolved["preset"] == "astra_G"
    assert resolved["robot"]["name"] == "astra_stance2"
    assert resolved["task"]["name"] == "rough_velocity"
    assert resolved["task"]["rewards"]["feet_slip"] == -0.001
    assert resolved["task"]["reward_ramps"]["torques_rated"]["end_steps"] == 24000


# ---- in simulation --------------------------------------------------------------------

@pytest.mark.sim
def test_new_terms_run_in_simulation():
    from quadruped_rl.envs.builder import make_env

    task = apply_dotted(load_group("tasks", "flat_velocity"), load_preset("astra_E")["task"])
    task["rewards"]["feet_stumble"] = -0.1
    task["rewards"]["knee_overbend"] = -0.1
    env = make_env(load_robot("astra_stance2"), task, num_envs=4, device="cpu")
    try:
        env.reset()
        active = set(env.reward_manager.active_terms)
        assert {"foot_clearance", "feet_slip", "feet_stumble", "base_height_band", "knee_bend",
                "torques_rated", "knee_overbend"} <= active
        assert "ramp_torques_rated" in env.curriculum_manager.active_terms
        assert env.reward_manager.get_term_cfg("torques_rated").weight == 0.0   # ramp at step 0
        for _ in range(10):
            env.step(torch.zeros(4, 12))
        for name in ("foot_clearance", "feet_slip", "base_height_band", "knee_bend", "knee_overbend"):
            term = env.reward_manager.get_term_cfg(name)
            value = term.func(env, **term.params)
            assert value.shape == (4,) and torch.isfinite(value).all(), name
        # standing at the default pose: knees bent 1.1 > 0.9, trunk ~0.48 above the feet
        knee = env.reward_manager.get_term_cfg("knee_bend")
        assert torch.allclose(knee.func(env, **knee.params), torch.zeros(4), atol=1e-3)
        over = env.reward_manager.get_term_cfg("knee_overbend")        # 1.1 < 1.35: no cost
        assert torch.allclose(over.func(env, **over.params), torch.zeros(4), atol=1e-3)
    finally:
        env.close()


@pytest.mark.sim
def test_gait_terms_and_clipped_fraction_in_simulation():
    from quadruped_rl.envs.builder import make_env

    task = apply_dotted(load_group("tasks", "flat_velocity"), load_preset("astra_O4_trot")["task"])
    env = make_env(load_robot("astra_stance3_rigid"), task, num_envs=4, device="cpu")
    try:
        env.reset()
        assert {"gait_sync", "air_time_variance", "low_support", "long_swing",
                "swing_height"} <= set(env.reward_manager.active_terms)
        assert {"ramp_air_time_variance", "ramp_low_support", "ramp_long_swing",
                "ramp_swing_height"} <= set(env.curriculum_manager.active_terms)
        for _ in range(10):
            _, reward, _, _, extras = env.step(torch.zeros(4, 12))
        frac = extras["log"]["Train/clipped_fraction"]
        assert 0.0 <= float(frac) <= 1.0 and (reward >= 0).all()
        for name in ("gait_sync", "air_time_variance", "long_swing"):   # stateless terms
            term = env.reward_manager.get_term_cfg(name)
            value = term.func(env, **term.params)
            assert value.shape == (4,) and torch.isfinite(value).all(), name
    finally:
        env.close()
