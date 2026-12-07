"""dc_motor motoring power cap (actuator.power_limit_w, actuator.efficiency): config,
torch (training) and numpy (CPU sim2sim backend) implementations, and the training path."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from quadruped_rl.robots.config import load_robot, robot_from_dict
from quadruped_rl.utils.config import load_group

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")


# ---- config -----------------------------------------------------------------------

def test_power_cap_config():
    for name in ("astra", "astra_stance2"):
        act = load_robot(name).actuator
        assert act.power_limit_w == [500.0, 500.0, 900.0] * 4
        assert act.efficiency == 0.85
        assert act.continuous_torque == [5.0, 5.0, 13.0] * 4
    for name in ("go1", "testdog"):                       # no keys: no cap, efficiency 1
        act = load_robot(name).actuator
        assert act.power_limit_w is None and act.efficiency == 1.0

    raw = copy.deepcopy(load_group("robots", "astra"))
    raw["actuator"]["power_limit_w"] = 700
    assert robot_from_dict(raw).actuator.power_limit_w == [700.0] * 12
    raw["actuator"]["power_limit_w"] = list(range(1, 13))
    assert robot_from_dict(raw).actuator.power_limit_w == [float(v) for v in range(1, 13)]
    raw["actuator"]["power_limit_w"] = None
    raw["actuator"]["efficiency"] = None
    act = robot_from_dict(raw).actuator
    assert act.power_limit_w is None and act.efficiency == 1.0
    del raw["actuator"]["power_limit_w"], raw["actuator"]["efficiency"]
    act = robot_from_dict(raw).actuator
    assert act.power_limit_w is None and act.efficiency == 1.0

    for key, value, match in (("power_limit_w", [500, 0, 900], "power_limit_w"),
                              ("power_limit_w", [500, 900], "power_limit_w"),
                              ("efficiency", 0.0, "efficiency"),
                              ("efficiency", 1.2, "efficiency")):
        raw = copy.deepcopy(load_group("robots", "astra"))
        raw["actuator"][key] = value
        with pytest.raises(ValueError, match=match):
            robot_from_dict(raw)
    raw = copy.deepcopy(load_group("robots", "go1"))       # the cap needs dc_motor
    raw["actuator"]["power_limit_w"] = 500
    with pytest.raises(ValueError, match="dc_motor"):
        robot_from_dict(raw)


# ---- torch == numpy ---------------------------------------------------------------

SAT, W0, TL, EFF = 250.0, 26.4, 30.0, 0.85
CORNERS = [EFF * 500 / TL, EFF * 900 / TL, W0 * (1 - TL / SAT), W0]   # 14.17, 25.5, 23.23, 26.4


def _torch_clip(tau, w, power):
    from mjlab.actuator.dc_actuator import dc_motor_clip

    from quadruped_rl.envs.actuators import power_cap_clip

    t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    shape = np.broadcast(tau, w).shape
    full = lambda v: torch.full(shape, v, dtype=torch.float64)
    out = dc_motor_clip(t(tau), full(SAT), full(W0), full(TL), t(w))
    return power_cap_clip(out, t(w), full(power), full(EFF)).numpy()


@pytest.mark.parametrize("power", [500.0, 900.0])
def test_power_cap_torch_matches_numpy(power):
    from quadruped_rl.envs.backends.mujoco_cpu import dc_motor_clip

    speeds = [0.0, 1e-9, 1.0, 5.0, 10.0, 14.0, 20.0, 24.0, 25.0, 30.0, 40.0]
    speeds += CORNERS + [c - 1e-3 for c in CORNERS] + [c + 1e-3 for c in CORNERS]
    w = np.array(sorted({s * sign for s in speeds for sign in (1.0, -1.0)}))
    tau = np.linspace(-60.0, 60.0, 49)
    tau, w = np.meshgrid(tau, w)
    ours = dc_motor_clip(tau, w, TL, SAT, W0, power, EFF)
    np.testing.assert_allclose(ours, _torch_clip(tau, w, power), atol=1e-9)
    # without power_limit_w the numpy clip is the plain torque-speed clip
    plain = dc_motor_clip(tau, w, TL, SAT, W0)
    assert np.all(np.abs(ours) <= np.abs(plain) + 1e-12)


def test_power_cap_values():
    """Motoring torque capped at efficiency * P / |w|; braking and w = 0 untouched."""
    from quadruped_rl.envs.backends.mujoco_cpu import dc_motor_clip

    def clip(tau, w, power):
        return dc_motor_clip(np.array(tau, float), np.array(w, float), TL, SAT, W0, power, EFF)

    np.testing.assert_allclose(clip([30, -30], [0, 0], 500), [30, -30])          # w = 0
    np.testing.assert_allclose(clip([30, -30], [14.0, -14.0], 500), [30, -30])   # below corner
    np.testing.assert_allclose(clip([30, -30], [20.0, -20.0], 500), [425 / 20, -425 / 20])
    np.testing.assert_allclose(clip([30, -30], [-20.0, 20.0], 500), [30, -30])   # braking
    np.testing.assert_allclose(clip([10], [20.0], 500), [10])                    # under the cap
    # knee, 900 W: 30 N m up to 23.2 rad/s, where the torque-speed line takes over first
    np.testing.assert_allclose(clip([30], [23.0], 900), [30])
    np.testing.assert_allclose(clip([30], [25.0], 900), [SAT * (1 - 25 / W0)])


# ---- training path ----------------------------------------------------------------

def _fake_initialize(acts, n_envs):
    """initialize() without a compiled model: what the base class reads is the entity's
    ctrl_ids, each actuator's MjsActuator ids and data.nworld."""
    ids = list(range(len(acts)))
    entity = SimpleNamespace(indexing=SimpleNamespace(ctrl_ids=torch.tensor(ids)))
    for i, a in enumerate(acts):
        a.entity = entity
        a._mjs_actuators = [SimpleNamespace(id=i)]
        a.initialize(None, None, SimpleNamespace(nworld=n_envs), "cpu")


def test_builder_actuator_caps_motoring_torque_on_fused_path():
    """The actuators builder.py makes for astra_stance2, fused the way mjlab's Entity fuses
    them for training (FusedActuatorGroup), give the capped torque; motor_strength
    (set_effort_limit) still writes through."""
    from mjlab.actuator import DcMotorActuatorCfg, FusedActuatorGroup

    from quadruped_rl.envs.actuators import (
        PowerCappedDcMotorActuator,
        PowerCappedDcMotorActuatorCfg,
    )
    from quadruped_rl.envs.builder import _actuator_cfg

    robot = load_robot("astra_stance2")
    cfgs = [_actuator_cfg(robot.actuator, j, name, 0, 0) for j, name in enumerate(robot.joint_names)]
    assert all(type(c) is PowerCappedDcMotorActuatorCfg for c in cfgs)
    assert [c.power_limit_w for c in cfgs[:3]] == [500.0, 500.0, 900.0]
    assert cfgs[0].efficiency == 0.85 and cfgs[2].velocity_limit == 26.4
    plain = copy.deepcopy(robot.actuator)
    plain.power_limit_w = None
    assert type(_actuator_cfg(plain, 0, robot.joint_names[0], 0, 0)) is DcMotorActuatorCfg

    n_envs, n = 2, len(cfgs)
    acts = [c.build(None, [j], [c.target_names_expr[0]]) for j, c in enumerate(cfgs)]
    assert all(type(a) is PowerCappedDcMotorActuator for a in acts)
    _fake_initialize(acts, n_envs)
    fused, rest = FusedActuatorGroup.process(acts)
    assert rest == () and len(fused._groups) == 1
    assert fused._groups[0].actuator_type is PowerCappedDcMotorActuator
    fused.initialize(n_envs, "cpu")

    # Every joint at +20 rad/s with a large target ahead: the PD saturates at 30 N m.
    vel = torch.full((n_envs, n), 20.0)
    zeros = torch.zeros(n_envs, n)
    written = {}
    data = SimpleNamespace(joint_pos_target=torch.full((n_envs, n), 10.0),
                           joint_vel_target=torch.full((n_envs, n), 20.0),
                           joint_effort_target=zeros, joint_pos=zeros, joint_vel=vel,
                           write_ctrl=lambda tau, ids: written.update(tau=tau.clone(), ids=ids))
    fused.apply_controls(data)
    tau = written["tau"]
    expect = torch.tensor([0.85 * 500 / 20, 0.85 * 500 / 20, 30.0] * 4)   # knee cap 38.25 > 30
    torch.testing.assert_close(tau, expect.expand(n_envs, n))

    # Braking (velocity against the torque) keeps the full torque limit.
    data.joint_vel = -vel
    data.joint_vel_target = -data.joint_vel_target
    fused.apply_controls(data)
    torch.testing.assert_close(written["tau"], torch.full((n_envs, n), 30.0))

    # The per-actuator compute (unfused path) gives the same torque.
    from mjlab.actuator import ActuatorCmd

    cmd = ActuatorCmd(position_target=torch.full((n_envs, 1), 10.0),
                      velocity_target=torch.full((n_envs, 1), 20.0),
                      effort_target=torch.zeros(n_envs, 1), pos=torch.zeros(n_envs, 1),
                      vel=torch.full((n_envs, 1), 20.0))
    torch.testing.assert_close(acts[0].compute(cmd), torch.full((n_envs, 1), 21.25))

    # motor_strength: set_effort_limit on one env scales that env's torque limit (fused view).
    for a in acts:
        a.set_effort_limit(torch.tensor([1]), a.default_force_limit[[1]] * 0.5)
    data.joint_vel = torch.full((n_envs, n), 5.0)                  # below every power corner
    data.joint_vel_target = torch.full((n_envs, n), 5.0)
    fused.apply_controls(data)
    torch.testing.assert_close(written["tau"][0], torch.full((n,), 30.0))
    torch.testing.assert_close(written["tau"][1], torch.full((n,), 15.0))


@pytest.mark.sim
def test_astra_stance2_env_uses_power_capped_actuators():
    from quadruped_rl.envs.actuators import PowerCappedDcMotorActuator
    from quadruped_rl.envs.builder import make_env

    env = make_env(load_robot("astra_stance2"), load_group("tasks", "flat_velocity"), num_envs=4,
                   device="cpu", seed=0)
    try:
        ent = env.scene["robot"]
        assert all(type(a) is PowerCappedDcMotorActuator for a in ent.actuators)
        groups = ent._fused_actuator_group._groups
        assert len(groups) == 1 and groups[0].actuator_type is PowerCappedDcMotorActuator
        p = groups[0].params
        torch.testing.assert_close(p["power_limit_w"][0].cpu(),
                                   torch.tensor([500.0, 500.0, 900.0] * 4))
        torch.testing.assert_close(p["efficiency"].cpu(), torch.full((4, 12), 0.85))
        env.reset()
        for _ in range(5):
            env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
    finally:
        env.close()
