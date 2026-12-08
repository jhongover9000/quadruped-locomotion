"""PACE actuator identification (sysid/pace.py, excitation.py, actuator_data.py)."""

import numpy as np
import pytest

from quadruped_rl.robots.config import load_robot
from quadruped_rl.sysid.actuator_data import JointLog
from quadruped_rl.sysid.excitation import chirp_targets, leg_mask
from quadruped_rl.sysid.pace import ParamSpace, PaceFitter, build_fixed_base_model

NAMES = [f"{leg}_{j}_joint" for leg in ("FR", "FL", "RR", "RL") for j in ("hip", "thigh", "calf")]


def test_param_space_round_trip():
    space = ParamSpace.default(NAMES, share="joint")
    assert len(space) == 4 * 12 + 1                       # PACE: 4n + 1
    assert len(ParamSpace.default(NAMES, share="type")) == 4 * 3 + 1
    base = space.base_values()
    rng = np.random.default_rng(0)
    u = rng.uniform(0, 1, len(space))
    v = space.decode(u, base)
    np.testing.assert_allclose(space.encode(v), u, atol=1e-9)
    assert np.all(v["armature"] > 0) and np.all(v["damping"] > 0)


def test_param_space_subset_keeps_base():
    mask = leg_mask("FL")
    space = ParamSpace.default(NAMES, share="joint", kinds=("armature",), joints=mask)
    assert len(space) == 3
    base = space.base_values()
    v = space.decode(np.ones(3), base)
    assert np.all(v["armature"][mask] == pytest.approx(0.15))
    np.testing.assert_array_equal(v["armature"][~mask], base["armature"][~mask])


def test_chirp_limits_and_speed_cap():
    center = np.tile([0.0, 0.77, -1.26], 4)
    lo, hi = center - 0.2, center + 0.2
    t, q = chirp_targets(center, 0.5, duration=10, f0=0.1, f1=8, max_velocity=4.0,
                         active=leg_mask("FR", "FL"), limits=(lo, hi), margin=0.05, rate=500)
    assert np.all(q >= lo + 0.05 - 1e-12) and np.all(q <= hi - 0.05 + 1e-12)
    v = np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]
    assert v.max() <= 4.0 * 1.05                          # peak target speed capped
    np.testing.assert_array_equal(q[:, 6:], np.tile(center[6:], (t.size, 1)))   # rear legs hold
    np.testing.assert_allclose(q[:, 0] - center[0], -(q[:, 3] - center[3]))      # hips mirrored
    np.testing.assert_allclose(q[0], center)               # faded in
    np.testing.assert_allclose(q[-1], center, atol=1e-3)   # faded out


def test_joint_log_save_load(tmp_path):
    t = np.linspace(0, 1, 50)
    q = np.random.default_rng(0).normal(size=(50, 12))
    log = JointLog(t, q, q, kp=50, kd=2, torque_limit=30, joint_names=NAMES, meta={"leg": "FL"})
    back = JointLog.load(log.save(tmp_path / "log.npz"))
    np.testing.assert_array_equal(back.q_target, log.q_target)
    assert back.kp.shape == (12,) and back.meta == {"leg": "FL"} and back.dq is None
    with pytest.raises(ValueError):
        JointLog(t[::-1], q, q, kp=50, kd=2, torque_limit=30, joint_names=NAMES)


@pytest.fixture(scope="module")
def astra():
    return load_robot("astra_stance3")


def _log(robot, legs=("FL",), duration=6.0, f1=5.0):
    names = robot.joint_names
    _, idx = build_fixed_base_model(robot.model_file, names)
    center = np.asarray(robot.default_joint_pos, float)
    t, qt = chirp_targets(center, np.tile([0.15, 0.3, 0.35], 4), duration=duration, f1=f1,
                          rate=150, active=leg_mask(*legs), limits=idx["range"].T)
    kp = np.tile(robot.actuator.kp, 12 // len(robot.actuator.kp))
    kd = np.tile(robot.actuator.kd, 12 // len(robot.actuator.kd))
    return JointLog(t, qt, np.tile(center, (t.size, 1)), kp, kd, 30.0, names)


def _truth(fitter):
    v = {k: np.array(x, dtype=float, copy=True) for k, x in fitter.base.items()}
    v.update(armature=np.full(12, 0.03), damping=np.full(12, 0.25),
             friction=np.tile([0.5, 0.2, 2.0], 4), bias=np.full(12, 0.01), delay=np.array(0.012))
    return v


@pytest.mark.sim
def test_replay_zero_loss_at_truth_and_held_legs(astra):
    log = _log(astra)
    space = ParamSpace.default(astra.joint_names)
    f = PaceFitter(astra.model_file, [log], space, robot=astra)
    truth = _truth(f)
    log.q = f.simulate([truth])[0][0]
    f = PaceFitter(astra.model_file, [log], space, robot=astra)
    assert f.cases[0].active.tolist() == leg_mask("FL").tolist()
    wrong = {**truth, "armature": truth["armature"] * 2}
    loss = f.losses([truth, wrong])
    assert loss[0] < 1e-12 and loss[1] > 1e-5
    held = ~leg_mask("FL")
    assert np.ptp(log.q[:, held], axis=0).max() < np.radians(0.2)   # resting legs stay put
    assert np.ptp(log.q[:, leg_mask("FL")], axis=0).min() > np.radians(10)


@pytest.mark.sim
def test_fit_recovers_shared_parameters(astra):
    """Two one-leg logs (as over the box edge), per-type values: recovered within 5%.

    The sweep must reach ~8 Hz: to 5 Hz armature, damping and delay trade off (armature
    25-40% low, delay 15 ms for 12)."""
    logs = [_log(astra, ("FL",), 12.0, 8.0), _log(astra, ("RR",), 12.0, 8.0)]
    space = ParamSpace.default(astra.joint_names, share="type",
                               kinds=("armature", "damping", "friction", "delay"))
    f = PaceFitter(astra.model_file, logs, space, robot=astra)
    truth = _truth(f)
    truth["bias"][:] = 0.0
    for log, q in zip(logs, f.simulate([truth])):
        log.q = q[0] + np.random.default_rng(0).normal(0, 2e-4, q[0].shape)
    f = PaceFitter(astra.model_file, logs, space, base_values={**f.base, "bias": np.zeros(12)},
                   robot=astra)
    res = f.fit(popsize=16, max_iter=200, verbose=False, seed=1)
    for k in ("armature", "damping", "friction"):
        np.testing.assert_allclose(res.values[k], truth[k], rtol=0.05, err_msg=k)
    assert abs(float(res.values["delay"]) - 0.012) < 0.001
