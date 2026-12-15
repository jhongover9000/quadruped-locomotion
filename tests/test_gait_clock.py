"""T1 (docs/specs/t1_clock_raibert.md, 12-13): the gait clock (envs/gait_clock.py), its
observation on both sides (training env, deploy obs_builder / policy_runner / export), the
clock rewards gait_contact_schedule, raibert_footstep and gait_swing_clearance, and the preset
astra_T1_clock.

CPU only: the terms run on hand-built states (a stand-in env holding tensors), the export
round trip on a fake run directory with a random actor. The last test builds a real
environment (``pytest -m sim``).
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from quadruped_rl.deploy import export  # noqa: E402
from quadruped_rl.deploy.obs_builder import ObservationBuilder, gait_clock_obs  # noqa: E402
from quadruped_rl.envs import gait_clock as gc  # noqa: E402
from quadruped_rl.envs import observations as O  # noqa: E402
from quadruped_rl.envs import rewards as R  # noqa: E402
from quadruped_rl.envs.builder import (  # noqa: E402
    make_observations,
    make_reward_ramps,
    make_rewards,
)
from quadruped_rl.robots import load_robot  # noqa: E402
from quadruped_rl.utils.config import apply_dotted, load_group, load_preset  # noqa: E402

ROBOT = "astra_stance3_v8b"
CLOCK = {"frequency": 2.0, "duty": 0.5, "offsets": {"FR": 0.0, "FL": 0.5, "RR": 0.5, "RL": 0.0},
         "kappa": 0.07}
FEET = ["FR_foot_collision", "FL_foot_collision", "RR_foot_collision", "RL_foot_collision"]
LEGS = ("FR", "FL", "RR", "RL")
DT = 0.02


def preset_task(name: str) -> dict:
    preset = load_preset(name)
    return apply_dotted(load_group("tasks", preset.get("task_name", "rough_velocity")),
                        preset.get("task"))


def clock_env(counter, cmd=None, found=None, pos=None, vel=None, force=None, base_pos=None,
              base_quat=None):
    """A stand-in env: N robots at episode step ``counter``, feet in FEET order."""
    counter = torch.as_tensor(counter, dtype=torch.long)
    n = counter.shape[0]
    cmd = torch.zeros(n, 3) if cmd is None else torch.as_tensor(cmd, dtype=torch.float)
    sensor = SimpleNamespace(
        primary_names=FEET,
        data=SimpleNamespace(found=torch.ones(n, 4) if found is None else found,
                             force=torch.zeros(n, 4, 3) if force is None else force))
    data = SimpleNamespace(
        geom_pos_w=torch.zeros(n, 4, 3) if pos is None else pos,
        geom_lin_vel_w=torch.zeros(n, 4, 3) if vel is None else vel,
        root_link_pos_w=torch.zeros(n, 3) if base_pos is None else base_pos,
        root_link_quat_w=(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1) if base_quat is None
                          else base_quat))
    env = SimpleNamespace(episode_length_buf=counter, step_dt=DT, device="cpu",
                          scene={"feet_contact": sensor, "robot": SimpleNamespace(data=data)},
                          command_manager=SimpleNamespace(get_command=lambda name: cmd))
    env._reward_term_cache = {("feet", "feet_contact"): (torch.arange(4), torch.full((4,), 0.035))}
    return env


def counter_at(phi: float) -> int:
    """Episode step whose clock phase is ``phi`` (a multiple of 0.04 at 2 Hz, 50 Hz)."""
    k = phi / (DT * CLOCK["frequency"])
    assert abs(k - round(k)) < 1e-9
    return round(k)


# ---- the clock ----------------------------------------------------------------------

def test_desired_contact_stance_and_swing():
    p = torch.tensor([0.25, 0.75, 0.0, 0.5])
    c = gc.contact_kernel(p, 0.5, 0.07)
    assert c[0].item() == pytest.approx(1.0, abs=1e-3)              # mid-stance
    assert c[1].item() == pytest.approx(0.0, abs=1e-3)              # mid-swing
    assert c[2].item() == pytest.approx(0.5, abs=1e-3)              # touchdown, smoothed
    assert c[3].item() == pytest.approx(0.5, abs=1e-3)              # liftoff, smoothed
    fine = torch.linspace(0.0, 0.999, 1000)
    c = gc.contact_kernel(fine, 0.5, 0.07)
    assert ((c >= 0.0) & (c <= 1.0)).all()


def test_diagonal_legs_share_a_phase_and_pairs_alternate():
    env = clock_env(torch.arange(0, 50))
    p = gc.leg_phases(env, CLOCK, LEGS)                              # [50, 4]
    torch.testing.assert_close(p[:, 0], p[:, 3])                     # FR + RL
    torch.testing.assert_close(p[:, 1], p[:, 2])                     # FL + RR
    torch.testing.assert_close((p[:, 0] + 0.5) % 1.0, p[:, 1])       # half a period apart
    c = gc.desired_contact(env, CLOCK, LEGS)
    assert ((c[:, 0] > 0.5) != (c[:, 1] > 0.5))[c[:, 0].sub(0.5).abs() > 0.1].all()


def test_standing_gives_full_contact():
    env = clock_env(torch.arange(0, 25))
    standing = torch.zeros(25)
    standing[::2] = 1.0
    c = gc.desired_contact(env, CLOCK, LEGS, standing)
    assert (c[::2] == 1.0).all()
    assert (c[1::2] < 0.01).any()                                    # the others swing
    # standing is read from the command value (rewards._standing), not is_standing_env
    cmd = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.01], [0.3, 0.0, 0.0], [0.0, 0.0, 0.2]])
    env = clock_env([counter_at(0.76)] * 4, cmd=cmd)
    assert R._standing(env, "twist", 0.03).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_clock_at_counter_zero_and_observation():
    env = clock_env([0, 1, 12, 25])
    phi = gc.gait_phase(env, 2.0)
    assert phi.dtype == torch.float64
    torch.testing.assert_close(phi, torch.tensor([0.0, 0.04, 0.48, 0.0], dtype=torch.float64))
    obs = O.gait_clock(env, frequency=2.0)
    assert obs.shape == (4, 2) and obs.dtype == torch.float32
    torch.testing.assert_close(obs[0], torch.tensor([0.0, 1.0]))     # (0, 1) after a reset
    torch.testing.assert_close(obs[3], torch.tensor([0.0, 1.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(torch.linalg.norm(obs, dim=1), torch.ones(4))


def test_clock_config_checks():
    assert gc.clock_config(CLOCK) == CLOCK
    with pytest.raises(ValueError, match="no task.gait_clock"):
        gc.clock_config(None)
    with pytest.raises(ValueError, match="offsets"):
        gc.clock_config({**CLOCK, "offsets": {"FR": 0.0, "FL": 0.5}})
    with pytest.raises(ValueError, match="duty"):
        gc.clock_config({**CLOCK, "duty": 1.0})


# ---- Raibert footstep -----------------------------------------------------------------

def test_nominal_footprint_and_zero_command_target():
    fp = R.nominal_footprint(load_robot(ROBOT))
    assert set(fp) == set(LEGS)
    for leg in LEGS:
        assert abs(fp[leg][1]) == pytest.approx(0.226, abs=0.005)    # 452 mm feet spacing
        hip_x = 0.2625 if leg[0] == "F" else -0.2625
        assert fp[leg][0] == pytest.approx(hip_x - 0.056, abs=0.005)  # feet behind the hips
    assert fp["FL"][1] > 0 > fp["FR"][1] and fp["FR"][0] > 0 > fp["RR"][0]
    p_nom = torch.tensor([fp[leg] for leg in LEGS])
    phases = torch.rand(16, 4)
    target = R.raibert_target(p_nom, phases, torch.zeros(16, 3), torch.zeros(16), 0.5, 2.0)
    torch.testing.assert_close(target, p_nom.expand(16, 4, 2))
    # standing: the nominal footprint even with a small (standing) command
    cmd = torch.tensor([[0.02, -0.01, 0.02]]).repeat(16, 1)
    target = R.raibert_target(p_nom, phases, cmd, torch.ones(16), 0.5, 2.0)
    torch.testing.assert_close(target, p_nom.expand(16, 4, 2))


def test_raibert_target_moves_back_in_stance():
    p_nom = torch.tensor([[0.2, -0.226], [0.2, 0.226], [-0.3, -0.226], [-0.3, 0.226]])
    p = torch.linspace(0.0, 0.49, 50)[:, None].repeat(1, 4)          # stance
    cmd = torch.tensor([[0.4, 0.0, 0.0]]).repeat(50, 1)
    target = R.raibert_target(p_nom, p, cmd, torch.zeros(50), 0.5, 2.0)
    x = target[..., 0]
    assert (x[1:] < x[:-1]).all()                                    # back relative to the body
    t_st = 0.5 / 2.0
    torch.testing.assert_close(x[0], p_nom[:, 0] + 0.5 * 0.4 * t_st)   # touchdown: ahead
    torch.testing.assert_close(target[..., 1], p_nom[:, 1].expand(50, 4))
    # the shape: +0.5 at touchdown, -0.5 at liftoff, |1 - 2p| - 0.5 at duty 0.5
    fine = torch.linspace(0.0, 0.999, 200)
    torch.testing.assert_close(gc.raibert_shape(fine, 0.5), (1 - 2 * fine).abs() - 0.5)
    # turning: u = (vx - wz y, vy + wz x), so left feet move back, right feet forward
    turn = R.raibert_target(p_nom, torch.zeros(1, 4), torch.tensor([[0.0, 0.0, 0.5]]),
                            torch.zeros(1), 0.5, 2.0)
    d = turn[0] - p_nom
    assert d[1, 0] < 0 < d[0, 0] and d[0, 1] > 0 > d[2, 1]


def test_raibert_footstep_term_in_the_yaw_frame():
    fp = R.nominal_footprint(load_robot(ROBOT))
    nom = torch.tensor([fp[leg] for leg in LEGS])
    yaw = torch.tensor([0.0, 0.7])
    quat = torch.stack([torch.cos(yaw / 2), torch.zeros(2), torch.zeros(2), torch.sin(yaw / 2)], 1)
    base = torch.tensor([[1.0, 2.0, 0.44], [-3.0, 0.5, 0.40]])
    rot = torch.stack([torch.stack([torch.cos(yaw), -torch.sin(yaw)], 1),
                       torch.stack([torch.sin(yaw), torch.cos(yaw)], 1)], 1)   # [2, 2, 2]
    pos = torch.zeros(2, 4, 3)
    pos[..., :2] = base[:, None, :2] + torch.einsum("nij,fj->nfi", rot, nom)
    pos[..., 2] = 0.035
    env = clock_env([5, 17], pos=pos, base_pos=base, base_quat=quat)   # zero command: standing
    out = R.raibert_footstep(env, CLOCK, fp, min_command=0.03)
    torch.testing.assert_close(out, torch.zeros(2), atol=1e-10, rtol=0)
    pos[1, 0, 1] += 0.1                                              # FR 10 cm off sideways
    out = R.raibert_footstep(clock_env([5, 17], pos=pos, base_pos=base, base_quat=quat),
                             CLOCK, fp, min_command=0.03)
    assert out[0].item() == pytest.approx(0.0, abs=1e-10)
    assert out[1].item() == pytest.approx(0.01, rel=1e-4)


# ---- contact schedule and swing clearance ---------------------------------------------

def test_gait_contact_schedule():
    k = counter_at(0.24)                                             # FR, RL stance; FL, RR swing
    vel = torch.zeros(2, 4, 3)
    force = torch.zeros(2, 4, 3)
    force[:, [0, 3], 2] = 50.0                                       # stance feet loaded
    env = clock_env([k, k], cmd=[[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]], vel=vel, force=force)
    out = R.gait_contact_schedule(env, CLOCK, sigma_v=0.25, sigma_f=100.0, min_command=0.03)
    assert out[0].item() == pytest.approx(1.0, abs=2e-3)             # perfect trot
    force[1, 1, 2] = 50.0                                            # env 1: FL loaded in swing
    vel[1, 0, 0] = 0.5                                               # and FR sliding in stance
    out = R.gait_contact_schedule(env, CLOCK, sigma_v=0.25, sigma_f=100.0, min_command=0.03)
    expected = (math.exp(-0.25 / 0.25) + 0.0 + 1.0 + 1.0) / 4
    assert out[1].item() == pytest.approx(expected, abs=2e-3)
    # standing: every foot counts as stance, so a still robot scores 1 whatever the clock says
    env = clock_env([k, k], vel=torch.zeros(2, 4, 3), force=torch.full((2, 4, 3), 30.0))
    out = R.gait_contact_schedule(env, CLOCK, sigma_v=0.25, sigma_f=100.0, min_command=0.03)
    torch.testing.assert_close(out, torch.ones(2))


def test_gait_swing_clearance():
    k = counter_at(0.76)                                             # FR, RL mid-swing (q 0.52)
    found = torch.ones(2, 4)
    pos = torch.zeros(2, 4, 3)
    pos[..., 2] = 0.035 + 0.02                                       # ground 2 cm up: on a step
    cmd = torch.tensor([[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]])
    env = clock_env([k, k], cmd=cmd, found=found, pos=pos)
    term = R.gait_swing_clearance(None, env)
    first = term(env, CLOCK, height=0.08, min_command=0.03)          # all down: reference set
    h_t = 0.08 * math.sin(math.pi * 0.52)
    c = gc.contact_kernel(torch.tensor(0.76), 0.5, 0.07).item()
    assert first[0].item() == pytest.approx(2 * h_t ** 2 * (1 - c), rel=1e-4)
    assert first[1].item() == 0.0                                    # standing
    found[:, [0, 3]] = 0.0                                           # FR, RL lift 6 cm
    pos[:, [0, 3], 2] += 0.06
    out = term(env, CLOCK, height=0.08, min_command=0.03)
    assert out[0].item() == pytest.approx(2 * (0.06 - h_t) ** 2 * (1 - c), rel=1e-3)
    assert out[1].item() == 0.0
    # after an episode reset a foot in the air has no reference yet and costs nothing
    term.reset(torch.tensor([0]))
    assert torch.isnan(term._ref_z[0]).all() and not torch.isnan(term._ref_z[1]).any()
    out = term(env, CLOCK, height=0.08, min_command=0.03)
    assert out[0].item() == pytest.approx(0.0, abs=1e-9)    # FR, RL unknown; FL, RR in stance
    assert out[1].item() == 0.0
    assert R.NEEDS_SENSOR["gait_swing_clearance"] == "feet_contact"


# ---- builder and preset ---------------------------------------------------------------

def test_t1_preset():
    preset = load_preset("astra_T1_clock")
    assert preset["robot"] == ROBOT
    task, r2b = preset_task("astra_T1_clock"), preset_task("astra_R2b_scratch")
    assert task["gait_clock"] == CLOCK
    assert task["observations"]["actor"] == r2b["observations"]["actor"] + ["gait_clock"]
    assert task["observations"]["critic"] == r2b["observations"]["critic"] + ["gait_clock"]
    assert task["commands"]["lin_vel_x"] == [-0.3, 0.5]
    assert task["commands"]["lin_vel_y"] == [-0.2, 0.2]
    assert task["commands"]["ang_vel_z"] == [-0.6, 0.6]
    algo = apply_dotted(load_group("algorithms", "ppo"), preset.get("algo_set"))
    assert algo["max_iterations"] == 1500
    assert algo["clipped_stop"]["dead_threshold"] == 0.98

    robot = load_robot(ROBOT)
    terms, base = make_rewards(task, robot), make_rewards(r2b, robot)
    dropped = {"feet_air_time", "gait_sync", "air_time_variance", "long_swing", "swing_height"}
    added = {"gait_contact_schedule", "raibert_footstep", "gait_swing_clearance"}
    assert set(base) - set(terms) == dropped and set(terms) - set(base) == added
    for name in set(base) - dropped:
        assert terms[name].weight == base[name].weight, name
    assert terms["gait_contact_schedule"].weight == 1.0
    assert terms["raibert_footstep"].weight == -10.0
    assert terms["gait_swing_clearance"].weight == -30.0
    assert terms["gait_contact_schedule"].params == {"clock": CLOCK, "sigma_v": 0.25,
                                                     "sigma_f": 100.0, "min_command": 0.03}
    assert terms["gait_swing_clearance"].params == {"clock": CLOCK, "height": 0.08,
                                                    "min_command": 0.03}
    assert terms["raibert_footstep"].params["footprint"] == R.nominal_footprint(robot)
    assert terms["torques_rated"].params["tau_ref"] == [100.0, 5.0, 13.0] * 4
    ramps = make_reward_ramps(task, terms)
    assert ramps["ramp_raibert_footstep"].params["end_steps"] == 4800
    assert ramps["ramp_gait_swing_clearance"].params == {
        **ramps["ramp_gait_swing_clearance"].params, "start_steps": 2400, "end_steps": 12000,
        "start_scale": 0.25}
    assert "ramp_gait_contact_schedule" not in ramps
    assert not {f"ramp_{n}" for n in dropped} & set(ramps)

    groups = make_observations(task["observations"], robot, task["gait_clock"])
    assert groups["actor"].terms["gait_clock"].params == {"frequency": 2.0}
    assert groups["actor"].terms["gait_clock"].noise is None
    assert groups["critic"].terms["gait_clock"].params == {"frequency": 2.0}
    with pytest.raises(ValueError, match="gait_clock"):
        make_observations(task["observations"], robot)
    assert export.observation_layout(task, 12)[-1] == {
        **export.observation_layout(task, 12)[-1], "name": "gait_clock", "start": 45, "end": 47}


# ---- deployment side ------------------------------------------------------------------

def clock_spec(dim: int = 47) -> dict:
    names = ["base_ang_vel", "projected_gravity", "velocity_command", "joint_pos_rel",
             "joint_vel", "last_action", "gait_clock"]
    terms, start = [], 0
    for name in names:
        d = {"gait_clock": 2, "joint_pos_rel": 12, "joint_vel": 12, "last_action": 12}.get(name, 3)
        terms.append({"name": name, "dim": d, "start": start, "end": start + d, "scale": 1.0})
        start += d
    assert start == dim
    joints = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]
    return {"observation": {"dim": dim, "terms": terms},
            "joints": {"names": joints, "default_joint_pos": [0.0, 0.7679, -1.2566] * 4,
                       "position_limits": [[-0.45, 0.45], [0.0, 1.57], [-2.75, -0.17]] * 4},
            "action": {"dim": 12, "scale_per_joint": [0.25] * 12},
            "actuator": {"kp": [50, 50, 80] * 4, "kd": [2, 2, 3.2] * 4,
                         "velocity_limit": [20.0] * 12},
            "timing": {"control_dt": DT},
            "gait_clock": {"frequency": 2.0}}


def test_obs_builder_and_policy_runner_clock_match_the_env(tmp_path):
    from torch import nn

    from quadruped_rl.algorithms.ppo.networks import EmpiricalNormalization
    from quadruped_rl.deploy.policy_runner import PolicyRunner, State
    from quadruped_rl.deploy.safety import SafetyConfig, SafetyLayer

    ks = np.arange(61)
    env_obs = gc.clock_obs(gc.phase(torch.as_tensor(ks), DT, 2.0)).numpy()
    np_obs = np.stack([gait_clock_obs(k, DT, 2.0) for k in ks])
    np.testing.assert_allclose(np_obs, env_obs, atol=1e-7, rtol=0)
    np.testing.assert_allclose(np_obs[0], [0.0, 1.0])
    np.testing.assert_allclose(np_obs[25], [0.0, 1.0], atol=1e-12)   # period 25 steps

    spec = clock_spec()
    builder = ObservationBuilder(spec)
    z = np.zeros(12)
    with pytest.raises(ValueError, match="clock_step"):
        builder.build(z[:3], [0, 0, -1], z[:3], spec["joints"]["default_joint_pos"], z, z)
    with pytest.raises(ValueError, match="gait_clock block"):
        ObservationBuilder({**spec, "gait_clock": None})

    # the runner owns the counter: 0 after reset, +1 after each step
    lin = nn.Linear(47, 12)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.zero_()
    onnx_path = export.export_onnx(export.DeployActor(EmpiricalNormalization(47, eps=0.0),
                                                      nn.Sequential(lin)), tmp_path / "p.onnx")

    class Fake:
        convention = "policy"
        t = 0.0

        def now(self):
            return self.t

        def sleep(self, s):
            self.t += s

        def read_state(self):
            return State(q=np.array(spec["joints"]["default_joint_pos"]), dq=np.zeros(12),
                         gyro=np.zeros(3), t=self.t, gravity=np.array([0.0, 0.0, -1.0]))

        def send_targets(self, q, kp, kd):
            self.t += 0.001

    runner = PolicyRunner(onnx_path, spec, Fake(),
                          SafetyLayer(spec, SafetyConfig(joint_margin=0.0, max_step=1.0)))
    records = []
    runner.run(steps=61, on_step=records.append)
    got = np.stack([r.obs[45:47] for r in records])
    np.testing.assert_allclose(got, env_obs, atol=1e-6, rtol=0)
    assert runner.clock_step == 61
    runner.reset()
    np.testing.assert_allclose(runner.step().obs[45:47], [0.0, 1.0])


def _fake_run(tmp_path: Path) -> Path:
    """A run directory with T1's config and a random 47 -> 12 actor checkpoint."""
    from quadruped_rl.algorithms.ppo.networks import EmpiricalNormalization, mlp

    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    algo = {"name": "ppo", "actor_hidden": [32, 16], "activation": "elu"}
    config = {"algo": algo, "task": preset_task("astra_T1_clock"),
              "robot": load_group("robots", ROBOT), "seed": 0, "preset": "astra_T1_clock",
              "overrides": []}
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    torch.manual_seed(0)
    norm, net = EmpiricalNormalization(47), mlp(47, [32, 16], 12, "elu")
    state = {**{f"actor_norm.{k}": v for k, v in norm.state_dict().items()},
             **{f"actor.{k}": v for k, v in net.state_dict().items()},
             "log_std": torch.zeros(12)}
    torch.save({"model": state, "optimizer": {}, "learning_rate": 1e-3, "iteration": 2},
               run / "checkpoints" / "model_2.pt")
    return run


def test_export_spec_round_trip_and_test_vectors(tmp_path):
    run = _fake_run(tmp_path)
    spec = json.loads(json.dumps(export.policy_spec(run, "model_2.pt")))
    assert spec["observation"]["dim"] == 47
    terms = spec["observation"]["terms"]
    assert terms[-1]["name"] == "gait_clock" and (terms[-1]["start"], terms[-1]["end"]) == (45, 47)
    clock = spec["gait_clock"]
    assert {k: clock[k] for k in CLOCK} == CLOCK
    builder = ObservationBuilder(spec)
    assert builder.clock_frequency == 2.0 and builder.control_dt == pytest.approx(DT)
    z = np.zeros(12)
    obs = builder.build(z[:3], [0, 0, -1], z[:3], spec["joints"]["default_joint_pos"], z, z,
                        clock_step=7)
    np.testing.assert_allclose(obs[45:47], gait_clock_obs(7, DT, 2.0), atol=1e-7)

    onnx_path = export.export_onnx(export.load_actor(run, "model_2.pt"), tmp_path / "policy.onnx")
    spec["onnx"]["file"] = "policy.onnx"
    tv = json.loads(json.dumps(export.make_test_vectors(onnx_path, spec)))
    vec = np.asarray(tv["obs"], np.float32)
    assert vec.shape == (64, 47)
    np.testing.assert_allclose(vec[0, 45:47], [0.0, 1.0])            # vector 0: phase 0
    np.testing.assert_allclose(np.linalg.norm(vec[:, 45:47], axis=1), 1.0, atol=1e-6)
    assert (np.abs(vec[1:, 45]) > 1e-3).mean() > 0.9                 # random phases, not zeros
    assert "gait_clock" in tv["generation"]["method"]
    # the earlier terms are drawn exactly as for a 45-term policy (the clock comes last)
    spec45 = json.loads(json.dumps(spec))
    spec45["observation"]["terms"] = spec45["observation"]["terms"][:-1]
    spec45["observation"]["dim"] = 45
    np.testing.assert_array_equal(export.sample_test_observations(spec45),
                                  export.sample_test_observations(spec)[:, :45])


# ---- in simulation --------------------------------------------------------------------

@pytest.mark.sim
def test_t1_terms_run_in_simulation():
    from quadruped_rl.envs.backends.mujoco_cpu import flat_task
    from quadruped_rl.envs.builder import make_env

    task = flat_task(preset_task("astra_T1_clock"))
    env = make_env(load_robot(ROBOT), task, num_envs=4, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (4, 47)
        torch.testing.assert_close(obs["actor"][:, 45:47], torch.tensor([[0.0, 1.0]] * 4))
        for _ in range(10):
            obs, *_ = env.step(torch.zeros(4, 12))
        assert int(env.episode_length_buf[0]) == 10
        torch.testing.assert_close(obs["actor"][:, 45:47],
                                   gc.clock_obs(gc.phase(env.episode_length_buf, DT, 2.0)))
        for name in ("gait_contact_schedule", "raibert_footstep", "gait_swing_clearance"):
            term = env.reward_manager.get_term_cfg(name)
            value = term.func(env, **term.params)
            assert value.shape == (4,) and torch.isfinite(value).all(), name
    finally:
        env.close()
