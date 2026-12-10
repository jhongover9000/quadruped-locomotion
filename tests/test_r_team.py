"""Phase R, the robot team's retrain (docs/specs/r_team_retrain.md, 12-09): robot
astra_stance3_v8b (knee armature 0.015, friction 0.3-1.2, mass DR 18-20.5 kg, whole-body COM x
DR -70...-11 mm), the reward pieces torque_budget and reward_params.ang_tracking_sigma, the
command option commands.min_moving_speed, presets astra_R1_ft, astra_R2_scratch and
astra_R2b_scratch (docs/specs/r2b_cold_start.md), and the phase R queue.

The model test compiles the robot on the CPU (plain MuJoCo, no Warp); the command tests build
the command term on a CPU stand-in env.
"""

import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from quadruped_rl.envs import rewards as R  # noqa: E402
from quadruped_rl.envs.builder import make_reward_ramps, make_rewards  # noqa: E402
from quadruped_rl.envs.commands import (  # noqa: E402
    MixedVelocityCommandCfg,
    RampedVelocityCommandCfg,
    make_velocity_command,
)
from quadruped_rl.robots.config import base_com_ranges, load_robot  # noqa: E402
from quadruped_rl.utils.config import apply_dotted, load_group, load_preset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V8B, V8 = "astra_stance3_v8b", "astra_stance3_v8"


def _load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str((ROOT / path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


def preset_task(name: str) -> dict:
    preset = load_preset(name)
    return apply_dotted(load_group("tasks", preset.get("task_name", "rough_velocity")),
                        preset.get("task"))


def preset_algo(name: str) -> dict:
    return apply_dotted(load_group("algorithms", "ppo"), load_preset(name).get("algo_set"))


def _diff(a: dict, b: dict, prefix: str = "") -> set[str]:
    """Dotted keys whose values differ between two nested dicts."""
    out = set()
    for key in set(a) | set(b):
        va, vb = a.get(key), b.get(key)
        if isinstance(va, dict) and isinstance(vb, dict):
            out |= _diff(va, vb, f"{prefix}{key}.")
        elif va != vb:
            out.add(f"{prefix}{key}")
    return out


# ---- robot astra_stance3_v8b ----------------------------------------------------------

def test_v8b_robot_values():
    robot, v8 = load_robot(V8B), load_robot(V8)
    assert robot.name == V8B
    act = robot.actuator
    assert act.armature == [0.014, 0.012, 0.015] * 4                   # knee 0.015, not 0.001
    assert v8.actuator.armature == [0.014, 0.012, 0.001] * 4           # v8 unchanged
    for key in ("frictionloss", "viscous_damping", "kp", "kd", "torque_limit", "power_limit_w",
                "params"):
        assert getattr(act, key) == getattr(v8.actuator, key), key
    assert act.frictionloss == [0.75, 0.42, 2.5] * 4
    for key in ("mass_nominal", "trunk_mass_add", "trunk_com_dx", "default_joint_pos",
                "base_height_nominal"):
        assert getattr(robot, key) == getattr(v8, key), key

    dr, dr8 = robot.domain_randomization, v8.domain_randomization
    assert dr["friction"] == [0.3, 1.2]
    lo, hi = dr["added_base_mass"]
    assert robot.mass_nominal + lo == pytest.approx(18.0)
    assert robot.mass_nominal + hi == pytest.approx(20.5)
    assert base_com_ranges(dr["base_com_offset"]) == {0: (-0.045, 0.066), 1: (-0.035, 0.035),
                                                      2: (-0.035, 0.035)}
    changed = {k for k in set(dr) | set(dr8) if dr.get(k) != dr8.get(k)}
    assert changed == {"friction", "added_base_mass", "base_com_offset"}
    assert dr["action_delay_substeps"] == [0, 8]                       # 0-40 ms, as v8


def _standing(name: str):
    """The robot's CPU model at its default pose, flat ground."""
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend

    return MujocoCpuBackend(load_robot(name), load_group("tasks", "flat_velocity"))


def _whole_body_com_x(backend) -> float:
    """Whole-body COM x in the trunk frame, relative to the centre of the four hips, m."""
    from quadruped_rl.envs.backends.mujoco_cpu import _has_body

    m, d, trunk = backend.model, backend.data, backend.trunk_id
    rot = d.xmat[trunk].reshape(3, 3)
    com = rot.T @ (d.subtree_com[trunk] - d.xpos[trunk])
    hips = [m.body(f"robot/{leg}_hip" if _has_body(m, f"robot/{leg}_hip") else f"{leg}_hip").id
            for leg in ("FR", "FL", "RR", "RL")]
    hip_centre = np.mean([rot.T @ (d.xpos[h] - d.xpos[trunk]) for h in hips], axis=0)
    return float(com[0] - hip_centre[0])


def test_v8b_whole_body_com_range():
    """The mass and trunk COM x randomization (added at / moving the trunk COM, as the DR
    events do) keep the whole-body COM x at the standing pose inside the team's -70...-10 mm."""
    import mujoco

    robot = load_robot(V8B)
    backend = _standing(V8B)
    m, d, trunk = backend.model, backend.data, backend.trunk_id
    assert m.body_subtreemass[trunk] == pytest.approx(19.05, abs=1e-3)
    mass0, ipos0 = m.body_mass[trunk].copy(), m.body_ipos[trunk].copy()
    assert mass0 == pytest.approx(8.65, abs=0.01)
    dr = robot.domain_randomization
    xs = []
    for dm, dx in itertools.product(dr["added_base_mass"], base_com_ranges(dr["base_com_offset"])[0]):
        m.body_mass[trunk] = mass0 + dm
        m.body_ipos[trunk] = ipos0 + np.array([dx, 0.0, 0.0])
        mujoco.mj_forward(m, d)
        xs.append(_whole_body_com_x(backend))
    m.body_mass[trunk], m.body_ipos[trunk] = mass0, ipos0
    mujoco.mj_forward(m, d)
    assert _whole_body_com_x(backend) == pytest.approx(-0.041, abs=0.003)
    assert -0.0705 <= min(xs) < -0.065                                 # back end: ~-70 mm
    assert -0.013 < max(xs) <= -0.010                                  # front end: ~-11 mm


# ---- torque_budget ------------------------------------------------------------------

def test_torque_budget_values():
    tau = torch.tensor([[0.0, 10.0, -22.0, 30.0],         # one joint 8 N m over
                        [-30.0, 30.0, 0.0, 0.0],          # two
                        [21.9, -21.9, 5.0, 0.0]])         # all under
    out = R.torque_budget_kernel(tau, 22.0)
    expected = (8 / 22) ** 2
    torch.testing.assert_close(out, torch.tensor([expected, 2 * expected, 0.0]))
    assert expected == pytest.approx(0.132, abs=1e-3)      # x 0.5 = 0.066 per step
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(actuator_force=tau))})
    torch.testing.assert_close(R.torque_budget(env, 22.0), out)
    # budget 10: |-22| and 30 are 12 and 20 over -> 1.2^2 + 2^2; 10 itself costs nothing
    torch.testing.assert_close(R.torque_budget(env, 10.0)[0], torch.tensor(1.2 ** 2 + 2.0 ** 2))


def _rewards(task: dict, **weights) -> dict:
    task = apply_dotted(task, {f"rewards.{k}": v for k, v in weights.items()})
    return make_rewards(task, load_robot(V8B))


def test_torque_budget_builder_params():
    flat = load_group("tasks", "flat_velocity")
    assert flat["rewards"]["torque_budget"] == 0.0                     # off by default
    assert flat["reward_params"]["torque_budget_nm"] == 22.0
    assert "torque_budget" not in make_rewards(flat, load_robot(V8B))
    terms = _rewards(flat, torque_budget=-0.5)
    assert terms["torque_budget"].func is R.torque_budget
    assert terms["torque_budget"].weight == -0.5 and terms["torque_budget"].params == {"budget": 22.0}
    other = apply_dotted(flat, {"reward_params.torque_budget_nm": 25})
    assert _rewards(other, torque_budget=-1.0)["torque_budget"].params == {"budget": 25.0}
    del other["reward_params"]["torque_budget_nm"]                     # absent: 22
    assert _rewards(other, torque_budget=-1.0)["torque_budget"].params == {"budget": 22.0}


# ---- ang_tracking_sigma -------------------------------------------------------------

def test_ang_tracking_sigma_only_for_track_ang_vel_z():
    flat = load_group("tasks", "flat_velocity")
    assert flat["reward_params"]["ang_tracking_sigma"] is None
    terms = make_rewards(flat, load_robot(V8B))                        # null: tracking_sigma
    assert terms["track_ang_vel_z"].params == {"sigma": 0.25}
    assert terms["track_lin_vel_xy"].params == {"sigma": 0.25}
    task = apply_dotted(flat, {"reward_params.ang_tracking_sigma": 0.02})
    terms = make_rewards(task, load_robot(V8B))
    assert terms["track_ang_vel_z"].params == {"sigma": 0.02}
    assert terms["track_lin_vel_xy"].params == {"sigma": 0.25}
    others = {n: t.params for n, t in make_rewards(flat, load_robot(V8B)).items()
              if n != "track_ang_vel_z"}
    assert {n: t.params for n, t in terms.items() if n != "track_ang_vel_z"} == others
    # the numbers of the spec: at 0.05 a 0.065 rad/s drift earns 92%, at 0.02 81%
    cmd = torch.zeros(1, 3)
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(
            root_link_ang_vel_b=torch.tensor([[0.0, 0.0, 0.065]])))})
    assert R.track_ang_vel_z(env, 0.05).item() == pytest.approx(0.919, abs=1e-3)
    assert R.track_ang_vel_z(env, 0.02).item() == pytest.approx(0.810, abs=1e-3)


# ---- min_moving_speed ---------------------------------------------------------------

CMD = {"resample_interval_s": 5.0, "standing_fraction": 0.2, "lin_vel_x": [-0.2, 0.3],
       "lin_vel_y": [-0.15, 0.15], "ang_vel_z": [-0.5, 0.5]}


def _command_term(cmd_cfg: dict, num_envs: int):
    """The command term built from ``make_velocity_command`` on a CPU stand-in env."""
    data = SimpleNamespace(heading_w=torch.zeros(num_envs))
    env = SimpleNamespace(num_envs=num_envs, device="cpu", step_dt=0.02,
                          scene={"robot": SimpleNamespace(data=data)})
    return make_velocity_command(cmd_cfg).build(env)


def test_min_moving_speed_config():
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

    assert load_group("tasks", "flat_velocity")["commands"]["min_moving_speed"] == 0.0
    for cfg in (CMD, {**CMD, "min_moving_speed": 0.0}, {**CMD, "min_moving_speed": None}):
        assert type(make_velocity_command(cfg)) is UniformVelocityCommandCfg
    c = make_velocity_command({**CMD, "min_moving_speed": 0.1})
    assert type(c) is MixedVelocityCommandCfg and c.min_moving_speed == 0.1 and c.slow_fraction == 0.0
    c = make_velocity_command({**CMD, "min_moving_speed": 0.1, "ramp_lin_acc": 0.4})
    assert type(c) is RampedVelocityCommandCfg and c.min_moving_speed == 0.1
    assert make_velocity_command({**CMD, "ramp_lin_acc": 0.4}).min_moving_speed == 0.0
    with pytest.raises(ValueError, match="min_moving_speed must be >= 0"):
        make_velocity_command({**CMD, "min_moving_speed": -0.1})


def test_min_moving_speed_on_given_commands():
    term = _command_term({**CMD, "min_moving_speed": 0.1, "heading_fraction": 0.5}, 7)
    term.vel_command_b[:] = torch.tensor([
        [0.03, 0.04, 0.05],     # 0 tiny: scaled to 0.1 in its direction
        [0.0, 0.0, 0.0],        # 1 zero, not standing: +x
        [0.05, 0.0, 0.3],       # 2 turning: untouched
        [0.05, 0.0, 0.3],       # 3 the same in a heading env: linear part only -> scaled
        [0.2, -0.1, 0.0],       # 4 large: untouched
        [0.02, 0.0, 0.0],       # 5 standing: untouched (it stands)
        [-0.06, 0.0, 0.0],      # 6 backwards: -x kept
    ])
    term.is_standing_env[:] = torch.tensor([False] * 5 + [True, False])
    term.is_heading_env[:] = torch.tensor([False, False, False, True, False, False, False])
    term._min_moving(torch.arange(7))
    torch.testing.assert_close(term.vel_command_b, torch.tensor([
        [0.06, 0.08, 0.05], [0.1, 0.0, 0.0], [0.05, 0.0, 0.3], [0.1, 0.0, 0.3],
        [0.2, -0.1, 0.0], [0.02, 0.0, 0.0], [-0.1, 0.0, 0.0]]))
    torch.testing.assert_close(term.vel_command_w[[0, 1, 3, 6]], term.vel_command_b[[0, 1, 3, 6]])


def test_min_moving_speed_on_sampled_commands():
    torch.manual_seed(0)
    n = 4000
    ids = torch.arange(n)
    for heading in (0.0, 0.3):
        term = _command_term({**CMD, "min_moving_speed": 0.1, "heading_fraction": heading}, n)
        term._resample_command(ids)
        cmd = term.vel_command_b.clone()
        speed = torch.norm(cmd[:, :2], dim=1)
        moving = ~term.is_standing_env
        head = term.is_heading_env & moving
        plain = moving & ~term.is_heading_env
        assert (speed[head] >= 0.1 - 1e-6).all()                       # heading: |v_xy| alone
        assert ((speed[plain] >= 0.1 - 1e-6) | (cmd[plain, 2].abs() >= 0.1)).all()
        scaled = moving & (torch.isclose(speed, torch.tensor(0.1)))
        assert scaled.sum() > 20                                       # small ones were scaled
        # larger ones untouched: the same random draw without the rule (mjlab's class)
        from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
        torch.manual_seed(1)
        term._resample_command(ids)
        with_rule = term.vel_command_b.clone()
        torch.manual_seed(1)
        UniformVelocityCommand._resample_command(term, ids)
        raw = term.vel_command_b.clone()
        big = torch.norm(raw[:, :2], dim=1) >= 0.1
        assert big.sum() > n // 2
        torch.testing.assert_close(with_rule[big], raw[big])
        term.vel_command_b[:] = with_rule
        # standing envs stand: their command is 0 once the per-step update runs
        term._update_command()
        assert (term.vel_command_b[term.is_standing_env] == 0).all()
        assert term.is_standing_env.float().mean().item() == pytest.approx(0.2, abs=0.03)


def test_fixed_command_evaluation_turns_min_moving_speed_off():
    """play.py --command pins the sampler: a slow fixed command must not be scaled up."""
    from quadruped_rl.evaluation.rollout import fixed_command_task

    task = preset_task("astra_R1_ft")
    out = fixed_command_task(task, [0.05, 0.0, 0.0])
    assert out["commands"]["min_moving_speed"] == 0.0
    assert task["commands"]["min_moving_speed"] == 0.1                 # input left alone
    assert type(make_velocity_command(out["commands"])) is RampedVelocityCommandCfg
    assert make_velocity_command(out["commands"]).min_moving_speed == 0.0


# ---- presets ------------------------------------------------------------------------

R1_TASK_CHANGES = {"rewards.torque_budget", "reward_ramps.torque_budget",
                   "reward_params.ang_tracking_sigma", "commands.min_moving_speed",
                   "commands.heading_fraction"}


def test_r1_preset():
    r1, v8soft = load_preset("astra_R1_ft"), load_preset("astra_O4_v8soft")
    assert r1["robot"] == V8B and v8soft["robot"] == V8
    task, base = preset_task("astra_R1_ft"), preset_task("astra_O4_v8soft")
    assert _diff(task, base) == R1_TASK_CHANGES                        # O4's other weights kept
    assert task["rewards"]["torque_budget"] == -0.5
    assert task["reward_ramps"]["torque_budget"] == task["reward_ramps"]["torques_rated"]
    assert task["reward_params"]["torque_budget_nm"] == 22.0
    assert task["reward_params"]["ang_tracking_sigma"] == 0.02
    assert task["reward_params"]["tracking_sigma"] == 0.05             # lin tracking: O4's
    assert task["commands"]["min_moving_speed"] == 0.1
    assert task["commands"]["heading_fraction"] == 0.3 and base["commands"]["heading_fraction"] == 0.7
    assert task["commands"]["ang_vel_z"] == [-0.5, 0.5]
    assert preset_algo("astra_R1_ft") == preset_algo("astra_O4_v8soft")
    assert preset_algo("astra_R1_ft")["clipped_stop"] == {"threshold": 0.35, "window": 50, "after": 300}
    assert preset_algo("astra_R1_ft")["max_iterations"] == 1500

    terms = make_rewards(task, load_robot(V8B))
    assert terms["torque_budget"].weight == -0.5 and terms["torque_budget"].params == {"budget": 22.0}
    assert terms["track_ang_vel_z"].params == {"sigma": 0.02}
    assert terms["track_lin_vel_xy"].params == {"sigma": 0.05}
    base_terms = make_rewards(base, load_robot(V8))
    assert set(terms) - set(base_terms) == {"torque_budget"}
    for name, t in base_terms.items():
        assert terms[name].weight == t.weight, name
    assert "ramp_torque_budget" in make_reward_ramps(task, terms)
    c = make_velocity_command(task["commands"])
    assert type(c) is RampedVelocityCommandCfg
    assert c.min_moving_speed == 0.1 and c.rel_heading_envs == 0.3


def test_r2_preset():
    assert load_preset("astra_R2_scratch")["robot"] == V8B
    assert preset_task("astra_R2_scratch") == preset_task("astra_R1_ft")
    algo, r1 = preset_algo("astra_R2_scratch"), preset_algo("astra_R1_ft")
    assert _diff(algo, r1) == {"clipped_stop.after"}
    assert algo["clipped_stop"] == {"threshold": 0.35, "window": 50, "after": 600}
    assert algo["max_iterations"] == 1500


def test_r2b_preset():
    assert load_preset("astra_R2b_scratch")["robot"] == V8B
    task, r2 = preset_task("astra_R2b_scratch"), preset_task("astra_R2_scratch")
    assert _diff(task, r2) == {"reward_ramps.base_height_band", "reward_ramps.feet_slip"}
    for name in ("base_height_band", "feet_slip"):
        assert task["reward_ramps"][name] == {"start_steps": 0, "end_steps": 4800,
                                              "start_scale": 0.0}
        assert task["rewards"][name] == r2["rewards"][name] != 0.0         # weights unchanged
    algo = preset_algo("astra_R2b_scratch")
    assert _diff(algo, preset_algo("astra_R2_scratch")) == {"clipped_stop.dead_threshold",
                                                            "clipped_stop.dead_after"}
    assert algo["clipped_stop"] == {"threshold": 0.35, "window": 50, "after": 600,
                                    "dead_threshold": 0.98, "dead_after": 100}
    assert algo["max_iterations"] == 1500

    ramps = make_reward_ramps(task, make_rewards(task, load_robot(V8B)))
    for name in ("base_height_band", "feet_slip"):
        params = ramps[f"ramp_{name}"].params
        scale = [R.ramp_scale(step, params["start_steps"], params["end_steps"],
                              params["start_scale"]) for step in (0, 2400, 4800, 24 * 1500)]
        assert scale == [0.0, 0.5, 1.0, 1.0]                  # full weight at iteration 200


# ---- the queue ----------------------------------------------------------------------

def plan_steps(tmp_path, monkeypatch, capsys, r1_status: dict | None = None,
               floor: str | None = "", tests: bool = False, only: list[str] | None = None):
    queue = _load_script("scripts/dev/queue_phaseR.py")
    from quadruped_rl.utils.jobqueue import JobQueue, Step

    base = tmp_path / "astra_O4_trot"
    (base / "checkpoints").mkdir(parents=True)
    (base / "checkpoints" / "model_1500.pt").touch()
    runs = [(tag, preset, tmp_path / preset, resumed, first, last)
            for tag, preset, _, resumed, first, last in queue.RUNS]
    monkeypatch.setattr(queue, "BASE", base)
    monkeypatch.setattr(queue, "RUNS", runs)
    monkeypatch.setattr(queue, "FLOOR_OUT", tmp_path / "floor")
    floor_path, sim2sim = tmp_path / "floor_compare.py", tmp_path / "sim2sim.py"
    if floor is not None:
        floor_path.write_text(floor)
    sim2sim.write_text('TOURS = {"default": TOUR, "slow": SLOW_TOUR, "team": TEAM_TOUR}\n')
    monkeypatch.setattr(queue, "FLOOR_COMPARE", floor_path)
    monkeypatch.setattr(queue, "SIM2SIM", sim2sim)
    if r1_status is not None:
        r1 = tmp_path / "astra_R1_ft"
        (r1 / "checkpoints").mkdir(parents=True)
        (r1 / "config.yaml").write_text("{}")
        for i in (1750, 2000, 2110):
            (r1 / "checkpoints" / f"model_{i}.pt").touch()
        (r1 / "status.json").write_text(json.dumps(r1_status))
    q = JobQueue("test", out_dir=tmp_path / "queue", dry_run=True)
    steps = [s for s in queue.plan(q, tests=tests, runs=only) if isinstance(s, Step)]
    return queue, steps, capsys.readouterr().out


def test_queue_dry_run_plans_r1_then_r2(tmp_path, monkeypatch, capsys):
    queue, steps, out = plan_steps(tmp_path, monkeypatch, capsys, tests=True,
                                   floor='p.add_argument("--accept", choices=["team"])\n')
    labels = [s.label for s in steps]
    assert labels == ["tests", "train astra_R1_ft", "floor_compare R1", "train astra_R2_scratch",
                      "floor_compare R2", "train astra_R2b_scratch", "floor_compare R2b"]
    assert steps[0].cmd[-3:] == ["tests/test_r_team.py", "tests/test_o4_v8.py",
                                 "tests/test_o4_soft.py"]
    r1, r2 = steps[1].cmd, steps[3].cmd
    assert r1[r1.index("--preset") + 1] == "astra_R1_ft"
    assert r1[r1.index("--resume") + 1] == str(tmp_path / "astra_O4_trot/checkpoints/model_1500.pt")
    assert r1[r1.index("--run-dir") + 1] == str(tmp_path / "astra_R1_ft")
    assert r2[r2.index("--preset") + 1] == "astra_R2_scratch" and "--resume" not in r2
    assert r2[r2.index("--run-dir") + 1] == str(tmp_path / "astra_R2_scratch")
    f1, f2 = steps[2].cmd, steps[4].cmd
    pol1 = f1[2:f1.index("--friction")]
    assert pol1 == [f"{tmp_path / 'astra_O4_trot'}@model_1500.pt"] + [
        f"{tmp_path / 'astra_R1_ft'}@model_{i}.pt" for i in range(1750, 3001, 250)]
    assert f2[2:f2.index("--friction")][1:] == [f"{tmp_path / 'astra_R2_scratch'}@model_{i}.pt"
                                                for i in range(250, 1501, 250)]
    for f, tag in ((f1, "R1"), (f2, "R2")):
        assert f[f.index("--friction"):f.index("--friction") + 5] == ["--friction", "1.0",
                                                                     "--delay-ms", "20", "40"]
        assert f[f.index("--tour") + 1] == "team" and f[f.index("--accept") + 1] == "team"
        assert Path(f[-1]).parent == tmp_path / "floor" and Path(f[-1]).name.startswith(f"{tag}_")
    assert steps[2].gpu is False


def test_queue_skips_a_stopped_r1_and_compares_its_checkpoints(tmp_path, monkeypatch, capsys):
    stopped = "clipped_fraction 0.400 > 0.35 at iteration 2110"
    queue, steps, out = plan_steps(tmp_path, monkeypatch, capsys, {
        "finished": True, "stopped": stopped, "iteration": 2110, "target_iterations": 3000,
        "latest_checkpoint": str(tmp_path / "astra_R1_ft/checkpoints/model_2110.pt")})
    labels = [s.label for s in steps]
    assert labels == ["floor_compare R1", "train astra_R2_scratch", "floor_compare R2",
                      "train astra_R2b_scratch", "floor_compare R2b"]
    assert f"SKIP   train astra_R1_ft: {tmp_path / 'astra_R1_ft'} was ended by the zero-reward " \
           f"stop ({stopped})" in out
    f1 = steps[0].cmd
    assert f1[2:f1.index("--friction")] == [f"{tmp_path / 'astra_O4_trot'}@model_1500.pt"] + [
        f"{tmp_path / 'astra_R1_ft'}@model_{i}.pt" for i in (1750, 2000, 2110)]
    assert "--accept" not in f1 and f1[f1.index("--tour") + 1] == "team"   # no --accept option


def test_queue_runs_r2b_only(tmp_path, monkeypatch, capsys):
    queue, steps, out = plan_steps(tmp_path, monkeypatch, capsys, only=["R2b"])
    assert [s.label for s in steps] == ["train astra_R2b_scratch", "floor_compare R2b"]
    train, floor = steps[0].cmd, steps[1].cmd
    assert train[train.index("--preset") + 1] == "astra_R2b_scratch" and "--resume" not in train
    assert train[train.index("--run-dir") + 1] == str(tmp_path / "astra_R2b_scratch")
    assert floor[2:floor.index("--friction")] == [f"{tmp_path / 'astra_O4_trot'}@model_1500.pt"] + [
        f"{tmp_path / 'astra_R2b_scratch'}@model_{i}.pt" for i in range(250, 1501, 250)]
    assert Path(floor[-1]).parent == tmp_path / "floor" and Path(floor[-1]).name.startswith("R2b_")
    assert "astra_R1_ft" not in out and "astra_R2_scratch" not in out


def test_queue_without_floor_compare(tmp_path, monkeypatch, capsys):
    _, steps, out = plan_steps(tmp_path, monkeypatch, capsys, floor=None)
    assert [s.label for s in steps] == ["train astra_R1_ft", "train astra_R2_scratch",
                                        "train astra_R2b_scratch"]
    assert "SKIP   floor_compare R1" in out


def test_floor_step_refs(tmp_path, monkeypatch):
    """refs (queue_phaseR2b): present checkpoints go after O4's, missing ones are left out, and
    the default changes nothing."""
    queue = _load_script("scripts/dev/queue_phaseR.py")
    from quadruped_rl.utils.jobqueue import JobQueue

    base, run, ref, other = (tmp_path / n for n in ("astra_O4_trot", "run", "ref", "other"))
    for d, ckpts in ((base, ["model_1500.pt"]), (run, ["model_1750.pt", "model_2000.pt"]),
                     (ref, ["model_1500.pt"]), (other, ["model_1000.pt"])):
        (d / "checkpoints").mkdir(parents=True)
        for c in ckpts:
            (d / "checkpoints" / c).touch()
    floor = tmp_path / "floor_compare.py"
    floor.write_text("")
    monkeypatch.setattr(queue, "BASE", base)
    monkeypatch.setattr(queue, "FLOOR_COMPARE", floor)
    monkeypatch.setattr(queue, "SIM2SIM", tmp_path / "no_sim2sim.py")
    monkeypatch.setattr(queue, "FLOOR_OUT", tmp_path / "floor")
    q = JobQueue("test", out_dir=tmp_path / "queue", dry_run=True)

    def policies(**kw):
        (step,) = queue.floor_step(q, "X", run, 1500, 2000, [], **kw)
        return step.cmd[2:step.cmd.index("--friction")]

    o4, own = f"{base}@model_1500.pt", [f"{run}@model_1750.pt", f"{run}@model_2000.pt"]
    assert policies() == policies(refs=None) == policies(refs=[]) == [o4, *own]
    refs = [f"{ref}@model_1500.pt", f"{tmp_path / 'missing'}@model_1500.pt",
            f"{ref}@model_9.pt", f"{other}@model_1000.pt"]
    assert policies(refs=refs) == [o4, f"{ref}@model_1500.pt", f"{other}@model_1000.pt", *own]
