"""The O4 fine-tune on the measured robot and soft ground (docs/specs/o4_soft_finetune.md rev 2,
12-09): robot astra_stance3_v8 (measured mass and COM built into the model, PACE actuator
values, v8 randomization ranges, a 0-40 ms command delay in physics steps), the
astra_O4_v8soft preset, the phase O4v8 queue, and sim2sim's command delay and robot-config
handling. The zero-reward stop itself is tested in tests/test_o4_soft.py.

The model tests compile the robot on the CPU (plain MuJoCo, no Warp); the ``sim`` test runs
the v4 release for a moment in sim2sim (``pytest -m sim``).
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mjlab")

from quadruped_rl.envs.domain_randomization import action_delay_lag, make_events  # noqa: E402
from quadruped_rl.evaluation import courses as E  # noqa: E402
from quadruped_rl.robots.config import (  # noqa: E402
    base_com_ranges,
    frictionloss_ranges,
    load_robot,
    robot_from_dict,
)
from quadruped_rl.utils.config import (  # noqa: E402
    apply_dotted,
    apply_overrides,
    load_group,
    load_preset,
)

ROOT = Path(__file__).resolve().parents[1]
V8 = "astra_stance3_v8"
RELEASE_V4 = ROOT / "policies" / "released" / "ppo_rough_astra_v4"


def _load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str((ROOT / path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


# ---- robot astra_stance3_v8 ---------------------------------------------------------

def test_v8_robot_values():
    robot, base = load_robot(V8), load_robot("astra_stance3")
    assert robot.name == V8
    assert robot.default_joint_pos == base.default_joint_pos            # O4's pose
    assert robot.base_height_nominal == base.base_height_nominal
    assert robot.mass_nominal == pytest.approx(19.05)
    assert robot.trunk_mass_add == pytest.approx(2.05) and robot.trunk_com_dx == pytest.approx(-0.060)
    assert base.trunk_mass_add == 0.0 and base.trunk_com_dx == 0.0     # existing robots unchanged
    act = robot.actuator
    assert act.armature == [0.014, 0.012, 0.001] * 4
    assert act.frictionloss == [0.75, 0.42, 2.5] * 4
    assert act.viscous_damping == [0.10, 0.14, 0.0] * 4
    for key in ("kp", "kd", "torque_limit", "power_limit_w", "params"):
        assert getattr(act, key) == getattr(base.actuator, key), key

    dr = robot.domain_randomization
    assert dr["added_base_mass"] == [-1.905, 1.905]
    assert base_com_ranges(dr["base_com_offset"]) == {0: (-0.066, 0.066), 1: (-0.035, 0.035),
                                                      2: (-0.035, 0.035)}
    assert dr["friction"] == [0.3, 2.5]
    assert dr["kp_scale"] == [0.85, 1.1] and dr["kd_scale"] == [0.85, 1.15]
    assert dr["armature_scale"] == [0.7, 1.4]
    fl = frictionloss_ranges(dr["frictionloss_range"], 12)[:3]
    assert fl[2] == (1.5, 3.5)
    for (lo, hi), nominal in zip(fl[:2], (0.75, 0.42)):                # hip, thigh contain PACE
        assert lo <= nominal <= hi
    # ground softness on, as astra_stance3
    for key in ("foot_solref_timeconst", "foot_solref_dampratio", "foot_solref_foot_scale"):
        assert dr[key] == base.domain_randomization[key], key
    assert dr["foot_solref_timeconst"] == [0.01, 0.08]
    # delay 0-40 ms in physics steps, the control-step key dropped
    assert dr["action_delay_substeps"] == [0, 8] and "action_delay_steps" not in dr
    assert action_delay_lag(robot, 4) == (0, 8)
    assert action_delay_lag(base, 4) == (0, 4)                          # [0, 1] control steps


def test_v8_randomization_events_and_eval_delay():
    from quadruped_rl.envs.builder import make_robot_entity

    events = make_events(load_robot(V8))
    assert events["base_mass"].params["ranges"] == (-1.905, 1.905)
    assert events["base_com"].params["ranges"] == {0: (-0.066, 0.066), 1: (-0.035, 0.035),
                                                   2: (-0.035, 0.035)}
    # one [lo, hi] still means every axis
    assert make_events(load_robot("astra_stance3"))["base_com"].params["ranges"] == {
        i: (-0.035, 0.035) for i in range(3)}
    acts = make_robot_entity(load_robot(V8), 4).articulation.actuators
    assert {(a.delay_min_lag, a.delay_max_lag) for a in acts} == {(0, 8)}
    # course evaluation: the middle of the training range (4 physics steps = 20 ms)
    assert E.eval_robot(load_robot(V8)).domain_randomization == {"action_delay_substeps": [4, 4]}
    assert E.eval_conditions(load_robot(V8))["action_delay_substeps"] == 4
    assert "action_delay_substeps" not in E.eval_conditions(load_robot("astra_stance3"))


def test_v8_config_validation():
    raw = load_group("robots", V8)
    both = dict(raw, domain_randomization=dict(raw["domain_randomization"],
                                               action_delay_steps=[0, 1]))
    with pytest.raises(ValueError, match="mutually exclusive"):
        robot_from_dict(both)
    bad = dict(raw, domain_randomization=dict(raw["domain_randomization"],
                                              base_com_offset=[[-0.1, 0.1], [0.0, 0.1]]))
    with pytest.raises(ValueError, match="base_com_offset"):
        robot_from_dict(bad)
    with pytest.raises(ValueError, match="trunk_mass_add"):
        robot_from_dict(dict(raw, trunk_mass_add=-1.0))


def _standing(name: str):
    """The robot's CPU model at its default pose, flat ground."""
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend

    return MujocoCpuBackend(load_robot(name), load_group("tasks", "flat_velocity"))


def whole_body_com_x(backend) -> float:
    """Whole-body COM x in the trunk frame, relative to the centre of the four hips, m."""
    m, d = backend.model, backend.data
    trunk = backend.trunk_id
    rot = d.xmat[trunk].reshape(3, 3)
    com = rot.T @ (d.subtree_com[trunk] - d.xpos[trunk])
    from quadruped_rl.envs.backends.mujoco_cpu import _has_body

    hips = [m.body(f"robot/{leg}_hip" if _has_body(m, f"robot/{leg}_hip") else f"{leg}_hip").id
            for leg in ("FR", "FL", "RR", "RL")]
    hip_centre = np.mean([rot.T @ (d.xpos[h] - d.xpos[trunk]) for h in hips], axis=0)
    return float(com[0] - hip_centre[0])


def test_v8_mass_and_com_are_built_into_the_model():
    v8, old = _standing(V8), _standing("astra_stance3")
    t_v8, t_old = v8.trunk_id, old.trunk_id
    assert old.model.body_subtreemass[t_old] == pytest.approx(17.0, abs=1e-3)
    assert v8.model.body_subtreemass[t_v8] == pytest.approx(19.05, abs=1e-3)
    assert v8.model.body_mass[t_v8] == pytest.approx(old.model.body_mass[t_old] + 2.05)
    k = v8.model.body_mass[t_v8] / old.model.body_mass[t_old]
    np.testing.assert_allclose(v8.model.body_inertia[t_v8], k * old.model.body_inertia[t_old],
                               rtol=1e-6)
    np.testing.assert_allclose(v8.model.body_ipos[t_v8] - old.model.body_ipos[t_old],
                               [-0.060, 0.0, 0.0], atol=1e-9)
    # whole body at the standing pose: ~-13 mm before, ~-40 mm measured (team v8)
    assert -0.018 < whole_body_com_x(old) < -0.008
    assert whole_body_com_x(v8) == pytest.approx(-0.040, abs=0.003)


# ---- preset astra_O4_v8soft ---------------------------------------------------------

def preset_task(name: str) -> dict:
    preset = load_preset(name)
    return apply_dotted(load_group("tasks", preset.get("task_name", "rough_velocity")),
                        preset.get("task"))


def test_o4_v8soft_preset():
    v8, o4 = load_preset("astra_O4_v8soft"), load_preset("astra_O4_trot")
    assert v8["robot"] == V8 and o4["robot"] == "astra_stance3_rigid"
    task = preset_task("astra_O4_v8soft")
    assert task == preset_task("astra_O4_trot")                 # weights and ramps: O4's
    # ramps stay: a resumed run's env counter starts at 1500 x steps_per_env, past all of them
    steps_per_env = load_group("algorithms", "ppo")["steps_per_env"]
    assert task["reward_ramps"] and "torques_rated" in task["reward_ramps"]
    assert all(r["end_steps"] <= 1500 * steps_per_env for r in task["reward_ramps"].values())

    algo = apply_dotted(load_group("algorithms", "ppo"), v8["algo_set"])
    assert algo["max_iterations"] == 1500 and algo["save_interval"] == 50
    assert algo["clipped_stop"] == {"threshold": 0.35, "window": 50, "after": 300}
    base = apply_dotted(load_group("algorithms", "ppo"), o4.get("algo_set"))
    assert {k for k in algo if algo[k] != base.get(k)} == {"save_interval", "clipped_stop"}
    assert load_group("algorithms", "ppo")["clipped_stop"] is None        # default off
    # the smoke command's dotted overrides work on the preset and on the null default
    smoke = apply_overrides(algo, ["clipped_stop.threshold=0.0", "clipped_stop.after=2",
                                   "clipped_stop.window=1"])
    assert smoke["clipped_stop"] == {"threshold": 0.0, "window": 1, "after": 2}
    assert apply_overrides(load_group("algorithms", "ppo"), ["clipped_stop.window=5"])[
        "clipped_stop"] == {"window": 5}
    # the rev 1 preset and queue are gone
    assert not (ROOT / "configs/experiments/astra_O4_soft.yaml").exists()
    assert not (ROOT / "scripts/dev/queue_phaseO4soft.py").exists()


# ---- the queue ----------------------------------------------------------------------

def plan_steps(tmp_path, monkeypatch, capsys, status: dict | None, tests: bool = False):
    queue = _load_script("scripts/dev/queue_phaseO4v8.py")
    from quadruped_rl.utils.jobqueue import JobQueue, Step

    base, run = tmp_path / "astra_O4_trot", tmp_path / "astra_O4_v8soft"
    (base / "checkpoints").mkdir(parents=True)
    (base / "checkpoints" / "model_1500.pt").touch()
    monkeypatch.setattr(queue, "BASE", base)
    monkeypatch.setattr(queue, "RUN", run)
    monkeypatch.setattr(queue, "SIM2SIM_OUT", tmp_path / "sim2sim")
    monkeypatch.setattr(queue, "GAUNTLET_PREFIX", str(tmp_path / "gauntlet_"))
    if status is not None:
        (run / "checkpoints").mkdir(parents=True)
        (run / "config.yaml").write_text("{}")
        for i in (1750, 1810):
            (run / "checkpoints" / f"model_{i}.pt").touch()
        (run / "status.json").write_text(json.dumps(status))
    q = JobQueue("test", out_dir=tmp_path / "queue", dry_run=True)
    steps = [s for s in queue.plan(q, tests=tests) if isinstance(s, Step)]
    return queue, steps, capsys.readouterr().out


def test_queue_skips_a_stopped_run_and_tours_on_the_measured_robot(tmp_path, monkeypatch, capsys):
    stopped = "clipped_fraction 0.400 > 0.35 at iteration 1810"
    queue, steps, out = plan_steps(tmp_path, monkeypatch, capsys, {
        "finished": True, "stopped": stopped, "iteration": 1810, "target_iterations": 3000,
        "latest_checkpoint": str(tmp_path / "astra_O4_v8soft/checkpoints/model_1810.pt")})
    labels = [s.label for s in steps]
    assert not any(lb.startswith("train") for lb in labels)
    assert f"SKIP   train astra_O4_v8soft: {tmp_path / 'astra_O4_v8soft'} was ended by the " \
           f"zero-reward stop ({stopped})" in out
    tours = {s.label.removeprefix("sim2sim "): s.cmd for s in steps if s.label.startswith("sim2sim")}
    want = {f"o4_1500_{d}ms_{g}" for d in (0, 20, 40) for g in ("rigid", "uneven")}
    want |= {f"v8soft_{i}_{d}ms_{g}" for i in (1750, 1810) for d in (20, 40)
             for g in ("rigid", "uneven")}
    assert set(tours) == want                                   # model_2000...: not there
    cmd = tours["v8soft_1810_40ms_uneven"]
    assert cmd[cmd.index("--robot-config") + 1] == "configs/robots/astra_stance3_v8.yaml"
    assert cmd[cmd.index("--action-delay-ms") + 1] == "40"
    assert cmd[cmd.index("--checkpoint") + 1] == "model_1810.pt"
    assert cmd[cmd.index("--foot-timeconst") + 1:cmd.index("--foot-timeconst") + 5] == \
        ["0.05", "0.08", "0.04", "0.07"]
    assert cmd[-1] == str(tmp_path / "sim2sim" / "v8soft_1810_40ms_uneven")
    assert "--foot-timeconst" not in tours["o4_1500_0ms_rigid"]
    assert tours["o4_1500_0ms_rigid"][2] == str(tmp_path / "astra_O4_trot")
    gauntlets = {s.label: s.cmd for s in steps if s.label.startswith("gauntlet")}
    assert set(gauntlets) == {"gauntlet astra_O4_trot@model_1500",
                              "gauntlet astra_O4_v8soft@model_1750",
                              "gauntlet astra_O4_v8soft@model_1810"}
    assert gauntlets["gauntlet astra_O4_trot@model_1500"][-1] == str(tmp_path / "gauntlet_o4_1500")
    assert gauntlets["gauntlet astra_O4_v8soft@model_1810"][-1] == str(tmp_path / "gauntlet_1810")


def test_queue_tours_o4_first_then_tests_then_trains_resumed_from_o4(tmp_path, monkeypatch, capsys):
    _, steps, _ = plan_steps(tmp_path, monkeypatch, capsys, None, tests=True)
    labels = [s.label for s in steps]
    first_test = labels.index("tests")
    assert labels[:first_test] == [f"sim2sim o4_1500_{d}ms_{g}" for d in (0, 20, 40)
                                   for g in ("rigid", "uneven")]
    assert "tests/test_o4_v8.py" in steps[first_test].cmd
    train = steps[first_test + 1]
    assert train.label == "train astra_O4_v8soft"
    cmd = train.cmd
    assert cmd[cmd.index("--preset") + 1] == "astra_O4_v8soft"
    assert cmd[cmd.index("--resume") + 1] == str(tmp_path / "astra_O4_trot/checkpoints/model_1500.pt")
    assert cmd[cmd.index("--run-dir") + 1] == str(tmp_path / "astra_O4_v8soft")
    assert "--continue-run" not in cmd


# ---- sim2sim: command delay, robot config ----------------------------------------------

def test_sim2sim_delay_and_robot_config_helpers(capsys):
    sim2sim = _load_script("scripts/sim2sim.py")
    assert sim2sim.delay_ms_to_substeps(40, 0.005) == 8
    assert sim2sim.delay_ms_to_substeps(0, 0.005) == 0
    assert sim2sim.delay_ms_to_substeps(20.0, 0.005) == 4
    for bad in (7, -5):
        with pytest.raises(ValueError, match="multiple of the physics step"):
            sim2sim.delay_ms_to_substeps(bad, 0.005)
    with pytest.raises(SystemExit):                             # tour only
        sim2sim.main(["--release", str(RELEASE_V4), "--course", "gauntlet",
                      "--action-delay-ms", "20"])

    names = load_robot(V8).joint_names
    spec = {"joints": {"names": names}}
    policy_robot = dict(load_group("robots", "astra_stance4_j"))   # another pose
    out = sim2sim.keep_policy_pose(load_group("robots", V8), policy_robot, spec)
    assert out["default_joint_pos"] == policy_robot["default_joint_pos"]
    assert out["base_height_nominal"] == policy_robot["base_height_nominal"]
    assert out["trunk_mass_add"] == 2.05 and out["actuator"]["armature"] == [0.014, 0.012, 0.001]
    assert "kept from the policy" in capsys.readouterr().out
    with pytest.raises(ValueError, match="joint_names"):
        sim2sim.keep_policy_pose(load_group("robots", V8), policy_robot,
                                 {"joints": {"names": list(reversed(names))}})


def test_cpu_backend_command_delay():
    """delay_substeps: the target sent before physics step t reaches the PD law at step
    t + delay; until then the previous one (after a reset: the spawn pose's) applies."""
    from quadruped_rl.envs.backends.mujoco_cpu import MujocoCpuBackend

    robot, task = load_robot(V8), load_group("tasks", "flat_velocity")
    backend = MujocoCpuBackend(robot, task, convention="sim", delay_substeps=2)
    assert backend.model.body_subtreemass[backend.trunk_id] == pytest.approx(19.05, abs=1e-3)
    default = np.asarray(robot.default_joint_pos)
    new = default + 0.05
    kp, kd = backend.kp_model, backend.kd_model

    def applied_target() -> np.ndarray:
        """Run one physics step; the target the PD law used (torques well inside the limits)."""
        d = backend.data
        q, dq = d.qpos[backend.qadr].copy(), d.qvel[backend.vadr].copy()
        backend.physics_step()
        return q + (d.ctrl[backend.ctrl_idx] + kd * dq) / kp

    backend.q_target = new
    np.testing.assert_allclose(applied_target(), default, atol=1e-9)
    np.testing.assert_allclose(applied_target(), default, atol=1e-9)
    np.testing.assert_allclose(applied_target(), new, atol=1e-9)
    backend.reset()                                             # in-flight commands dropped
    backend.q_target = new
    np.testing.assert_allclose(applied_target(), default, atol=1e-9)
    with pytest.raises(ValueError, match="delay_substeps"):
        MujocoCpuBackend(robot, task, model=backend.model, delay_substeps=-1)
    assert not MujocoCpuBackend(robot, task, model=backend.model).pending   # no delay: none


@pytest.mark.sim
@pytest.mark.skipif(not (RELEASE_V4 / "policy.onnx").exists(),
                    reason="the v4 release is not in policies/released")
def test_sim2sim_tour_runs_v4_on_the_measured_robot_with_delay():
    sim2sim = _load_script("scripts/sim2sim.py")
    inputs = sim2sim.load_inputs(argparse.Namespace(release=RELEASE_V4))
    config = inputs["config"]
    config["robot"] = sim2sim.keep_policy_pose(load_group("robots", V8), config["robot"],
                                               inputs["spec"])
    result = sim2sim.run_tour(inputs, tour=[(1.5, 0.0, 0.0, 0.0, "stand")], progress=False,
                              delay_substeps=8)
    seg = result["segments"][0]
    assert seg["falls"] == 0 and seg["samples"] > 0
    assert not math.isnan(seg["knee_rms"])
