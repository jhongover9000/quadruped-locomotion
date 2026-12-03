"""scripts/import_robot.py --sync: the SuperMimic files written from a robot YAML (no simulation).

The stance of the retargeting config (including the hip abduction of astra_stance2), the
rollback when a sync fails half way, the backend.robot_specs entries, and the action scale
taken from the task an experiment preset trains with."""

import shutil
import types
from pathlib import Path

import pytest
import yaml

from quadruped_rl.robots import load_robot
from quadruped_rl.robots import supermimic_port as port
from quadruped_rl.utils.config import load_group

REPO = Path(__file__).resolve().parents[1]
REGISTRY = '''ROBOTS: dict[str, str] = {
    "g1": "supermimic.robots.g1:g1_spec",
    "go1": "supermimic.robots.go1:go1_spec",
}
'''


def test_retarget_yaml_writes_the_hip_when_it_is_not_zero():
    abducted = yaml.safe_load(port.retarget_yaml(load_robot("astra_stance2"), "x.xml"))
    assert abducted["stance"] == pytest.approx([0.2, 0.65, -1.1], abs=1e-4)  # FR hip, thigh, calf
    flat = yaml.safe_load(port.retarget_yaml(load_robot("testdog"), "x.xml"))
    assert len(flat["stance"]) == 2 and flat["knee_sign"] == -1


def test_retarget_yaml_refuses_hips_that_are_not_mirrored():
    robot = load_robot("astra_stance2")
    q = list(robot.default_joint_pos)
    q[3] = -q[3]                                     # FL hip = FR hip: not a left-right mirror
    with pytest.raises(port.PortError, match="mirrored"):
        port.retarget_yaml(types.SimpleNamespace(name="x", joint_names=robot.joint_names, default_joint_pos=q), "x.xml")


def _fake_supermimic(tmp_path: Path) -> tuple[Path, tuple[Path, Path]]:
    root = tmp_path / "sm"
    (root / "src" / "supermimic" / "robots").mkdir(parents=True)
    (root / "configs" / "robots").mkdir(parents=True)
    (root / "src" / "supermimic" / "robots" / "__init__.py").write_text(REGISTRY)
    algos = []
    for a in ("supermimic", "deepmimic"):
        algos.append(tmp_path / f"{a}.yaml")
        shutil.copyfile(REPO / "configs" / "algorithms" / f"{a}.yaml", algos[-1])
    return root, tuple(algos)


def _snapshot(root: Path, algos) -> dict[str, bytes]:
    files = [p for p in root.rglob("*") if p.is_file()] + list(algos)
    return {str(p): p.read_bytes() for p in files}


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["height", "layout"])
def test_failed_sync_leaves_nothing_behind(tmp_path, monkeypatch, existing, failure):
    """A sync that fails after writing (the stance height check, or the retargeting refusing
    the model) puts every file back: new ones removed, earlier ones restored."""
    root, algos = _fake_supermimic(tmp_path)
    if existing:                                     # an earlier sync's files
        (root / "src" / "supermimic" / "robots" / "assets" / "testdog").mkdir(parents=True)
        (root / "src" / "supermimic" / "robots" / "assets" / "testdog" / "old.xml").write_text("<old/>")
        (root / "configs" / "robots" / "testdog.yaml").write_text("old: config\n")
    before = _snapshot(root, algos)

    def load(_root, _cfg):
        assert (root / "configs" / "robots" / "testdog.yaml").read_text() != "old: config\n"
        if failure == "layout":
            raise AssertionError("FL: foot site must be on the calf body")
        return types.SimpleNamespace(nominal_root_height=lambda: 99.0)

    monkeypatch.setattr(port, "_load_retarget", load)
    robot = load_robot("testdog")
    with pytest.raises(port.PortError, match="stance height" if failure == "height" else "cannot use this model"):
        port.sync(robot, load_group("robots", "testdog"), root, {}, algo_configs=algos)
    assert _snapshot(root, algos) == before
    assert (root / "src" / "supermimic" / "robots" / "assets" / "testdog").exists() == existing


def test_sync_maps_the_robot_in_both_algorithm_configs(tmp_path, monkeypatch):
    root, algos = _fake_supermimic(tmp_path)
    for algo in algos:                               # as before testdog was first synced
        algo.write_text(algo.read_text().replace("    testdog: testdog\n", ""))
        assert "testdog" not in yaml.safe_load(algo.read_text())["backend"]["robot_specs"]
    robot = load_robot("testdog")
    monkeypatch.setattr(port, "_load_retarget",
                        lambda _r, _c: types.SimpleNamespace(nominal_root_height=lambda: robot.base_height_nominal))
    port.sync(robot, load_group("robots", "testdog"), root, {"scale": 0.25, "scale_mode": "absolute"},
              algo_configs=algos)
    for algo in algos:
        specs = yaml.safe_load(algo.read_text())["backend"]["robot_specs"]
        assert specs["testdog"] == "testdog" and specs["go1"] == "go1"
    robots_dir = root / "src" / "supermimic" / "robots"
    assert '"testdog": "supermimic.robots.testdog:testdog_spec"' in (robots_dir / "__init__.py").read_text()
    assert 'ACTION_SCALE: dict[str, float] = {\n    "FR_hip_joint": 0.25, ' in (robots_dir / "testdog.py").read_text()


def test_add_robot_spec_to_deepmimic(tmp_path):
    algo = tmp_path / "deepmimic.yaml"
    original = (REPO / "configs" / "algorithms" / "deepmimic.yaml").read_text()
    algo.write_text(original)
    assert port.add_robot_spec(algo, "newdog")
    text = algo.read_text()
    assert yaml.safe_load(text)["backend"]["robot_specs"]["newdog"] == "newdog"
    assert text.replace("    newdog: newdog\n", "", 1) == original     # one line added, nothing else
    assert not port.add_robot_spec(algo, "newdog") and algo.read_text() == text  # idempotent


def test_action_scale_from_a_preset():
    """K (astra_K_heading) trains with an absolute 0.25 rad scale (astra_F); without a preset
    the scale is flat_velocity's, effort-relative."""
    robot = load_robot("astra_stance2")
    k = port.task_action_cfg("astra_K_heading")
    assert k["scale_mode"] == "absolute" and port.action_scales(robot, k) == [0.25] * 12
    flat = port.task_action_cfg(None)
    assert flat == load_group("tasks", "flat_velocity")["action"] and flat["scale_mode"] == "effort_relative"
    assert port.action_scales(robot, flat) != [0.25] * 12
