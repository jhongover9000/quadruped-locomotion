"""AMP on astra_stance2 without the real clip library (B3 prep): the style-clip selection,
the amp.base_height feature modes, the checkpoint guard on the mode, and
scripts/motions.py --amp, all on a tiny synthetic library written to tmp_path (CPU)."""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from quadruped_rl.algorithms.amp.agent import AMPAgent, style_clip_names  # noqa: E402
from quadruped_rl.algorithms.amp.features import (  # noqa: E402
    clip_features,
    env_features,
    feature_dim,
)
from quadruped_rl.algorithms.supermimic import backend  # noqa: E402
from quadruped_rl.robots import load_robot  # noqa: E402
from quadruped_rl.utils.config import load_group  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROBOT = load_robot("astra_stance2")
J = len(ROBOT.joint_names)


def write_clip(path, fps=50.0, seconds=1.0, bodies=("trunk", "FR_hip")):
    frames = int(round(fps * seconds))
    t = np.arange(frames) / fps
    quat = np.zeros((frames, len(bodies), 4))
    quat[..., 0] = 1.0
    pos = np.zeros((frames, len(bodies), 3))
    pos[:, :, 0] = (0.5 * t)[:, None]
    pos[:, :, 2] = 0.45
    vel = np.zeros_like(pos)
    vel[..., 0] = 0.5
    joint_pos = np.tile(np.asarray(ROBOT.default_joint_pos), (frames, 1)) + 0.1 * np.sin(t)[:, None]
    np.savez(path, fps=fps, joint_names=np.array(ROBOT.joint_names),
             body_names=np.array(bodies), joint_pos=joint_pos,
             joint_vel=0.1 * np.cos(t)[:, None].repeat(J, 1), body_pos_w=pos, body_quat_w=quat,
             body_lin_vel_w=vel, body_ang_vel_w=np.zeros_like(vel))


# name, keep, group, category; AMP keeps train/hard clips of its categories.
ROWS = [("walk_a", "1", "train", "walk"), ("trot_b", "1", "hard", "trot"),
        ("flip_c", "1", "train", "flip"), ("walk_d", "1", "holdout", "walk"),
        ("walk_e", "0", "train", "walk")]


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Write a library where AMP looks for astra_stance2's clips: $SUPERMIMIC_ROOT/data/npz/
    astra_stance2 (this repository's own data/ is hidden). Returns a writer."""
    root = tmp_path / "supermimic"
    (root / "src" / "supermimic").mkdir(parents=True)
    monkeypatch.setenv("SUPERMIMIC_ROOT", str(root))
    monkeypatch.setattr(backend, "REPO_ROOT", tmp_path / "repo")
    directory = root / "data" / "npz" / "astra_stance2"
    directory.mkdir(parents=True)

    def write(rows=ROWS, fps=None):
        for name, *_ in rows:
            write_clip(directory / f"{name}.npz", fps=(fps or {}).get(name, 50.0))
        lines = ["name,keep,group,category"] + [",".join(r) for r in rows]
        (directory / "manifest.csv").write_text("\n".join(lines) + "\n")
        return directory

    return write


def test_selection_keeps_the_right_clips(library, tmp_path):
    directory = library()
    algo = load_group("algorithms", "amp")
    lib, names = style_clip_names(algo, "astra_stance2")
    assert lib.directory.resolve() == directory.resolve()
    assert names == ["walk_a", "trot_b"]
    agent = AMPAgent(robot=ROBOT, task_cfg={}, algo_cfg=algo, run_dir=tmp_path)
    clips = agent.style_clips()
    assert [c.name for c in clips] == ["walk_a", "trot_b"]
    assert all(c.fps == 50.0 and c.frames == 50 for c in clips)


def test_feature_size_by_base_height_mode(library):
    directory = library()
    from quadruped_rl.motions.format import load_clip

    clip = load_clip(directory / "walk_a.npz")
    origin = clip_features(clip, "trunk", "origin")
    none = clip_features(clip, "trunk", "none")
    assert origin.shape == (50, 2 * J + 10) and feature_dim(J, "origin") == 2 * J + 10
    assert none.shape == (50, 2 * J + 9) and feature_dim(J, "none") == 2 * J + 9
    assert torch.equal(none, origin[:, :-1])                  # only the height is left out
    assert torch.allclose(origin[:, -1], torch.full((50,), 0.45))
    with pytest.raises(ValueError, match="base_height"):
        clip_features(clip, "trunk", "terrain")

    class Scene(dict):                                        # env.scene["robot"].data
        env_origins = torch.zeros(3, 3)

    data = SimpleNamespace(joint_pos=torch.zeros(3, J), joint_vel=torch.zeros(3, J),
                           root_link_pos_w=torch.tensor([[0.0, 0.0, 0.45]]).repeat(3, 1),
                           root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(3, 1),
                           root_link_lin_vel_w=torch.zeros(3, 3),
                           root_link_ang_vel_w=torch.zeros(3, 3))
    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)))
    assert env_features(env, base_height="origin").shape == (3, 2 * J + 10)
    assert env_features(env, base_height="none").shape == (3, 2 * J + 9)


TOY = SimpleNamespace(name="toy", num_joints=J, base_body="trunk", joint_names=ROBOT.joint_names)


def toy_cfg(base_height):
    return {"learning_rate": 1e-3, "actor_hidden": [8], "critic_hidden": [8], "activation": "elu",
            "init_noise_std": 0.5,
            "amp": {"base_height": base_height, "disc_hidden": [8], "disc_obs_frames": 2,
                    "disc_learning_rate": 1e-3}}


def test_checkpoint_refuses_the_other_base_height_mode(tmp_path):
    agents = {}
    for mode in ("origin", "none"):
        agent = AMPAgent(robot=TOY, task_cfg={}, algo_cfg=toy_cfg(mode), run_dir=tmp_path)
        agent.build(actor_dim=2, critic_dim=2, action_dim=J)
        assert agent.disc_input_dim == 2 * feature_dim(J, mode)
        agent.save(tmp_path / f"{mode}.pt")
        agents[mode] = agent
    with pytest.raises(ValueError, match="amp.base_height=origin"):
        agents["none"].load(tmp_path / "origin.pt")
    with pytest.raises(ValueError, match="amp.base_height=none"):
        agents["origin"].load(tmp_path / "none.pt")
    agents["none"].load(tmp_path / "none.pt")                 # the same mode resumes
    agents["origin"].load(tmp_path / "none.pt", actor_only=True)   # play.py needs only the actor

    # A checkpoint written before the key existed counts as origin.
    ckpt = torch.load(tmp_path / "origin.pt", weights_only=True)
    del ckpt["amp_base_height"]
    torch.save(ckpt, tmp_path / "old.pt")
    agents["origin"].load(tmp_path / "old.pt")
    with pytest.raises(ValueError, match="amp.base_height"):
        agents["none"].load(tmp_path / "old.pt")


# ---- scripts/motions.py --amp ---------------------------------------------------------

def run_motions_amp(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("motions_script", REPO / "scripts" / "motions.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(sys, "argv", ["motions.py", "--robot", "astra_stance2", "--amp"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    return exit_info.value.code, capsys.readouterr().out


def test_motions_amp_accepts_a_ready_library(library, monkeypatch, capsys):
    library()
    code, out = run_motions_amp(monkeypatch, capsys)
    assert code == 0, out
    assert "AMP keeps 2 clips" in out and "OK" in out
    assert f"origin {2 * J + 10}, none {2 * J + 9}" in out


def test_motions_amp_reports_a_clip_at_another_rate(library, monkeypatch, capsys):
    library(fps={"trot_b": 25.0})
    code, out = run_motions_amp(monkeypatch, capsys)
    assert code == 1
    assert "trot_b: 25 Hz" in out and "FAIL" in out


def test_motions_amp_reports_no_matching_category(library, monkeypatch, capsys):
    library(rows=[("flip_a", "1", "train", "flip"), ("dance_b", "1", "hard", "dance")])
    code, out = run_motions_amp(monkeypatch, capsys)
    assert code == 1
    assert "AMP keeps 0 clips" in out and "keep no clips" in out


def test_motions_amp_without_a_library(tmp_path, monkeypatch, capsys):
    root = tmp_path / "supermimic"
    (root / "src" / "supermimic").mkdir(parents=True)
    monkeypatch.setenv("SUPERMIMIC_ROOT", str(root))
    monkeypatch.setattr(backend, "REPO_ROOT", tmp_path / "repo")
    code, out = run_motions_amp(monkeypatch, capsys)
    assert code == 1 and "not found" in out


def test_astra_amp_preset():
    from quadruped_rl.utils.config import apply_dotted, load_preset

    preset = load_preset("astra_K_amp")
    assert (preset["algo"], preset["robot"], preset["task_name"]) == ("amp", "astra_stance2",
                                                                        "rough_velocity")
    algo = apply_dotted(load_group("algorithms", "amp"), preset["algo_set"])
    assert algo["amp"]["base_height"] == "none" and algo["max_iterations"] == 3000
    assert algo["amp"]["task_reward_weight"] == 0.5 and algo["amp"]["style_reward_weight"] == 0.5
    assert math.isclose(float(preset["task"]["commands.heading_fraction"]), 0.7)
