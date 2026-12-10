"""The zero-reward stop of docs/specs/o4_soft_finetune.md (12-09): PPO algo key clipped_stop,
status.json "stopped" in train.py and --continue-run, and the env step counter a resumed run
starts from. The rev 2 preset, robot and queue (astra_O4_v8soft, astra_stance3_v8,
queue_phaseO4v8.py) are tested in tests/test_o4_v8.py. The dead-start rule
(clipped_stop.dead_threshold / dead_after, docs/specs/r2b_cold_start.md) is tested here too.

No simulator: the PPO loop runs on a stand-in env that logs a scripted clipped fraction.
"""

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from quadruped_rl.algorithms.ppo.agent import ClippedStop, PPOAgent  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEY = "Train/clipped_fraction"


def _load_script(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str((ROOT / path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


# ---- the stop rule on a fake sequence --------------------------------------------------

def feed(rule: ClippedStop, start: int, values) -> tuple[int, str] | None:
    """Feed values for iterations start+1, start+2, ...; (iteration, reason) when it fires."""
    for i, v in enumerate(values, start=start + 1):
        reason = rule.update(i, {} if v is None else {KEY: v})
        if reason:
            return i, reason
    return None


def test_clipped_stop_fires_on_windowed_mean_after_warmup():
    cfg = {"threshold": 0.35, "window": 3, "after": 5}
    # high from the start: the rule waits for `after` iterations of this run
    assert feed(ClippedStop(cfg, 0), 0, [0.9] * 10)[0] == 5
    # windowed mean, not the last value: 0.2 0.2 0.6 -> 0.333 (no), 0.2 0.6 0.6 -> 0.467 (fires)
    it, reason = feed(ClippedStop(cfg, 0), 0, [0.2] * 5 + [0.2, 0.2, 0.6, 0.6])
    assert it == 9
    assert reason == "clipped_fraction 0.467 > 0.35 at iteration 9"
    # a single spike does not fire it: 0.2 0.2 0.6 -> 0.333 (a 0.8 spike would give 0.4 > 0.35)
    assert feed(ClippedStop(cfg, 0), 0, [0.2] * 6 + [0.6] + [0.2] * 10) is None


def test_clipped_stop_counts_after_from_the_resumed_iteration():
    cfg = {"threshold": 0.35, "window": 2, "after": 300}
    rule = ClippedStop(cfg, 1500)
    assert feed(rule, 1500, [0.5] * 299) is None
    assert rule.update(1800, {KEY: 0.5}) == "clipped_fraction 0.500 > 0.35 at iteration 1800"


def test_clipped_stop_inert_when_off_or_metric_missing(capsys):
    assert not ClippedStop(None, 0).enabled
    assert feed(ClippedStop(None, 0), 0, [1.0] * 50) is None
    rule = ClippedStop({"threshold": 0.1, "window": 1, "after": 0}, 0)
    assert feed(rule, 0, [None] * 20) is None
    assert capsys.readouterr().out.count("WARNING: clipped_stop") == 1   # warned once


DEAD = {"threshold": 0.35, "window": 50, "after": 600, "dead_threshold": 0.98, "dead_after": 100}


def test_dead_start_fires_at_the_first_iteration_allowed():
    assert feed(ClippedStop(DEAD, 0), 0, [1.0] * 700) == (
        100, "dead start: clipped_fraction 1.000 >= 0.98 at iteration 100")
    assert feed(ClippedStop(DEAD, 0), 0, [0.98] * 700)[0] == 100               # >=, not >
    # and not before the window is full: dead_after 10 < window 50
    assert feed(ClippedStop(dict(DEAD, dead_after=10), 0), 0, [1.0] * 100)[0] == 50


def test_dead_start_does_not_fire_below_its_threshold_or_before_dead_after():
    # 0.97: only the old rule, at `after`
    assert feed(ClippedStop(DEAD, 0), 0, [0.97] * 700) == (
        600, "clipped_fraction 0.970 > 0.35 at iteration 600")
    rule = ClippedStop(DEAD, 0)
    assert feed(rule, 0, [1.0] * 99) is None
    assert rule.update(100, {KEY: 1.0}).startswith("dead start: ")


def test_dead_start_keys_absent_is_the_old_rule():
    old = {"threshold": 0.35, "window": 50, "after": 600}
    rule = ClippedStop(old, 0)
    assert rule.dead_after is None
    assert feed(rule, 0, [1.0] * 700) == (600, "clipped_fraction 1.000 > 0.35 at iteration 600")


def test_dead_start_counts_from_the_resumed_iteration():
    rule = ClippedStop(DEAD, 1500)
    assert feed(rule, 1500, [1.0] * 99) is None
    assert rule.update(1600, {KEY: 1.0}) == \
        "dead start: clipped_fraction 1.000 >= 0.98 at iteration 1600"


@pytest.mark.parametrize("bad", [{"dead_threshold": 0.0}, {"dead_threshold": 1.01},
                                 {"dead_after": -1}, {"dead_after": None},
                                 {"dead_threshold": None}])
def test_dead_start_validation(bad):
    with pytest.raises(ValueError):
        ClippedStop(dict(DEAD, **bad), 0)
    assert ClippedStop(dict(DEAD, dead_threshold=1.0, dead_after=0), 0).dead_threshold == 1.0


# ---- the stop inside PPOAgent.learn, and status.json -----------------------------------

class ScriptedClipEnv:
    """Stand-in env: random observations, and Train/clipped_fraction from a per-iteration
    schedule (None: not logged, as with clip_reward_at_zero off)."""

    def __init__(self, schedule, steps_per_env, num_envs=8):
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, 2, 20
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.common_step_counter = 0
        self.schedule, self.T, self.steps = schedule, steps_per_env, 0
        self.counter_at_first_step = None

    def _obs(self):
        o = torch.randn(self.num_envs, 3)
        return {"actor": o, "critic": o}

    def reset(self):
        return self._obs(), {}

    def step(self, action):
        if self.counter_at_first_step is None:
            self.counter_at_first_step = self.common_step_counter
        value = self.schedule[min(self.steps // self.T, len(self.schedule) - 1)]
        self.steps += 1
        self.common_step_counter += 1
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        log = {} if value is None else {KEY: torch.tensor(value)}
        return self._obs(), torch.ones(self.num_envs), done, done, {"log": log}


ALGO = {"steps_per_env": 4, "learning_rate": 1e-3, "adaptive_lr_target_kl": 0.01,
        "num_epochs": 1, "num_minibatches": 1, "clip_ratio": 0.2, "gamma": 0.99,
        "gae_lambda": 0.95, "entropy_coef": 0.0, "value_loss_coef": 1.0, "max_grad_norm": 1.0,
        "init_noise_std": 0.5, "actor_hidden": [8], "critic_hidden": [8],
        "activation": "elu", "save_interval": 1000}


def run_learn(tmp_path, schedule, clipped_stop, iterations=10, start=0):
    torch.manual_seed(0)
    agent = PPOAgent(robot=None, task_cfg={}, algo_cfg=dict(ALGO, clipped_stop=clipped_stop),
                     run_dir=tmp_path)
    env = ScriptedClipEnv(schedule, ALGO["steps_per_env"])
    agent._build_for_env(env)
    if start:                     # as after --resume: the checkpoint's iteration
        agent.iteration = start
        agent.model.actor_norm.count += 1      # loaded normalizers: no warm-up rollout
    agent.learn(env, max_iterations=iterations)
    return agent, env


def test_learn_stops_saves_and_status_says_finished_and_stopped(tmp_path, capsys):
    train = _load_script("scripts/train.py")
    # resumed at 100: iterations 101.. log 0.1, 0.1, 0.9, 0.9, ...; after 2, window 2
    agent, _ = run_learn(tmp_path, [0.1, 0.1] + [0.9] * 20,
                         {"threshold": 0.35, "window": 2, "after": 2}, start=100)
    # 103: mean(0.1, 0.9) = 0.5 > 0.35 fires (2 iterations of this run done before it)
    assert agent.iteration == 103
    assert agent.stopped == "clipped_fraction 0.500 > 0.35 at iteration 103"
    assert (tmp_path / "checkpoints" / "model_103.pt").exists()
    assert "Zero-reward stop: clipped_fraction 0.500 > 0.35 at iteration 103" in capsys.readouterr().out

    status = train.write_status(tmp_path, PPOAgent, 110, time.time(), stopped=agent.stopped)
    saved = json.loads((tmp_path / "status.json").read_text())
    assert saved == status
    assert saved["finished"] is True and saved["stopped"] == agent.stopped
    assert saved["iteration"] == 103 and saved["target_iterations"] == 110
    for key in ("latest_checkpoint", "last_session_hours", "updated", "error"):
        assert key in saved                                   # existing keys kept
    # without a stop the same run would not be finished, and an error never is
    assert train.write_status(tmp_path, PPOAgent, 110, time.time())["finished"] is False
    assert train.write_status(tmp_path, PPOAgent, 110, time.time(), error="x",
                              stopped=agent.stopped)["finished"] is False


def test_learn_dead_start_ends_training_like_the_zero_reward_stop(tmp_path, capsys):
    train = _load_script("scripts/train.py")
    cfg = {"threshold": 0.35, "window": 2, "after": 50, "dead_threshold": 0.98, "dead_after": 3}
    agent, _ = run_learn(tmp_path, [1.0], cfg, iterations=20)
    assert agent.iteration == 3
    assert agent.stopped == "dead start: clipped_fraction 1.000 >= 0.98 at iteration 3"
    assert (tmp_path / "checkpoints" / "model_3.pt").exists()
    assert f"Zero-reward stop: {agent.stopped}" in capsys.readouterr().out
    saved = train.write_status(tmp_path, PPOAgent, 20, time.time(), stopped=agent.stopped)
    assert saved["finished"] is True and saved["stopped"] == agent.stopped


@pytest.mark.parametrize("clipped_stop, schedule", [
    (None, [0.9]),                                            # off
    ({"threshold": 0.35, "window": 1, "after": 0}, [None]),  # clip_reward_at_zero off
])
def test_learn_runs_to_the_end_when_inert(tmp_path, clipped_stop, schedule):
    agent, _ = run_learn(tmp_path, schedule, clipped_stop, iterations=4)
    assert agent.iteration == 4 and agent.stopped is None
    assert (tmp_path / "checkpoints" / "model_4.pt").exists()


def test_resumed_run_starts_the_env_counter_at_the_checkpoint(tmp_path):
    """--resume puts env.common_step_counter at iteration x steps_per_env, so reward_ramps
    (keyed on that counter) do not start over (O4's ramps vs that counter: test_o4_v8.py)."""
    _, env = run_learn(tmp_path, [0.0], None, iterations=1, start=1500)
    assert env.counter_at_first_step == 1500 * ALGO["steps_per_env"]


def test_continue_run_does_not_restart_a_stopped_run(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps(
        {"finished": True, "stopped": "clipped_fraction 0.4 > 0.35 at iteration 1900"}))
    out = subprocess.run([sys.executable, "scripts/train.py", "--continue-run", str(tmp_path)],
                         cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "nothing to continue" in out.stdout
    assert json.loads((tmp_path / "status.json").read_text())["stopped"]
