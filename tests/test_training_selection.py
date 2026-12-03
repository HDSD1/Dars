import hashlib
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.dars import training
from src.dars.configuration import resolve_experiment
from src.dars.records import RunRecorder, read_json, write_json


def test_validation_seeds_exclude_every_configured_training_and_test_seed():
    runs = resolve_experiment({"seeds": [20000, 20002], "eval_seeds": [10000, 20001]})["runs"]
    assert [run["validation_seeds"] for run in runs] == [[20003, 20004, 20005, 20006, 20007]] * 2
    rng = Mock()
    rng.integers.side_effect = [20003, 10000, 42]
    assert training._episode_seed(rng, set(runs[0]["validation_seeds"] + runs[0]["eval_seeds"])) == 42


def test_validation_preserves_training_rng_even_when_evaluation_fails(monkeypatch):
    def failing_evaluation(*args, **kwargs):
        random.random()
        np.random.random()
        torch.rand(1)
        raise ValueError("incomplete validation")

    def samples():
        return random.random(), np.random.random(), torch.rand(1).item()

    def reset():
        random.seed(811)
        np.random.seed(812)
        torch.manual_seed(813)

    monkeypatch.setattr(training, "evaluate", failing_evaluation)
    reset()
    expected = samples()
    reset()
    with pytest.raises(ValueError, match="incomplete validation"):
        training._validation_score(object(), None, {}, [20000])
    assert samples() == expected


@pytest.mark.parametrize("algo", ["sac_cvx", "ppo_cvx", "tmc_ppo_cvx"])
def test_stochastic_baselines_use_deterministic_policy_for_validation(algo):
    from config import ACTION_DIM, STATE_DIM

    agent, _, _ = training.ALGO_REGISTRY[algo]()
    state = np.linspace(0, 1, STATE_DIM)
    torch.manual_seed(10)
    first = agent.deterministic_action(state)
    torch.manual_seed(11)
    second = agent.deterministic_action(state)
    assert first.shape == (ACTION_DIM,)
    np.testing.assert_array_equal(first, second)
    assert np.isfinite(first).all() and (np.abs(first) <= 1).all()


class OneStepEnv:
    use_cvx_alloc = True
    disable_wct = False
    use_hotspot = True
    action_dim = 1

    def __init__(self, **_):
        self.seeds = []

    def reset(self, seed):
        self.seeds.append(seed)
        return 0

    def step(self, action):
        return 0, 1, True, {"delay_active_mean": 1, "rho_mean": 0.5}


class EpisodeAgent:
    def __init__(self):
        self.episode = 0
        self.buffer = SimpleNamespace(ready=lambda size: True)
        self.schedule = []
        self.loaded = None

    def step_lr(self, progress):
        self.schedule.append(progress)

    def select_action(self, state, **kwargs):
        return [0]

    def store(self, *args):
        self.episode += 1

    def learn(self):
        return {}

    def save(self, path):
        Path(path).write_text(str(self.loaded if self.loaded is not None else self.episode), encoding="utf-8")

    def load(self, path):
        self.loaded = int(Path(path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("warmup,episodes", [(55, 251), (100, 4)])
def test_training_selects_only_on_training_scenario_and_exports_final_weights(
        tmp_path, monkeypatch, warmup, episodes):
    snapshot = resolve_experiment({"scenario": "hotspot-random-phases",
                                   "eval_scenario": "hotspot-ccw-two-phase",
                                   "episodes": episodes, "eval_seeds": [10000]})["runs"][0]
    write_json(tmp_path / "config.resolved.json", snapshot)
    recorder = RunRecorder(tmp_path)
    agent, env = EpisodeAgent(), OneStepEnv()
    monkeypatch.setitem(training.ALGO_REGISTRY, "stub", lambda: (agent, True, {"use_cvx_alloc": True}))
    monkeypatch.setattr(training, "UAVEnv", lambda **kw: env)
    monkeypatch.setattr(training, "StateNormalization", lambda: SimpleNamespace(normalize=lambda s: s))
    monkeypatch.setattr(training, "WARMUP_STEPS", warmup)
    monkeypatch.setattr(training, "SLOT_NUM", 1)

    # Strict ordering: survival outranks rho, rho outranks reward, and an exact tie retains the earlier weight.
    candidates = {100: (3, .99, 100), 150: (5, .6, 10), 200: (5, .6, 11),
                  250: (5, .6, 11), 251: (5, .5, 101)}
    calls = []

    def evaluate(agent, normalizer, environment, seeds, **kwargs):
        calls.append((agent.episode, tuple(seeds)))
        if seeds == snapshot["eval_seeds"]:
            assert agent.loaded == (agent.episode if episodes <= warmup else 200)
            assert environment == recorder.snapshot["eval_environment"]
            return [], {"eval_seed": seeds[0]}
        assert environment == recorder.snapshot["environment"]
        assert environment["random_hotspot_phases"]
        assert "hotspot_phases" not in environment
        assert seeds == snapshot["validation_seeds"]
        assert agent.loaded is None
        completed, rho, reward = candidates[agent.episode]
        return [{"completed": i < completed, "rho": rho, "reward": reward}
                for i in range(len(seeds))], None

    monkeypatch.setattr(training, "evaluate", evaluate)
    training.run_experiment("stub", episodes, 42, recorder=recorder)
    meta = read_json(tmp_path / "run.json")
    resolved = read_json(tmp_path / "config.resolved.json")
    assert agent.schedule[0] == 0.0 and agent.schedule[-1] == 1.0
    assert set(env.seeds).isdisjoint(meta["validation_seeds"] + snapshot["eval_seeds"])
    assert meta["validation_scenario"] == "hotspot-random-phases"
    assert meta["selection_criteria"] == ["completed_rate", "mean_rho", "mean_reward"]
    model = tmp_path / "model.pth"
    assert model.read_text() == str(agent.loaded)
    assert meta["eval_model_file"] == resolved["eval_model_file"] == model.name
    assert meta["eval_model_sha256"] == resolved["eval_model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    selected_episode = episodes if episodes <= warmup else 200
    assert meta["eval_model_episode"] == resolved["eval_model_episode"] == selected_episode
    assert meta["last_model_file"] == "last_model.pth"
    assert Path(meta["last_model_file"]).name == (tmp_path / "last_model.pth").name
    assert (tmp_path / "last_model.pth").read_text() == str(episodes)
    assert calls[-1] == (episodes, (10000,))
    if episodes > warmup:
        best = tmp_path / "best_model.pth"
        assert calls[:-1] == [(episode, tuple(meta["validation_seeds"])) for episode in candidates]
        assert [entry["episode"] for entry in meta["validation_history"]] == list(candidates)
        assert meta["best_episode"] == 200 and best.read_text() == "200"
        assert meta["best_val_completed_rate"] == 1 and meta["best_val_rho"] == pytest.approx(.6)
        assert meta["best_val_reward"] == 11 and meta["best_model_file"] == best.name
        assert meta["best_model_sha256"] == hashlib.sha256(best.read_bytes()).hexdigest()
    else:
        assert len(calls) == 1
        assert not (tmp_path / "best_model.pth").exists()
        assert meta["validation_history"] == [] and meta["best_episode"] is None

