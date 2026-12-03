import json
import os
import subprocess
import sys

import numpy as np
import pytest

import UAV_env
from src.dars.configuration import resolve_experiment


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 5, 8])
def test_station_layout_observation_and_charging(count, monkeypatch):
    run, = resolve_experiment({"cases": {"layout": {"N_WCT": count, "GROUND_WIDTH": 400.0}}})["runs"]
    p = run["parameters"]
    positions = np.asarray(p["WCT_POSITIONS"], dtype=float).reshape(-1, 2)
    assert positions.shape == (count, 2)
    bounds = np.array([p["GROUND_LENGTH"], p["GROUND_WIDTH"]])
    normalized = positions / bounds
    quadrants = [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]
    if count == 1:
        np.testing.assert_array_equal(normalized, [[.5, .5]])
    elif count == 2:
        np.testing.assert_array_equal(normalized, [quadrants[0], quadrants[3]])
    elif count in (3, 4):
        np.testing.assert_array_equal(normalized, quadrants[:count])
    elif count > 4:
        np.testing.assert_allclose(normalized.mean(axis=0), [.5, .5])
        np.testing.assert_allclose(np.linalg.norm(normalized - .5, axis=1), .25)
        assert len(np.unique(positions, axis=0)) == count
    monkeypatch.setattr(UAV_env, "WCT_POSITIONS", positions)
    for disabled in (False, True):
        env = UAV_env.UAVEnv(disable_wct=disabled)
        env.reset(seed=3)
        if count:
            env.loc_uav[:] = positions[-1] - [2.0, 0.0]
        observation = env._get_obs()
        geometry = observation[-(3 * UAV_env.K + 1):-1].reshape(-1, 3)
        power = env._compute_charging(env.loc_uav)
        assert np.isfinite(observation).all()
        if disabled or count == 0:
            assert not geometry.any() and not power.any()
        else:
            np.testing.assert_allclose(geometry, np.tile([2.0 / p["GROUND_LENGTH"], 1, 0], (UAV_env.K, 1)))
            assert np.all((power > 0) & (power <= p["P_TH"]))


def test_zero_station_config_runs_with_fewer_stations_than_uavs(tmp_path):
    run, = resolve_experiment({"cases": {"no-station": {"K": 3, "N_WCT": 0}},
                               "training": {"MEMORY_CAPACITY": 32, "BATCH_SIZE": 8}})["runs"]
    snapshot = tmp_path / "config.json"
    snapshot.write_text(json.dumps(run), encoding="utf-8")
    script = """
from config import K, WCT_POSITIONS
from UAV_env import UAVEnv
from src.dars.agents import ALGO_REGISTRY
from state_normalization import StateNormalization
import numpy as np
assert K == 3 and WCT_POSITIONS.shape == (0, 2)
env = UAVEnv()
state = StateNormalization().normalize(env.reset(seed=47))
for name in ('greedy_cvx', 'priority_greedy_cvx', 'knn_ddpg_cvx'):
    agent, _, _ = ALGO_REGISTRY[name]()
    action = agent.select_action(state, noise_std=0.0)
    _, _, _, info = env.step(action)
    assert np.isfinite(action).all() and not info['energy_in'].any()
"""
    subprocess.run([sys.executable, "-c", script], env=os.environ | {"DARS_RUN_CONFIG": str(snapshot)}, check=True)


def test_wct_count_must_be_a_nonnegative_integer():
    for invalid in (-1, False, 2.5):
        with pytest.raises(ValueError, match="N_WCT"):
            resolve_experiment({"cases": {"invalid": {"N_WCT": invalid}}})


def test_dars_step_horizon_is_independent_of_baselines():
    methods = ["dars", "dars_local_demand", "per_sac_cvx_1step", "sac_cvx", "att_sac_cvx", "esac_per_cvx"]
    runs = resolve_experiment({"algorithms": methods})["runs"]
    assert [run["parameters"]["N_STEP"] for run in runs] == [3, 3, 1, 3, 3, 3]
