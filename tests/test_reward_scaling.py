from copy import deepcopy

import numpy as np
import pytest

import UAV_env as model
from src.dars.configuration import resolve_experiment


def test_resolved_battery_weights_across_user_counts():
    counts = (15, 20, 25, 30, 35)
    cases = {f"users-{m}": {"M": m} for m in counts}
    rows = resolve_experiment({"cases": cases})["runs"]
    weights = [row["parameters"]["REWARD_BATTERY_PENALTY_EFFECTIVE"] for row in rows]
    np.testing.assert_allclose(weights, [5, 20 / 3, 25 / 3, 10, 35 / 3])
    assert all(row["parameters"]["REWARD_SHIELD_PENALTY"] == 0 for row in rows)


@pytest.mark.parametrize("ratios, squared_deficit", [
    ((0.30, 0.80), 0.0),
    ((0.15, 1.00), 0.15 ** 2),
    ((0.10, 0.25), 0.20 ** 2 + 0.05 ** 2),
])
def test_battery_penalty_uses_squared_fractional_deficits(ratios, squared_deficit):
    env = model.UAVEnv(use_cvx_alloc=True)
    env.reset(seed=10000)
    env.active_mask[:] = False
    env._fly_power = lambda v: 0.0
    env._hover_power = lambda: 0.0
    env._compute_charging = lambda p: np.zeros(model.K)

    env.e_battery_uav[:] = model.E_BATTERY_INIT
    env.e_battery_uav[:2] = np.asarray(ratios) * model.E_BATTERY_INIT
    action = np.zeros(model.ACTION_DIM)
    _, reward_low, _, info = env.step(action)

    assert info["shield_status"] == "accepted"
    expected_penalty = (5.0 * model.M / 15.0) * squared_deficit
    np.testing.assert_allclose(reward_low, -expected_penalty, rtol=1e-6)


@pytest.mark.parametrize("surcharge", [0.0, 0.15])
def test_shield_correction_cost_matches_the_configured_surcharge(monkeypatch, surcharge):
    monkeypatch.setattr(model, "REWARD_SHIELD_PENALTY", surcharge)
    env = model.UAVEnv(use_cvx_alloc=True)
    env.reset(seed=10000)
    env.active_mask[:] = False
    env.e_battery_uav[:] = 20.0 * model.T_FLY
    env._fly_power = lambda v: 10.0 + 100.0 * v
    env._hover_power = lambda: 1.0
    env._compute_charging = lambda p: np.full(model.K, 1000.0)
    reference = deepcopy(env)

    action = np.zeros(model.ACTION_DIM)
    _, reward, done, info = env.step(action)
    assert not done
    assert info["shield_status"] == "corrected"
    assert reward == env.reward_log[-1]
    _, accepted_reward, _, accepted = reference.step(info["executed_action"])
    assert accepted["shield_status"] == "accepted"
    np.testing.assert_allclose(accepted_reward - reward, surcharge * model.M)
