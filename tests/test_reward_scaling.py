import numpy as np

import UAV_env as model


def test_battery_penalty_scales_with_user_count():
    env = model.UAVEnv(use_cvx_alloc=True)
    env.reset(seed=10000)
    env.active_mask[:] = False
    env._fly_power = lambda v: 0.0
    env._hover_power = lambda: 0.0
    env._compute_charging = lambda p: np.zeros(model.K)

    # Set one UAV at 15% battery (half of 30% threshold), other at 100%.
    env.e_battery_uav[0] = 0.15 * model.E_BATTERY_INIT
    env.e_battery_uav[1] = model.E_BATTERY_INIT
    action = np.zeros(model.ACTION_DIM)
    _, reward_low, _, info = env.step(action)

    assert info["shield_status"] == "accepted"
    expected_penalty = model.REWARD_BATTERY_PENALTY * (model.M / model.K) * (0.5 ** 1.5)
    np.testing.assert_allclose(reward_low, -expected_penalty, rtol=1e-6)


def test_shield_correction_applies_scaled_penalty():
    env = model.UAVEnv(use_cvx_alloc=True)
    env.reset(seed=10000)
    env.active_mask[:] = False
    env.e_battery_uav[:] = 20.0 * model.T_FLY
    env._fly_power = lambda v: 10.0 + 100.0 * v
    env._hover_power = lambda: 1.0
    env._compute_charging = lambda p: np.full(model.K, 1000.0)

    action = np.zeros(model.ACTION_DIM)
    _, reward, done, info = env.step(action)
    assert not done
    assert info["shield_status"] == "corrected"
    assert reward == env.reward_log[-1]
    assert reward < -model.REWARD_SHIELD_PENALTY * model.M + 1e-6
