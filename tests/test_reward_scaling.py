import numpy as np

import UAV_env as model


def test_battery_penalty_scales_with_user_count():
    """低电量惩罚应按 M/K 缩放，与主奖励 M*rho_mean 同量级。"""
    env = model.UAVEnv(use_cvx_alloc=True)
    env.reset(seed=10000)
    env.active_mask[:] = False
    env._fly_power = lambda v: 0.0
    env._hover_power = lambda: 0.0
    env._compute_charging = lambda p: np.zeros(model.K)

    # 单架 UAV 电量降至 15%（归一化缺口 = 0.5），另一架满电
    env.e_battery_uav[0] = 0.15 * model.E_BATTERY_INIT
    env.e_battery_uav[1] = model.E_BATTERY_INIT
    action = np.zeros(model.ACTION_DIM)
    _, reward_low, _, info = env.step(action)

    assert info["shield_status"] == "accepted"
    expected_penalty = model.REWARD_BATTERY_PENALTY * (model.M / model.K) * (0.5 ** 1.5)
    np.testing.assert_allclose(reward_low, -expected_penalty, rtol=1e-6)


def test_shield_correction_has_no_extra_penalty():
    """护盾干预不再附加额外惩罚，只有正常的低电量惩罚。"""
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
    # 只有低电量惩罚，没有护盾额外扣分，所以 reward 等于 -(低电量惩罚)
    battery_penalty = 0.0
    for k in range(model.K):
        ratio = env.e_battery_uav[k] / model.E_BATTERY_INIT
        if ratio < model.BATTERY_LOW_THRESHOLD:
            norm_deficit = (model.BATTERY_LOW_THRESHOLD - ratio) / model.BATTERY_LOW_THRESHOLD
            battery_penalty += norm_deficit ** 1.5
    expected = -model.REWARD_BATTERY_PENALTY * (model.M / model.K) * battery_penalty
    np.testing.assert_allclose(reward, expected, rtol=1e-5)
