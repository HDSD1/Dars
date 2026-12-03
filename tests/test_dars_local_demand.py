"""Lightweight DARS masking, shared-user heads, local demand and time handling."""

import pytest
import torch

from config import ACTION_DIM, K, M, STATE_DIM
from DARS import PERSACAgent, SACActor, TwinCritic, UserAttention, local_demand_features


def test_active_demand_is_user_order_independent_and_masked():
    positions = torch.tensor([[[0.1, 0.5], [0.9, 0.5]]])
    users = torch.tensor([[[0.4, 0.5, 1.0, 1.0], [0.8, 0.8, 1.0, 0.0]]])
    features = local_demand_features(positions, users)
    assert features.shape == (1, 2, 10)
    torch.testing.assert_close(features, local_demand_features(positions, users.flip(1)))
    torch.testing.assert_close(features.flip(1), local_demand_features(positions.flip(1), users))
    assert torch.all(features[..., 4] > 0)
    assert torch.all(features[..., 9] >= features[..., 4])
    users[..., 3] = 0
    assert torch.equal(local_demand_features(positions, users), torch.zeros_like(features))


def pack_state(uavs, users, clock):
    return torch.cat([
        uavs[..., 0], uavs[..., 1:3].flatten(1), users[..., :2].flatten(1),
        users[..., 2], users[..., 3], uavs[..., 3:].flatten(1), clock,
    ], dim=1)


def permute_action(action, order):
    return torch.cat([action[:, :3 * K], action[:, 3 * K:][:, order]], dim=1)


def test_actor_shared_user_heads_and_critic_are_user_permutation_consistent():
    torch.manual_seed(71)
    batch = 3
    uavs = torch.rand(batch, K, 6)
    users = torch.rand(batch, M, 4)
    users[..., 3] = (users[..., 3] > .4).float()
    users[0, :, 3] = 1
    users[1, :, 3] = 0
    clock = torch.rand(batch, 1)
    state = pack_state(uavs, users, clock)
    action = torch.rand(batch, ACTION_DIM)
    actor = SACActor(STATE_DIM, ACTION_DIM)
    critic = TwinCritic(STATE_DIM, ACTION_DIM)

    assert actor.local_motion_weight is not None
    distribution = actor(state)
    q_values = critic(state, action)
    order = torch.randperm(M)
    changed_state = pack_state(uavs, users[:, order], clock)
    changed_action = permute_action(action, order)
    for before, after in zip(distribution, actor(changed_state)):
        torch.testing.assert_close(before[:, :3 * K], after[:, :3 * K], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(before[:, 3 * K:][:, order], after[:, 3 * K:], atol=1e-6, rtol=1e-5)
    for before, after in zip(q_values, critic(changed_state, changed_action)):
        torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)


def test_actor_and_critic_receive_time_and_mask_inactive_actions():
    state = torch.rand(2, STATE_DIM)
    state[:, 3 * K + 3 * M:3 * K + 4 * M] = 0
    state[0, 3 * K + 3 * M] = 1
    later = state.clone()
    later[:, -1] += .5
    actor = SACActor(STATE_DIM, ACTION_DIM)
    assert not torch.equal(actor(state)[0], actor(later)[0])

    critic = TwinCritic(STATE_DIM, ACTION_DIM)
    actions = torch.rand(2, ACTION_DIM)
    changed = actions.clone()
    changed[:, 3 * K + 1:] = -1
    for before, after in zip(critic(state, actions), critic(state, changed)):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_attention_masks_inactive_users_and_all_inactive_rows():
    attention = UserAttention()
    users = torch.rand(2, M, 4, requires_grad=True)
    with torch.no_grad():
        users[..., 3] = 1
        users[0, 1::2, 3] = 0
        users[1, :, 3] = 0
    tokens = attention(users, return_tokens=True)
    pooled = attention(users)
    weights = attention(users, return_weights=True)
    torch.testing.assert_close(pooled[0], tokens[0, ::2].mean(dim=0))
    torch.testing.assert_close(pooled[1], torch.zeros_like(pooled[1]))
    torch.testing.assert_close(tokens[1], torch.zeros_like(tokens[1]))
    assert torch.count_nonzero(weights[1]) == 0
    assert torch.count_nonzero(weights[0, :, 1, :]) == 0
    assert torch.count_nonzero(weights[0, :, :, 1]) == 0
    assert torch.isfinite(weights).all()
    pooled.square().sum().backward()
    assert torch.isfinite(users.grad).all()


def test_dars_factory_defaults_to_local_demand_and_alias_is_compatible(monkeypatch):
    import DARS
    from src.dars.agents import ALGO_REGISTRY

    monkeypatch.setattr(DARS, "MEMORY_CAPACITY", 16)
    assert ALGO_REGISTRY["dars_local_demand"] is ALGO_REGISTRY["dars"]
    agent, needs_training, environment = ALGO_REGISTRY["dars"]()
    assert needs_training and environment["use_cvx_alloc"]
    assert isinstance(agent, PERSACAgent)
    assert agent.actor.local_motion_weight is not None
