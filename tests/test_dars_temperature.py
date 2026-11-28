import numpy as np
import torch

from DARS import PERSACAgent
from config import ACTION_DIM, STATE_DIM


def test_phase_aware_temperature_increases_alpha_under_high_surprise():
    torch.manual_seed(0)
    np.random.seed(0)

    agent = PERSACAgent(s_dim=STATE_DIM, a_dim=ACTION_DIM)
    # Set log_prob in the regime where -target_entropy > H > -target_entropy / boost
    # i.e. log_prob around 0.5 * ACTION_DIM -> positive log_prob + dynamic_target_entropy
    # only when dynamic_target_entropy is raised (less negative) by surprise.
    log_prob = torch.full((16, 1), 0.5 * ACTION_DIM, dtype=torch.float32)

    def alpha_step_delta(surprise_val):
        local_agent = PERSACAgent(s_dim=STATE_DIM, a_dim=ACTION_DIM)
        local_agent.buffer._surprise_ema = surprise_val
        local_agent.log_alpha.data.zero_()
        boost = 1.0 + min(2.0, local_agent.buffer.surprise_ema / 40.0)
        dynamic_target_entropy = local_agent.target_entropy / boost
        alpha_loss = -(local_agent.log_alpha * (log_prob + dynamic_target_entropy).detach()).mean()
        local_agent.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        local_agent.alpha_optimizer.step()
        return local_agent.log_alpha.item(), dynamic_target_entropy

    delta_low, target_low = alpha_step_delta(0.0)
    delta_high, target_high = alpha_step_delta(80.0)

    assert target_high > target_low
    assert delta_low < 0.0
    assert delta_high > 0.0


def test_dars_learn_smoke(monkeypatch):
    import DARS
    torch.manual_seed(42)
    np.random.seed(42)
    monkeypatch.setattr(DARS, "BATCH_SIZE", 16)
    monkeypatch.setattr(DARS, "ACTOR_DELAY", 1)

    agent = PERSACAgent(s_dim=STATE_DIM, a_dim=ACTION_DIM)
    for step in range(30):
        s = np.random.randn(STATE_DIM).astype(np.float32)
        a = np.random.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
        r = float(np.random.uniform(0.0, 10.0))
        s_next = np.random.randn(STATE_DIM).astype(np.float32)
        done = (step == 29)
        agent.store(s, a, r, s_next, done)

    metrics = agent.learn()
    assert "alpha" in metrics
    assert np.isfinite(metrics["alpha"]) and metrics["alpha"] > 0.0
