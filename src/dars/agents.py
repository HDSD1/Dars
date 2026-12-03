"""Registered agent factories for both training entry points."""

import numpy as np

from config import ACTION_DIM, K


ALGO_REGISTRY = {}


def register_algo(name):
    """装饰器: 注册一个算法工厂. 返回 (agent, needs_training, env_kwargs)."""
    def wrapper(fn):
        ALGO_REGISTRY[name] = fn
        return fn
    return wrapper


@register_algo('ddpg')
def create_ddpg():
    from ddpg_agent import DDPGAgent
    return DDPGAgent(), True, {}  # (agent, needs_training, env_kwargs)


@register_algo('per_ddpg')
def create_per_ddpg():
    from per_ddpg_agent import PERDDPGAgent
    return PERDDPGAgent(), True, {}


# ---- 凸优化版本: 与上面完全相同的 Agent, 但环境用最优算力分配 ----
@register_algo('ddpg_cvx')
def create_ddpg_cvx():
    from ddpg_agent import DDPGAgent
    return DDPGAgent(), True, {'use_cvx_alloc': True}


@register_algo('knn_ddpg_cvx')
def create_knn_ddpg_cvx():
    from knn_ddpg_agent import KNNDDPGAgent
    return KNNDDPGAgent(), True, {'use_cvx_alloc': True}


@register_algo('per_ddpg_cvx')
def create_per_ddpg_cvx():
    from per_ddpg_agent import PERDDPGAgent
    return PERDDPGAgent(), True, {'use_cvx_alloc': True}


# ---- 弱化版 Vanilla DDPG (无 LayerNorm/Xavier/梯度裁剪, 小网络) ----
@register_algo('tp_drl')
def create_tp_drl():
    # Task-priority guided DRL baseline adapted from TMC 2024:
    # "Joint Task Offloading, Resource Allocation, and Trajectory Design for
    # Multi-UAV Cooperative Edge Computing With Task Priority".
    from tp_drl_agent import TPDRLAgent
    return TPDRLAgent(), True, {'use_cvx_alloc': True}


@register_algo('ddpg_vanilla')
def create_ddpg_vanilla():
    from ddpg_vanilla import VanillaDDPGAgent
    return VanillaDDPGAgent(), True, {}


@register_algo('ddpg_vanilla_cvx')
def create_ddpg_vanilla_cvx():
    from ddpg_vanilla import VanillaDDPGAgent
    return VanillaDDPGAgent(), True, {'use_cvx_alloc': True}

class RandomAgent:
    """随机策略 — 每步随机动作."""
    def __init__(self):
        self.a_dim = ACTION_DIM
        self.ou_noise = type('', (), {'reset': lambda s: None})()
        self.buffer = type('', (), {'ready': lambda s, b: False})()

    def select_action(self, state, noise_std=0.0, **kw):
        return np.random.uniform(-1, 1, self.a_dim)

    def store(self, *args): pass
    def learn(self): pass
    def save(self, path): pass


class FixedOffloadAgent:
    """固定卸载比例策略."""
    def __init__(self, offload_ratio=1.0):
        self.a_dim = ACTION_DIM
        self.offload_ratio = offload_ratio
        self.ou_noise = type('', (), {'reset': lambda s: None})()
        self.buffer = type('', (), {'ready': lambda s, b: False})()

    def select_action(self, state, noise_std=0.0, **kw):
        action = np.zeros(self.a_dim)
        # 飞行: cos=0, sin=0, speed=-1 (悬停)
        for k in range(K):
            action[3 * k] = 0.0       # cos → 0
            action[3 * k + 1] = 0.0   # sin → 0
            action[3 * k + 2] = -1.0  # 速度 → 0
        # 卸载比例
        x = self.offload_ratio * 2 - 1  # [0,1] → [-1,1]
        action[3 * K:] = x
        return np.clip(action, -1, 1)

    def store(self, *args): pass
    def learn(self): pass
    def save(self, path): pass


@register_algo('random')
def create_random():
    return RandomAgent(), False, {'use_cvx_alloc': True}


@register_algo('all_local')
def create_all_local():
    return FixedOffloadAgent(offload_ratio=0.0), False, {}


@register_algo('all_offload')
def create_all_offload():
    return FixedOffloadAgent(offload_ratio=1.0), False, {}


@register_algo('half_offload')
def create_half_offload():
    return FixedOffloadAgent(offload_ratio=0.5), False, {}


# ---- 本文方法 (Attention-PER-SAC+CVX) ----
@register_algo('dars')
@register_algo('dars_local_demand')
@register_algo('per_sac_cvx')
def create_per_sac_cvx():
    from DARS import PERSACAgent
    return PERSACAgent(), True, {'use_cvx_alloc': True}


@register_algo('no_atten')
def create_no_atten():
    # DARS ablation: keep PER/N-step/CVX, remove only user attention.
    from no_atten import NoAttentionPERSACAgent
    return NoAttentionPERSACAgent(), True, {'use_cvx_alloc': True}


@register_algo('att_per_sac_cvx')
def create_att_per_sac_cvx():
    from DARS import PERSACAgent
    return PERSACAgent(), True, {'use_cvx_alloc': True}


# ---- 消融实验: w/o Dual-Priority (纯 TD-error PER, λ=0) ----
@register_algo('per_sac_cvx_no_surprise')
def create_per_sac_cvx_no_surprise():
    from DARS import PERSACAgent
    return PERSACAgent(lambda_surprise=0.0), True, {'use_cvx_alloc': True}


# ---- 消融实验: w/o CVX (均分资源) ----
@register_algo('per_sac_no_cvx')
def create_per_sac_no_cvx():
    from DARS import PERSACAgent
    return PERSACAgent(), True, {'use_cvx_alloc': False}


@register_algo('att_per_sac_eq')
def create_att_per_sac_eq():
    from DARS import PERSACAgent
    return PERSACAgent(), True, {'use_cvx_alloc': False}


# ---- 消融实验: w/o N-step (n=1) ----
@register_algo('per_sac_cvx_1step')
def create_per_sac_cvx_1step():
    from DARS import PERSACAgent
    return PERSACAgent(n_step=1), True, {'use_cvx_alloc': True}


# ---- Baseline 对比算法 ----
@register_algo('sac_cvx')
def create_sac_cvx():
    from sac_agent import SACAgent
    return SACAgent(), True, {'use_cvx_alloc': True}


@register_algo('att_sac_cvx')
def create_att_sac_cvx():
    from att_sac_agent import AttSACAgent
    return AttSACAgent(), True, {'use_cvx_alloc': True}


@register_algo('ppo_cvx')
def create_ppo_cvx():
    from ppo_agent import PPOAgent
    return PPOAgent(), True, {'use_cvx_alloc': True}


@register_algo('tmc_ppo_cvx')
def create_tmc_ppo_cvx():
    from tmc_ppo_agent import TMCPPOAgent
    return TMCPPOAgent(), True, {'use_cvx_alloc': True}


@register_algo('esac_per_cvx')
def create_esac_per_cvx():
    from esac_per_agent import ESACPERAgent
    return ESACPERAgent(), True, {'use_cvx_alloc': True}


@register_algo('maddpg_cvx')
def create_maddpg_cvx():
    from maddpg_agent import MADDPGAgent
    return MADDPGAgent(), True, {'use_cvx_alloc': True}


@register_algo('td3_cvx')
def create_td3_cvx():
    from td3_agent import TD3Agent
    return TD3Agent(), True, {'use_cvx_alloc': True}


@register_algo('greedy_cvx')
def create_greedy_cvx():
    from greedy_agent import GreedyAgent
    return GreedyAgent(), False, {'use_cvx_alloc': True}


@register_algo('priority_greedy_cvx')
def create_priority_greedy_cvx():
    from priority_greedy_agent import PriorityGreedyAgent
    return PriorityGreedyAgent(), False, {'use_cvx_alloc': True}


# ---- 热点场景变体 ----
@register_algo('per_ddpg_cvx_hotspot')
def create_per_ddpg_cvx_hotspot():
    from per_ddpg_agent import PERDDPGAgent
    return PERDDPGAgent(), True, {'use_cvx_alloc': True, 'use_hotspot': True}


@register_algo('ddpg_cvx_hotspot')
def create_ddpg_cvx_hotspot():
    from ddpg_agent import DDPGAgent
    return DDPGAgent(), True, {'use_cvx_alloc': True, 'use_hotspot': True}


@register_algo('per_ddpg_hotspot')
def create_per_ddpg_hotspot():
    from per_ddpg_agent import PERDDPGAgent
    return PERDDPGAgent(), True, {'use_hotspot': True}


# ---- 无 WCT 消融 ----
@register_algo('per_ddpg_cvx_nowct')
def create_per_ddpg_cvx_nowct():
    from per_ddpg_agent import PERDDPGAgent
    return PERDDPGAgent(), True, {'use_cvx_alloc': True, 'disable_wct': True}
