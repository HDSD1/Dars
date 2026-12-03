"""
多 UAV-MEC 计算卸载系统 · 全局参数配置 (V4 — 优化版)
"""

import json
import os
from pathlib import Path

import numpy as np

# ============================================================
# 1. 场景与系统参数
# ============================================================
K = 2                       # UAV 数量
M =30                      # 地面用户 (UE/GU) 数量
H = 100.0                   # UAV 固定飞行高度 (m)
GROUND_LENGTH = 500.0       # 场地 x (m)
GROUND_WIDTH = 500.0        # 场地 y (m)
N_MAX = 10                  # 每架 UAV 最大同时服务 UE 数

# ============================================================
# 2. 时隙参数
# ============================================================
T_TOTAL = 400.0             # 一个 episode 总时长 (s)
T_FLY = 1.0                 # 每时隙中飞行阶段时长 (s)
T_COM = 7.0                 # 每时隙中悬停计算阶段时长 (s)

# ============================================================
# 3. UAV 运动参数
# ============================================================
V_MAX = 25.0                # UAV 最大飞行速度 (m/s)
R_COV = 150.0               # UAV 通信覆盖半径 (m, 缩小强制追踪热簇)
M_UAV = 9.65                # UAV 质量 (kg)

# ============================================================
# 4. 旋翼空气动力学能耗模型参数 (经典值)
#    参考: Zeng & Zhang, "Energy Minimization for Wireless
#    Communication with Rotary-wing UAV", IEEE TWC, 2019
# ============================================================
P0 = 79.86                  # 桨叶截面功率 (W)
PI = 88.63                  # 诱导功率 (W)
U_TIP = 120.0               # 旋翼桨尖速度 (m/s)
V0 = 4.03                   # 悬停时平均诱导速度 (m/s)
D0 = 0.6                    # 机身阻力比
RHO = 1.225                 # 空气密度 (kg/m³)
ROTOR_SOLIDITY = 0.05       # 旋翼实度 s (桨叶面积/旋翼盘面积)
ROTOR_AREA = 0.503          # 旋翼盘面积 A (m²)

# ============================================================
# 5. 信道模型参数 — 概率视距 (Probabilistic LoS)
#    参考: Al-Hourani et al., "Optimal LAP Altitude for
#    Maximum Coverage", IEEE WCL, 2014
# ============================================================
# 城市环境 LoS 概率 S 型函数参数
A_ENV = 9.61                # 环境参数 a_e (Urban)
B_ENV = 0.16                # 环境参数 b_e (Urban)

# 额外路径损耗 (dB → 线性)
MU_LOS_DB = 1.0             # LoS 额外路径损耗 (dB)
MU_NLOS_DB = 20.0           # NLoS 额外路径损耗 (dB)

# 路径损耗指数
ALPHA_PL = 2.0              # 路径损耗指数 α

# 参考增益 (可选，与 alpha0 等价)
FC = 2e9                    # 载频 2 GHz
C_LIGHT = 3e8               # 光速 (m/s)
# 自由空间 1m 处参考增益: (c / 4πf)^2

# ============================================================
# 6. 通信参数
# ============================================================
BANDWIDTH = 1e6             # 系统总带宽 B = 1 MHz
P_TX = 0.1                  # UE 上行传输功率 (W)
SIGMA2 = 1e-13              # AWGN 噪声功率 σ² = -100 dBm

# ============================================================
# 7. 计算参数
# ============================================================
F_UE = 2e8                  # UE 本地 CPU 频率 (Hz) = 0.2 GHz
F_UAV = 3e9                 # UAV MEC 服务器 CPU 频率 (Hz) = 3 GHz
KAPPA = 1e-27               # CPU 能耗系数 κ
S_CYCLES = 1000             # 每 bit 计算所需 CPU 周期数
V_UE = 1.0                  # UE 随机移动速度 (m/s)

# 任务大小范围 (bits): 约 2.5 ~ 3 Mbits
TASK_MIN = 2621440          # 2.5 Mbits
TASK_MAX = 3145729          # 3.0 Mbits
TASK_PROB = 0.5             # 每时隙每用户有任务的概率 (伯努利到达)

# 用户热点模型 (RPGM: Reference Point Group Mobility)
N_CLUSTERS = 4              # 用户热点群组数量
CLUSTER_STD = 60.0          # 热点内用户分布标准差 (m)
V_CLUSTER = 8.0             # 热点中心漂移速度 (m/s)
HOTSPOT_HOT_PROB = 0.9      # 热簇任务到达概率 (★ V5: 0.8→0.9 加大热/冷差异)
HOTSPOT_COLD_PROB = 0.1     # 冷簇任务到达概率 (★ V5: 0.2→0.1)

# ============================================================
# 8. 电池参数
# ============================================================
E_BATTERY_INIT = 40000.0   # UAV 初始电池电量 (J) = 40 kJ (★ V5: 50→40 增加能量压力)

# ============================================================
# 9. WCT 无线充电模型 (论文 eq.9-14)
# ============================================================
N_WCT = 4                                          # 4 个充电站 (四象限)
H_WCT = 70.0                                       # WCT 安装在高架上 (70m, 距 UAV 30m)
# 充电功率: P = η / (θ * l + μ)²
# 正上方 (l=10m): P = 50000/(0.5*10+0.1)² ≈ 1923W → 被 P_TH 截断到 200W
# 水平 50m (l≈51m): P = 50000/(25.6)² ≈ 76W
# 水平 100m (l≈100.5m): P = 50000/(50.35)² ≈ 20W
ETA_WCT = 50000.0           # η 大幅增大 (从5000→50000)
THETA_WCT = 0.5
MU_WCT = 0.1
L_C = 100.0                 # 充电覆盖半径 (3D 距离)
P_TH = 200.0                # UAV 单机最大充电输入功率 (★ V5: 500→200 降低充电速率)
P_MAX_WCT = 200.0           # 单个 WCT 最大输出功率 (★ V5: 500→200)

# ============================================================
# 10. 动作/状态维度
# ============================================================
ACTION_BOUND = [-1.0, 1.0]

# ============================================================
# 10. DDPG 训练超参数
# ============================================================
MAX_EPISODES = 5000         # 训练回合数
LR_ACTOR = 1e-4             # Actor 学习率
LR_CRITIC = 3e-4            # Critic 学习率 (降低稳定训练, 原1e-3震荡)
GAMMA = 0.99                # 折扣因子 (视野100步, 覆盖40步episode)
TAU_SOFT = 0.001            # 目标网络软更新 (慢更新防震荡, 0.005太快)
MEMORY_CAPACITY = 100000    # 经验回放缓冲区
BATCH_SIZE = 512            # 批量大小 (增大减少梯度方差, 降低震荡)
WARMUP_STEPS = 8000        # 随机填充 buffer (160ep探索, 保证经验多样性)
EXPLORE_NOISE_INIT = 0.3    # 初始噪声 (降低, 0.4对36维动作干扰过强)
EXPLORE_NOISE_MIN = 0.02    # 最小噪声 (降低, 减少后期抖动)
EXPLORE_DECAY = 0.9995      # 每集衰减 (减慢, 保持更长探索期)

# 网络结构
HIDDEN_DIM_1 = 400          # 第一隐藏层神经元数
HIDDEN_DIM_2 = 300          # 第二隐藏层神经元数
GRAD_CLIP = 1.0             # 梯度裁剪阈值

# TD3 参数 (Fujimoto et al., ICML 2018)
TD3_POLICY_NOISE = 0.2      # 目标策略平滑噪声 σ
TD3_NOISE_CLIP = 0.5        # 噪声裁剪范围 c
TD3_POLICY_DELAY = 2        # Actor 延迟更新频率 d

# PER 参数 (Schaul et al., ICLR 2016)
PER_ALPHA = 0.6             # 优先级指数 α (0=均匀, 1=完全优先)
PER_BETA_START = 0.6        # IS 权重初始 β₀
PER_BETA_FRAMES = 60000     # β 退火步数 (线性增到 1.0)
PER_EPSILON = 1e-6          # 防止优先级为 0
PER_MAX_IS_WEIGHT = 5.0     # IS 权重上限

# ============================================================
# 12. 奖励塑形
# 归一化延迟缩减目标:
#   r(t) = M × mean(ρ_active)  (活跃用户平均延迟缩减比 × M)
#   用 mean(ρ) 消除不同时隙活跃用户数波动, 乘 M 保持 Q 值量级
# 充电只是辅助手段 (满足能量约束), 不出现在奖励中.
# UAV 不充电 → 早死 → 少赚 ρ → 充电动机自然涌现.
# ============================================================
REWARD_BATTERY_PENALTY = 1.0  # 低电量惩罚权重 (按 M/K 与归一化缺口缩放)
BATTERY_LOW_THRESHOLD = 0.3   # 低电量阈值 (30%)

# ============================================================
# 13. 随机种子
# ============================================================
SEED = 42

# DARS-specific defaults.
DARS_COSINE_LR = False
N_STEP = 3
LAMBDA_SURPRISE = 0.3
ATTENTION_EMBED_DIM = 64
ATTENTION_HEADS = 2
PER_SAC_ALPHA = 0.4
PER_SAC_BETA_START = 0.4
PER_SAC_BETA_FRAMES = 40000
PER_SAC_EPSILON = 1e-5
PER_SAC_MAX_IS_WEIGHT = 3.0
REWARD_EMA_DECAY = 0.995
ACTOR_DELAY = 2


def validate_hotspot_phases(phases):
    """Validate the ordered hot-cluster IDs for equally spaced workload phases."""
    if not isinstance(phases, (list, tuple)) or not phases:
        raise ValueError("hotspot_phases must contain at least one phase")
    for phase in phases:
        if not isinstance(phase, (list, tuple)) or not phase:
            raise ValueError("Each hotspot phase must contain at least one cluster ID")
        if any(type(i) is not int or not 0 <= i < N_CLUSTERS for i in phase):
            raise ValueError(f"Hot-cluster IDs must be integers in [0, {N_CLUSTERS - 1}]")
        if len(set(phase)) != len(phase):
            raise ValueError("Each hot-cluster ID must be unique within a phase")


def wct_layout(count, length, width):
    """Return station coordinates in metres, ordered as in historical four-station runs."""
    quadrants = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
    if count == 1:
        positions = [(0.5, 0.5)]
    elif count == 2:
        positions = [quadrants[0], quadrants[3]]
    elif 0 <= count <= 4:
        positions = quadrants[:count]
    else:
        # Equally spaced sites on a centred ellipse in rectangular maps.
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        positions = zip(0.5 + 0.25 * np.cos(angles), 0.5 + 0.25 * np.sin(angles))
    return [[float(x * length), float(y * width)] for x, y in positions]


def derive_parameters(values):
    k, m = values["K"], values["M"]
    length, width = values["GROUND_LENGTH"], values["GROUND_WIDTH"]
    tau_slot = values["T_FLY"] + values["T_COM"]
    return {
        "TAU_SLOT": tau_slot,
        "SLOT_NUM": int(values["T_TOTAL"] / tau_slot),
        "MU_LOS": 10 ** (values["MU_LOS_DB"] / 10),
        "MU_NLOS": 10 ** (values["MU_NLOS_DB"] / 10),
        "ALPHA0": (values["C_LIGHT"] / (4 * np.pi * values["FC"])) ** 2,
        "WCT_POSITIONS": wct_layout(values["N_WCT"], length, width),
        "ACTION_DIM": 3 * k + m,
        "STATE_DIM": 6 * k + 4 * m + 1,
        "REWARD_BATTERY_PENALTY_EFFECTIVE": values["REWARD_BATTERY_PENALTY"] * m / 15.0,
    }


def _configure_process():
    # Legacy agents import constants at module load. Each new run uses a fresh
    # process so all imports see the same parameters for that run.
    parameters = dict(PARAMETER_DEFAULTS)
    snapshot = os.environ.get("DARS_RUN_CONFIG")
    if snapshot:
        with Path(snapshot).open(encoding="utf-8") as handle:
            recorded = json.load(handle)["parameters"]
        # Snapshots predating the shield surcharge used zero correction cost.
        recorded.setdefault("REWARD_SHIELD_PENALTY", 0.0)
        recorded.setdefault("DARS_COSINE_LR", DARS_COSINE_LR)
        parameters.update({key: recorded[key] for key in parameters})
    parameters.update(derive_parameters(parameters))
    parameters["WCT_POSITIONS"] = np.asarray(parameters["WCT_POSITIONS"], dtype=np.float64).reshape(-1, 2)
    globals().update(parameters)


PARAMETER_DEFAULTS = {key: value for key, value in globals().copy().items()
                      if key.isupper() and not key.startswith("_")}
_configure_process()
