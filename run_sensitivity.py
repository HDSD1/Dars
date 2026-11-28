"""Sensitivity CLI for new runs and historical sensitivity figures."""

import os
import sys
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt

# 目标文件路径
DDPG_DIR = os.path.dirname(os.path.abspath(__file__))
SENS_DIR = os.path.join(DDPG_DIR, "results", "sensitivity")

# 设置字体为 Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 敏感性实验参数配置
# ============================================================
EXPERIMENTS = {
    'M': {
        'var': 'M',
        'values': [15, 20, 25, 30, 35],
        'xlabel': 'Number of Users ($M$)',
        'coupled': {},
    },
    'K': {
        'var': 'K',
        'values': [2, 3, 4, 5, 6],
        'xlabel': 'Number of UAVs ($K$)',
        'coupled': {},
    },
    'E': {
        'var': 'E_BATTERY_INIT',
        'values': [20000.0, 25000.0, 30000.0, 35000.0, 40000.0],
        'xlabel': 'Battery Capacity $E_{max}$ (J)',
        'coupled': {},
    },
    'HOT': {
        'var': 'HOTSPOT_HOT_PROB',
        'values': [0.6, 0.7, 0.8, 0.9, 1.0],
        'xlabel': 'Hotspot Task Arrival Prob ($p_{hot}$)',
        'coupled': {
            'HOTSPOT_COLD_PROB': lambda hot: round(1.0 - hot, 2)
        },
    },
    'TASK': {
        'var': 'TASK_MAX',
        'values': [2097152, 2621440, 3145728, 3670016, 4194304],
        'xlabel': 'Maximum Task Size $D_{max}$ (bits)',
        'coupled': {},
    },
}

# 默认包含的 6 个 DRL 对比算法 (支持顺序)
TARGET_ALGOS = [
    'per_sac_cvx',      # DARS (Ours)
    'sac_cvx',          # SAC
    'random',           # Random
    'td3_cvx',          # TD3
    'maddpg_cvx',       # MADDPG
    'esac_per_cvx',     # ESAC-PER
]

# 学术画图样式
STYLES = {
    'per_sac_cvx':  {'color': '#D62728', 'marker': '*', 'ms': 12, 'label': 'DARS (Ours)'},
    'tp_drl':       {'color': '#7B1FA2', 'marker': 'X', 'ms': 8,  'label': 'TP-DRL'},
    'sac_cvx':      {'color': '#2CA02C', 'marker': 'o', 'ms': 8,  'label': 'SAC+CVX'},
    'random':       {'color': '#BCBD22', 'marker': '+', 'ms': 10, 'label': 'Random+CVX'},
    'td3_cvx':      {'color': '#9467BD', 'marker': 'D', 'ms': 8,  'label': 'TD3+CVX'},
    'maddpg_cvx':   {'color': '#FF7F0E', 'marker': '^', 'ms': 8,  'label': 'MADDPG+CVX'},
    'esac_per_cvx': {'color': '#0000FF', 'marker': 'p', 'ms': 8,  'label': 'TMC-2025 ESAC-PER'},
}


# ============================================================
# 历史结果读取
# ============================================================
def extract_average_performance(exp_name, val, algos, seeds):
    """
    提取该参数点下所有成功运行的种子结果，并计算均值。
    支持分方法运行的逻辑：同时检索当前的临时结果目录以及以前跑完已归档的 raw_data 目录。
    """
    algo_metrics = {algo: {'rewards': [], 'rhos': [], 'delays': [], 'survivals': []} for algo in algos}
    
    for seed in seeds:
        for algo in algos:
            # 1. 优先尝试从本次训练产生的临时目录加载
            tag = f"sens_{exp_name}_{val}_seed{seed}"
            src_dir = os.path.join(DDPG_DIR, "results", tag)
            npz_file = os.path.join(src_dir, f"{algo}.npz")
            
            # 2. 如果临时目录不存在（比如之前分方法运行过，临时目录已删，但数据已归档），则从归档目录加载
            if not os.path.exists(npz_file):
                archive_dir = os.path.join(SENS_DIR, "raw_data")
                npz_file = os.path.join(archive_dir, f"{exp_name}_{val}_seed{seed}_{algo}.npz")
                
            if os.path.exists(npz_file):
                try:
                    data = np.load(npz_file)
                    r = np.mean(data['ep_reward'][-50:])
                    rho = np.mean(data['avg_rho'][-50:])
                    delay = np.mean(data['avg_delay'][-50:])
                    surv_key = 'survival_steps' if 'survival_steps' in data else None
                    surv = np.mean(data[surv_key][-50:]) if surv_key else 40.0
                    
                    algo_metrics[algo]['rewards'].append(float(r))
                    algo_metrics[algo]['rhos'].append(float(rho))
                    algo_metrics[algo]['delays'].append(float(delay))
                    algo_metrics[algo]['survivals'].append(float(surv))
                except Exception as e:
                    print(f"  [Warning] Failed to load {npz_file}: {e}")

    # 计算平均值 (无论是多随机种子还是单随机种子)
    perf_dict = {}
    for algo in algos:
        m = algo_metrics[algo]
        if len(m['rewards']) > 0:
            perf_dict[algo] = {
                'reward': float(np.mean(m['rewards'])),
                'rho': float(np.mean(m['rhos'])),
                'delay': float(np.mean(m['delays'])),
                'survival': float(np.mean(m['survivals'])),
                'seeds_count': len(m['rewards'])
            }
    return perf_dict


def plot_sensitivity_2x2(exp_name, x_values, x_label, results_dict, algos):
    """画 2x2 子图的敏感性综合对比曲线图"""
    norm_dict = {}
    for k, v in results_dict.items():
        try:
            norm_dict[float(k)] = v
        except ValueError:
            norm_dict[k] = v

    valid_x = [x for x in x_values if norm_dict.get(x)]
    if not valid_x:
        return

    found_algos = set()
    for x in valid_x:
        found_algos.update(norm_dict[x].keys())
    if not found_algos:
        return

    plot_algos = [a for a in algos if a in found_algos]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    metrics = [
        ('reward', 'Episode Reward', 'Reward'),
        ('rho', 'Delay Reduction Ratio ($\\rho$)', 'Delay Reduction Ratio'),
        ('delay', 'Average Delay (s)', 'Average Delay'),
        ('survival', 'Survival Steps', 'Survival Steps'),
    ]

    for ax, (metric_key, ylabel, title) in zip(axes, metrics):
        for algo in plot_algos:
            style = STYLES.get(algo, {'color': 'black', 'marker': 'o', 'ms': 8, 'label': algo})
            y_data = []
            plot_x = []
            for x in valid_x:
                if algo in norm_dict[x]:
                    plot_x.append(x)
                    y_data.append(norm_dict[x][algo][metric_key])

            ax.plot(plot_x, y_data,
                    marker=style['marker'], color=style['color'],
                    linewidth=2, markersize=style.get('ms', 8),
                    label=style['label'])

        ax.set_xlabel(x_label, fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(f'{title} vs {x_label}', fontsize=14, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(fontsize=9, loc='best')
        ax.tick_params(axis='both', which='major', labelsize=11)

    plt.tight_layout(pad=2.0)
    save_dir = SENS_DIR
    os.makedirs(save_dir, exist_ok=True)

    for ext in ['png', 'pdf']:
        save_path = os.path.join(save_dir, f"fig_sens_{exp_name}.{ext}")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved綜合图: fig_sens_{exp_name}.png / .pdf")


def plot_sensitivity_rho_only(exp_name, x_values, x_label, results_dict, algos):
    """画单张专属高清学术图：Average Delay Reduction Ratio (rho) vs Parameter (专用于论文排版)"""
    norm_dict = {}
    for k, v in results_dict.items():
        try:
            norm_dict[float(k)] = v
        except ValueError:
            norm_dict[k] = v

    valid_x = [x for x in x_values if norm_dict.get(x)]
    if not valid_x:
        return

    found_algos = set()
    for x in valid_x:
        found_algos.update(norm_dict[x].keys())
    if not found_algos:
        return

    plot_algos = [a for a in algos if a in found_algos]

    plt.figure(figsize=(8.5, 6))
    
    for algo in plot_algos:
        style = STYLES.get(algo, {'color': 'black', 'marker': 'o', 'ms': 8, 'label': algo})
        y_data = []
        plot_x = []
        for x in valid_x:
            if algo in norm_dict[x]:
                plot_x.append(x)
                y_data.append(norm_dict[x][algo]['rho'])

        plt.plot(plot_x, y_data,
                 marker=style['marker'], color=style['color'],
                 linewidth=2.5, markersize=style.get('ms', 8) + 1,
                 label=style['label'])

    plt.xlabel(x_label, fontsize=14, fontweight='bold')
    plt.ylabel('Average Delay Reduction Ratio ($\\rho$)', fontsize=14, fontweight='bold')
    plt.title(f'Delay Reduction Ratio ($\\rho$) vs {x_label}', fontsize=15, fontweight='bold', pad=15)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11, loc='best')
    plt.tick_params(axis='both', which='major', labelsize=12)

    save_dir = SENS_DIR
    os.makedirs(save_dir, exist_ok=True)

    for ext in ['png', 'pdf']:
        save_path = os.path.join(save_dir, f"fig_sens_{exp_name}_rho.{ext}")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved专属 rho 曲线图: fig_sens_{exp_name}_rho.png / .pdf")


# ============================================================
# 主逻辑
# ============================================================
def main():
    global TARGET_ALGOS, SENS_DIR
    
    parser = argparse.ArgumentParser(
        description='UAV-MEC 参数敏感性分析 (6 算法、专属 rho 曲线、支持分方法运行)')
    parser.add_argument('--smoke_test', action='store_true',
                        help='冒烟测试: 每个点只跑 5 集')
    parser.add_argument('--plot_only', action='store_true',
                        help='仅画图: 基于已有的结果汇总画图')
    parser.add_argument('--episodes', type=int, default=8000,
                        help='每个参数点训练集数 (默认 8000)')
    parser.add_argument('--exp', type=str, default='HOT,E,TASK',
                        help='要运行的实验维度, 逗号分隔. 可选: M,K,E,HOT,TASK (默认 HOT,E,TASK)')
    parser.add_argument('--seeds', type=str, default='42',
                        help='随机种子列表，逗号分隔 (如传入单个种子 --seeds 42 即可不做多种子平均)')
    parser.add_argument('--algos', type=str, default='per_sac_cvx,sac_cvx,random,td3_cvx,maddpg_cvx,esac_per_cvx',
                        help='对比的对比算法列表，逗号分隔')
    parser.add_argument('--out', type=str, default='sensitivity',
                        help='新批次名称前缀。仅画图模式下指 results/ 的历史目录')
    args = parser.parse_args()

    SENS_DIR = os.path.join(DDPG_DIR, "results", args.out)
    episodes = 5 if args.smoke_test else args.episodes
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    algos = [a.strip() for a in args.algos.split(',') if a.strip()]
    TARGET_ALGOS = algos

    # 解析要跑的实验维度
    if args.exp:
        exp_names = [e.strip().upper() for e in args.exp.split(',')]
        for e in exp_names:
            if e not in EXPERIMENTS:
                print(f"[Error] Unknown experiment '{e}'. Choose from: {list(EXPERIMENTS.keys())}")
                return
    else:
        exp_names = list(EXPERIMENTS.keys())

    print(f"\n{'#'*75}")
    print(f"  UAV-MEC 参数敏感性分析 V4 (学术增益版)")
    print(f"  Mode: {'PLOT ONLY' if args.plot_only else ('SMOKE TEST' if args.smoke_test else 'FULL')}")
    print(f"  Experiments: {exp_names} (你可以用 --exp M,K,E 指定任意三个参数)")
    print(f"  Seeds: {seeds} (传入单个种子即为单随机种子测试)")
    print(f"  Algorithms to track: {algos} (支持分方法运行！)")
    print(f"  Episodes per point: {episodes}")
    print(f"  Output folder: {SENS_DIR if args.plot_only else os.path.join(DDPG_DIR, 'runs')}")
    print(f"{'#'*75}\n")

    if not args.plot_only:
        from config import PARAMETER_DEFAULTS
        from experiment import run_batch
        from src.dars.configuration import ROOT, resolve_experiment

        status = 0
        for dimension in exp_names:
            exp = EXPERIMENTS[dimension]
            cases = {}
            for value in exp["values"]:
                if dimension == "TASK" and value < PARAMETER_DEFAULTS["TASK_MIN"]:
                    print(f"Skipping TASK_MAX={value}: below TASK_MIN={PARAMETER_DEFAULTS['TASK_MIN']}")
                    continue
                coupled = {key: function(value) for key, function in exp["coupled"].items()}
                cases[f"{dimension.lower()}-{value}"] = {exp["var"]: value, **coupled}
            spec = {
                "name": f"{args.out}-{dimension.lower()}", "scenario": "hotspot",
                "episodes": episodes, "algorithms": algos, "seeds": seeds,
                "sweep_axis": exp["var"], "cases": cases,
            }
            if args.smoke_test:
                spec["eval_seeds"] = [10000, 10001]
            options = argparse.Namespace(runs_dir=ROOT / "runs", resume=None, no_report=False)
            status |= run_batch(resolve_experiment(spec), options)
        return status

    for dimension in exp_names:
        exp = EXPERIMENTS[dimension]
        json_path = os.path.join(SENS_DIR, f"summary_{dimension}.json")
        results = {}
        if os.path.isfile(json_path):
            with open(json_path, encoding="utf-8") as handle:
                results.update(json.load(handle))
        for value in exp["values"]:
            performance = extract_average_performance(dimension, value, algos, seeds)
            if performance:
                results[str(value)] = performance
        plot_sensitivity_2x2(dimension, exp["values"], exp["xlabel"], results, algos)
        plot_sensitivity_rho_only(dimension, exp["values"], exp["xlabel"], results, algos)
    return 0


if __name__ == "__main__":
    sys.exit(main())
