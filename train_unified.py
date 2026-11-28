"""
统一训练入口 — 支持所有算法和消融实验
=========================================
用法:
  python train_unified.py --algo per_ddpg --episodes 500 --tag exp1
  python train_unified.py --algo ddpg --episodes 500 --tag exp1
  python train_unified.py --algo random --episodes 100 --tag baseline
  python train_unified.py --algo all_local --episodes 100 --tag baseline
  python train_unified.py --algo all_offload --episodes 100 --tag baseline

所有结果统一保存到 results/<tag>_<algo>.npz, 供 plot_results.py 读取.
"""

import argparse

import numpy as np

from config import SEED
from src.dars.agents import ALGO_REGISTRY, register_algo
from src.dars.training import run_experiment


def main():
    parser = argparse.ArgumentParser(description='Multi-UAV MEC 统一训练')
    parser.add_argument('--algo', type=str, default='per_ddpg',
                        help='算法名(逗号分隔多个) 或 "all". 可选: ' + str(list(ALGO_REGISTRY.keys())))
    parser.add_argument('--episodes', type=int, default=500,
                        help='训练回合数')
    parser.add_argument('--seed', type=int, default=SEED,
                        help='随机种子')
    parser.add_argument('--tag', type=str, default='exp',
                        help='实验标签 (用于区分不同批次的实验)')
    parser.add_argument('--hotspot', action='store_true',
                        help='启用热点轮转 (3阶段热/冷簇)')
    parser.add_argument('--nowct', action='store_true',
                        help='关闭 WCT 充电 (消融实验)')
    args = parser.parse_args()

    # 解析算法列表
    if args.algo == 'all':
        algo_list = [name for name in ALGO_REGISTRY if name != 'dars']
    elif ',' in args.algo:
        algo_list = [a.strip() for a in args.algo.split(',')]
    else:
        algo_list = [args.algo]

    # 验证算法名
    for a in algo_list:
        if a not in ALGO_REGISTRY:
            print(f"  [ERROR] Unknown algo: {a}")
            print(f"  Available: {list(ALGO_REGISTRY.keys())}")
            return

    print(f"\n{'#'*60}")
    print(f"  Batch run: {len(algo_list)} algorithms")
    print(f"  Algos: {algo_list}")
    print(f"  Episodes: {args.episodes}, Tag: {args.tag}")
    print(f"{'#'*60}")

    results = []
    for i, algo in enumerate(algo_list):
        print(f"\n>>> [{i+1}/{len(algo_list)}] {algo.upper()}")
        res = run_experiment(algo, args.episodes, args.seed, args.tag,
                             use_hotspot=args.hotspot, disable_wct=args.nowct)
        results.append(res)

    # 汇总
    if len(results) > 1:
        print(f"\n{'='*60}")
        print(f"  Batch Summary ({args.tag})")
        print(f"{'='*60}")
        for res in results:
            r50 = np.mean(res['ep_rewards'][-50:])
            rho50 = np.mean(res['avg_rhos'][-50:])
            print(f"  {res['algo']:20s} | R={r50:8.2f} | rho={rho50:.4f} | {res['total_time']:.0f}s")


if __name__ == '__main__':
    main()

