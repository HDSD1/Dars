"""Measure batch-one policy latency, parameter counts and DARS permutation errors.

Example:
    python tools/model_complexity_and_permutation_report.py --device cpu --output-dir results/model-complexity
"""
import argparse
import csv
from functools import partial
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ALGORITHMS = ("dars", "esac_per_cvx", "sac_cvx", "td3_cvx", "maddpg_cvx")


def cpu_model():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def normalized_states(environment, count, seed):
    from UAV_env import UAVEnv
    from state_normalization import StateNormalization

    env, normalizer = UAVEnv(**environment), StateNormalization()
    rng = np.random.default_rng(seed)
    states = []
    for i in range(count):
        state = env.reset(seed=seed + i)
        for _ in range(i % 6):
            state, _, done, _ = env.step(rng.uniform(-1.0, 1.0, env.action_dim))
            if done:
                break
        states.append(normalizer.normalize(state))
    return np.asarray(states, dtype=np.float32)


def permutation_indices(k, m, uavs, users):
    """New-to-old state and action feature indices in UAVEnv's flat layout."""
    state = np.arange(6 * k + 4 * m + 1)
    battery, uav_xy, user_xy, task, active, wct, time = np.split(
        state, [k, 3*k, 3*k + 2*m, 3*k + 3*m, 3*k + 4*m, len(state) - 1])
    state_idx = np.concatenate([battery[uavs], uav_xy.reshape(k, 2)[uavs].ravel(),
                                user_xy.reshape(m, 2)[users].ravel(), task[users], active[users],
                                wct.reshape(k, 3)[uavs].ravel(), time])
    motion = np.arange(3 * k).reshape(k, 3)[uavs].ravel()
    return state_idx, np.concatenate([motion, 3 * k + users])


def nonidentity_order(rng, size):
    order = rng.permutation(size)
    if size > 1 and np.array_equal(order, np.arange(size)):
        order = np.roll(order, 1)
    return order


def permutation_errors(agent, states, k, m, device, args):
    import torch

    rng = np.random.default_rng(args.seed + 1)
    # Include an all-inactive state to exercise the attention mask.
    inactive = states[:1].copy()
    inactive[:, 3*k + 2*m:3*k + 4*m] = 0
    states = torch.as_tensor(np.concatenate([states, inactive]), device=device)
    actions = torch.tensor(rng.uniform(-1, 1, (len(states), 3*k + m)), dtype=torch.float32, device=device)
    policy = agent.actor.deterministic(states)
    q1, q2 = agent.critic(states, actions)
    checks = []
    for axis in ("users", "uavs"):
        maxima = np.zeros(4)
        for _ in range(args.permutations):
            users = nonidentity_order(rng, m) if axis == "users" else np.arange(m)
            uavs = nonidentity_order(rng, k) if axis == "uavs" else np.arange(k)
            state_idx, action_idx = permutation_indices(k, m, uavs, users)
            reordered = states[:, state_idx]
            diff = (agent.actor.deterministic(reordered) - policy[:, action_idx]).abs()
            next_q1, next_q2 = agent.critic(reordered, actions[:, action_idx])
            observed = [diff[:, :3*k].max(), diff[:, 3*k:].max(),
                        (q1-next_q1).abs().max(), (q2-next_q2).abs().max()]
            maxima = np.maximum(maxima, torch.stack(observed).cpu().numpy())
        keys = ("motion_max_abs", "offload_max_abs", "q1_max_abs", "q2_max_abs")
        checks.append({"K": k, "M": m, "permuted_axis": axis,
                       "states_including_all_inactive": len(states), **dict(zip(keys, maxima.tolist())),
                       "passed": bool(np.all(maxima <= args.tolerance))})
    return checks


def measure_latency(decide, states, device, args):
    import torch

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    for i in range(args.warmup):
        decide(states[i % len(states)])
    sync()
    elapsed = []
    for i in range(args.repeats):
        state = states[i % len(states)]
        sync()
        start = perf_counter_ns()
        decide(state)
        sync()
        elapsed.append((perf_counter_ns() - start) / 1e6)
    return {"policy_mean_ms": float(np.mean(elapsed)), "policy_median_ms": float(np.median(elapsed)),
            "policy_p95_ms": float(np.percentile(elapsed, 95))}


def benchmark_worker(args):
    import torch
    from src.dars.agents import ALGO_REGISTRY

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run = json.loads(Path(os.environ["DARS_RUN_CONFIG"]).read_text(encoding="utf-8"))
    k, m = run["parameters"]["K"], run["parameters"]["M"]
    agent, _, factory = ALGO_REGISTRY[run["agent"]]()
    actors = [*agent.actors, agent.offload_actor] if run["algorithm"] == "maddpg_cvx" else [agent.actor]
    for network in [*actors, agent.critic]:
        network.eval()
    device = next(actors[0].parameters()).device
    if device.type != args.device:
        raise RuntimeError(f"Requested {args.device}, actual model device is {device}")
    states = normalized_states(factory | run["environment"], args.samples, args.seed)
    decide = getattr(agent, "deterministic_action", partial(agent.select_action, noise_std=0.0))
    actor_count = sum(p.numel() for net in actors for p in net.parameters() if p.requires_grad)
    critic_count = sum(p.numel() for p in agent.critic.parameters() if p.requires_grad)
    with torch.inference_mode():
        action = decide(states[0])
        if action.shape != (3*k + m,) or not np.isfinite(action).all():
            raise ValueError("Policy must return one finite action per output coordinate")
        latency = measure_latency(decide, states, device, args)
        errors = permutation_errors(agent, states, k, m, device, args) if run["algorithm"] == "dars" else []
    return {"row": {"K": k, "M": m, "algorithm": run["algorithm"], "actor_parameters": actor_count,
                    "critic_parameters": critic_count, **latency}, "permutations": errors,
            "runtime": {"device": str(device), "cpu": cpu_model(), "os": platform.platform(),
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                        "python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": np.__version__, "dtype": str(next(actors[0].parameters()).dtype),
                        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads()}}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report(args):
    from src.dars.configuration import resolve_experiment
    from src.dars.records import write_json

    cases = {f"k{k}-m{m}": {"K": k, "M": m} for k, m in args.layout}
    spec = {"cases": cases, "algorithms": list(ALGORITHMS), "seeds": [args.seed],
            "training": {"MEMORY_CAPACITY": 512, "BATCH_SIZE": 32}}
    runs = resolve_experiment(spec)["runs"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    measurements, checks = [], []
    # Legacy agents bind dimensional and device constants at import time.
    # Give each configured method its own interpreter, as the training CLI does.
    with TemporaryDirectory() as work:
        snapshot = Path(work) / "config.resolved.json"
        env["DARS_RUN_CONFIG"] = str(snapshot)
        for run in runs:
            write_json(snapshot, run)
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--device", args.device,
                       "--seed", str(args.seed), "--samples", str(args.samples), "--permutations", str(args.permutations),
                       "--warmup", str(args.warmup), "--repeats", str(args.repeats), "--tolerance", str(args.tolerance)]
            proc = subprocess.run(command, env=env, cwd=ROOT, check=True, stdout=subprocess.PIPE,
                                  encoding="utf-8")
            result = json.loads(proc.stdout)
            row = result["row"]
            print(f"K={row['K']:2} M={row['M']:3} {row['algorithm']:14}  actor {row['actor_parameters']:>8,}  "
                  f"critic {row['critic_parameters']:>8,}  policy median {row['policy_median_ms']:.4f} ms", flush=True)
            measurements.append(row)
            checks.extend(result["permutations"])
    runtime = result["runtime"]
    sizes = {(r["actor_parameters"], r["critic_parameters"]) for r in measurements if r["algorithm"] == "dars"}
    passed = all(c["passed"] for c in checks) and len(sizes) == 1
    output = {"runtime": runtime, "protocol": {"batch": 1, "warmup": args.warmup, "timed_calls": args.repeats,
              "states": args.samples, "seed": args.seed, "permutations_per_axis": args.permutations,
              "tolerance": args.tolerance,
              "weights": "Seeded initialization of each registered algorithm.",
              "parameter_count": "Trainable online actor and twin-critic parameters; MADDPG includes all motion actors and the offload actor.",
              "timing": "Normalized host state to deterministic host action. Includes tensor transfers and framework overhead. "
                        "Environment transition and normalization are outside the timed region. CUDA synchronizes each call.",
              "permutation": "New-to-old ordering of every entity feature and its action. Maximum absolute errors on raw [-1,1] actor actions "
                             "and individual critic Q values with independently sampled actions."},
              "complexity": measurements, "dars_permutation_tests": checks,
              "dars_parameter_counts_constant_across_layouts": len(sizes) == 1, "passed": passed}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "model_complexity.csv", measurements)
    write_csv(args.output_dir / "permutation_errors.csv", checks)
    write_json(args.output_dir / "report.json", output)
    print(f"Permutation tests: {'PASS' if passed else 'FAIL'}. Results: {args.output_dir.resolve()}")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "model-complexity")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--layout", nargs=2, action="append", type=int, metavar=("K", "M"))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.layout = args.layout or [(2, 15), (2, 35), (4, 30)]
    if min(args.warmup, args.repeats, args.samples, args.permutations, *[n for pair in args.layout for n in pair]) < 1:
        parser.error("Counts and dimensions must be positive.")
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("Tolerance must be positive and finite.")
    if args.worker:
        print(json.dumps(benchmark_worker(args), allow_nan=False))
        return 0
    return report(args)


if __name__ == "__main__":
    raise SystemExit(main())
