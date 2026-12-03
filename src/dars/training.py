"""Shared training loop used by the legacy CLI and isolated experiment workers."""

import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from config import (
    SLOT_NUM, BATCH_SIZE, WARMUP_STEPS,
    EXPLORE_NOISE_INIT, EXPLORE_NOISE_MIN, EXPLORE_DECAY,
)
from UAV_env import UAVEnv
from state_normalization import StateNormalization
from src.dars.agents import ALGO_REGISTRY
from src.dars.configuration import validation_seeds
from src.dars.evaluation import evaluate
from src.dars.records import write_json


LEGACY_RESULTS = Path(__file__).resolve().parents[2] / "results"


def _episode_seed(rng, held_out):
    seed = int(rng.integers(2**32))
    while seed in held_out:
        seed = int(rng.integers(2**32))
    return seed


def _validation_score(agent, normalizer, training_environment, seeds):
    # The shared evaluator and some policy implementations use global RNGs.
    # Validation must leave subsequent exploration and replay samples untouched.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            rows, _ = evaluate(agent, normalizer, training_environment, seeds,
                               action_fn=getattr(agent, "deterministic_action", None))
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    return tuple(float(np.mean([row[key] for row in rows])) for key in ("completed", "rho", "reward"))


def _save_model(agent, path):
    # Publish only a complete checkpoint without TemporaryDirectory's 0o700 Windows DACL.
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        agent.save(str(staged))
        digest = hashlib.sha256(staged.read_bytes()).hexdigest()
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return digest


def run_experiment(algo_name, n_episodes, seed, tag='default',
                   use_hotspot=False, disable_wct=False, *, recorder=None):
    if recorder is None:
        return _run_experiment(algo_name, n_episodes, seed, tag, use_hotspot, disable_wct)
    with recorder.training_rows() as append_row:
        return _run_experiment(algo_name, n_episodes, seed, tag, use_hotspot, disable_wct,
                               recorder=recorder, append_row=append_row)


def _run_experiment(algo_name, n_episodes, seed, tag, use_hotspot, disable_wct,
                    *, recorder=None, append_row=None):
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent, needs_training, env_kwargs = ALGO_REGISTRY[algo_name]()
    env_kwargs = dict(env_kwargs)
    if use_hotspot:
        env_kwargs['use_hotspot'] = True
    if disable_wct:
        env_kwargs['disable_wct'] = True
    snapshot = recorder.snapshot if recorder is not None else {}
    eval_seeds = snapshot.get("eval_seeds", list(range(10000, 10050)))
    val_seeds = snapshot.get("validation_seeds") or validation_seeds([seed], eval_seeds)
    test_seeds = set(eval_seeds) | set(range(10000, 10050))
    if not set(val_seeds).isdisjoint(test_seeds | {seed}):
        raise ValueError("validation seeds must be disjoint from training and test seeds")
    held_out = set(val_seeds) | test_seeds
    if recorder is not None:
        # Preserve the allocation mode supplied by the algorithm factory.
        factory_env_kwargs = env_kwargs.copy()
        env_kwargs.update(recorder.snapshot["environment"])
        episode_rng = np.random.default_rng(seed)
    env = UAVEnv(**env_kwargs)
    if recorder is not None:
        recorder.initialize(env, agent, needs_training)
    normalizer = StateNormalization()

    noise_std = EXPLORE_NOISE_INIT
    total_steps = 0
    learning_updates = 0
    if 'ppo' in algo_name:
        actual_warmup_steps = 0
    elif algo_name == 'tp_drl':
        actual_warmup_steps = min(2000, WARMUP_STEPS)
    else:
        actual_warmup_steps = WARMUP_STEPS

    ep_rewards, avg_delays, avg_rhos, ep_survival_steps = [], [], [], []
    ep_avg_q, ep_avg_td_error, ep_critic_loss = [], [], []  # 训练诊断指标
    shield_stats = {'steps': 0, 'interventions': 0, 'search_failures': 0,
                    'deadline_proposals': 0, 'env_seconds': 0.0}
    if recorder is None:
        result_dir = LEGACY_RESULTS / tag
        os.makedirs(result_dir, exist_ok=True)
    else:
        result_dir = recorder.directory
        tag = recorder.snapshot["case"]
    validation_interval = max(50, n_episodes // 20)
    best_score = None
    best_path = result_dir / ("best_model.pth" if recorder else f"{algo_name}_best_model.pth")
    selection = {
        "validation_scenario": snapshot.get("scenario"), "validation_seeds": val_seeds,
        "validation_interval": validation_interval, "validation_history": [],
        "selection_criteria": ["completed_rate", "mean_rho", "mean_reward"],
        "best_episode": None, "best_val_completed_rate": None, "best_val_rho": None,
        "best_val_reward": None, "best_model_file": None, "best_model_sha256": None,
    }
    step_lr = getattr(agent, "step_lr", None)
    t_start = time.time()

    print(f"\n{'='*58}")
    print(f"  Algorithm: {algo_name.upper()}")
    print(f"  Episodes: {n_episodes}, Seed: {seed}, Tag: {tag}")
    print(f"{'='*58}")

    for ep in range(n_episodes):
        if needs_training and step_lr is not None:
            step_lr(ep / max(1, n_episodes - 1))
        episode_seed = _episode_seed(episode_rng, held_out) if recorder is not None else None
        state = env.reset(seed=episode_seed)
        ep_updates = ep_interventions = ep_failures = 0
        if hasattr(agent, 'ou_noise'):
            agent.ou_noise.reset()

        ep_reward = 0.0
        ep_d, ep_r = [], []
        step_q_vals, step_td_errors, step_critic_losses = [], [], []

        for step in range(SLOT_NUM):
            s_norm = normalizer.normalize(state)

            if needs_training and total_steps < actual_warmup_steps:
                action = np.random.uniform(-1, 1, env.action_dim)
            else:
                action = agent.select_action(s_norm, noise_std=noise_std, use_ou=True)

            step_start = time.perf_counter()
            next_state, reward, done, info = env.step(action)
            shield_stats['env_seconds'] += time.perf_counter() - step_start
            shield_stats['steps'] += 1
            shield_stats['interventions'] += int(info.get('shield_intervened', False))
            shield_stats['search_failures'] += int(
                info.get('shield_status') == 'no_feasible_candidate_found')
            shield_stats['deadline_proposals'] += int(
                info.get('shield_original_failure') == 'edge_deadline')
            ep_interventions += int(info.get('shield_intervened', False))
            ep_failures += int(info.get('shield_status') == 'no_feasible_candidate_found')
            s_next_norm = normalizer.normalize(next_state)

            if needs_training:
                agent.store(s_norm, action, reward, s_next_norm, done)
                if total_steps >= actual_warmup_steps and agent.buffer.ready(BATCH_SIZE):
                    learn_info = agent.learn()
                    ep_updates += 1
                    if isinstance(learn_info, dict):
                        step_q_vals.append(learn_info.get('avg_q', 0.0))
                        step_td_errors.append(learn_info.get('avg_td_error', 0.0))
                        step_critic_losses.append(learn_info.get('critic_loss', 0.0))

            state = next_state
            ep_reward += reward
            ep_d.append(info['delay_active_mean'])  # 活跃用户平均时延
            ep_r.append(info['rho_mean'])  # 只对 active 用户的 ρ 均值
            total_steps += 1

            if done:
                break

        # ★ PPO: episode 结束时 flush buffer (处理非 done 终止的 episode)
        if 'ppo' in algo_name and needs_training:
            if hasattr(agent, 'episode_buffer'):
                agent.episode_buffer.finish_episode_if_needed()
            # PPO 在 episode 边界学习 (on-policy)
            if agent.buffer.ready(0):
                learn_info = agent.learn()
                if learn_info is not None:
                    ep_updates += 1
                    step_q_vals.append(learn_info['avg_q'])
                    step_td_errors.append(learn_info['avg_td_error'])
                    step_critic_losses.append(learn_info['critic_loss'])

        if needs_training and total_steps >= actual_warmup_steps:
            noise_std = max(EXPLORE_NOISE_MIN, noise_std * EXPLORE_DECAY)

        ep_rewards.append(ep_reward)
        avg_delays.append(np.mean(ep_d))
        avg_rhos.append(np.mean(ep_r))
        ep_survival_steps.append(step + 1)
        # 记录诊断指标 (episode 内平均)
        ep_avg_q.append(np.mean(step_q_vals) if step_q_vals else 0.0)
        ep_avg_td_error.append(np.mean(step_td_errors) if step_td_errors else 0.0)
        ep_critic_loss.append(np.mean(step_critic_losses) if step_critic_losses else 0.0)

        learning_updates += ep_updates
        if append_row is not None:
            append_row({
                "episode": ep + 1, "env_steps": total_steps, "reward": ep_reward,
                "delay_s": avg_delays[-1], "rho": avg_rhos[-1], "survival_steps": step + 1,
                "learning_updates": ep_updates, "shield_interventions": ep_interventions,
                "shield_failures": ep_failures, "avg_q": ep_avg_q[-1] if step_q_vals else "",
                "avg_td_error": ep_avg_td_error[-1] if step_td_errors else "",
                "critic_loss": ep_critic_loss[-1] if step_critic_losses else "",
            })
            if needs_training and (ep + 1) % 250 == 0:
                agent.save(str(recorder.directory / "checkpoint.pth"))

        episode = ep + 1
        if needs_training and learning_updates and total_steps > actual_warmup_steps and (
                episode % validation_interval == 0 or episode == n_episodes):
            score = _validation_score(agent, normalizer, env_kwargs, val_seeds)
            completed_rate, rho, reward = score
            selection["validation_history"].append({
                "episode": episode, "completed_rate": completed_rate, "mean_rho": rho, "mean_reward": reward,
            })
            if best_score is None or score > best_score:
                digest = _save_model(agent, best_path)
                best_score = score
                selection.update(best_episode=episode, best_val_completed_rate=completed_rate,
                                 best_val_rho=rho, best_val_reward=reward,
                                 best_model_file=best_path.name, best_model_sha256=digest)
            if recorder is not None:
                recorder.set_state("running", **selection)

        if (ep + 1) % min(50, max(1, n_episodes // 10)) == 0 or ep == 0:
            r50 = np.mean(ep_rewards[-50:]) if len(ep_rewards) >= 50 else np.mean(ep_rewards)
            rho50 = np.mean(avg_rhos[-50:]) if len(avg_rhos) >= 50 else np.mean(avg_rhos)
            surv50 = np.mean(ep_survival_steps[-50:]) if len(ep_survival_steps) >= 50 else np.mean(ep_survival_steps)
            elapsed = time.time() - t_start
            print(f"  [{algo_name}] Ep {ep+1:5d}/{n_episodes} | "
                  f"R_50: {r50:.2f} | ρ_50: {rho50:.3f} | Surv_50: {surv50:.1f} | "
                  f"Time: {elapsed:.0f}s")
            if recorder is None:
                progress = dict(shield_stats, episode=ep + 1, episodes=n_episodes,
                                seed=seed, elapsed_seconds=elapsed,
                                recent_reward=float(r50), recent_rho=float(rho50))
                with open(os.path.join(result_dir, f'{algo_name}_progress.json'),
                          'w', encoding='utf-8') as handle:
                    json.dump(progress, handle, indent=2)
                np.savez(os.path.join(result_dir, f'{algo_name}_progress.npz'),
                         ep_reward=ep_rewards, avg_delay=avg_delays,
                         avg_rho=avg_rhos, survival_steps=ep_survival_steps)
                if needs_training and (ep + 1) % 250 == 0:
                    agent.save(os.path.join(result_dir, f'{algo_name}_checkpoint.pth'))

    total_time = time.time() - t_start
    print(f"  [{algo_name}] Done! {total_time:.0f}s ({total_time/60:.1f}min)")
    if recorder is not None:
        if needs_training:
            last_model = result_dir / "last_model.pth"
            last_digest = _save_model(agent, last_model)
            selected_model = best_path if best_path.is_file() else last_model
            selected_episode = selection["best_episode"] or n_episodes
            # Every trainable method is evaluated from its held-out-validation
            # winner. Keep the final training weights independently for audit.
            agent.load(str(selected_model))
            model = result_dir / "model.pth"
            digest = _save_model(agent, model)
            provenance = {
                "eval_model_file": model.name, "eval_model_sha256": digest,
                "eval_model_episode": selected_episode,
                "last_model_file": last_model.name, "last_model_sha256": last_digest,
                "best_model_file": selection["best_model_file"],
                "best_model_sha256": selection["best_model_sha256"],
            }
            recorder.snapshot.update(provenance)
            write_json(recorder.snapshot_path, recorder.snapshot)
            recorder.set_state("running", **(selection | provenance))
        eval_env_kwargs = factory_env_kwargs | snapshot.get("eval_environment", snapshot["environment"])
        print(f"  [{algo_name}] Evaluating {len(eval_seeds)} episodes...")
        rows, trace = evaluate(agent, normalizer, eval_env_kwargs, eval_seeds)
        recorder.save_evaluation(rows, trace)
        return {"learning_updates": learning_updates}


    # ★ 确定性评估 (关闭噪声, 验证真正收敛)
    N_EVAL = 50
    eval_rewards, eval_rhos, eval_survs = [], [], []
    if needs_training:
        print(f"  [{algo_name}] Running {N_EVAL} deterministic eval episodes...")
        eval_env = UAVEnv(**env_kwargs)
        for eval_ep in range(N_EVAL):
            state = eval_env.reset()
            ep_reward = 0.0
            ep_r = []
            for step in range(SLOT_NUM):
                s_norm = normalizer.normalize(state)
                action = agent.select_action(s_norm, noise_std=0.0)  # ★ 无噪声
                next_state, reward, done, info = eval_env.step(action)
                state = next_state
                ep_reward += reward
                ep_r.append(info['rho_mean'])
                if done:
                    break
            eval_rewards.append(ep_reward)
            eval_rhos.append(np.mean(ep_r))
            eval_survs.append(step + 1)
        print(f"  [{algo_name}] Eval: R={np.mean(eval_rewards):.2f}±{np.std(eval_rewards):.2f} | "
              f"ρ={np.mean(eval_rhos):.4f}±{np.std(eval_rhos):.4f} | "
              f"Surv={np.mean(eval_survs):.1f}±{np.std(eval_survs):.1f}")

    # 保存结果 → results/<tag>/<algo>.npz
    result_dir = LEGACY_RESULTS / tag
    os.makedirs(result_dir, exist_ok=True)

    save_name = f"{algo_name}.npz"
    save_path = os.path.join(result_dir, save_name)
    # 提取最后一次 Episode 的各类日志（为了画图）
    last_trajectory = np.array(env.trajectory_log)  # shape: (SLOT_NUM, K, 2)
    last_battery = np.array(env.battery_log)
    np.savez(save_path,
             algo=algo_name,
             ep_reward=np.array(ep_rewards),
             avg_delay=np.array(avg_delays),
             avg_rho=np.array(avg_rhos),
             survival_steps=np.array(ep_survival_steps),
             avg_q=np.array(ep_avg_q),
             avg_td_error=np.array(ep_avg_td_error),
             critic_loss=np.array(ep_critic_loss),
             eval_reward=np.array(eval_rewards) if eval_rewards else np.array([]),
             eval_rho=np.array(eval_rhos) if eval_rhos else np.array([]),
             eval_surv=np.array(eval_survs) if eval_survs else np.array([]),
             last_trajectory=last_trajectory,
             last_battery=last_battery,
             total_time=total_time,
             n_episodes=n_episodes,
             best_episode=selection["best_episode"] or 0,
             best_val_rho=selection["best_val_rho"] if best_score else np.nan,
             validation_seeds=val_seeds,
             seed=seed)
    print(f"  Saved: {save_path}")

    # 保存模型
    if needs_training:
        model_path = os.path.join(result_dir, f"{algo_name}.pth")
        agent.save(model_path)
        print(f"  Model: {model_path}")

    return {
        'algo': algo_name,
        'ep_rewards': np.array(ep_rewards),
        'avg_delays': np.array(avg_delays),
        'avg_rhos': np.array(avg_rhos),
        'total_time': total_time,
    }
