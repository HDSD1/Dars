"""Evaluate every policy on the same seeded scenario episodes."""

import random

import numpy as np

from UAV_env import UAVEnv


def evaluate(agent, normalizer, environment, seeds):
    rows = []
    trace = None
    env = UAVEnv(**environment)
    capture_attention = getattr(agent, "attention_weights", None)
    for i, seed in enumerate(seeds):
        random.seed(seed)
        np.random.seed(seed)
        state = env.reset(seed=seed)
        tracking = i == 0
        if tracking:
            trace = {
                "eval_seed": seed,
                "uav": [env.loc_uav.copy()],
                "users": [env.loc_ue.copy()],
                "battery": [env.e_battery_uav.copy()],
                "wct": env.wct_positions.copy(),
                "phase": [],
                "association": [],
                "attention_steps": [],
                "attention_scores": [],
            }
        third = env.slot_num / 3
        snapshots = {min(int(third * fraction), env.slot_num - 1) for fraction in (0.5, 1.5, 2.5)}
        reward_sum = 0.0
        delays, rhos = [], []
        interventions = failures = 0
        done = False
        for step in range(env.slot_num):
            norm_state = normalizer.normalize(state)
            if tracking and step in snapshots and capture_attention:
                weights = capture_attention(norm_state)
                if weights is not None:
                    trace["attention_steps"].append(step)
                    trace["attention_scores"].append(weights.mean(axis=(0, 1)))
            action = agent.select_action(norm_state, noise_std=0.0)
            phase = env._get_current_phase() if env.use_hotspot else 0
            state, reward, done, info = env.step(action)
            reward_sum += reward
            delays.append(info["delay_active_mean"])
            rhos.append(info["rho_mean"])
            interventions += int(info.get("shield_intervened", False))
            failures += int(info.get("shield_status") == "no_feasible_candidate_found")
            if tracking:
                trace["uav"].append(env.loc_uav.copy())
                trace["users"].append(env.loc_ue.copy())
                trace["battery"].append(env.e_battery_uav.copy())
                trace["phase"].append(phase)
                trace["association"].append(info.get("association", np.full(len(env.loc_ue), -1)))
            if done:
                break
        rows.append({
            "eval_seed": seed, "reward": reward_sum,
            "delay_s": float(np.mean(delays)), "rho": float(np.mean(rhos)),
            "survival_steps": step + 1, "completed": int(env.current_step == env.slot_num and failures == 0),
            "shield_interventions": interventions, "shield_failures": failures,
        })
    return rows, trace
