"""Evaluate every policy on the same seeded scenario episodes."""

from functools import partial
import random
import time

import numpy as np

from config import E_BATTERY_INIT
from UAV_env import UAVEnv


def evaluate(agent, normalizer, environment, seeds, *, action_fn=None):
    rows = []
    trace = None
    battery_by_seed = []
    env = UAVEnv(**environment)
    if action_fn is None:
        action_fn = partial(agent.select_action, noise_std=0.0)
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
        snapshots = env.phase_snapshot_steps() if tracking and capture_attention else set()
        reward_sum = 0.0
        delays, rhos = [], []
        interventions = failures = 0
        active_hotspots = served_hotspots = 0
        energy_out_j = energy_in_j = offloaded_bits = decision_seconds = 0.0
        min_battery_j = float(np.min(env.e_battery_uav))
        battery_episode = [env.e_battery_uav.copy()]
        done = False
        for step in range(env.slot_num):
            norm_state = normalizer.normalize(state)
            if tracking and step in snapshots and capture_attention:
                weights = capture_attention(norm_state)
                if weights is not None:
                    trace["attention_steps"].append(step)
                    trace["attention_scores"].append(weights.mean(axis=(0, 1)))
            decision_start = time.perf_counter()
            action = action_fn(norm_state)
            decision_seconds += time.perf_counter() - decision_start
            phase = env._get_current_phase() if env.use_hotspot else 0
            state, reward, done, info = env.step(action)
            min_battery_j = min(min_battery_j, float(np.min(info["battery_start"])),
                                float(np.min(info["battery_postflight"])), float(np.min(env.e_battery_uav)))
            battery_episode.append(env.e_battery_uav.copy())
            reward_sum += reward
            delays.append(info["delay_active_mean"])
            rhos.append(info["rho_mean"])
            interventions += int(info.get("shield_intervened", False))
            failures += int(info.get("shield_status") == "no_feasible_candidate_found")
            hot = info["active_hotspot_mask"]
            bits = info["offloaded_bits"]
            active_hotspots += np.count_nonzero(hot)
            served_hotspots += np.count_nonzero(hot & (info["association"] >= 0) & (bits > 0))
            offloaded_bits += float(bits.sum())
            energy_out_j += float(np.sum(info["energy_out"]))
            energy_in_j += float(np.sum(info["energy_in"]))
            if tracking:
                trace["uav"].append(env.loc_uav.copy())
                trace["users"].append(env.loc_ue.copy())
                trace["battery"].append(env.e_battery_uav.copy())
                trace["phase"].append(phase)
                trace["association"].append(info.get("association", np.full(len(env.loc_ue), -1)))
            if done:
                break
        # Keep one aligned battery curve per evaluation seed. If an episode
        # terminates early, extend its terminal charge to the common horizon.
        battery_curve = np.empty((env.slot_num + 1, len(env.e_battery_uav)), dtype=np.float64)
        observed = min(len(battery_episode), env.slot_num + 1)
        battery_curve[:observed] = battery_episode[:observed]
        if observed < env.slot_num + 1:
            battery_curve[observed:] = battery_curve[observed - 1]
        battery_by_seed.append(battery_curve)
        rows.append({
            "eval_seed": seed, "reward": reward_sum,
            "delay_s": float(np.mean(delays)), "rho": float(np.mean(rhos)),
            "survival_steps": step + 1, "completed": int(env.current_step == env.slot_num and failures == 0),
            "shield_interventions": interventions, "shield_failures": failures,
            "hotspot_coverage": served_hotspots / active_hotspots if active_hotspots else 0.0,
            "energy_efficiency_mb_per_kj": offloaded_bits / energy_out_j / 1000.0 if energy_out_j else 0.0,
            "eta_e": energy_in_j / energy_out_j if energy_out_j else 0.0,
            "decision_time_ms": decision_seconds * 1000.0 / (step + 1),
            "min_battery_j": min_battery_j, "min_battery_ratio": min_battery_j / E_BATTERY_INIT,
        })
    if trace is not None:
        trace["battery_by_seed"] = np.stack(battery_by_seed)
        trace["battery_eval_seeds"] = np.asarray(seeds, dtype=np.int64)
    return rows, trace
