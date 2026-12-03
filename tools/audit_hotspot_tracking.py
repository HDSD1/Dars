"""Replay two frozen policies and isolate UAV 2 motion in the three-phase sweep."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


NORTH_IDS = np.array([0, 4, 8, 1, 5, 9, 13])
SOUTH_IDS = np.array([3, 7, 11, 2, 6, 10, 14])


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dars-run", "esac-run", "esac-model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dars-model", type=Path, help="Defaults to the final model in --dars-run")
    parser.add_argument("--seed-count", type=int)
    return parser.parse_args()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_config(run):
    return json.loads((run / "config.resolved.json").read_text(encoding="utf-8"))


def green_motion(action, vmax):
    speed = (float(action[5]) + 1.0) * vmax / 2.0
    angle = np.arctan2(float(action[4]), float(action[3]))
    return speed, np.array([np.cos(angle), np.sin(angle)]) * speed


def aim_at_southwest(env, vmax, fly_time):
    delta = env.cluster_centers[3] - env.loc_uav[1]
    distance = np.linalg.norm(delta)
    heading = delta / max(distance, 1e-12)
    speed = min(distance / fly_time, vmax)
    return [*heading, 2.0 * speed / vmax - 1.0]


def observation_probes(state, env, normalizer, policies, cfg):
    # North and south each have exactly seven tasks of the same size. Select matched
    # cluster counts (three western, four eastern); all remaining observations stay fixed.
    task_start = 3 * cfg.K + 2 * cfg.M
    versions = {}
    for name, ids in (("north", NORTH_IDS), ("south", SOUTH_IDS)):
        modified = state.copy()
        modified[task_start:task_start + 2 * cfg.M] = 0
        modified[task_start + ids] = (cfg.TASK_MIN + cfg.TASK_MAX) // 2
        modified[task_start + cfg.M + ids] = 1
        versions[name] = modified
    for name, step in (("early", 8), ("late", 41)):
        versions[name] = state.copy()
        versions[name][-1] = step / env.slot_num
    rows = []
    for name, policy in policies.items():
        actions = {key: policy.select_action(normalizer.normalize(v), noise_std=0.0)
                   for key, v in versions.items()}
        for title, first, second in (("tasks_south_minus_north", "north", "south"),
                                     ("late_minus_early_clock", "early", "late")):
            v1, vec1 = green_motion(actions[first], cfg.V_MAX)
            v2, vec2 = green_motion(actions[second], cfg.V_MAX)
            rows.append(dict(actor=name, probe=title, speed_delta=v2 - v1,
                             southward_speed_delta=vec1[1] - vec2[1],
                             vector_delta=float(np.linalg.norm(vec2 - vec1))))
    return rows


def critic_probes(norm, base, alternate, southwest, policies):
    """Both fitted critics rank the same joint proposals on an on-policy DARS state."""
    import torch

    candidates = np.stack([base, base, base, base])
    candidates[1, 3:6] = alternate[3:6]
    candidates[2, 3:6] = southwest
    candidates[3, 5] = -1.0
    states = torch.tensor(np.repeat(norm[None, :], len(candidates), axis=0), dtype=torch.float32)
    actions = torch.tensor(candidates, dtype=torch.float32)
    rows = []
    with torch.no_grad():
        for name, policy in policies.items():
            q1, q2 = policy.critic(states, actions)
            values = torch.minimum(q1, q2).squeeze(1)
            for i, variant in enumerate(("dars", "esac_green", "aim_sw", "speed_zero")):
                rows.append(dict(critic=name, variant=variant, q1=q1[i].item(), q2=q2[i].item(),
                                 qmin_delta_vs_dars=(values[i] - values[0]).item()))
    return rows


def both_centers(distances, radius):
    return min(max(distances[0, 0], distances[1, 1]),
               max(distances[0, 1], distances[1, 0])) <= radius


def tracking_env(settings):
    from UAV_env import UAVEnv

    class AuditEnv(UAVEnv):
        def _generate_tasks(self):
            super()._generate_tasks()
            self.sampled_task_phase = self._get_current_phase()

    return AuditEnv(**settings)


def replay(seed, mode, policies, env, normalizer, cfg, probes, rankings):
    state = env.reset(seed=seed)
    exogenous = hashlib.sha256()
    rows = []
    pure = mode in policies
    parent = mode if pure else mode.split("_", 1)[0]
    for slot in range(1, env.slot_num + 1):
        for values in (env.loc_ue, env.active_mask, env.task_list):
            exogenous.update(values.tobytes())
        phase = env.sampled_task_phase
        if phase == 2 and mode in ("dars_tasks_north", "esac_tasks_north"):
            # Move the actual sampled work between seven north/south user pairs,
            # preserving the random stream, all positions, active count and exact sizes.
            for values in (env.active_mask, env.task_list):
                values[NORTH_IDS], values[SOUTH_IDS] = values[SOUTH_IDS], values[NORTH_IDS]
            state = env._get_obs()
        norm = normalizer.normalize(state)
        action = policies[parent].select_action(norm, noise_std=0.0).copy()
        green_sw = aim_at_southwest(env, cfg.V_MAX, cfg.T_FLY)
        swap_feasible = sw_feasible = ""
        alternate = None
        if phase >= 1 and mode in ("dars", "dars_esac_heading", "dars_esac_speed",
                                   "dars_esac_motion", "esac_dars_motion", "dars_one_step_esac"):
            donor = "dars" if parent == "esac" else "esac"
            alternate = policies[donor].select_action(norm, noise_std=0.0)
        if mode == "dars" and phase >= 1:
            candidate = action.copy()
            candidate[3:6] = alternate[3:6]
            swap_feasible = int(env._step_candidate(candidate, evaluate_only=True)["feasible"])
            candidate[3:6] = green_sw
            sw_feasible = int(env._step_candidate(candidate, evaluate_only=True)["feasible"])
        if mode == "dars" and slot in (19, 35, 36, 42, 48):
            probes.extend(dict(seed=seed, slot=slot, **p) for p in
                          observation_probes(state, env, normalizer, policies, cfg))
            rankings.extend(dict(seed=seed, slot=slot, **rating)
                            for rating in critic_probes(norm, action, alternate, green_sw, policies))
        if phase >= 1 and mode in ("dars_esac_heading", "dars_esac_motion", "esac_dars_motion"):
            action[3:5] = alternate[3:5]
        if phase >= 1 and mode in ("dars_esac_speed", "dars_esac_motion", "esac_dars_motion"):
            action[5] = alternate[5]
        if phase == 2 and mode == "dars_southwest":
            action[3:6] = green_sw
        if slot == 36 and mode == "dars_one_step_southwest":
            action[3:6] = green_sw
        if slot == 36 and mode == "dars_one_step_esac":
            action[3:6] = alternate[3:6]
        loc_before = env.loc_uav.copy()
        active_sw = env.active_mask & (env.user_cluster_ids == 3)
        active_north = env.active_mask & (env.user_cluster_ids < 2)
        state, reward, done, info = env.step(action)
        applied = info["executed_action"]
        active_served = np.zeros(cfg.M, dtype=bool)
        if applied is not None:
            active_served = ((info["association"] >= 0)
                             & ((applied[3 * cfg.K:] + 1.0) / 2 > 1e-10))
        v, vec = green_motion(action, cfg.V_MAX)
        v_exec = green_motion(applied, cfg.V_MAX)[0] if applied is not None else 0.0
        dist = np.linalg.norm(env.loc_uav - loc_before, axis=1)
        to_south = np.linalg.norm(env.loc_uav[:, None, :] - env.cluster_centers[[2, 3]], axis=-1)
        to_north = np.linalg.norm(env.loc_uav[:, None, :] - env.cluster_centers[[0, 1]], axis=-1)
        row = dict(mode=mode, seed=seed, slot=slot, task_phase=phase + 1,
                   blue_x=env.loc_uav[0, 0], blue_y=env.loc_uav[0, 1],
                   green_x=env.loc_uav[1, 0], green_y=env.loc_uav[1, 1],
                   blue_path_m=dist[0], green_path_m=dist[1],
                   green_heading_x_raw=action[3], green_heading_y_raw=action[4],
                   green_speed_raw=action[5], green_req_mps=v, green_exec_mps=v_exec,
                   green_req_south_mps=-vec[1],
                   green_exec_x_raw=applied[3] if applied is not None else "",
                   green_exec_y_raw=applied[4] if applied is not None else "",
                   green_exec_speed_raw=applied[5] if applied is not None else "",
                   green_battery_j=env.e_battery_uav[1], green_charge_j=info["energy_in"][1],
                   distance_green_sw_m=to_south[1, 1], distance_green_nw_m=to_north[1, 0],
                   two_south_centers=int(both_centers(to_south, cfg.R_COV)),
                   two_north_centers=int(both_centers(to_north, cfg.R_COV)),
                   sw_active=int(active_sw.sum()), sw_offloading=int((active_sw & active_served).sum()),
                   north_active=int(active_north.sum()), north_offloading=int((active_north & active_served).sum()),
                   delay_s=info["delay_active_mean"], reward=reward,
                   shield=int(info["shield_intervened"]), failure=int(applied is None),
                   green_edited=int(applied is not None and not np.array_equal(applied[3:6], action[3:6])),
                   shield_reason=info["shield_original_failure"] or "",
                   other_green_feasible=swap_feasible, aim_sw_feasible=sw_feasible)
        rows.append(row)
        if done:
            break
    last = rows[-1]
    southern = [r for r in rows if r["task_phase"] == 3]
    def total(key, subset):
        return sum(r[key] for r in subset)
    episode = dict(mode=mode, seed=seed, slots=len(rows), exogenous_sha256=exogenous.hexdigest(),
                   end_green_x=last["green_x"], end_green_y=last["green_y"],
                   end_green_sw_m=last["distance_green_sw_m"], two_south_centers=last["two_south_centers"],
                   end_green_nw_m=last["distance_green_nw_m"], two_north_centers=last["two_north_centers"],
                   south_slots=len(southern), south_green_path_m=total("green_path_m", southern),
                   south_sw_active=total("sw_active", southern), south_sw_offloading=total("sw_offloading", southern),
                   late_north_active=total("north_active", southern),
                   late_north_offloading=total("north_offloading", southern),
                   south_delay_s=(total("delay_s", southern) / len(southern) if southern else ""),
                   south_discounted_return=sum(cfg.GAMMA ** t * r["reward"] for t, r in enumerate(southern)),
                   mean_delay_s=total("delay_s", rows) / len(rows), reward=total("reward", rows),
                   shield=total("shield", rows), green_edited=total("green_edited", rows),
                   failures=total("failure", rows),
                   terminal_proposal_failure=last["shield_reason"] if last["failure"] else "")
    return episode, rows if pure else []


def main():
    args = arguments()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["DARS_RUN_CONFIG"] = str((args.dars_run / "config.resolved.json").resolve())
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    import config as cfg
    from DARS import PERSACAgent
    from esac_per_agent import ESACPERAgent
    from state_normalization import StateNormalization

    torch.set_num_threads(1)
    first, second = (read_config(run) for run in (args.dars_run, args.esac_run))
    if (first["algorithm"], second["algorithm"]) != ("dars", "esac_per_cvx"):
        raise ValueError("Expected DARS and ESAC-PER-CVX run directories, in that order")
    sources = [json.loads((run / "run.json").read_text(encoding="utf-8"))["source"]
               for run in (args.dars_run, args.esac_run)]
    if sources[0] != sources[1]:
        raise ValueError("Different source snapshots for the two models")
    if {k: v for k, v in first.items() if k not in ("algorithm", "agent")} != {
        k: v for k, v in second.items() if k not in ("algorithm", "agent")
    }:
        raise ValueError("The paired runs have different settings")
    if (cfg.K, cfg.M, cfg.SLOT_NUM) != (2, 15, 50):
        raise ValueError("This audit is designed for the 2-UAV, 15-user, 50-slot case")
    paths = {"dars": args.dars_model or args.dars_run / "model.pth", "esac": args.esac_model}
    policies = {"dars": PERSACAgent(), "esac": ESACPERAgent()}
    model_hashes = {}
    for name, path in paths.items():
        policies[name].load(path)
        policies[name].actor.eval()
        policies[name].critic.eval()
        model_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    modes = [*policies, "dars_esac_heading", "dars_esac_speed", "dars_esac_motion",
             "esac_dars_motion", "dars_southwest", "dars_one_step_southwest", "dars_one_step_esac",
             "dars_tasks_north", "esac_tasks_north"]
    if args.seed_count is not None and not 1 <= args.seed_count <= len(first["eval_seeds"]):
        raise ValueError("--seed-count must be in the recorded evaluation seed range")
    seeds = first["eval_seeds"][:args.seed_count]
    episodes, steps, probes, rankings = [], [], [], []
    normalizer = StateNormalization()
    env = tracking_env(first["environment"])
    for index, seed in enumerate(seeds):
        matched = {}
        for mode in modes:
            ep, rows = replay(seed, mode, policies, env, normalizer, cfg, probes, rankings)
            episodes.append(ep)
            steps.extend(rows)
            digest = matched.setdefault(ep["slots"], ep["exogenous_sha256"])
            assert ep["exogenous_sha256"] == digest, (seed, mode)
        if index == 0 or (index + 1) % 10 == 0:
            print(f"{index + 1}/{len(seeds)} paired seeds", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "episodes.csv", episodes)
    write_csv(args.out / "policy-steps.csv", steps)
    write_csv(args.out / "observation-probes.csv", probes)
    write_csv(args.out / "critic-probes.csv", rankings)
    phase_slots = []
    for phase in range(1, 4):
        slots = [r["slot"] for r in steps if r["mode"] == "dars" and r["task_phase"] == phase]
        phase_slots.append([min(slots), max(slots)])
    manifest = dict(source=str(args.source.resolve()), source_identity=sources[0],
                    runs=[str(args.dars_run.resolve()), str(args.esac_run.resolve())],
                    models={k: str(v.resolve()) for k, v in paths.items()}, sha256=model_hashes,
                    evaluation_seeds=seeds, device="cpu", task_phase_slots=phase_slots,
                    settings=first["environment"], modes=modes,
                    workload_hash="Native positions, task flags and bits before any controlled reassignment")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
