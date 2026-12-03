"""Compare the trained local-demand variant to the frozen 15-user DARS/ESAC audit."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from audit_hotspot_tracking import read_config, replay, tracking_env, write_csv


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure_variant(run, source):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["DARS_RUN_CONFIG"] = str(run / "config.resolved.json")
    sys.path.insert(0, str(source))
    import torch
    import config
    from experiment import source_version
    from src.dars.agents import ALGO_REGISTRY
    from state_normalization import StateNormalization

    if source_version()["source_sha256"] != read_json(run / "run.json")["source"]["source_sha256"]:
        raise ValueError("Training source fingerprint differs from the supplied source")
    torch.set_num_threads(1)
    cfg = read_config(run)
    if cfg["agent"] != "dars_local_demand" or (config.K, config.M, config.SLOT_NUM) != (2, 15, 50):
        raise ValueError("Expected the 15-user, 2-UAV local-demand run")
    name = cfg["algorithm"]
    agent, _, _ = ALGO_REGISTRY[cfg["agent"]]()
    agent.load(run / "model.pth")
    agent.actor.eval()
    env = tracking_env(cfg["environment"])
    norm = StateNormalization()
    episodes, steps = [], []
    with torch.no_grad():
        for seed in cfg["eval_seeds"]:
            episode, rows = replay(seed, name, {name: agent}, env, norm, config, [], [])
            episodes.append(episode)
            steps.extend(rows)
    return episodes, steps


def mean(rows, field):
    values = [float(row[field]) for row in rows if row[field] != ""]
    return float(np.mean(values)) if values else None


def draw_speed(steps, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    styles = {"dars": ("DARS", "#174B8B", "-"), "esac": ("ESAC-PER-CVX", "#8C549E", "--"),
              "dars_local_demand": ("DARS + local demand", "#087E83", "-.")}
    for name, (label, color, style) in styles.items():
        slots = [[] for _ in range(50)]
        for row in steps[name]:
            slots[int(row["slot"]) - 1].append(row)
        for ax, field in zip(axes, ("green_req_mps", "distance_green_sw_m")):
            ax.plot(range(1, 51), [mean(rows, field) for rows in slots],
                    label=label, color=color, linestyle=style, linewidth=2)
    for ax, title in zip(axes, ("UAV 2 proposed speed (m/s)", "UAV 2 distance to southwest center (m)")):
        ax.axvspan(35.5, 50, color="#d9e0de", alpha=.4)
        ax.axvline(18.5, linewidth=.85, color="#777777", linestyle=":")
        ax.set(xlabel="Slot", ylabel=title, xlim=(1, 50))
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "source", "reference-audit", "out"):
        parser.add_argument("--" + key, type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--wait", action="store_true", help="Wait for this training run to finish")
    args = parser.parse_args()
    status_path = args.run / "run.json"
    status = read_json(status_path)["status"]
    while args.wait and status in ("queued", "running"):
        time.sleep(30)
        status = read_json(status_path)["status"]
    if status != "completed":
        raise RuntimeError(f"Training status: {status}")

    audit = args.reference_audit
    reference = read_json(audit / "manifest.json")
    config = read_config(args.run)
    fields = set(config) - {"algorithm", "agent"}
    paths = {key: Path(value) for key, value in zip(("dars", "esac"), reference["runs"], strict=True)}
    weights = {}
    for key, path in paths.items():
        saved = read_config(path)
        if any(saved[k] != config[k] for k in fields) or config["eval_seeds"] != reference["evaluation_seeds"]:
            raise ValueError(f"Run settings differ for {key}")
        weights[key] = checksum(path / "model.pth")
        if weights[key] != reference["sha256"][key]:
            raise ValueError(f"Reference data does not match the final {key} weights")

    names = tuple(paths)
    reference_episodes = read_rows(audit / "episodes.csv")
    reference_steps = read_rows(audit / "policy-steps.csv")
    episodes = {name: [r for r in reference_episodes if r["mode"] == name] for name in names}
    steps = {name: [r for r in reference_steps if r["mode"] == name] for name in names}
    variant = config["algorithm"]
    episodes[variant], steps[variant] = measure_variant(args.run, args.source)
    paths[variant] = args.run
    weights[variant] = checksum(args.run / "model.pth")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "variant-policy-steps.csv", steps[variant])
    paired, summary = [], []
    workloads = {}
    for name, path in paths.items():
        scores = {int(r["eval_seed"]): r for r in read_rows(path / "eval.csv")}
        if set(scores) != set(config["eval_seeds"]) or [int(e["seed"]) for e in episodes[name]] != config["eval_seeds"]:
            raise ValueError(f"Evaluation seeds differ for {name}")
        for ep in episodes[name]:
            seed, length = int(ep["seed"]), int(ep["slots"])
            key = seed, length
            if workloads.setdefault(key, ep["exogenous_sha256"]) != ep["exogenous_sha256"]:
                raise ValueError(f"Different user positions/tasks on seed {seed} for {name}")
            score = scores[seed]
            full = length == 50 and int(ep["failures"]) == 0
            paired.append(dict(algorithm=name, eval_seed=seed, official_delay_s=score["delay_s"],
                               official_reward=score["reward"], official_completed=score["completed"],
                               official_shield=score["shield_interventions"], replay_slots=length,
                               replay_completed=int(full), south_slots=ep["south_slots"],
                               replay_delay_s=ep["mean_delay_s"], south_delay_s=ep["south_delay_s"],
                               green_end_sw_m=ep["end_green_sw_m"], green_last_phase_m=ep["south_green_path_m"],
                               both_south_at_slot50=int(full and int(ep["two_south_centers"]) == 1),
                               sw_active=ep["south_sw_active"], sw_offloaded=ep["south_sw_offloading"],
                               replay_workload_sha256=ep["exogenous_sha256"]))
        group = [r for r in paired if r["algorithm"] == name]
        south_active = sum(int(r["sw_active"]) for r in group)
        summary.append(dict(algorithm=name, eval_episodes=len(group), official_delay_s=mean(group, "official_delay_s"),
                            official_reward=mean(group, "official_reward"),
                            official_completed=sum(int(r["official_completed"]) for r in group),
                            official_shield=sum(int(r["official_shield"]) for r in group),
                            both_south_at_slot50=sum(r["both_south_at_slot50"] for r in group),
                            mean_terminal_green_sw_m=mean(group, "green_end_sw_m"),
                            mean_south_delay_s=mean(group, "south_delay_s"),
                            sw_offload_fraction=(sum(int(r["sw_offloaded"]) for r in group) / south_active
                                                 if south_active else None)))
    write_csv(args.out / "paired-evaluation.csv", paired)
    write_csv(args.out / "summary.csv", summary)
    draw_speed(steps, args.out / "green-uav-comparison.png")
    from plot_phase_trajectory import render
    render(args.run)
    details = {"runs": {k: str(v) for k, v in paths.items()}, "weights_sha256": weights,
               "source": str(args.source), "reference_audit": str(audit),
               "train_seed": config["seed"], "evaluation_seeds": config["eval_seeds"],
               "actual_task_phase_slots": reference["task_phase_slots"], "motion_replay_device": "cpu"}
    (args.out / "provenance.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(args.out / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
