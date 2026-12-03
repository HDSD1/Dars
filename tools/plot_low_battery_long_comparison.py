"""Aggregate low-battery-long evaluation runs and generate comparison plots."""

import argparse
import csv
from pathlib import Path

import numpy as np


ALGORITHMS = ["dars", "esac_per_cvx", "sac_cvx", "td3_cvx", "maddpg_cvx"]
LABELS = {
    "dars": "DARS", "esac_per_cvx": "ESAC-PER", "sac_cvx": "SAC",
    "td3_cvx": "TD3", "maddpg_cvx": "MADDPG",
}
METRICS = [
    ("reward", "reward"), ("rho", "SLRR (rho)"), ("delay_s", "delay_s"),
    ("completed", "completed / survival rate"), ("survival_steps", "survival_steps"),
    ("min_battery_j", "min_battery_j"), ("min_battery_ratio", "min_battery_ratio"),
    ("hotspot_coverage", "hotspot_coverage"),
    ("energy_efficiency_mb_per_kj", "energy_efficiency_mb_per_kj"),
    ("eta_e", "eta_e"), ("decision_time_ms", "decision_time_ms"),
]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_runs(root):
    result = {}
    for eval_path in root.rglob("eval.csv"):
        run_path = eval_path.with_name("run.json")
        config_path = eval_path.with_name("config.resolved.json")
        if not run_path.is_file() or not config_path.is_file():
            continue
        import json
        run = json.loads(run_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        algorithm = config.get("algorithm")
        if (run.get("status") == "completed" and algorithm in ALGORITHMS
                and config.get("case") == "low-bat-m30" and config.get("seed") == 42):
            result[algorithm] = (eval_path.parent, config, read_csv(eval_path))
    missing = set(ALGORITHMS) - result.keys()
    if missing:
        raise RuntimeError(f"Missing completed evaluation runs: {', '.join(sorted(missing))}")
    for algorithm, (_, _, rows) in result.items():
        if len(rows) != 50:
            raise RuntimeError(f"{algorithm}: expected 50 evaluation seeds, found {len(rows)}")
    return result


def aggregate(rows):
    stats = {}
    for key, _ in METRICS:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        stats[key] = (float(values.mean()), float(values.std(ddof=1)), float(np.median(values)))
    return stats


def write_metrics(root, runs, stats):
    with (root / "comparison_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["algorithm", "n", "metric", "mean", "std", "median"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for algorithm in ALGORITHMS:
            for key, label in METRICS:
                mean, std, median = stats[algorithm][key]
                writer.writerow({"algorithm": algorithm, "n": len(runs[algorithm][2]),
                                 "metric": label, "mean": mean, "std": std, "median": median})
    lines = [
        "| Metric (mean ± SD; n=50) | " + " | ".join(LABELS[a] for a in ALGORITHMS) + " |",
        "|---|" + "---:|" * len(ALGORITHMS),
    ]
    for key, label in METRICS:
        cells = []
        for algorithm in ALGORITHMS:
            mean, std, _ = stats[algorithm][key]
            if key == "completed":
                cells.append(f"{mean * 100:.1f}% ± {std * 100:.1f}%")
            elif key == "min_battery_j":
                cells.append(f"{mean / 1000:.2f} ± {std / 1000:.2f} kJ")
            elif key == "min_battery_ratio":
                cells.append(f"{mean:.3f} ± {std:.3f}")
            else:
                cells.append(f"{mean:.4g} ± {std:.3g}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"
    (root / "comparison_table.md").write_text(table, encoding="utf-8")
    return table


def plot_battery(root, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.6), constrained_layout=True)
    palette = ["#174B8B", "#8C549E", "#C05D25", "#168272", "#B13C54"]
    for algorithm, color in zip(ALGORITHMS, palette):
        directory, _, _ = runs[algorithm]
        with np.load(directory / "traces.npz") as trace:
            battery = trace["battery_by_seed"].astype(np.float64).copy()
        survival = np.asarray([int(row["survival_steps"]) for row in runs[algorithm][2]])
        for index, steps in enumerate(survival):
            battery[index, steps + 1:, :] = np.nan
        valid_uavs = np.isfinite(battery).sum(axis=2)
        per_episode = np.divide(
            np.nansum(battery, axis=2), valid_uavs,
            out=np.full(battery.shape[:2], np.nan), where=valid_uavs > 0,
        ) / 1000.0
        valid_runs = np.isfinite(per_episode)
        counts = valid_runs.sum(axis=0)
        slots = np.arange(per_episode.shape[1])
        mean = np.divide(
            np.nansum(per_episode, axis=0), counts,
            out=np.full(per_episode.shape[1], np.nan), where=counts > 0,
        )
        squared = np.where(valid_runs, (per_episode - mean) ** 2, 0.0).sum(axis=0)
        spread = np.sqrt(np.divide(
            squared, counts - 1,
            out=np.full(per_episode.shape[1], np.nan), where=counts > 1,
        ))
        ax.plot(slots, mean, color=color, label=LABELS[algorithm], linewidth=2)
        ax.fill_between(slots, mean - spread, mean + spread, color=color, alpha=.12, linewidth=0)
    ax.set(title="Battery trajectory on unseen CCW hotspot schedule (50 seeds)",
           xlabel="Slot", ylabel="Mean battery per UAV (kJ, active eval runs)")
    ax.set_xlim(0, 80)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.25)
    ax.legend(ncol=3, frameon=False)
    fig.savefig(root / "battery_comparison.png", dpi=180)
    plt.close(fig)


def plot_survival_battery(root, runs, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
    palette = ["#174B8B", "#8C549E", "#C05D25", "#168272", "#B13C54"]
    survival = [stats[a]["completed"][0] * 100 for a in ALGORITHMS]
    survival_sd = [stats[a]["completed"][1] * 100 for a in ALGORITHMS]
    axes[0].bar(range(5), survival, yerr=survival_sd, color=palette, capsize=4)
    axes[0].set_xticks(range(5), [LABELS[a] for a in ALGORITHMS], rotation=20)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Completed episodes (%)")
    axes[0].set_title("80-slot survival")
    axes[0].grid(axis="y", alpha=.25)

    battery = [[float(row["min_battery_j"]) / 1000 for row in runs[a][2]] for a in ALGORITHMS]
    box = axes[1].boxplot(battery, tick_labels=[LABELS[a] for a in ALGORITHMS], patch_artist=True,
                          showmeans=True, meanprops={"marker": "D", "markerfacecolor": "white",
                                                    "markeredgecolor": "black", "markersize": 4})
    for patch, color in zip(box["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(.72)
    axes[1].set_ylabel("Minimum battery per episode (kJ)")
    axes[1].set_title("50-seed minimum battery")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=.25)
    fig.savefig(root / "survival_min_battery.png", dpi=180)
    plt.close(fig)


def plot_trajectories(root, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(ALGORITHMS), figsize=(19, 4.6), constrained_layout=True)
    colors = ["#D97706", "#2563EB"]
    clusters = np.asarray([[125, 375], [375, 375], [375, 125], [125, 125]], dtype=float)
    for ax, algorithm in zip(axes, ALGORITHMS):
        directory, config, _ = runs[algorithm]
        with np.load(directory / "traces.npz") as trace:
            trajectory = trace["uav"].astype(float)
            phases = trace["phase"].astype(int)
            stations = trace["wct"].astype(float)
        for phase in (0, 1):
            active = [0, 1] if phase == 0 else [0, 3]
            ax.scatter(clusters[active, 0], clusters[active, 1], marker="o", s=68,
                       facecolors="none", edgecolors=colors[phase], linewidths=1.6,
                       label=f"hot clusters phase {phase + 1}")
            indices = np.flatnonzero(phases == phase)
            if len(indices):
                lo, hi = int(indices[0]), int(indices[-1]) + 1
                for uav in range(trajectory.shape[1]):
                    ax.plot(trajectory[lo:hi + 1, uav, 0], trajectory[lo:hi + 1, uav, 1],
                            color=colors[phase], linewidth=1.8, alpha=.86,
                            linestyle="-" if uav == 0 else "--")
        ax.scatter(stations[:, 0], stations[:, 1], marker="s", s=80, c="#17823B",
                   edgecolors="black", linewidths=.6, label="WCT")
        ax.scatter(trajectory[0, :, 0], trajectory[0, :, 1], marker="^", s=35,
                   c="#222222", label="start")
        ax.scatter(trajectory[-1, :, 0], trajectory[-1, :, 1], marker="x", s=40,
                   c="#222222", label="end")
        ax.set_title(LABELS[algorithm])
        ax.set_xlim(0, 500)
        ax.set_ylim(0, 500)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Y (m)")
    for ax in axes:
        ax.set_xlabel("X (m)")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Phase trajectories, held-out CCW schedule, evaluation seed 10000")
    fig.savefig(root / "phase_trajectories.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results/low-battery-long-comparison directory")
    args = parser.parse_args()
    root = args.results.resolve()
    root.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    stats = {algorithm: aggregate(runs[algorithm][2]) for algorithm in ALGORITHMS}
    table = write_metrics(root, runs, stats)
    plot_battery(root, runs)
    plot_survival_battery(root, runs, stats)
    plot_trajectories(root, runs)
    print(table, end="")
    print("FILES=" + ", ".join(str(root / name) for name in (
        "comparison_metrics.csv", "comparison_table.md", "battery_comparison.png",
        "survival_min_battery.png", "phase_trajectories.png")))


if __name__ == "__main__":
    main()
