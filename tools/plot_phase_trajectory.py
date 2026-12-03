"""Plot the recorded hotspot phases of a single saved evaluation episode."""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D


UAV_COLORS = ("#205DA3", "#008073", "#A34973", "#6950A5")
UAV_LINES = ("-", "--", "-.", ":")
HOT = "#C17A25"
COLD = "#9AA7B6"
INK = "#233447"


def load_scene(run, config, seed):
    """Read cluster membership and hotspot rotation from the matching environment."""
    revision = json.loads((run / "run.json").read_text(encoding="utf-8"))["source"]["git_commit"]
    batch = next(parent for parent in run.parents if (parent / "experiment.json").is_file())
    saved_source = batch.parent / "_sources" / str(revision)[:7]
    source = saved_source if saved_source.is_dir() else Path(__file__).resolve().parents[1]
    os.environ["DARS_RUN_CONFIG"] = str(run / "config.resolved.json")
    sys.path.insert(0, str(source))
    from UAV_env import UAVEnv

    scene = UAVEnv(**config.get("eval_environment", config["environment"]))
    scene.reset(seed=seed)
    return scene


def draw_route(ax, points, color, line):
    ax.plot(*points.T, color=color, lw=2.1, ls=line, solid_capstyle="round", zorder=4)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if len(lengths) and lengths.max() >= 12:
        # Place the arrow on a real flight segment, avoiding clusters of tiny movements.
        candidates = np.flatnonzero(lengths >= 12)
        midpoints = np.cumsum(lengths) - lengths / 2
        idx = candidates[np.argmin(abs(midpoints[candidates] - .47 * lengths.sum()))]
        ax.annotate("", xy=points[idx + 1], xytext=points[idx], zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                    mutation_scale=12, shrinkA=0, shrinkB=0))
    ax.plot(*points[0], "o", ms=8.8, mfc="none", mec=color, mew=1.8, zorder=6)
    ax.plot(*points[-1], "^", ms=6.2, mfc=color, mec="white", mew=.65, zorder=7)
    return lengths.sum()


def render(run, checkpoint=None):
    config = json.loads((run / "config.resolved.json").read_text(encoding="utf-8"))
    params = config["parameters"]
    evaluation = run if checkpoint is None else checkpoint
    training_label = f"训练 {config['episodes']:,} 回合"
    if checkpoint is not None:
        snapshot = json.loads((checkpoint / "summary.json").read_text(encoding="utf-8"))
        run_state = json.loads((run / "run.json").read_text(encoding="utf-8"))
        if snapshot["run_id"] != run_state["run_id"]:
            raise ValueError("Checkpoint evaluation belongs to a different training run")
        training_label = f"第 {snapshot['checkpoint_episode']:,} 回合检查点"
    with np.load(evaluation / "traces.npz", allow_pickle=False) as trace:
        uav, users, phase = trace["uav"], trace["users"], trace["phase"]
        stations, seed = trace["wct"], int(trace["eval_seed"])
    if not len(phase) or len(uav) != len(phase) + 1 or len(users) != len(uav):
        raise ValueError("Expected a starting position and one position per recorded slot")
    scene = load_scene(run, config, seed)
    if not np.array_equal(scene.loc_ue, users[0]):
        raise ValueError("Saved user positions differ from the seeded source environment")
    bounds = np.r_[0, np.flatnonzero(np.diff(phase)) + 1, len(phase)]
    spans = list(zip(bounds[:-1], bounds[1:]))
    n_uav = uav.shape[1]
    width, height = params["GROUND_LENGTH"], params["GROUND_WIDTH"]
    installed = set(font_manager.get_font_names())
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei"):
        if family in installed:
            plt.rcParams["font.family"] = family
            break
    plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": False})

    fig, panels = plt.subplots(1, len(spans), figsize=(max(7.8, 4.05 * len(spans) + .75), 6.1),
                               sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.055, right=.986, top=.802, bottom=.235, wspace=.115)
    name = config["algorithm"].upper().replace("_", "-")
    fig.text(.056, .945, f"{name} 的分阶段飞行轨迹", fontsize=20, weight="bold", color=INK)
    fig.text(.057, .886, f"{params['M']} 名地面用户   ·   {n_uav} 架无人机   ·   "
             f"{training_label}，种子 {config['seed']}   ·   评估种子 {seed}",
             fontsize=10, color="#536579")

    sample_slots = []
    for ax, (start, stop) in zip(panels[0], spans):
        phase_id = int(phase[start])
        # users[t] is the state at the start of slot t+1. uav[stop] is its closing boundary.
        mid = (start + stop - 1) // 2
        sample_slots.append(str(mid + 1))
        hot_ids = scene._hotspot_phases[phase_id] if scene.use_hotspot else []
        mask = np.isin(scene.user_cluster_ids, hot_ids)
        ax.set(xlim=(0, width), ylim=(0, height), aspect="equal", xlabel="x (m)")
        ax.tick_params(length=3, labelsize=8, colors="#536579")
        for spine in ax.spines.values():
            spine.set_color("#A7B5C1")
        ax.grid(color="#E5EAEE", lw=.6)
        ax.set_axisbelow(True)
        ax.text(0, 1.042, f"阶段 {phase_id + 1}　时隙 {start + 1}–{stop}",
                transform=ax.transAxes, ha="left", fontsize=11.5, weight="bold", color=INK)
        if hot_ids:
            hot_label = "设定热簇 " + "、".join(f"C{i}" for i in hot_ids)
            ax.text(1, 1.045, hot_label, transform=ax.transAxes, ha="right",
                    fontsize=9, color="#925818")
        for is_hot, tint in ((False, COLD), (True, HOT)):
            subset = users[mid, mask == is_hot]
            ax.scatter(*subset.T, s=24, c=tint, edgecolors="white", linewidths=.5, zorder=2)
        if not scene.disable_wct:
            ax.scatter(*stations.T, marker="P", s=75, facecolors="white",
                       edgecolors="#45586A", linewidths=1.2, zorder=3)
        for cluster, (cx, cy) in enumerate(scene.cluster_centers):
            left, upper = cx < width / 2, cy > height / 2
            ax.annotate(f"C{cluster}", (cx, cy), xytext=(-10 if left else 10, 8 if upper else -8),
                        textcoords="offset points", ha="right" if left else "left",
                        va="bottom" if upper else "top", fontsize=8, weight="bold",
                        color="#925818" if cluster in hot_ids else "#748393", zorder=3)
        distances = [draw_route(ax, uav[start:stop + 1, k], UAV_COLORS[k % len(UAV_COLORS)],
                                UAV_LINES[k % len(UAV_LINES)]) for k in range(n_uav)]
        ax.text(.5, -.197, "　 /　".join(f"UAV {k+1}  {d:.1f} m" for k, d in enumerate(distances)),
                transform=ax.transAxes, ha="center", fontsize=8.5, color="#495C6F")
    panels[0, 0].set_ylabel("y (m)")

    legend = [Line2D([], [], color=UAV_COLORS[k % len(UAV_COLORS)], lw=2.2,
                     ls=UAV_LINES[k % len(UAV_LINES)], label=f"UAV {k + 1}") for k in range(n_uav)]
    symbols = [("o", "none", INK, "阶段起点"), ("^", INK, INK, "阶段终点")]
    if not scene.disable_wct:
        symbols.append(("P", "white", "#45586A", "充电站"))
    if scene.use_hotspot:
        symbols.extend([("o", HOT, HOT, "热簇用户"), ("o", COLD, COLD, "冷簇用户")])
    else:
        symbols.append(("o", COLD, COLD, "地面用户"))
    for marker, fill, edge, label in symbols:
        legend.append(Line2D([], [], color=edge, marker=marker, mfc=fill, mec=edge,
                             ms=6, mew=1.15, ls="none", label=label))
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.52, .081),
               ncol=min(len(legend), 7), frameon=False, fontsize=9, columnspacing=1.6)
    snapshot_label = "、".join(sample_slots)
    fig.text(.5, .023, f"按评估记录的阶段标签切分。用户点取自第 {snapshot_label} 时隙开始时的位置。各图下方为阶段累计航程。",
             ha="center", fontsize=8.5, color="#536579")
    directory = evaluation / "figures"
    directory.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        path = directory / f"trajectory-phases.{ext}"
        fig.savefig(path, dpi=220, facecolor="white")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Saved training attempt directory")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint evaluation directory containing traces.npz")
    args = parser.parse_args()
    render(args.run.resolve(), args.checkpoint.resolve() if args.checkpoint else None)
