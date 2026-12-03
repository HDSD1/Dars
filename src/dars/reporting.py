"""Build searchable experiment indexes and consistent figures from saved data."""

from collections import defaultdict
import csv
from html import escape
from urllib.parse import quote

import numpy as np

from src.dars.records import atomic_write_text, read_json, write_json


METRICS = {
    "reward": "Episode reward",
    "delay_s": "Active-user delay (s)",
    "rho": "Delay reduction ratio",
    "completed": "Episode completion rate",
    "hotspot_coverage": "Hotspot coverage",
    "energy_efficiency_mb_per_kj": "Energy efficiency (Mbit/kJ)",
    "eta_e": "Energy recovery ratio",
    "decision_time_ms": "Mean decision time (ms)",
    "min_battery_j": "Minimum battery (J)",
    "min_battery_ratio": "Minimum battery / initial energy",
}
METHOD_STYLES = {
    "dars": ("DARS", "#174B8B", "o", "-"),
    "dars_local_demand": ("DARS + local demand", "#087E83", "D", "--"),
    "per_sac_cvx": ("DARS", "#174B8B", "o", "-"),
    "att_per_sac_cvx": ("DARS", "#174B8B", "o", "-"),
    "sac_cvx": ("SAC + KKT", "#C05D25", "s", "--"),
    "td3_cvx": ("TD3 + KKT", "#168272", "^", "-."),
    "esac_per_cvx": ("ESAC-PER + KKT", "#8C549E", "P", "--"),
    "maddpg_cvx": ("MADDPG + KKT", "#B13C54", "D", "-."),
    "tp_drl": ("TP-DRL + KKT", "#786425", "X", "--"),
    "random": ("Random + KKT", "#73777E", "x", ":"),
    "no_atten": ("DARS w/o attention", "#8B50A6", "D", "--"),
    "per_sac_cvx_no_surprise": ("DARS w/o surprise", "#BF4774", "v", "-."),
    "per_sac_cvx_1step": ("DARS 1-step", "#748525", "P", ":"),
    "per_sac_no_cvx": ("DARS + equal allocation", "#927546", "X", "--"),
}


def style(method):
    from hashlib import sha256

    fallback = ("#554787", "#247299", "#AD654A", "#407559", "#9F4E56", "#55606F")
    return METHOD_STYLES.get(method, (
        method, fallback[sha256(method.encode()).digest()[0] % len(fallback)], "o", "-",
    ))


def load_attempts(batch):
    for state_path in sorted(batch.glob("*/*/seed-*/attempt-*/run.json")):
        snapshot = state_path.with_name("config.resolved.json")
        if snapshot.exists():
            yield state_path.parent, read_json(snapshot), read_json(state_path)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate_index(root):
    rows = []
    for manifest in sorted(root.glob("*/experiment.json"), reverse=True):
        batch = manifest.parent
        for directory, config, state in load_attempts(batch):
            links = [("config", directory / "config.resolved.json"), ("log", directory / "train.log"),
                     ("train", directory / "train.csv"), ("eval", directory / "eval.csv"),
                     ("trajectory", directory / "figures" / "trajectory.png"),
                     ("battery", directory / "figures" / "battery.png"),
                     ("attention", directory / "figures" / "attention.png"),
                     ("comparison", batch / "figures" / "evaluation.png"),
                     ("summary", batch / "summary.csv")]
            links_html = " · ".join(
                f'<a href="{quote(path.relative_to(root).as_posix())}">{label}</a>'
                for label, path in links if path.exists()
            )
            params = config["parameters"]
            changed = " ".join(f"{key}={value}" for key, value in config["overrides"].items())
            values = [batch.name, config["scenario"], config["case"], config["algorithm"], config["seed"],
                      f"K={params['K']} M={params['M']} {changed}".strip(),
                      directory.name, state["status"]]
            cells = "".join(f"<td>{escape(str(value))}</td>" for value in values)
            rows.append(f"<tr>{cells}<td>{links_html}</td></tr>")
    output = root / "index.html"
    atomic_write_text(output,
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DARS 实验索引</title><style>
body{font:15px system-ui,sans-serif;margin:2rem;color:#16243a;background:#f8fafc}
input{padding:.65rem;width:min(36rem,90%);margin:.5rem 0 1rem}
main{overflow:auto}table{border-collapse:collapse;width:100%;background:white}
th,td{text-align:left;padding:.6rem .75rem;border-bottom:1px solid #dce4ef}
th{white-space:nowrap;background:#eef3f9}a{color:#17549c}
</style><h1>DARS 实验索引</h1>
<label for="filter">筛选实验</label>
<input id="filter" type="search" placeholder="批次、场景、算法、K=2、种子或状态">
<main><table><thead><tr>
<th>批次</th><th>场景</th><th>组合</th><th>算法</th><th>种子</th>
<th>参数</th><th>运行</th><th>状态</th><th>记录与图</th></tr></thead><tbody>"""
        + "\n".join(rows)
        + r"""</tbody></table></main><script>
const filter=document.getElementById("filter");
filter.addEventListener("input",()=>{
  const terms=filter.value.toLowerCase().trim().split(/\s+/);
  for(const row of document.querySelectorAll("tbody tr")){
    row.hidden=!terms.every(term=>row.textContent.toLowerCase().includes(term));
  }
});
</script></html>""",
    )
    return output


def save_figure(plt, fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def training_figure(plt, output, case, runs, window):
    grouped = defaultdict(list)
    for _, config, _, training, _ in runs:
        if config["case"] == case and training:
            grouped[config["algorithm"]].append(training)
    if not grouped:
        return
    window = min(window, min(len(seed) for group in grouped.values() for seed in group))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), layout="constrained")
    for method, group in grouped.items():
        name, color, _, line = style(method)
        axes_x = [np.array([int(row["env_steps"]) for row in seed])[window - 1:] for seed in group]
        low, high = max(x[0] for x in axes_x), min(x[-1] for x in axes_x)
        for ax, metric in zip(axes, ("reward", "delay_s", "rho")):
            smoothed = [np.convolve([float(row[metric]) for row in seed],
                                    np.ones(window) / window, mode="valid") for seed in group]
            label = f"{name} (n={len(group)})"
            if low > high:
                for i, (x, y) in enumerate(zip(axes_x, smoothed)):
                    ax.plot(x, y, ".", color=color, alpha=.75,
                            label=f"{label}, individual runs" if i == 0 else None)
            else:
                axis = np.linspace(low, high, min(500, high - low + 1))
                values = np.vstack([np.interp(axis, x, y) for x, y in zip(axes_x, smoothed)])
                mean = values.mean(axis=0)
                ax.plot(axis, mean, linestyle=line, color=color,
                        marker="o" if len(axis) == 1 else None, label=label)
                if len(group) > 1:
                    sd = values.std(axis=0, ddof=1)
                    ax.fill_between(axis, mean - sd, mean + sd, color=color, alpha=.15)
            ax.set(xlabel="Environment steps", ylabel=METRICS[metric])
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{case} · trailing {window} episodes · mean ± seed SD")
    save_figure(plt, fig, output, f"training_curves__{case}")


def evaluation_figure(plt, output, aggregate, sweep_axis):
    if not aggregate:
        return
    metrics = [(metric, title) for metric, title in METRICS.items()
               if any(f"{metric}_mean" in row for row in aggregate)]
    if not metrics:
        return
    height = (len(metrics) + 1) // 2
    fig, axes = plt.subplots(height, 2, figsize=(9.6, 3.3 * height), layout="constrained")
    cases = list(dict.fromkeys(row["case"] for row in aggregate))
    methods = list(dict.fromkeys(row["algorithm"] for row in aggregate))
    bar_width = .8 / len(methods)
    for ax, (metric, title) in zip(axes.flat, metrics):
        for i, method in enumerate(methods):
            rows = [row for row in aggregate if row["algorithm"] == method and f"{metric}_mean" in row]
            if not rows:
                continue
            name, color, marker, line = style(method)
            y = [row[f"{metric}_mean"] for row in rows]
            errors = [row[f"{metric}_sd"] or 0.0 for row in rows]
            label = f"{name} (n={','.join(map(str, sorted({row['n_seeds'] for row in rows})))})"
            if sweep_axis:
                order = sorted(range(len(rows)), key=lambda j: rows[j]["sweep_value"])
                ax.errorbar([rows[j]["sweep_value"] for j in order], [y[j] for j in order],
                            [errors[j] for j in order], marker=marker, linestyle=line,
                            capsize=3, color=color, label=label)
            else:
                x = [cases.index(row["case"]) - .4 + bar_width * (i + .5) for row in rows]
                ax.bar(x, y, width=bar_width, yerr=errors, capsize=2, label=label, color=color)
                ax.set_xticks(range(len(cases)), cases)
            ax.set_ylabel(title)
            ax.grid(axis="y", alpha=.18)
            if sweep_axis:
                ax.set_xlabel(sweep_axis)
        if metric in {"completed", "hotspot_coverage"}:
            ax.set_ylim(0, max(1.06, ax.get_ylim()[1]))
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Evaluation on shared scenario seeds · mean ± seed SD")
    save_figure(plt, fig, output, "evaluation")


def trace_figures(plt, directory, config):
    with np.load(directory / "traces.npz", allow_pickle=False) as trace:
        uav, users, energy = trace["uav"], trace["users"], trace["battery"]
        station = trace["wct"]
        phase = trace["phase"]
        scores, steps = trace["attention_scores"], trace["attention_steps"]
        seed = int(trace["eval_seed"])
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    p = config["parameters"]
    label = f"{style(config['algorithm'])[0]} · {config['case']} · eval seed {seed}"
    fig, ax = plt.subplots(figsize=(5.3, 4.7), layout="constrained")
    ax.scatter(*users[0].T, s=10, color="#7D8B9A", label="Initial users")
    if len(station) and not config.get("eval_environment", config["environment"])["disable_wct"]:
        ax.scatter(*station.T, s=55, marker="P", color="#D28C3C", label="WCT")
    for k in range(uav.shape[1]):
        ax.plot(*uav[:, k].T, linewidth=1.5, label=f"UAV {k + 1}")
        ax.scatter(*uav[[0, -1], k].T, s=17, color=ax.lines[-1].get_color())
    ax.set(xlim=(0, p["GROUND_LENGTH"]), ylim=(0, p["GROUND_WIDTH"]),
           xlabel="x (m)", ylabel="y (m)", title=label, aspect="equal")
    ax.legend(fontsize=8, loc="best")
    save_figure(plt, fig, output, "trajectory")

    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for k in range(energy.shape[1]):
        ax.plot(np.arange(len(energy)), energy[:, k] / 1000, label=f"UAV {k + 1}")
    for boundary in np.flatnonzero(np.diff(phase)) + 1:
        ax.axvline(boundary, linestyle=":", color=".5")
    ax.set(xlim=(0, p["SLOT_NUM"]), ylim=(0, None), xlabel="Slot", ylabel="Battery (kJ)", title=label)
    ax.legend(fontsize=8)
    save_figure(plt, fig, output, "battery")

    if len(steps):
        fig, ax = plt.subplots(figsize=(max(6, min(14, p["M"] * .31)), 2.8), layout="constrained")
        # Relative to uniform attention, giving a common scale across different M.
        tiles = ax.imshow(scores * p["M"], aspect="auto", vmin=0, vmax=2, cmap="YlOrRd")
        ax.set_yticks(range(len(steps)), [f"Slot {step + 1}" for step in steps])
        ax.set_xticks(np.arange(0, p["M"], max(1, p["M"] // 20)))
        ax.set(xlabel="User ID (zero based)", title=label)
        fig.colorbar(tiles, ax=ax, extend="max", label="Attention / uniform")
        save_figure(plt, fig, output, "attention")


def generate_report(batch):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcdefaults()
    manifest = read_json(batch / "experiment.json")
    attempts = list(load_attempts(batch))
    selected = {}
    for row in attempts:
        directory, config, state = row
        if state["status"] == "completed":
            selected[(config["case"], config["algorithm"], config["seed"])] = row
    plan = manifest["plan"]
    sweep_axis = plan["sweep_axis"]
    output = batch / "figures"
    output.mkdir(exist_ok=True)
    runs, rows = [], []
    grouped = defaultdict(list)
    for config in plan["runs"]:
        key = config["case"], config["algorithm"], config["seed"]
        base = {"case": key[0], "algorithm": key[1], "seed": key[2],
                "sweep_value": config["parameters"][sweep_axis] if sweep_axis else ""}
        if key not in selected:
            matching = [state for _, c, state in attempts
                        if (c["case"], c["algorithm"], c["seed"]) == key]
            latest = matching[-1] if matching else {}
            rows.append(base | {"status": latest.get("status", "not_started"),
                                "run_id": latest.get("run_id", "")})
            continue
        directory, config, state = selected[key]
        training, evaluation = read_csv(directory / "train.csv"), read_csv(directory / "eval.csv")
        runs.append((directory, config, state, training, evaluation))
        means = {}
        for metric in METRICS:
            values = [float(row[metric]) for row in evaluation if row.get(metric, "") != ""]
            if values:
                means[metric] = float(np.mean(values))
        grouped[key[:2]].append(base | means)
        rows.append(base | means | {"status": state["status"], "run_id": state["run_id"],
                                    "n_eval": len(evaluation),
                                    "learning_updates": state["learning_updates"]})
        trace_figures(plt, directory, config)
    aggregate = []
    for (case, method), group in grouped.items():
        row = {"case": case, "algorithm": method, "sweep_value": group[0]["sweep_value"],
               "n_seeds": len(group)}
        for metric in METRICS:
            values = [seed[metric] for seed in group if metric in seed]
            if not values:
                continue
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        aggregate.append(row)
    save_csv(batch / "summary.csv",
             ("case", "algorithm", "seed", "sweep_value", "status", "run_id",
              "n_eval", "learning_updates", *METRICS), rows)
    save_csv(batch / "aggregate.csv", ("case", "algorithm", "sweep_value", "n_seeds",
             *(f"{key}_{suffix}" for key in METRICS for suffix in ("mean", "sd"))), aggregate)
    for case in dict.fromkeys(config["case"] for config in plan["runs"]):
        training_figure(plt, output, case, runs, plan["smooth_window"])
    evaluation_figure(plt, output, aggregate, sweep_axis)
    write_json(batch / "report.json", {
        "schema_version": 1, "smooth_window": plan["smooth_window"], "sweep_axis": sweep_axis,
        "spread": "sample SD across training seeds",
        "run_ids": [state["run_id"] for _, _, state, _, _ in runs],
    })
