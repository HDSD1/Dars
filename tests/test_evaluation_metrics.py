import csv
from types import SimpleNamespace

import numpy as np
import pytest

from config import E_BATTERY_INIT, GROUND_LENGTH, GROUND_WIDTH, K, M
from src.dars import evaluation
from src.dars.records import EVAL_FIELDS, RunRecorder, write_json
from UAV_env import UAVEnv


def test_environment_counts_executed_bits_and_attempted_hot_users():
    env = UAVEnv(disable_wct=True, hotspot_phases=[[0, 1], [0, 3]])
    env.reset(seed=42)
    env.active_mask[:] = False
    env.active_mask[:3] = True
    env.task_list[:3] = 1_000_000
    center = np.array([GROUND_LENGTH, GROUND_WIDTH]) / 2
    env.loc_uav[:] = center
    env.loc_ue[:2] = center
    env.loc_ue[2] = 0
    action = np.full(env.action_dim, -1.0)
    action[3*K] = -0.5  # Covered user offloads one quarter of its task.
    action[3*K+2] = 1.0  # Uncovered user requests full offloading.
    _, _, _, info = env.step(action)
    assert info["association"][0] >= 0 and info["association"][1] >= 0
    assert info["association"][2] == -1
    np.testing.assert_array_equal(info["offloaded_bits"], [250_000] + [0] * (M - 1))
    np.testing.assert_array_equal(info["active_hotspot_mask"], [True, True] + [False] * (M - 2))

    env.e_battery_uav.fill(0)
    expected = env.active_mask & np.isin(env.user_cluster_ids, (0, 1))
    _, _, done, failed = env.step(action)
    assert done and not failed["service_executed"]
    np.testing.assert_array_equal(failed["active_hotspot_mask"], expected)
    assert not failed["offloaded_bits"].any()


def test_episode_metrics_and_csv_use_total_energy_and_successful_bits(monkeypatch, tmp_path):
    class StubEnv:
        slot_num = 2
        use_hotspot = False
        loc_uav = loc_ue = e_battery_uav = wct_positions = np.zeros(3)

        def reset(self, seed):
            self.current_step = 0
            self.e_battery_uav = np.array([80.0, 95.0])
            return seed

        def step(self, state):
            self.current_step += 1
            first = self.current_step == 1
            populated = state == 42
            served = first and populated
            start = self.e_battery_uav.copy()
            postflight = start - [15.0, 30.0] if first else start
            if first:
                self.e_battery_uav = np.array([85.0, 90.0] if populated else [30.0, 60.0])
            info = {
                "battery_start": start, "battery_postflight": postflight,
                "association": np.array([0, -1, 1] if served else [-1, -1, -1]),
                "active_hotspot_mask": np.array([populated, populated and first, False]),
                "offloaded_bits": np.array([2_000_000, 0, 1_000_000] if served else [0, 0, 0]),
                "energy_out": np.array([1000, 500]) if served else np.zeros(2),
                "energy_in": np.array([300, 450]) if served else np.zeros(2),
                "delay_active_mean": 0.1,
                "rho_mean": 0.2,
            }
            if not first:
                info["shield_status"] = "no_feasible_candidate_found"
            return state, 1.0, not first, info

    ticks = iter([0.0, 0.002, 1.0, 1.004, 2.0, 2.002, 3.0, 3.004])
    monkeypatch.setattr(evaluation, "UAVEnv", StubEnv)
    monkeypatch.setattr(evaluation, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    agent = SimpleNamespace(select_action=lambda state, noise_std: state)
    normalizer = SimpleNamespace(normalize=lambda state: state)
    rows, trace = evaluation.evaluate(agent, normalizer, {}, [42, 43])

    populated, empty = rows
    assert populated["hotspot_coverage"] == pytest.approx(1 / 3)
    assert populated["energy_efficiency_mb_per_kj"] == pytest.approx(2.0)
    assert populated["eta_e"] == pytest.approx(0.5)
    assert populated["decision_time_ms"] == pytest.approx(3.0)
    assert populated["shield_failures"] == 1
    assert populated["min_battery_j"] == 65.0
    assert populated["min_battery_ratio"] == pytest.approx(65.0 / E_BATTERY_INIT)
    assert empty["min_battery_j"] == 30.0
    assert empty["hotspot_coverage"] == empty["energy_efficiency_mb_per_kj"] == empty["eta_e"] == 0.0
    assert trace["battery_by_seed"].shape == (2, 3, 2)
    np.testing.assert_array_equal(trace["battery_eval_seeds"], [42, 43])
    np.testing.assert_array_equal(trace["battery_by_seed"][0, :, 0], [80.0, 85.0, 85.0])

    write_json(tmp_path / "config.resolved.json", {})
    RunRecorder(tmp_path).save_evaluation(rows, trace)
    with (tmp_path / "eval.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == EVAL_FIELDS
        assert [int(row["eval_seed"]) for row in reader] == [42, 43]


def test_first_step_shield_failure_records_unchanged_battery(monkeypatch):
    class DepletedEnv(UAVEnv):
        def reset(self, seed=None):
            super().reset(seed=seed)
            self.e_battery_uav[:] = np.arange(K) + 3.5
            return self._get_obs()

    monkeypatch.setattr(evaluation, "UAVEnv", DepletedEnv)
    agent = SimpleNamespace(select_action=lambda state, noise_std: np.zeros(3 * K + M))
    normalizer = SimpleNamespace(normalize=lambda state: state)
    (result,), _ = evaluation.evaluate(agent, normalizer, {}, [11])
    assert result["survival_steps"] == result["shield_failures"] == 1
    assert result["min_battery_j"] == 3.5
    assert result["min_battery_ratio"] == pytest.approx(3.5 / E_BATTERY_INIT)


def test_report_keeps_missing_historical_battery_measurements_blank(tmp_path, monkeypatch):
    from src.dars import reporting
    from src.dars.configuration import resolve_experiment

    plan = resolve_experiment({"seeds": [11, 12]})
    write_json(tmp_path / "experiment.json", {"plan": plan})
    for config in plan["runs"]:
        seed = config["seed"]
        directory = tmp_path / "default" / "dars" / f"seed-{seed}" / "attempt-001"
        directory.mkdir(parents=True)
        write_json(directory / "config.resolved.json", config)
        write_json(directory / "run.json", {"status": "completed", "run_id": str(seed), "learning_updates": 0})
        (directory / "train.csv").write_text("episode\n", encoding="utf-8")
        contents = "eval_seed,rho\n10000,0.3\n" if seed == 11 else (
            "eval_seed,rho,min_battery_j,min_battery_ratio\n10000,0.4,8000,0.2\n10001,0.5,4000,0.1\n")
        (directory / "eval.csv").write_text(contents, encoding="utf-8")
    for function in ("trace_figures", "training_figure", "evaluation_figure"):
        monkeypatch.setattr(reporting, function, lambda *args: None)
    reporting.generate_report(tmp_path)
    with (tmp_path / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        old, current = csv.DictReader(handle)
    with (tmp_path / "aggregate.csv").open(encoding="utf-8-sig", newline="") as handle:
        aggregate, = csv.DictReader(handle)
    assert old["min_battery_j"] == old["min_battery_ratio"] == ""
    assert float(current["min_battery_j"]) == float(aggregate["min_battery_j_mean"]) == 6000.0
    assert float(aggregate["min_battery_ratio_mean"]) == pytest.approx(.15)
