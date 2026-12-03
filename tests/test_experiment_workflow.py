import unittest
from unittest.mock import patch

import numpy as np

from UAV_env import UAVEnv
from src.dars.configuration import CONFIGS, read_yaml, resolve_experiment


class ExperimentConfigurationTests(unittest.TestCase):
    def test_cases_resolve_independent_layouts_and_scenarios(self):
        plan = resolve_experiment({
            "algorithms": ["dars", "per_sac_cvx_1step"],
            "seeds": [42, 43],
            "eval_seeds": [10000, 10001],
            "cases": {
                "smaller": {"K": 1, "M": 8, "T_TOTAL": 64},
                "uniform": {"scenario": "uniform", "parameters": {"K": 3, "M": 12}},
            },
        })
        self.assertEqual(len(plan["runs"]), 8)
        smaller, uniform = plan["runs"][0], plan["runs"][4]
        self.assertEqual(smaller["parameters"]["STATE_DIM"], 39)
        self.assertEqual(smaller["parameters"]["ACTION_DIM"], 11)
        self.assertEqual(smaller["parameters"]["SLOT_NUM"], 8)
        self.assertEqual(uniform["parameters"]["STATE_DIM"], 67)
        self.assertFalse(uniform["environment"]["use_hotspot"])
        self.assertEqual(plan["runs"][2]["parameters"]["N_STEP"], 1)
        self.assertEqual({tuple(row["eval_seeds"]) for row in plan["runs"]}, {(10000, 10001)})

    def test_rejects_invalid_dimensions_and_no_slots(self):
        for overrides in ({"K": 0}, {"T_TOTAL": 1}, {"ACTION_DIM": 10}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve_experiment({"cases": {"invalid": overrides}})

    def test_seeded_reset_is_independent_of_policy_draws_and_previous_phase(self):
        env = UAVEnv()
        expected = env.reset(seed=10000)
        env.current_step = env.slot_num
        np.random.random(100)
        np.testing.assert_array_equal(env.reset(seed=10000), expected)

    def test_counterclockwise_tasks_and_labels_switch_together_on_slot_26(self):
        config = resolve_experiment({"scenario": "hotspot-ccw-two-phase"})["runs"][0]
        env = UAVEnv(**config["environment"])
        with patch("UAV_env.HOTSPOT_HOT_PROB", 1.0), patch("UAV_env.HOTSPOT_COLD_PROB", 0.0):
            env.reset(seed=42)
            action = np.full(env.action_dim, -1.0)
            for step in range(50):
                phase = int(step >= 25)
                self.assertEqual(env._get_current_phase(), phase)
                expected = np.isin(env.user_cluster_ids, (0, 3) if phase else (0, 1))
                np.testing.assert_array_equal(env.active_mask, expected)
                env.e_battery_uav.fill(40000.0)
                _, _, done, info = env.step(action)
                np.testing.assert_array_equal(info["active_hotspot_mask"], expected)
                self.assertEqual(done, step == 49)
            env.reset()
            np.testing.assert_array_equal(env.active_mask, np.isin(env.user_cluster_ids, (0, 1)))

    def test_users15_trains_and_evaluates_on_distinct_schedules(self):
        path = CONFIGS / "experiments" / "dars-local-demand-users15.yaml"
        run = resolve_experiment(read_yaml(path))["runs"][0]
        self.assertEqual((run["parameters"]["K"], run["parameters"]["M"]), (2, 15))
        self.assertEqual(run["scenario"], "hotspot-random-phases")
        self.assertTrue(run["environment"]["random_hotspot_phases"])
        self.assertEqual(run["eval_scenario"], "hotspot-ccw-two-phase")
        self.assertEqual(run["eval_environment"]["hotspot_phases"], [[0, 1], [0, 3]])
        self.assertFalse(UAVEnv(**run["eval_environment"]).random_hotspot_phases)

    def test_low_battery_long_configuration_resolves_requested_five_method_design(self):
        path = CONFIGS / "experiments" / "low-battery-long-comparison.yaml"
        plan = resolve_experiment(read_yaml(path))
        self.assertEqual([run["algorithm"] for run in plan["runs"]],
                         ["dars", "esac_per_cvx", "sac_cvx", "td3_cvx", "maddpg_cvx"])
        self.assertEqual(len(plan["runs"]), 5)
        for run in plan["runs"]:
            parameters = run["parameters"]
            self.assertEqual((parameters["K"], parameters["M"], parameters["SLOT_NUM"]), (2, 30, 80))
            self.assertEqual(parameters["E_BATTERY_INIT"], 26000.0)
            self.assertEqual(parameters["N_WCT"], 2)
            self.assertEqual((parameters["P_TH"], parameters["P_MAX_WCT"]), (180.0, 180.0))
            self.assertEqual(run["episodes"], 4000)
            self.assertEqual(run["eval_seeds"], list(range(10000, 10050)))
            self.assertTrue(run["environment"]["random_hotspot_phases"])
            self.assertEqual(run["eval_environment"]["hotspot_phases"], [[0, 1], [0, 3]])

    def test_random_hotspots_reproduce_slots_and_vary_between_episodes(self):
        config = resolve_experiment({"scenario": "hotspot-random-phases"})["runs"][0]
        env = UAVEnv(**config["environment"])

        def schedule():
            return tuple(map(frozenset, env._hotspot_phases)), tuple(env._random_phase_boundaries)

        with patch("UAV_env.HOTSPOT_HOT_PROB", 1.0), patch("UAV_env.HOTSPOT_COLD_PROB", 0.0):
            initial = env.reset(seed=42)
            initial_schedule = schedule()
            unseeded_schedules = set()
            for _ in range(8):
                env.reset()
                unseeded_schedules.add(schedule())
            self.assertGreater(len(unseeded_schedules), 1)
            self.assertEqual({len(phases) for phases, _ in unseeded_schedules}, {2, 3})
            self.assertTrue(all(phases[0].isdisjoint(phases[1]) for phases, _ in unseeded_schedules
                                if len(phases) == 2))
            np.random.random(100)
            np.testing.assert_array_equal(env.reset(seed=42), initial)
            self.assertEqual(schedule(), initial_schedule)

            phases, boundaries = initial_schedule
            action = np.full(env.action_dim, -1.0)
            sampled_phases = set()
            for step in range(env.slot_num):
                phase = sum(step >= boundary for boundary in boundaries)
                self.assertEqual(env._get_current_phase(), phase)
                if step in env.phase_snapshot_steps():
                    sampled_phases.add(phase)
                expected = np.isin(env.user_cluster_ids, list(phases[phase]))
                np.testing.assert_array_equal(env.active_mask, expected)
                env.e_battery_uav.fill(40000.0)
                _, _, _, info = env.step(action)
                np.testing.assert_array_equal(info["active_hotspot_mask"], expected)
            self.assertEqual(sampled_phases, set(range(len(phases))))


if __name__ == "__main__":
    unittest.main()
