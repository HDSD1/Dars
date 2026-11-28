import unittest

import numpy as np

from UAV_env import UAVEnv
from src.dars.configuration import resolve_experiment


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


if __name__ == "__main__":
    unittest.main()
