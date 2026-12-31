import unittest

import numpy as np
import pandas as pd

from src.metrics import (
    BASE,
    areas,
    choose,
    curve,
    experiment,
    random_curve,
    simulate,
    validation_winner,
)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.t = np.tile([1, 0], 100)
        self.y = np.r_[np.tile([1, 0], 50), np.tile([0, 1], 50)]
        self.s = np.arange(200, 0, -1)
        self.good = curve(self.t, self.y, self.s, "good")

    def test_balanced_effect_and_test(self):
        e = experiment(1000, 60, 1000, 30)
        self.assertAlmostEqual(e["effect"], 0.03)
        self.assertTrue(e["lower"] > 0 and e["upper"] > 0.03)
        self.assertLess(e["p_value"], 0.01)
        self.assertEqual(experiment(10, 0, 20, 0)["p_value"], 1)

    def test_known_area(self):
        self.assertEqual(self.good.iloc[50].gain, BASE / 2)
        self.assertEqual(self.good.iloc[-1].gain, 0)
        self.assertAlmostEqual(areas(self.good).iloc[0].qini, BASE / 4)
        reverse = curve(self.t, self.y, -self.s, "reverse")
        self.assertAlmostEqual(areas(reverse).iloc[0].qini, -BASE / 4)

    def test_random_and_endpoint(self):
        ref = curve(self.t, np.r_[self.y[:100], np.zeros(100)], self.s, "test")
        random = random_curve(ref)
        self.assertAlmostEqual(areas(random).iloc[0].qini, 0)
        self.assertEqual(ref.iloc[-1].gain, BASE / 2)
        self.assertEqual(ref.iloc[-1].gain, random.iloc[-1].gain)

    def test_no_spend_and_budget_limit(self):
        sim = simulate(self.good, 10000, 1, 10)
        self.assertEqual(choose(sim, 0).contacts, 0)
        self.assertEqual(choose(sim, 2100).contacts, 2000)
        self.assertEqual(choose(sim, 20000).reach, 0.5)
        self.assertEqual(choose(simulate(self.good, 10000, 15, 10), 20000).contacts, 0)

    def test_inconsistent_data(self):
        with self.assertRaises(ValueError):
            curve(self.t, self.y, [1], "broken")
        with self.assertRaises(ValueError):
            experiment(0, 1, 10, 1)
        with self.assertRaises(ValueError):
            curve(self.t, self.y, self.s * np.nan, "broken")

    def test_ties_repeat(self):
        a = curve(self.t, self.y, np.zeros(200), "tied", steps=5)
        b = curve(self.t, self.y, np.zeros(200), "tied", steps=5)
        pd.testing.assert_frame_equal(a, b)

    def test_selection_cannot_see_test_data(self):
        metrics = pd.DataFrame(
            [("validation", "a", 1.0), ("test", "a", 999.0), ("validation", "b", 2.0)],
            columns=["split", "strategy", "qini"],
        )
        self.assertEqual(validation_winner(metrics), "b")
        with self.assertRaisesRegex(ValueError, "validation"):
            choose(simulate(self.good.assign(split="test"), 1000, 0.1, 1), 10)

    def test_whole_contacts_and_free_campaign(self):
        # Each selected contact in the top half contributes one conversion.
        sim = simulate(self.good, 1003, 0.1, 1)
        self.assertEqual(sim.iloc[20].contacts, 201)
        self.assertAlmostEqual(sim.iloc[20].incremental, 201)
        self.assertEqual(choose(sim, 20).reach, 0.15)
        self.assertEqual(choose(simulate(self.good, 1000, 0, 1), 0).contacts, 500)
        self.assertEqual(choose(simulate(self.good, 1000, 0, 0), 0).contacts, 0)

    def test_area_ignores_row_order_and_rejects_duplicates(self):
        shuffled = self.good.sample(frac=1, random_state=7)
        pd.testing.assert_frame_equal(areas(self.good), areas(shuffled))
        with self.assertRaises(ValueError):
            areas(pd.concat([self.good, self.good]))

    def test_invalid_shapes_and_missing_arm(self):
        with self.assertRaises(ValueError):
            curve(self.t, self.y.reshape(-1, 1), self.s, "bad")
        with self.assertRaises(ValueError):
            curve(np.sort(self.t), self.y, self.s, "bad")
        with self.assertRaises(ValueError):
            curve(self.t, self.y, self.s, "bad", steps=0)
        with self.assertRaises(ValueError):
            simulate(self.good, 1000, float("nan"), 10)
        with self.assertRaises(ValueError):
            choose(simulate(self.good, 1000, 0, 1), float("inf"))


if __name__ == "__main__":
    unittest.main()
