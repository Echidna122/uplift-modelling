import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import areas, choose, simulate


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.curves = pd.read_csv("reports/curves.csv")

    def test_recompute_areas_and_endpoints(self):
        saved = pd.read_csv("reports/metrics.csv")
        for split, group in self.curves.groupby("split"):
            self.assertEqual(len(group), 404)
            end = group[group.reach == 1].gain
            np.testing.assert_allclose(end, end.iloc[0])
            metrics = areas(group).set_index("strategy")
            scores = saved[saved.split == split].set_index("strategy")
            np.testing.assert_allclose(metrics.qini, scores.loc[metrics.index].qini, atol=1e-8)

    def test_paired_results(self):
        paired = pd.read_csv("reports/paired.csv")
        subset = self.curves.query("split == 'test' and reach == 0.20").set_index("strategy")
        delta = subset.loc["Response", "gain"] - subset.loc[paired.comparator, "gain"]
        np.testing.assert_allclose(delta, paired.difference)
        self.assertTrue((paired.lower < paired.upper).all())

    def test_frozen_policy(self):
        example = pd.read_csv("reports/scenario.csv")
        valid = self.curves[self.curves.split == "validation"]
        policy = choose(simulate(valid, 100000, 0.1, 100), 2000)
        self.assertTrue((example.strategy == policy.strategy).all())
        self.assertTrue((example.reach == policy.reach).all())

    def test_raw_counts_reproduce_arm_effect_and_gains(self):
        meta = json.loads(Path("reports/run.json").read_text())
        self.assertEqual(meta["features"], [f"f{i}" for i in range(12)])
        arms = pd.read_csv("reports/experiment.csv")
        self.assertEqual(arms.users.sum(), 13_979_592)
        self.assertEqual(arms.invalid.sum(), 0)
        counts = arms.groupby("treatment")[["users", "conversions"]].sum()
        rates = counts.conversions / counts.users
        self.assertAlmostEqual(rates[1] - rates[0], meta["experiment"]["effect"])
        for split, group in self.curves.groupby("split"):
            totals = arms[arms.split == split].set_index("treatment")
            selected = group[(group.reach > 0) & (group.strategy != "Random")]
            effect = selected.y1 / selected.n1 - selected.y0 / selected.n0
            np.testing.assert_allclose(selected.gain, effect * selected.reach * 100_000)
            end = selected[selected.reach == 1]
            for arm in (0, 1):
                self.assertTrue(end[f"n{arm}"].eq(totals.loc[arm, "users"]).all())
                self.assertTrue(end[f"y{arm}"].eq(totals.loc[arm, "conversions"]).all())

    def test_feature_balance(self):
        balance = pd.read_csv("reports/balance.csv")
        self.assertEqual(balance.feature.tolist(), [f"f{i}" for i in range(12)])
        self.assertTrue(np.isfinite(balance.standardized_difference).all())
        self.assertAlmostEqual(balance.standardized_difference.abs().max(), 0.04883635, places=6)
