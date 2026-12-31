"""Small deterministic fixtures exercise training code without user-level data."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

FULL_INSTALL = all(find_spec(name) for name in ("duckdb", "sklearn", "xgboost"))
if FULL_INSTALL:
    import duckdb

    from src.compare import bootstrap
    from src.prepare import feature_balance, verify
    from src.train import RESPONSE, S_MODEL, T_MODEL, predict


class ProbabilityModel:
    """Predict a fixed probability or use the supplied assignment."""

    def __init__(self, p=None):
        self.p = p

    def predict_proba(self, x):
        if self.p is None:
            assert x.shape[1] == 13
            p = 0.1 + 0.3 * x[:, -1]
        else:
            assert x.shape[1] == 12
            p = np.full(len(x), self.p)
        return np.column_stack([1 - p, p])


@unittest.skipUnless(FULL_INSTALL, "Requires the training dependencies")
class PipelineTests(unittest.TestCase):
    def test_counterfactual_order(self):
        models = {
            "treated": ProbabilityModel(0.2),
            "control": ProbabilityModel(0.4),
            "pooled": ProbabilityModel(),
        }
        result = predict(models, np.zeros((10, 12)))
        np.testing.assert_allclose(result[T_MODEL], -0.2)
        np.testing.assert_allclose(result[S_MODEL], 0.3)
        np.testing.assert_allclose(result[RESPONSE], 0.2)

    def test_paired_resample_preserves_overlap(self):
        n = 2000
        t = np.arange(n) % 2
        y = np.where(np.arange(n) < n / 2, t, 1 - t)
        same = -np.arange(n, dtype=float)
        scores = {RESPONSE: same, S_MODEL: same, T_MODEL: -same}
        table = bootstrap(t, y, scores, reach=0.5, repeats=200).set_index("comparator")
        identical = table.loc[S_MODEL, ["difference", "lower", "upper"]].to_numpy(dtype=float)
        np.testing.assert_allclose(identical, 0)
        self.assertAlmostEqual(table.loc[T_MODEL, "difference"], 100000.0)
        self.assertAlmostEqual(table.loc["Random", "difference"], 50000.0)

    def test_reject_changed_archive(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "criteo.csv.gz"
            path.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify(path)

    def test_balance_computation(self):
        features = ", ".join(f"i AS f{j}" for j in range(12))
        with duckdb.connect() as db:
            db.execute(
                f"CREATE VIEW benchmark AS SELECT {features}, (i>=2)::INT AS treatment FROM range(4) t(i)"
            )
            report = feature_balance(db)
            np.testing.assert_allclose(report.standardized_difference, 4.0)
