"""Paired bootstrap at the fixed 20% operating point using overlap counts."""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from .metrics import BASE, binary_arms, ranked_indices
from .train import RESPONSE, S_MODEL, T_MODEL, load, predict


def bootstrap(t, y, scores, reach=0.2, repeats=5000):
    # One bit per strategy records inclusion in the fixed test-set audience.
    # Lower bits encode arm and outcome. Aggregating preserves paired outcomes.
    t, y = binary_arms(t, y)
    if not 0 < reach <= 1 or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("Expected reach in (0, 1] and at least one bootstrap draw")
    code = (2 * t + y).astype(np.int32)
    names = [RESPONSE, S_MODEL, T_MODEL]
    for i, name in enumerate(names):
        order = ranked_indices(scores[name], len(t))
        code[order[: round(len(t) * reach)]] += 1 << (i + 2)
    counts = np.bincount(code, minlength=32).reshape(8, 2, 2)
    rng = np.random.default_rng(421)
    # Condition on assignment totals, bootstrap users within arm.
    draws = np.zeros((repeats + 1, 8, 2, 2), dtype=np.int64)
    draws[0] = counts
    for arm in (0, 1):
        cells = counts[:, arm, :].ravel()
        n = cells.sum()
        draws[1:, :, arm, :] = rng.multinomial(n, cells / n, size=repeats).reshape(-1, 8, 2)

    def gain(mask):
        group = draws[:, mask].sum(axis=1)
        totals = group.sum(axis=2)
        if (totals == 0).any():
            raise ValueError(
                "A bootstrap sample lacks a selected arm. Increase reach or sample size."
            )
        rate = group[:, :, 1] / totals
        return BASE * reach * (rate[:, 1] - rate[:, 0])

    gains = {name: gain((np.arange(8) & (1 << i)) > 0) for i, name in enumerate(names)}
    gains["Random"] = gain(np.ones(8, dtype=bool))
    rows = []
    for other in [S_MODEL, T_MODEL, "Random"]:
        delta = gains[RESPONSE] - gains[other]
        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
        rows.append(
            {
                "reference": RESPONSE,
                "comparator": other,
                "reach": reach,
                "difference": delta[0],
                "lower": lo,
                "upper": hi,
                "draws": repeats,
            }
        )
    return pd.DataFrame(rows)


def main():
    models = {}
    for name in ["treated", "control", "pooled"]:
        estimator = XGBClassifier(n_jobs=4)
        estimator.load_model(f"models/{name}.json")
        models[name] = estimator
    x, t, y = load("test")
    result = bootstrap(t, y, predict(models, x))
    curves = pd.read_csv("reports/curves.csv")
    check = curves[(curves.split == "test") & (curves.reach == 0.2)].set_index("strategy").gain
    np.testing.assert_allclose(result.difference, check[RESPONSE] - check.loc[result.comparator])
    result.to_csv("reports/paired.csv", index=False, lineterminator="\n")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
