"""Train three boosted trees and compare four policies on two untouched splits."""

import gc
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from .metrics import areas, curve, experiment, random_curve
from .prepare import FEATURES, ROWS

PARAMS = {
    "n_estimators": 85,
    "learning_rate": 0.1,
    "max_depth": 5,
    "min_child_weight": 12,
    "reg_lambda": 8,
    "max_bin": 64,
    "tree_method": "hist",
    "n_jobs": 4,
    "random_state": 2026,
}
T_MODEL = "T-learner"
S_MODEL = "S-learner"
RESPONSE = "Response"


def load(split, arm=None):
    where = "split = ?" + (" AND treatment = ?" if arm is not None else "")
    args = [split] if arm is None else [split, arm]
    with duckdb.connect(config={"threads": 1, "memory_limit": "900MB"}) as db:
        values = db.execute(
            f"""
            SELECT {", ".join(FEATURES)}, treatment, conversion
            FROM 'data/benchmark.parquet' WHERE {where}
        """,
            args,
        ).fetchnumpy()
    return np.column_stack([values[f] for f in FEATURES]), values["treatment"], values["conversion"]


def with_arm(x, t):
    return np.column_stack((x, np.broadcast_to(np.asarray(t, np.float32), len(x))))


def fit():
    Path("models").mkdir(exist_ok=True)
    models = {}
    for arm, name in [(0, "control"), (1, "treated"), (None, "pooled")]:
        x, t, y = load("train", arm)
        if arm is None:
            x = with_arm(x, t)
        print(f"Fitting {name} on {len(y):,} rows...", flush=True)
        model = XGBClassifier(**PARAMS).fit(x, y)
        model.save_model(f"models/{name}.json")
        models[name] = model
        del x, y, t
        gc.collect()
    return models


def predict(models, x):
    p1 = models["treated"].predict_proba(x)[:, 1]
    p0 = models["control"].predict_proba(x)[:, 1]
    pooled = models["pooled"]
    s1 = pooled.predict_proba(with_arm(x, 1))[:, 1]
    s0 = pooled.predict_proba(with_arm(x, 0))[:, 1]
    return {T_MODEL: p1 - p0, S_MODEL: s1 - s0, RESPONSE: p1}


def evaluate(models, split):
    print(f"Evaluating {split}...", flush=True)
    x, t, y = load(split)
    scores = predict(models, x)
    curves = [curve(t, y, v, k) for k, v in scores.items()]
    curves.append(random_curve(curves[0]))
    report = pd.concat(curves, ignore_index=True)
    report["split"] = split
    summary = areas(report)
    summary["split"] = split
    print(summary.to_string(index=False), flush=True)
    return report, summary


def main():
    stats = pd.read_csv("reports/experiment.csv")
    if stats.users.sum() != ROWS:
        raise ValueError("Run python -m src.prepare before training.")
    arms = stats.groupby("treatment")[["users", "conversions"]].sum()
    effect = experiment(*map(int, [*arms.loc[1], *arms.loc[0]]))
    models = fit()
    curves, summaries = zip(*(evaluate(models, split) for split in ["validation", "test"]))
    pd.concat(curves).to_csv("reports/curves.csv", index=False, lineterminator="\n")
    pd.concat(summaries).to_csv("reports/metrics.csv", index=False, lineterminator="\n")
    Path("reports/run.json").write_text(
        json.dumps(
            {
                "rows": ROWS,
                "features": FEATURES,
                "params": PARAMS,
                "experiment": effect,
                "outcome": "conversion",
                "assignment": "treatment",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
