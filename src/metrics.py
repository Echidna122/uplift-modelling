"""All gain curves report incremental conversions per 100,000 eligible users."""

from math import erfc, sqrt

import numpy as np
import pandas as pd

BASE = 100_000
RANDOM = "Random"
Z = 1.95996398454


def experiment(n1, y1, n0, y0):
    """Independent Bernoulli arms. Pooled null test and unpooled Wald CI."""
    if min(n0, n1) <= 0 or not (0 <= y1 <= n1 and 0 <= y0 <= n0):
        raise ValueError("Check experiment counts")
    p1, p0 = y1 / n1, y0 / n0
    diff = p1 - p0
    se = sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    pooled = (y1 + y0) / (n1 + n0)
    null_se = sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    p = erfc(abs(diff) / (sqrt(2) * null_se)) if null_se else 1.0
    return {
        "treated": p1,
        "control": p0,
        "effect": diff,
        "lower": diff - Z * se,
        "upper": diff + Z * se,
        "p_value": p,
    }


def ranked_indices(scores, size):
    """Use exactly the same tie order for all curves and paired comparisons."""
    values = np.asarray(scores, dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError("Expected one finite score per user")
    shuffle = np.random.default_rng(2026).permutation(size)
    return shuffle[np.argsort(-values[shuffle], kind="stable")]


def binary_arms(treatment, outcome):
    t, y = np.asarray(treatment), np.asarray(outcome)
    if t.ndim != 1 or t.shape != y.shape or not t.size:
        raise ValueError("Expected matching nonempty vectors")
    if not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary assignments and outcomes")
    if t.min() == t.max():
        raise ValueError("Both treatment and control are required")
    return t, y


def curve(treatment, outcome, scores, name, steps=100):
    """Rank by descending score, with reproducible random tie breaking."""
    t, y = binary_arms(treatment, outcome)
    if not isinstance(steps, int) or not 1 <= steps <= len(t):
        raise ValueError("Use a positive integer grid size no larger than the sample")
    order = ranked_indices(scores, len(t))
    t, y = t[order].astype("int64"), y[order].astype("int64")
    k = np.rint(np.arange(1, steps + 1) * len(t) / steps).astype(int)
    nt = t.cumsum()[k - 1]
    yt = (t * y).cumsum()[k - 1]
    yc = y.cumsum()[k - 1] - yt
    if nt[0] == 0 or nt[0] == k[0]:
        raise ValueError("First reach point lacks one arm. Use fewer steps or more data.")
    records = [(0, 0, 0, 0, 0, 0.0, 0.0, 0.0)]
    for j, (size, n1, y1, y0) in enumerate(zip(k, nt, yt, yc), 1):
        n0 = size - n1
        e = experiment(int(n1), int(y1), int(n0), int(y0))
        scale = BASE * j / steps
        records.append(
            (j / steps, n1, n0, y1, y0, e["effect"] * scale, e["lower"] * scale, e["upper"] * scale)
        )
    frame = pd.DataFrame(
        records, columns=["reach", "n1", "n0", "y1", "y0", "gain", "lower", "upper"]
    )
    frame["strategy"] = name
    return frame


def random_curve(reference):
    """Expected gain under random targeting, using the full-split effect."""
    result = reference.copy()
    result["strategy"] = RANDOM
    for col in ["gain", "lower", "upper"]:
        result[col] = result["reach"] * result[col].iloc[-1]
    # No actual selected subset exists for the analytical baseline.
    result[["n1", "n0", "y1", "y0"]] = np.nan
    return result


def areas(curves):
    rows = []
    for name, group in curves.groupby("strategy"):
        group = group.sort_values("reach")
        x, y = group.reach.to_numpy(), group.gain.to_numpy()
        if (
            x[0] != 0
            or x[-1] != 1
            or (np.diff(x) <= 0).any()
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Expected one finite curve from 0 to 1 per strategy and split")
        auuc = float(np.trapezoid(y, x))
        qini = float(np.trapezoid(y - x * y[-1], x))
        rows.append({"strategy": name, "auuc": auuc, "qini": qini})
    return pd.DataFrame(rows).sort_values("qini", ascending=False)


def validation_winner(metrics):
    """Rank by the validation metric regardless of report row order."""
    candidates = metrics[metrics.split == "validation"]
    if candidates.empty or not np.isfinite(candidates.qini).all():
        raise ValueError("Expected finite validation Qini scores")
    return candidates.sort_values(["qini", "strategy"], ascending=[False, True]).iloc[0].strategy


def simulate(frame, audience, cost, margin):
    if (
        not np.isfinite([audience, cost, margin]).all()
        or audience <= 0
        or int(audience) != audience
        or min(cost, margin) < 0
    ):
        raise ValueError("Use a positive whole audience and finite nonnegative prices")
    out = frame.copy()
    out["contacts"] = np.rint(out.reach * audience).astype(int)
    out["spend"] = out.contacts * cost
    # Keep revenue and cost on the same rounded number of contacts.
    scale = out.contacts / (BASE * out.reach.replace(0, np.nan))
    scale = scale.fillna(0.0)
    out["incremental"] = out.gain * scale
    out["net"] = out.incremental * margin - out.spend
    out["net_low"] = out.lower * scale * margin - out.spend
    out["net_high"] = out.upper * scale * margin - out.spend
    return out


def choose(validation, budget):
    """Preselect policy on the validation set on a five-point reach grid."""
    if "split" in validation and not validation.split.eq("validation").all():
        raise ValueError("Select policies on validation data only")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be finite and nonnegative")
    allowed = validation[
        (validation.spend <= budget + 1e-8)
        & np.isclose(validation.reach * 20, np.rint(validation.reach * 20), rtol=0)
    ]
    if allowed.empty or not allowed.reach.eq(0).any():
        raise ValueError("The search must include the no-contact option")
    return allowed.sort_values(
        ["net", "spend", "contacts", "strategy"], ascending=[False, True, True, True]
    ).iloc[0]
