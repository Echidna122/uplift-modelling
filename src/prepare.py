"""Download and verify the original release, then prepare local Parquet."""

import gzip
import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import duckdb
import pandas as pd

RAW = Path("data/raw/criteo.csv.gz")
SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
FEATURES = [f"f{i}" for i in range(12)]
ROWS = 13_979_592


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected checksum for {path}. Check or replace the download.")
    with gzip.open(path, "rt") as stream:
        header = stream.readline().strip().split(",")
        if header != FEATURES + ["treatment", "conversion", "visit", "exposure"]:
            raise ValueError("Unexpected Criteo schema")


def feature_balance(db):
    """Describe baseline differences between assignment arms in the release."""
    columns = ", ".join(f"avg({f}), var_pop({f})" for f in FEATURES)
    control, treated = db.sql(
        f"SELECT {columns} FROM benchmark GROUP BY treatment ORDER BY treatment"
    ).fetchall()
    rows = []
    for j, feature in enumerate(FEATURES):
        mean0, var0 = control[2 * j : 2 * j + 2]
        mean1, var1 = treated[2 * j : 2 * j + 2]
        pooled_sd = ((var0 + var1) / 2) ** 0.5
        if not pooled_sd:
            raise ValueError(f"No within-arm variation for {feature}")
        rows.append(
            {
                "feature": feature,
                "control_mean": mean0,
                "treatment_mean": mean1,
                "standardized_difference": (mean1 - mean0) / pooled_sd,
            }
        )
    return pd.DataFrame(rows)


def prepare():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    if not RAW.exists():
        temp = RAW.with_suffix(".part")
        print("Downloading the Criteo v2.1 archive...", flush=True)
        with urlopen(URL, timeout=180) as response, temp.open("wb") as stream:
            copyfileobj(response, stream, 1024 * 1024)
        verify(temp)
        temp.replace(RAW)
    else:
        verify(RAW)
    print("Archive verified. Converting to Parquet...", flush=True)
    with duckdb.connect(config={"threads": 1, "memory_limit": "2GB"}) as db:
        db.execute(Path("sql/prepare.sql").read_text())
        db.execute("CREATE TEMP VIEW benchmark AS SELECT * FROM read_parquet('data/benchmark.tmp')")
        stats = db.sql(Path("sql/experiment.sql").read_text()).df()
        expected = {(s, t) for s in ("train", "validation", "test") for t in (0, 1)}
        if (
            stats.users.sum() != ROWS
            or stats.invalid.sum()
            or set(zip(stats.split, stats.treatment)) != expected
        ):
            raise ValueError("Invalid record count, labels or missing experiment arm")
        checks = " OR ".join(f"({f} IS NULL OR NOT isfinite({f}))" for f in FEATURES)
        bad = db.sql(f"SELECT count(*) FROM benchmark WHERE {checks}").fetchone()[0]
        if bad:
            raise ValueError(f"Found {bad} records with missing or infinite features")
        balance = feature_balance(db)
    # Close all readers before replacing the existing file on Windows.
    Path("data/benchmark.tmp").replace("data/benchmark.parquet")
    stats.to_csv("reports/experiment.csv", index=False, lineterminator="\n")
    balance.to_csv("reports/balance.csv", index=False, float_format="%.9g", lineterminator="\n")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    prepare()
