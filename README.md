# Uplift Modelling

**Who should receive an ad if a campaign can reach only one person in five?**

This project compares two uplift models with a conventional conversion model and random targeting on 13,979,592 records from Criteo's advertising experiments. The goal is to estimate how many conversions a campaign could add at a fixed reach.

![Held-out gain curves for four ways to select an audience](reports/benchmark.png)

## Findings

At **20% reach**, response scoring produced an estimated **99.7 incremental conversions per 100,000 eligible users** on the test split. Random targeting produced **23.5**. The difference was **76.2** with a paired 95% bootstrap interval of **63.8 to 88.1**.

The S-learner came close. The estimated gap between response scoring and the S-learner was only **0.77** conversions per 100,000, with a 95% interval of **−2.66 to 4.25**. This experiment leaves the better of those two policies at 20% reach unresolved.

| Targeting strategy | Validation Qini area | Test AUUC | Test Qini area | Test gain at 20% |
|---|---:|---:|---:|---:|
| Response model | 47.11 | 106.02 | 47.31 | 99.68 |
| S-learner | 46.19 | 105.26 | 46.55 | 98.92 |
| T-learner | 37.24 | 97.88 | 39.17 | 94.47 |
| Random targeting | 0.00 | 58.71 | 0.00 | 23.49 |

**Recommendation.** Pilot response scoring against the S-learner with a randomized holdout. Measure incremental contribution per eligible user. Criteo changed the sampling for privacy, so a new campaign needs its own effect and cost estimates.

[Analysis notebook](notebooks/01_campaign_analysis.ipynb) · [Ranking metrics](reports/metrics.csv) · [Paired comparisons](reports/paired.csv) · [Example budget](reports/scenario.csv)

## Run the dashboard

The saved aggregate reports let you explore the project without downloading customer-level data or rebuilding the models. Run commands from the folder containing `app.py`. The project was tested with CPython 3.12 on Windows.

If the project environment is already installed, run this in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For a fresh checkout, create the environment first.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `python3.12 -m venv .venv` and substitute `.venv/bin/python` for the Windows executable. The launcher `run.ps1` uses the existing Windows environment. Stop the local server with Ctrl+C.

| Dashboard tab | What to try |
|---|---|
| Targeting performance | Change reach, compare cumulative gain with gain above random, and export the underlying curves. |
| Budget planner | Adjust audience size, budget, cost and contribution margin. Set a zero budget to check the no-spend policy. |
| Experiment | Compare conversion, visits and exposure by assignment and split. Check baseline feature balance. |

### Example campaign

For 100,000 eligible users, assume a USD 2,000 limit, a USD 0.10 cost per assignment and USD 100 of margin per extra conversion. The planner searches validation results in five-percentage-point increments, including zero spend. It then reports the matching test result. The scenario CSV records the assumptions, affordability and selected policy.

The **S-learner at 20% reach** wins this particular validation search. Its held-out estimate is 98.92 extra conversions and **$7,892 in simulated net contribution**. The model with the largest area across all reach levels can differ from the model that maximizes contribution at a specific budget.

```text
spend                 = contacted users × cost per assignment
net contribution      = incremental conversions × unit margin − spend
ROI                   = net contribution / spend when spend is positive
```

These prices are hypothetical. Changing the assumptions after seeing test results makes subsequent comparisons exploratory. The calculator scales benchmark rates linearly and assumes constant prices, no interference between users and no saturation beyond the measured reach curve.

## Reproduce the analysis

Install the full dependencies in the same environment. These commands download the [Criteo Uplift v2.1 archive](https://huggingface.co/datasets/criteo/criteo-uplift/tree/main) on the first run, verify its SHA-256 checksum and regenerate the reports. The archive is about 311 MB. Allow several GB of free RAM for fitting.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.prepare
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.compare
.\.venv\Scripts\python.exe -m src.report
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Windows, `rebuild.ps1` runs the four analysis modules in order. For an offline rebuild, put the verified archive in `data/raw/criteo.csv.gz`. Open the [notebook](notebooks/01_campaign_analysis.ipynb) in VS Code with the project environment as the kernel to explore the saved results.

### Data and experiment design

1. [DuckDB SQL](sql/prepare.sql) reads the compressed CSV with a fixed schema. The preparation step checks the checksum, column names, row count, binary flags and finite features. A hash of row position assigns users to three disjoint sets. The pinned DuckDB version and original row order matter for reproducing the split.
2. [Experiment SQL](sql/experiment.sql) aggregates the assignment groups. Full-sample conversion was **0.3089%** for treatment and **0.1938%** for control. The observed difference was **+0.1152 percentage points** with a 95% interval of **0.1085 to 0.1219**. The dashboard uses a two-sided pooled proportions z-test and an unpooled normal interval.
3. Assignment (`treatment`) defines the comparison. Only the twelve anonymized features `f0` through `f11` describe users. Exposure and visits can occur after assignment and never enter the customer features. The outcome is `conversion`.
4. [XGBoost training](src/train.py) uses 8,388,790 users. The validation split of 2,796,692 users selects the strategy by Qini area or by budget-specific contribution. The remaining 2,794,110 users provide the final evaluation. Model settings and full-sample estimates are in [run.json](reports/run.json).

The [balance check](reports/balance.csv) compares each feature's mean between arms, divided by the square root of the average within-arm variance. The largest absolute difference was 0.049 standard deviations for `f3`. Similar feature means across arms cannot establish comparability within every selected audience.

### Models

| Strategy | Ranking score |
|---|---|
| S-learner | Predict twice with a shared tree ensemble, once for each assignment, then subtract the control probability. |
| T-learner | Fit an ensemble per assignment arm and subtract the control prediction from the treatment prediction. |
| Response | Use the treated ensemble's conversion probability. A likely buyer may also purchase without the ad. |
| Random | Use the expected gain of an unranked audience at each reach level. |

A user contributes only one observed outcome. Uplift is an estimate of an average effect among similar users. It cannot establish which individual would have purchased anyway.

### Evaluation and uncertainty

[Evaluation code](src/metrics.py) sorts scores in descending order and breaks ties with a seeded shuffle. For the top fraction `q`, the curve uses this scale.

```text
gain(q)   = 100,000 × q × (treated rate in top q − control rate in top q)
random(q) = q × gain(1)
AUUC      = area under gain(q)
Qini area = area between gain(q) and random(q), with sign
```

Areas use the trapezoid rule on a one-percentage-point grid over [0, 1]. This is an unnormalized, population-scaled convention. Other libraries may scale Qini differently. At 100% reach every policy selects the entire audience and the gains coincide.

Pointwise intervals in [curves.csv](reports/curves.csv) cover sampling error for each selected group. For [paired comparisons](src/compare.py), 5,000 bootstrap draws resample within assignment arms using counts of overlapping policy membership and observed outcomes. The same resample evaluates every strategy. The intervals hold trained scores and audience membership fixed. They exclude model refitting, selection uncertainty and changes in future campaign conditions.

### Repository guide

| Path | Contents |
|---|---|
| `app.py`, `.streamlit/` | Interactive dashboard and local configuration |
| `src/`, `sql/` | Acquisition, validation, modelling, evaluation and figure generation |
| `notebooks/` | Walkthrough from experiment results to spending decision |
| `reports/` | Aggregated results and the benchmark graphic |
| `tests/` | Metric checks, regression tests and simulated dashboard interactions |
| `data/`, `models/`, `.venv/` | Local files excluded from Git |

### Data credit and limits

[Documentation and licence](https://huggingface.co/datasets/criteo/criteo-uplift) · [Source file and checksum](https://huggingface.co/datasets/criteo/criteo-uplift/blob/main/criteo-research-uplift-v2.1.csv.gz)

Diemert, Betlei, Renaudin and Amini. *A Large Scale Benchmark for Uplift Modeling*. AdKDD 2018. Criteo distributes the data under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The aggregate benchmark tables and figure are adaptations of this data and carry the same licence.

The release combines multiple experiments and uses non-uniform privacy sampling. The unadjusted arm comparisons assume comparable assignment within each ranked subgroup. Hidden campaign differences and sampling can affect these estimates. The anonymized features also limit interpretation and prevent direct scoring of ordinary CRM records.
