"""Build a shareable benchmark graphic using only the aggregate results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .metrics import choose, simulate, validation_winner

COLORS = {
    "T-learner": "#007568",
    "S-learner": "#5755BC",
    "Response": "#C15D21",
    "Random": "#75838B",
}
INK = "#152E39"


def main():
    curves = pd.read_csv("reports/curves.csv")
    metrics = pd.read_csv("reports/metrics.csv")
    winner = validation_winner(metrics)
    test = curves[curves.split == "test"]
    comparison = test[test.reach == 0.2].set_index("strategy")
    print(comparison.round(3).to_string())
    sim = simulate(curves, 100000, 0.10, 100)
    pick = choose(sim[sim.split == "validation"], 2000)
    example = sim[(sim.reach == pick.reach) & (sim.strategy == pick.strategy)]
    example.to_csv("reports/scenario.csv", index=False, lineterminator="\n")
    print(example.round(3).to_string(index=False))
    fig = plt.figure(figsize=(12.6, 6.2), facecolor="#F7FAFB")
    fig.text(
        0.055,
        0.91,
        "UPLIFT MODELLING     /     CRITEO V2.1     /     HELD-OUT TEST",
        fontsize=10,
        weight="bold",
        color="#007568",
    )
    fig.text(
        0.055, 0.815, "Which users should receive an ad?", fontsize=24, weight="bold", color=INK
    )
    fig.text(
        0.055,
        0.755,
        "Estimated incremental conversions per 100,000 eligible users",
        fontsize=12,
        color="#48616A",
    )
    ax = fig.add_axes([0.095, 0.19, 0.5, 0.47], facecolor="#F7FAFB")
    for name in ["Random", "Response", "S-learner", "T-learner"]:
        group = test[test.strategy == name]
        ax.plot(
            group.reach,
            group.gain,
            lw=2.4,
            color=COLORS[name],
            linestyle="--" if name == "Random" else "-",
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Audience reached", color=INK, labelpad=9)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.axvline(0.2, lw=1, color="#829DA8", linestyle=":")
    ax.grid(axis="y", color="#DAE4E7")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors="#4A606C", length=0, pad=7)
    fig.text(0.66, 0.675, "AT 20% REACH", color="#48616A", weight="bold", fontsize=10)
    for i, (name, row) in enumerate(comparison.sort_values("gain", ascending=False).iterrows()):
        pos = 0.595 - i * 0.085
        fig.text(0.66, pos, name, color=COLORS[name], weight="bold", fontsize=13)
        fig.text(0.935, pos, f"{row.gain:.1f}", ha="right", color=INK, fontsize=14)
    fig.text(
        0.66,
        0.213,
        f"Validation pick by Qini area\n{winner}",
        fontsize=11,
        color=INK,
        linespacing=1.6,
    )
    fig.text(
        0.055,
        0.042,
        "Assignment-based estimates on privacy-sampled data. "
        "Validate the policy in a new experiment before allocating spend.",
        color="#48616A",
        fontsize=9.8,
    )
    fig.savefig(Path("reports") / "benchmark.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
