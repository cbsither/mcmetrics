"""Regenerate the figures used in README.md.

Run from the repository root with matplotlib installed:

    python data/figures/make_figures.py
"""

from pathlib import Path

import matplotlib

from mcmetrics import MCMetrics, plot_posterior, plot_screening_curve

OUT = Path(__file__).resolve().parent
CLASSES = ["negative", "positive"]


def main() -> None:
    matplotlib.use("Agg")

    # 18 of 20 positive cases detected; rows are actual classes, columns predicted.
    model = MCMetrics(cm=[[17, 3], [2, 18]], class_names=CLASSES, seed=0)
    model.sample(n=100_000).calculate_metric("sensitivity")
    ax = plot_posterior(model, "sensitivity", class_name="positive", figsize=(8, 4.5),
                        title="Sensitivity after detecting 18 of 20 positive cases")
    ax.figure.savefig(OUT / "posterior.png", dpi=200, bbox_inches="tight")

    screening = MCMetrics(cm=[[180, 20], [10, 90]], class_names=CLASSES, seed=0)
    screening.sample(n=100_000).calculate_metric(["sensitivity", "specificity"])
    ax = plot_screening_curve(screening, class_name="positive", figsize=(8, 5.5),
                              title="Screening curve: 90% observed sensitivity and specificity")
    ax.figure.savefig(OUT / "screening_curve.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
