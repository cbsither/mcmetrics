"""Regenerate the screening-curve figure at the top of README.md.

Run from the repository root with matplotlib installed:

    python data/figures/make_figures.py
"""

from pathlib import Path

import matplotlib

from mcmetrics import MCMetrics, plot_screening_curve

OUT = Path(__file__).resolve().parent


def main() -> None:
    matplotlib.use("Agg")

    # Rows are actual classes, columns predicted: 18 of 20 positives detected,
    # 1 false positive among 93 negatives.
    model = MCMetrics(cm=[[18, 2], [1, 92]], class_names=["Positive", "Negative"], seed=0)
    model.sample(n=100_000).calculate_metric(["sensitivity", "specificity"])
    ax = plot_screening_curve(model, class_name="Positive", show_phi_ci=False, figsize=(8, 6))
    ax.figure.savefig(OUT / "screening_curve.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
