"""Exact checks of the posterior on a lopsided confusion matrix.

The matrix is not symmetric, so a posterior with rows and columns swapped
(sensitivity and precision trading places) fails these tests.
"""

import numpy as np
import pytest
from scipy import stats

from mcmetrics import MCMetrics
from mcmetrics.sampler import Sampler
from mcmetrics.storage import InMemoryStorage

# Rows are actual classes, columns predicted: 90 TN, 10 FP, 5 FN, 45 TP.
CM = np.array([[90, 10], [5, 45]])


def test_sampled_matrices_have_the_dirichlet_mean():
    sampler = Sampler(CM, prior=np.ones((2, 2)), seed=0)
    storage = InMemoryStorage((2, 2))
    sampler.generate(200_000, storage)
    alpha = CM + 1.0
    expected = alpha / alpha.sum() * CM.sum()   # samples are on the scale of the counts
    np.testing.assert_allclose(storage.get_samples().mean(axis=0), expected, rtol=0.01)


@pytest.mark.parametrize("mode", ["memory", "streaming"])
def test_metric_posteriors_are_the_exact_beta_distributions(mode):
    metrics = ["sensitivity", "precision", "specificity"]
    model = MCMetrics(cm=CM, class_names=["negative", "positive"], seed=0)
    model.sample(n=200_000, storage_mode=mode, metrics=metrics)
    model.calculate_metric(metrics)

    # With a prior of 1 per cell, these ratios of two cells are Beta-distributed.
    expected = {
        "sensitivity": stats.beta(45 + 1, 5 + 1),    # TP, FN of 'positive'
        "precision": stats.beta(45 + 1, 10 + 1),     # TP, FP
        "specificity": stats.beta(90 + 1, 10 + 1),   # TN, FP
    }
    for metric, dist in expected.items():
        summary = model.get_summary(metric, "positive")
        assert summary["mean"] == pytest.approx(dist.mean(), abs=0.002), metric
        assert summary["ci_lower"] == pytest.approx(dist.ppf(0.025), abs=0.004), metric
        assert summary["ci_upper"] == pytest.approx(dist.ppf(0.975), abs=0.004), metric
