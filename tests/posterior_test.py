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
    expected = alpha / alpha.sum() * CM.sum()  # samples are on the scale of the counts
    np.testing.assert_allclose(storage.get_samples().mean(axis=0), expected, rtol=0.01)


@pytest.mark.parametrize("mode", ["memory", "streaming"])
@pytest.mark.parametrize(("prior", "added"), [(None, 0.5), (1, 1)])
def test_metric_posteriors_are_the_exact_beta_distributions(prior, added, mode):
    metrics = ["sensitivity", "precision", "specificity"]
    model = MCMetrics(cm=CM, prior=prior, class_names=["negative", "positive"], seed=0)
    model.sample(n=200_000, storage_mode=mode, metrics=metrics)
    model.calculate_metric(metrics)

    # These ratios of two cells are Beta-distributed.
    expected = {
        "sensitivity": stats.beta(45 + added, 5 + added),  # TP, FN of 'positive'
        "precision": stats.beta(45 + added, 10 + added),  # TP, FP
        "specificity": stats.beta(90 + added, 10 + added),  # TN, FP
    }
    for metric, dist in expected.items():
        summary = model.get_summary(metric, "positive")
        assert summary["mean"] == pytest.approx(dist.mean(), abs=0.002), metric
        assert summary["ci_lower"] == pytest.approx(dist.ppf(0.025), abs=0.004), metric
        assert summary["ci_upper"] == pytest.approx(dist.ppf(0.975), abs=0.004), metric
