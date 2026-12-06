"""Tests for storage backends."""

import numpy as np
import pytest

from mcmetrics import constants, utils
from mcmetrics.metrics import MetricsCalculator
from mcmetrics.sampler import Sampler
from mcmetrics.storage import (
    InMemoryStorage,
    StorageFactory,
    StreamingStorage,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MATRIX_SHAPE = (2, 2)


def _make_samples(n: int = 10, shape: tuple = MATRIX_SHAPE) -> np.ndarray:
    """Generate random confusion matrix samples."""
    rng = np.random.default_rng(42)
    return rng.random((n, *shape)) * 100


def _posterior_samples(n: int, cm=None, prior=1.0, seed=0) -> np.ndarray:
    """Draw posterior samples with the real sampler."""
    cm = np.array([[80, 20], [10, 90]], dtype=float) if cm is None else np.asarray(cm, float)
    storage = InMemoryStorage(cm.shape)
    Sampler(cm, prior, n_threads=1, seed=seed).generate(n, storage)
    return storage.get_samples()


# ---------------------------------------------------------------------------
# InMemoryStorage
# ---------------------------------------------------------------------------


class TestInMemoryStorage:
    """Tests for InMemoryStorage."""

    def test_init(self):
        s = InMemoryStorage(MATRIX_SHAPE)
        assert s.get_sample_count() == 0
        assert s.get_matrix_shape() == MATRIX_SHAPE
        assert s.supports_sample_retrieval is True

    def test_add_and_get_samples(self):
        s = InMemoryStorage(MATRIX_SHAPE)
        samples = _make_samples(20)
        s.add_samples(samples[:10])
        s.add_samples(samples[10:])
        assert s.get_sample_count() == 20
        np.testing.assert_array_equal(s.get_samples(), samples)

    def test_blocks_joined_once(self):
        """After reading, only the joined array is kept (no second copy)."""
        s = InMemoryStorage(MATRIX_SHAPE)
        s.add_samples(_make_samples(5))
        s.add_samples(_make_samples(7))
        joined = s.get_samples()
        assert len(s._chunks) == 1
        assert np.shares_memory(s.get_samples(), joined)

    def test_get_samples_slicing(self):
        s = InMemoryStorage(MATRIX_SHAPE)
        samples = _make_samples(10)
        s.add_samples(samples)
        np.testing.assert_array_equal(s.get_samples(2, 5), samples[2:5])

    def test_get_samples_empty(self):
        s = InMemoryStorage(MATRIX_SHAPE)
        empty = s.get_samples()
        assert empty.shape == (0, *MATRIX_SHAPE)

    def test_wrong_shape_rejected(self):
        s = InMemoryStorage(MATRIX_SHAPE)
        with pytest.raises(ValueError, match="shape"):
            s.add_samples(np.ones((4, 3, 3)))

    def test_close(self):
        s = InMemoryStorage(MATRIX_SHAPE)
        s.add_samples(_make_samples(5))
        s.close()
        assert s.get_sample_count() == 0


# ---------------------------------------------------------------------------
# StreamingStorage
# ---------------------------------------------------------------------------


class TestStreamingStorage:
    """Tests for StreamingStorage."""

    def test_init_requires_metrics(self):
        with pytest.raises(ValueError, match="metrics"):
            StreamingStorage(MATRIX_SHAPE, metrics=None)

    def test_streaming_empty_metrics_list(self):
        """Empty metrics list should raise ValueError."""
        with pytest.raises(ValueError, match="metrics"):
            StreamingStorage(MATRIX_SHAPE, metrics=[])

    def test_unknown_metric_rejected(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            StreamingStorage(MATRIX_SHAPE, metrics=["bogus"])

    def test_aliases_resolved(self):
        s = StreamingStorage(MATRIX_SHAPE, metrics=["recall", "sensitivity", "tnr"])
        assert s.metrics == ["sensitivity", "specificity"]

    def test_supports_sample_retrieval(self):
        s = StreamingStorage(MATRIX_SHAPE, metrics=["accuracy"])
        assert s.supports_sample_retrieval is False

    def test_get_samples_raises(self):
        s = StreamingStorage(MATRIX_SHAPE, metrics=["accuracy"])
        with pytest.raises(NotImplementedError):
            s.get_samples()

    def test_add_samples_welford_stats(self):
        """Verify Welford accumulators produce correct mean/std."""
        cm = np.array([[50, 10], [5, 35]], dtype=float)
        n = 2000
        rng = np.random.default_rng(42)
        samples = np.tile(cm, (n, 1, 1)) + rng.normal(0, 0.5, (n, 2, 2))
        samples = np.maximum(samples, 0.01)

        s = StreamingStorage(MATRIX_SHAPE, metrics=["sensitivity"])
        s.add_samples(samples[:1000])
        s.add_samples(samples[1000:])

        assert s.get_sample_count() == n

        stats = s.get_statistics()
        assert "sensitivity" in stats
        mean = stats["sensitivity"]["mean"]
        std = stats["sensitivity"]["std"]

        expected_sens_0 = cm[0, 0] / (cm[0, 0] + cm[0, 1])
        assert abs(mean[0] - expected_sens_0) < 0.05
        assert std[0] > 0

    def test_get_statistics_ci_bounds(self):
        """CI bounds are present and bracket the mean."""
        samples = _posterior_samples(5_000)
        s = StreamingStorage(MATRIX_SHAPE, metrics=["accuracy"])
        s.add_samples(samples)

        stats = s.get_statistics()
        ci_lower = stats["accuracy"]["ci_lower"]
        ci_upper = stats["accuracy"]["ci_upper"]
        mean = stats["accuracy"]["mean"]
        assert np.all(ci_lower <= mean)
        assert np.all(ci_upper >= mean)

    def test_memory_does_not_grow(self):
        """The summaries have a fixed size, whatever the number of samples."""
        s = StreamingStorage(MATRIX_SHAPE, metrics=["sensitivity"])
        hist_shape = s._stats["sensitivity"].hist.shape
        for seed in range(5):
            s.add_samples(_posterior_samples(20_000, seed=seed))
        assert s._stats["sensitivity"].hist.shape == hist_shape
        assert np.all(s._stats["sensitivity"].hist.sum(axis=1) == 100_000)

    def test_close(self):
        s = StreamingStorage(MATRIX_SHAPE, metrics=["accuracy"])
        s.add_samples(_make_samples(5))
        s.close()
        assert s.get_sample_count() == 0


# ---------------------------------------------------------------------------
# Streaming statistics match the exact statistics of the same samples
# ---------------------------------------------------------------------------


class TestStreamingMatchesExact:
    """Streaming summaries should agree with exact statistics of the samples."""

    @pytest.mark.parametrize(
        "metric",
        [
            "sensitivity",
            "precision",
            "matthews_correlation_coefficient",
            "positive_likelihood_ratio",
            "diagnostic_odds_ratio",
            "prevalence_threshold",
        ],
    )
    def test_quantiles_close_to_exact(self, metric):
        samples = _posterior_samples(200_000, seed=1)
        exact = MetricsCalculator.compute_metric_values(samples, [metric])[metric]

        s = StreamingStorage(MATRIX_SHAPE, metrics=[metric])
        for start in range(0, len(samples), 30_000):
            s.add_samples(samples[start : start + 30_000])
        stats = s.get_statistics(ci=0.95)[metric]

        for j in range(2):
            values = exact[:, j]
            sd = np.std(values)
            np.testing.assert_allclose(stats["mean"][j], values.mean(), rtol=1e-10)
            np.testing.assert_allclose(stats["std"][j], values.std(ddof=1), rtol=1e-8)
            lo, hi = np.quantile(values, [0.025, 0.975])
            # Far tighter than the Monte Carlo error of 200k samples
            assert abs(stats["ci_lower"][j] - lo) < 1e-3 * sd
            assert abs(stats["ci_upper"][j] - hi) < 1e-3 * sd

    def test_precision_improves_with_more_samples(self):
        """Interval bounds are not limited by a fixed-size subsample."""
        exact_lo = []
        streamed_lo = []
        for seed in range(3):
            samples = _posterior_samples(400_000, seed=seed)
            values = MetricsCalculator.compute_metric_values(samples, ["sensitivity"])
            exact_lo.append(np.quantile(values["sensitivity"][:, 0], 0.025))
            s = StreamingStorage(MATRIX_SHAPE, metrics=["sensitivity"])
            s.add_samples(samples)
            streamed_lo.append(s.get_statistics()["sensitivity"]["ci_lower"][0])
        # The streamed bound tracks each run's exact sample quantile
        np.testing.assert_allclose(streamed_lo, exact_lo, atol=5e-5)

    def test_one_sided_interval_uses_extremes(self):
        samples = _posterior_samples(10_000)
        exact = MetricsCalculator.compute_metric_values(samples, ["sensitivity"])["sensitivity"]
        s = StreamingStorage(MATRIX_SHAPE, metrics=["sensitivity"])
        s.add_samples(samples)
        stats = s.get_statistics(cil=0.0, ciu=1.0)["sensitivity"]
        np.testing.assert_allclose(stats["ci_lower"], exact.min(axis=0))
        np.testing.assert_allclose(stats["ci_upper"], exact.max(axis=0))

    def test_infinite_values(self):
        """Infinite ratios give an infinite mean and std, not NaN."""
        values = np.full((1000, 2, 2), 10.0)
        values[:5, 1, 0] = 0.0  # FP = 0 for class 0 -> PLR = inf
        s = StreamingStorage(MATRIX_SHAPE, metrics=["positive_likelihood_ratio"])
        s.add_samples(values)
        stats = s.get_statistics(cil=0.01, ciu=0.999)["positive_likelihood_ratio"]
        assert stats["mean"][0] == np.inf
        assert stats["std"][0] == np.inf
        assert np.isfinite(stats["ci_lower"][0])
        assert stats["ci_upper"][0] == np.inf
        assert not np.isnan(stats["mean"]).any()

    def test_mode_matches_memory_mode(self):
        samples = _posterior_samples(100_000, seed=2)
        values = MetricsCalculator.compute_metric_values(samples, ["f1_score"])["f1_score"]
        s = StreamingStorage(MATRIX_SHAPE, metrics=["f1_score"])
        s.add_samples(samples)
        modes = s.get_statistics()["f1_score"]["mode"]
        for j in range(2):
            column = values[:, j]
            expected = utils.histogram_mode(column)
            bin_width = (column.max() - column.min()) / utils.mode_bin_count(len(column))
            assert abs(modes[j] - expected) <= 2 * bin_width


# ---------------------------------------------------------------------------
# Batch Welford correctness
# ---------------------------------------------------------------------------


class TestStreamingBatchWelford:
    """Verify batch Welford produces results consistent with reference."""

    def test_batch_matches_reference(self):
        """Mean/std from batched streaming should match numpy reference."""
        cm = np.array([[50, 10], [5, 35]], dtype=float)
        n = 5000
        rng = np.random.default_rng(42)
        samples = np.tile(cm, (n, 1, 1)) + rng.normal(0, 1.0, (n, 2, 2))
        samples = np.maximum(samples, 0.01)

        s = StreamingStorage(MATRIX_SHAPE, metrics=["sensitivity"])
        s.add_samples(samples[:800])
        s.add_samples(samples[800:3500])
        s.add_samples(samples[3500:])

        assert s.get_sample_count() == n

        stats = s.get_statistics()
        tp = samples[:, 0, 0]
        p = samples[:, 0, :].sum(axis=1)
        ref_sens = tp / p
        assert stats["sensitivity"]["mean"][0] == pytest.approx(np.mean(ref_sens), rel=1e-12)
        assert stats["sensitivity"]["std"][0] == pytest.approx(np.std(ref_sens, ddof=1), rel=1e-9)

    def test_single_batch_equals_multi_batch(self):
        """Feeding all samples in one batch vs many small batches."""
        samples = _posterior_samples(2000, seed=7)

        s1 = StreamingStorage(MATRIX_SHAPE, metrics=["accuracy"])
        s1.add_samples(samples)

        s2 = StreamingStorage(MATRIX_SHAPE, metrics=["accuracy"])
        for i in range(0, 2000, 100):
            s2.add_samples(samples[i : i + 100])

        stats1 = s1.get_statistics()
        stats2 = s2.get_statistics()
        np.testing.assert_allclose(
            stats1["accuracy"]["mean"], stats2["accuracy"]["mean"], atol=1e-10
        )
        np.testing.assert_allclose(stats1["accuracy"]["std"], stats2["accuracy"]["std"], atol=1e-10)

    def test_mode_in_streaming_statistics(self):
        """Mode should be present in streaming statistics."""
        s = StreamingStorage(MATRIX_SHAPE, metrics=["sensitivity"])
        s.add_samples(_posterior_samples(500, seed=1))

        stats = s.get_statistics()
        mode = stats["sensitivity"]["mode"]
        assert len(mode) == 2
        assert np.all(np.isfinite(mode))


# ---------------------------------------------------------------------------
# StorageFactory
# ---------------------------------------------------------------------------


class TestStorageFactory:
    """Tests for StorageFactory."""

    def test_auto_memory(self):
        s = StorageFactory.create(1000, MATRIX_SHAPE, mode="auto")
        assert isinstance(s, InMemoryStorage)

    def test_auto_memory_at_threshold(self):
        s = StorageFactory.create(constants.SAMPLE_THRESHOLD, MATRIX_SHAPE, mode="auto")
        assert isinstance(s, InMemoryStorage)

    def test_auto_streaming(self):
        s = StorageFactory.create(
            constants.SAMPLE_THRESHOLD + 1,
            MATRIX_SHAPE,
            mode="auto",
            metrics=["accuracy"],
        )
        assert isinstance(s, StreamingStorage)

    def test_explicit_memory(self):
        s = StorageFactory.create(1, MATRIX_SHAPE, mode="memory")
        assert isinstance(s, InMemoryStorage)

    def test_explicit_streaming(self):
        s = StorageFactory.create(
            1,
            MATRIX_SHAPE,
            mode="streaming",
            metrics=["accuracy"],
        )
        assert isinstance(s, StreamingStorage)

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="Invalid storage mode"):
            StorageFactory.create(1, MATRIX_SHAPE, mode="bogus")

    def test_disk_mode_removed(self):
        with pytest.raises(ValueError, match="removed"):
            StorageFactory.create(1, MATRIX_SHAPE, mode="disk")


# ---------------------------------------------------------------------------
# Robustness of the streaming histograms
# ---------------------------------------------------------------------------


class TestStreamingRobustness:
    def test_interval_near_a_bound(self):
        """Jeffreys prior with zero cells: FPR is squeezed against 0."""
        cm = np.array([[1000, 0], [0, 1000]], dtype=float)
        samples = _posterior_samples(500_000, cm=cm, prior=0.5, seed=1)
        exact = MetricsCalculator.compute_metric_values(samples, ["fpr"])["fpr"][:, 0]
        s = StreamingStorage(MATRIX_SHAPE, metrics=["fpr"])
        for start in range(0, len(samples), 65_536):
            s.add_samples(samples[start : start + 65_536])
        stats = s.get_statistics()["false_positive_rate"]
        lo, hi = np.quantile(exact, [0.025, 0.975])
        assert stats["ci_lower"][0] == pytest.approx(lo, rel=1e-2)
        assert stats["ci_upper"][0] == pytest.approx(hi, rel=1e-3)

    def test_degenerate_first_batch(self):
        """A constant first batch must not fix the bin range for later values."""
        from mcmetrics.storage import _MetricAccumulator

        acc = _MetricAccumulator(1, 4096, (0.0, 1.0))
        acc.update(np.full((1, 1000), 0.5))
        later = np.random.default_rng(0).beta(50, 50, (1, 100_000))
        acc.update(later)
        everything = np.concatenate([np.full(1000, 0.5), later[0]])
        for q in (0.025, 0.5, 0.975):
            assert acc.quantile(0, q) == pytest.approx(np.quantile(everything, q), abs=1e-4)

    def test_single_positive_value_first(self):
        from mcmetrics.storage import _MetricAccumulator

        acc = _MetricAccumulator(1, 4096, (0.0, np.inf), log_mode=True)
        acc.update(np.array([[0.0, 0.0, 1.0]]))
        later = np.random.default_rng(1).lognormal(0, 0.5, (1, 100_000))
        acc.update(later)
        everything = np.concatenate([[0.0, 0.0, 1.0], later[0]])
        assert acc.quantile(0, 0.5) == pytest.approx(np.median(everything), rel=1e-3)
        assert acc.quantile(0, 0.0) == 0.0

    def test_huge_values_give_infinite_std(self):
        from mcmetrics.storage import _MetricAccumulator

        acc = _MetricAccumulator(1, 4096, (0.0, np.inf), log_mode=True)
        acc.update(np.array([[1e300, 2e300, 3e300]]))
        mean, std = acc.moments(0)
        assert mean == pytest.approx(2e300)
        assert std == np.inf

    def test_empty_batch_ignored(self):
        s = StreamingStorage(MATRIX_SHAPE, metrics=["sensitivity"])
        s.add_samples(np.empty((0, 2, 2)))
        assert s.get_sample_count() == 0
