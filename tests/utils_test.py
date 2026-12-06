"""Tests for utility / validation functions."""

import numpy as np
import pytest

from mcmetrics import constants, utils

# ---------------------------------------------------------------------------
# validate_confusion_matrix
# ---------------------------------------------------------------------------


class TestValidateConfusionMatrix:
    def test_valid_cm(self):
        utils.validate_confusion_matrix(np.array([[5, 1], [2, 4]], dtype=float))

    def test_non_square(self):
        with pytest.raises(ValueError, match="square"):
            utils.validate_confusion_matrix(np.array([[1, 2, 3], [4, 5, 6]], dtype=float))

    def test_negative_values(self):
        with pytest.raises(ValueError, match="negative"):
            utils.validate_confusion_matrix(np.array([[1, -1], [0, 2]], dtype=float))

    def test_all_zeros(self):
        with pytest.raises(ValueError, match="zeros"):
            utils.validate_confusion_matrix(np.zeros((2, 2)))

    def test_non_2d(self):
        with pytest.raises(ValueError, match="2-dimensional"):
            utils.validate_confusion_matrix(np.array([1, 2, 3], dtype=float))


# ---------------------------------------------------------------------------
# validate_prior
# ---------------------------------------------------------------------------


class TestValidatePrior:
    def test_scalar_prior(self):
        result = utils.validate_prior(1.0, (2, 2))
        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result, np.ones((2, 2)))

    def test_array_prior(self):
        p = np.array([[1, 2], [3, 4]], dtype=float)
        result = utils.validate_prior(p, (2, 2))
        np.testing.assert_array_equal(result, p)

    def test_negative_scalar(self):
        with pytest.raises(ValueError, match="positive"):
            utils.validate_prior(-1, (2, 2))

    def test_wrong_shape(self):
        with pytest.raises(ValueError, match="shape"):
            utils.validate_prior(np.ones((3, 3)), (2, 2))

    def test_invalid_type(self):
        with pytest.raises(TypeError):
            utils.validate_prior("bad", (2, 2))

    def test_prior_array_negative_element(self):
        with pytest.raises(ValueError, match="positive"):
            utils.validate_prior(np.array([[1, -1], [1, 1]], dtype=float), (2, 2))

    def test_prior_array_exceeds_max(self):
        big = np.array([[constants.MAX_PRIOR_VALUE + 1, 1], [1, 1]], dtype=float)
        with pytest.raises(ValueError, match="exceed"):
            utils.validate_prior(big, (2, 2))

    def test_prior_scalar_exceeds_max(self):
        with pytest.raises(ValueError, match="exceeds maximum"):
            utils.validate_prior(constants.MAX_PRIOR_VALUE + 1, (2, 2))

    def test_prior_from_list(self):
        result = utils.validate_prior([[1, 2], [3, 4]], (2, 2))
        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result, np.array([[1, 2], [3, 4]]))


# ---------------------------------------------------------------------------
# validate_sample_size
# ---------------------------------------------------------------------------


class TestValidateSampleSize:
    def test_valid(self):
        utils.validate_sample_size(1000)

    def test_below_min(self):
        with pytest.raises(ValueError, match="below minimum"):
            utils.validate_sample_size(10)

    def test_above_max(self):
        with pytest.raises(ValueError, match="exceeds maximum"):
            utils.validate_sample_size(constants.MAX_SAMPLE_SIZE + 1)

    def test_non_int(self):
        with pytest.raises(TypeError, match="integer"):
            utils.validate_sample_size(1000.5)

    def test_sample_size_numpy_int(self):
        """numpy integer types should be accepted."""
        utils.validate_sample_size(np.int64(1000))


# ---------------------------------------------------------------------------
# calculate_ci_bounds
# ---------------------------------------------------------------------------


class TestCalculateCiBounds:
    def test_symmetric(self):
        lo, hi = utils.calculate_ci_bounds(0.95)
        assert abs(lo - 0.025) < 1e-10
        assert abs(hi - 0.975) < 1e-10

    def test_custom_bounds(self):
        lo, hi = utils.calculate_ci_bounds(0.95, cil=0.05, ciu=0.95)
        assert lo == 0.05
        assert hi == 0.95

    def test_invalid_ci(self):
        with pytest.raises(ValueError):
            utils.calculate_ci_bounds(1.5)

    def test_ci_bounds_cil_only(self):
        lo, hi = utils.calculate_ci_bounds(0.95, cil=0.10)
        assert lo == 0.10
        assert hi == 0.90

    def test_ci_bounds_ciu_only(self):
        lo, hi = utils.calculate_ci_bounds(0.95, ciu=0.90)
        assert abs(lo - 0.10) < 1e-10
        assert abs(hi - 0.90) < 1e-10

    def test_ci_bounds_invalid_cil_only(self):
        with pytest.raises(ValueError, match="Lower CI bound"):
            utils.calculate_ci_bounds(0.95, cil=1.5)


# ---------------------------------------------------------------------------
# validate_metrics_list
# ---------------------------------------------------------------------------


class TestValidateMetricsList:
    def test_string(self):
        assert utils.validate_metrics_list("accuracy") == ["accuracy"]

    def test_list(self):
        assert utils.validate_metrics_list(["a", "b"]) == ["a", "b"]

    def test_bad_type(self):
        with pytest.raises(TypeError):
            utils.validate_metrics_list(42)

    def test_non_string_elements(self):
        with pytest.raises(TypeError, match="strings"):
            utils.validate_metrics_list([1, 2])


# ---------------------------------------------------------------------------
# validate_class_names
# ---------------------------------------------------------------------------


class TestValidateClassNames:
    def test_validate_class_names_non_list(self):
        with pytest.raises(TypeError, match="list"):
            utils.validate_class_names(("A", "B"), 2)

    def test_validate_class_names_non_string_elements(self):
        with pytest.raises(ValueError, match="strings"):
            utils.validate_class_names([1, 2], 2)


# ---------------------------------------------------------------------------
# get_optimal_thread_count
# ---------------------------------------------------------------------------


class TestGetOptimalThreadCount:
    def test_auto(self):
        result = utils.get_optimal_thread_count(1_000_000)
        assert result >= 1

    def test_requested(self):
        result = utils.get_optimal_thread_count(1_000_000, requested_threads=2)
        assert result >= 1

    def test_small_n(self):
        result = utils.get_optimal_thread_count(100, requested_threads=4)
        assert result == 1

    def test_optimal_threads_zero(self):
        """requested_threads=0 means use all CPUs."""
        result = utils.get_optimal_thread_count(1_000_000, requested_threads=0)
        import multiprocessing

        assert result >= 1
        assert result <= multiprocessing.cpu_count()


# ---------------------------------------------------------------------------
# smooth_histogram
# ---------------------------------------------------------------------------


class TestSmoothHistogram:
    def test_smooth_histogram_basic(self):
        hist = np.random.default_rng(0).random(100)
        result = utils.smooth_histogram(hist)
        assert len(result) == len(hist)

    def test_smooth_histogram_short_input(self):
        hist = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = utils.smooth_histogram(hist, window=51)
        assert len(result) == len(hist)


# ---------------------------------------------------------------------------
# Input validation fixes
# ---------------------------------------------------------------------------


class TestValidationFixes:
    @pytest.mark.parametrize(
        "cm",
        [
            np.array([[np.nan, 1], [1, 5]]),
            np.array([[np.inf, 1], [1, 5]]),
        ],
    )
    def test_cm_non_finite(self, cm):
        with pytest.raises(ValueError, match="NaN or infinite"):
            utils.validate_confusion_matrix(cm)

    def test_cm_one_class(self):
        with pytest.raises(ValueError, match="at least 2 classes"):
            utils.validate_confusion_matrix(np.array([[10.0]]))

    @pytest.mark.parametrize("prior", [np.int64(2), np.float32(0.5), np.float64(1.0), 3])
    def test_numpy_scalar_prior(self, prior):
        result = utils.validate_prior(prior, (2, 2))
        np.testing.assert_allclose(result, float(prior))

    @pytest.mark.parametrize("prior", [float("nan"), float("inf"), 0, -0.5])
    def test_bad_scalar_prior(self, prior):
        with pytest.raises(ValueError, match="positive finite"):
            utils.validate_prior(prior, (2, 2))

    def test_prior_array_with_nan(self):
        with pytest.raises(ValueError, match="positive finite"):
            utils.validate_prior(np.array([[1, np.nan], [1, 1]]), (2, 2))

    def test_bool_prior(self):
        with pytest.raises(TypeError):
            utils.validate_prior(True, (2, 2))

    def test_prior_array_is_copied(self):
        p = np.ones((2, 2))
        result = utils.validate_prior(p, (2, 2))
        p[0, 0] = 5
        assert result[0, 0] == 1

    def test_sample_size_returns_int(self):
        assert utils.validate_sample_size(np.int64(1000)) == 1000
        assert utils.validate_sample_size(1e5) == 100_000
        assert isinstance(utils.validate_sample_size(1e5), int)

    def test_sample_size_bool(self):
        with pytest.raises(TypeError):
            utils.validate_sample_size(True)

    def test_duplicate_class_names(self):
        with pytest.raises(ValueError, match="unique"):
            utils.validate_class_names(["A", "A"], 2)

    def test_validate_labels(self):
        assert utils.validate_labels(np.array([0, 1, 2])) == [0, 1, 2]
        assert utils.validate_labels(("a", "b")) == ["a", "b"]
        with pytest.raises(ValueError, match="unique"):
            utils.validate_labels([0, 0, 1])
        with pytest.raises(ValueError, match="at least one"):
            utils.validate_labels([])
        with pytest.raises(TypeError):
            utils.validate_labels("ab")

    def test_default_class_names(self):
        assert utils.default_class_names([0, 2]) == ["Class 0", "Class 2"]
        assert utils.default_class_names(["cat", "dog"]) == ["cat", "dog"]

    def test_metrics_list_tuple(self):
        assert utils.validate_metrics_list(("a", "b")) == ["a", "b"]

    def test_metrics_list_empty(self):
        with pytest.raises(ValueError, match="At least one"):
            utils.validate_metrics_list([])

    @pytest.mark.parametrize("bad", [-2, 1.5, True, "all"])
    def test_invalid_thread_count(self, bad):
        with pytest.raises(ValueError, match="n_threads"):
            utils.get_optimal_thread_count(1_000_000, requested_threads=bad)


# ---------------------------------------------------------------------------
# Credible interval bounds
# ---------------------------------------------------------------------------


class TestCiBoundsFixes:
    def test_cil_only_must_be_below_half(self):
        """cil=0.9 alone used to give the inverted interval (0.9, 0.1)."""
        with pytest.raises(ValueError, match="cil < 0.5"):
            utils.calculate_ci_bounds(0.95, cil=0.9)

    def test_ciu_only_must_be_above_half(self):
        with pytest.raises(ValueError, match="ciu > 0.5"):
            utils.calculate_ci_bounds(0.95, ciu=0.2)

    def test_one_sided_intervals_allowed(self):
        assert utils.calculate_ci_bounds(0.95, cil=0.05, ciu=1.0) == (0.05, 1.0)
        assert utils.calculate_ci_bounds(0.95, cil=0.0, ciu=0.95) == (0.0, 0.95)
        assert utils.calculate_ci_bounds(0.95, cil=0.0) == (0.0, 1.0)

    def test_both_bounds_inverted(self):
        with pytest.raises(ValueError, match="cil < ciu"):
            utils.calculate_ci_bounds(0.95, cil=0.9, ciu=0.1)

    def test_ci_one_rejected(self):
        with pytest.raises(ValueError):
            utils.calculate_ci_bounds(1.0)


# ---------------------------------------------------------------------------
# Smoothing and robust statistics
# ---------------------------------------------------------------------------


class TestSmoothingAndStatistics:
    def test_smoothing_matches_scipy(self):
        """Same result as scipy's Savitzky-Golay filter (no scipy needed at runtime)."""
        signal = pytest.importorskip("scipy.signal")
        hist = np.random.default_rng(0).poisson(40, 300).astype(float)
        np.testing.assert_allclose(
            utils.smooth_histogram(hist, 51, 3), signal.savgol_filter(hist, 51, 3), atol=1e-8
        )

    def test_smoothing_same_without_scipy(self):
        """The mode estimate no longer depends on whether scipy is installed."""
        import importlib
        import sys
        from unittest import mock

        hist = np.random.default_rng(3).poisson(40, 300).astype(float)
        with_scipy = utils.smooth_histogram(hist, 51, 3)
        try:
            with mock.patch.dict(sys.modules, {"scipy": None, "scipy.signal": None}):
                importlib.reload(utils)
                without_scipy = utils.smooth_histogram(hist, 51, 3)
        finally:
            importlib.reload(utils)
        np.testing.assert_array_equal(with_scipy, without_scipy)

    def test_quantiles_with_inf_match_numpy(self):
        x = np.random.default_rng(1).normal(size=999)
        levels = [0.0, 0.025, 0.5, 0.975, 1.0]
        np.testing.assert_allclose(
            utils.quantiles_with_inf(x, 0, 0, levels), np.quantile(x, levels)
        )

    def test_quantiles_next_to_inf(self):
        x = np.arange(100, dtype=float)
        lower, upper = utils.quantiles_with_inf(x, 5, 0, [0.0, 1.0])
        assert lower == 0.0
        assert upper == np.inf

    def test_summarize_with_inf_and_nan(self):
        values = np.concatenate([np.linspace(1, 2, 1000), [np.inf, np.nan]])
        stats, n_nan = utils.summarize_samples(values, 0.025, 0.975)
        assert n_nan == 1
        assert stats["mean"] == np.inf
        assert stats["std"] == np.inf
        assert np.isfinite(stats["ci_lower"]) and np.isfinite(stats["ci_upper"])
        assert 1 <= stats["mode"] <= 2

    def test_summarize_finite(self):
        values = np.random.default_rng(2).normal(5, 2, 10_000)
        stats, n_nan = utils.summarize_samples(values, 0.025, 0.975)
        assert n_nan == 0
        assert stats["mean"] == pytest.approx(np.mean(values))
        assert stats["std"] == pytest.approx(np.std(values, ddof=1))
        assert stats["ci_lower"] == pytest.approx(np.quantile(values, 0.025))
        assert abs(stats["mode"] - 5) < 0.3
