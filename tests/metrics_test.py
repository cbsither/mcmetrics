"""Tests for MetricsCalculator and all individual metrics.

Reference confusion matrix:
    [[50, 10],
     [ 5, 35]]

For class 0 (one-vs-rest):
    TP = 50, FP = 5, FN = 10, TN = 35
For class 1 (one-vs-rest):
    TP = 35, FP = 10, FN = 5, TN = 50
"""

import math

import numpy as np
import pytest

from mcmetrics.metrics import MetricsCalculator
from mcmetrics.storage import InMemoryStorage, StreamingStorage

CM = np.array([[50, 10], [5, 35]], dtype=float)

# Class 0 components
TP0, FP0, FN0, TN0 = 50, 5, 10, 35
P0 = TP0 + FN0  # 60
N0 = FP0 + TN0  # 40
TOTAL = 100

# Class 1 components (mirror)
TP1, FP1, FN1, TN1 = 35, 10, 5, 50
P1 = TP1 + FN1  # 40
N1 = FP1 + TN1  # 60


# ---------------------------------------------------------------------------
# Helper to compute expected values for both classes
# ---------------------------------------------------------------------------


def _sens(tp, p):
    return tp / p if p > 0 else 0.0


def _spec(tn, n):
    return tn / n if n > 0 else 0.0


def _prec(tp, fp):
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def _npv(tn, fn):
    return tn / (tn + fn) if (tn + fn) > 0 else 0.0


def _fpr(fp, n):
    return fp / n if n > 0 else 0.0


def _fnr(fn, p):
    return fn / p if p > 0 else 0.0


# Pre-computed expected values for class 0 and class 1
EXPECTED = {
    "prevalence": (P0 / TOTAL, P1 / TOTAL),
    "accuracy": ((TP0 + TN0) / TOTAL, (TP1 + TN1) / TOTAL),
    "sensitivity": (_sens(TP0, P0), _sens(TP1, P1)),
    "specificity": (_spec(TN0, N0), _spec(TN1, N1)),
    "precision": (_prec(TP0, FP0), _prec(TP1, FP1)),
    "negative_predictive_value": (_npv(TN0, FN0), _npv(TN1, FN1)),
    "false_positive_rate": (_fpr(FP0, N0), _fpr(FP1, N1)),
    "false_negative_rate": (_fnr(FN0, P0), _fnr(FN1, P1)),
    "false_discovery_rate": (1 - _prec(TP0, FP0), 1 - _prec(TP1, FP1)),
    "false_omission_rate": (1 - _npv(TN0, FN0), 1 - _npv(TN1, FN1)),
    "f1_score": (
        2 * TP0 / (2 * TP0 + FP0 + FN0),
        2 * TP1 / (2 * TP1 + FP1 + FN1),
    ),
    "balanced_accuracy": (
        (_sens(TP0, P0) + _spec(TN0, N0)) / 2,
        (_sens(TP1, P1) + _spec(TN1, N1)) / 2,
    ),
    "fowlkes_mallows_index": (
        math.sqrt(_prec(TP0, FP0) * _sens(TP0, P0)),
        math.sqrt(_prec(TP1, FP1) * _sens(TP1, P1)),
    ),
    "informedness": (
        _sens(TP0, P0) + _spec(TN0, N0) - 1,
        _sens(TP1, P1) + _spec(TN1, N1) - 1,
    ),
    "markedness": (
        _prec(TP0, FP0) + _npv(TN0, FN0) - 1,
        _prec(TP1, FP1) + _npv(TN1, FN1) - 1,
    ),
    "screening_coefficient": (
        _sens(TP0, P0) + _spec(TN0, N0),
        _sens(TP1, P1) + _spec(TN1, N1),
    ),
    "threat_score": (
        TP0 / (TP0 + FN0 + FP0),
        TP1 / (TP1 + FN1 + FP1),
    ),
    "cohens_kappa": (
        2 * (TP0 * TN0 - FN0 * FP0) / ((TP0 + FP0) * (FP0 + TN0) + (TP0 + FN0) * (FN0 + TN0)),
        2 * (TP1 * TN1 - FN1 * FP1) / ((TP1 + FP1) * (FP1 + TN1) + (TP1 + FN1) * (FN1 + TN1)),
    ),
}

# Likelihood ratios (computed separately to handle inf)
_plr0 = _sens(TP0, P0) / _fpr(FP0, N0) if _fpr(FP0, N0) > 0 else np.inf
_plr1 = _sens(TP1, P1) / _fpr(FP1, N1) if _fpr(FP1, N1) > 0 else np.inf
_nlr0 = _fnr(FN0, P0) / _spec(TN0, N0) if _spec(TN0, N0) > 0 else np.inf
_nlr1 = _fnr(FN1, P1) / _spec(TN1, N1) if _spec(TN1, N1) > 0 else np.inf

EXPECTED["positive_likelihood_ratio"] = (_plr0, _plr1)
EXPECTED["negative_likelihood_ratio"] = (_nlr0, _nlr1)
EXPECTED["diagnostic_odds_ratio"] = (
    _plr0 / _nlr0 if _nlr0 > 0 and not np.isinf(_plr0) else np.inf,
    _plr1 / _nlr1 if _nlr1 > 0 and not np.isinf(_plr1) else np.inf,
)


# MCC
def _mcc(tp, tn, fp, fn, p, n):
    sens = _sens(tp, p)
    spec = _spec(tn, n)
    prec = _prec(tp, fp)
    npv = _npv(tn, fn)
    fnr = _fnr(fn, p)
    fpr = _fpr(fp, n)
    for_val = 1 - npv
    fdr = 1 - prec
    return math.sqrt(sens * spec * prec * npv) - math.sqrt(fnr * fpr * for_val * fdr)


EXPECTED["matthews_correlation_coefficient"] = (
    _mcc(TP0, TN0, FP0, FN0, P0, N0),
    _mcc(TP1, TN1, FP1, FN1, P1, N1),
)


# Prevalence threshold
def _pt(tp, tn, fp, fn, p, n):
    sens = _sens(tp, p)
    spec = _spec(tn, n)
    num = math.sqrt(sens * (1 - spec)) + spec - 1
    den = sens + spec - 1
    return num / den if den != 0 else float("nan")


EXPECTED["prevalence_threshold"] = (
    _pt(TP0, TN0, FP0, FN0, P0, N0),
    _pt(TP1, TN1, FP1, FN1, P1, N1),
)


# ---------------------------------------------------------------------------
# Exact-value tests for primary metrics
# ---------------------------------------------------------------------------


class TestMetricExactValues:
    """Verify each metric against hand-computed expected values."""

    @pytest.mark.parametrize("metric_name", list(EXPECTED.keys()))
    def test_metric_class_0(self, metric_name):
        func = MetricsCalculator.METRIC_REGISTRY[metric_name]
        result = func(CM, 0)
        expected = EXPECTED[metric_name][0]
        if np.isnan(expected):
            assert np.isnan(result), f"{metric_name} class 0: expected NaN"
        elif np.isinf(expected):
            assert np.isinf(result), f"{metric_name} class 0: expected inf"
        else:
            assert abs(result - expected) < 1e-10, f"{metric_name} class 0: {result} != {expected}"

    @pytest.mark.parametrize("metric_name", list(EXPECTED.keys()))
    def test_metric_class_1(self, metric_name):
        func = MetricsCalculator.METRIC_REGISTRY[metric_name]
        result = func(CM, 1)
        expected = EXPECTED[metric_name][1]
        if np.isnan(expected):
            assert np.isnan(result), f"{metric_name} class 1: expected NaN"
        elif np.isinf(expected):
            assert np.isinf(result), f"{metric_name} class 1: expected inf"
        else:
            assert abs(result - expected) < 1e-10, f"{metric_name} class 1: {result} != {expected}"


# ---------------------------------------------------------------------------
# Alias consistency
# ---------------------------------------------------------------------------


class TestAliasConsistency:
    """Verify aliases return identical results."""

    ALIASES = [
        ("sensitivity", "recall"),
        ("sensitivity", "tpr"),
        ("sensitivity", "true_positive_rate"),
        ("specificity", "tnr"),
        ("specificity", "true_negative_rate"),
        ("precision", "ppv"),
        ("precision", "positive_predictive_value"),
        ("negative_predictive_value", "npv"),
        ("false_positive_rate", "fpr"),
        ("false_negative_rate", "fnr"),
        ("false_discovery_rate", "fdr"),
        ("false_omission_rate", "for"),
        ("f1_score", "f1"),
        ("fowlkes_mallows_index", "fm"),
        ("matthews_correlation_coefficient", "mcc"),
        ("positive_likelihood_ratio", "plr"),
        ("negative_likelihood_ratio", "nlr"),
        ("diagnostic_odds_ratio", "dor"),
        ("prevalence_threshold", "pt"),
        ("threat_score", "ts"),
        ("threat_score", "jaccard_index"),
        ("threat_score", "csi"),
        ("cohens_kappa", "kappa"),
    ]

    @pytest.mark.parametrize("canonical,alias", ALIASES)
    def test_alias_matches(self, canonical, alias):
        reg = MetricsCalculator.METRIC_REGISTRY
        for j in range(2):
            val_canonical = reg[canonical](CM, j)
            val_alias = reg[alias](CM, j)
            if np.isnan(val_canonical):
                assert np.isnan(val_alias)
            else:
                assert val_canonical == val_alias, f"{alias} != {canonical} for class {j}"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge-case confusion matrices."""

    def test_identity_cm(self):
        """Perfect classifier."""
        cm = np.array([[50, 0], [0, 50]], dtype=float)
        assert MetricsCalculator.sensitivity(cm, 0) == 1.0
        assert MetricsCalculator.specificity(cm, 0) == 1.0
        assert MetricsCalculator.precision(cm, 0) == 1.0

    def test_all_wrong_cm(self):
        """Classifier that's always wrong."""
        cm = np.array([[0, 50], [50, 0]], dtype=float)
        assert MetricsCalculator.sensitivity(cm, 0) == 0.0
        assert MetricsCalculator.specificity(cm, 0) == 0.0

    def test_zero_denominator_is_undefined(self):
        """A class with no actual cases has undefined (NaN) sensitivity."""
        cm = np.array([[0, 0], [5, 10]], dtype=float)
        assert np.isnan(MetricsCalculator.sensitivity(cm, 0))
        assert np.isnan(MetricsCalculator.false_negative_rate(cm, 0))
        assert MetricsCalculator.specificity(cm, 0) == pytest.approx(10 / 15)

    def test_likelihood_ratio_with_zero_denominator_is_infinite(self):
        cm = np.array([[50, 0], [0, 50]], dtype=float)
        assert MetricsCalculator.positive_likelihood_ratio(cm, 0) == np.inf
        assert MetricsCalculator.diagnostic_odds_ratio(cm, 0) == np.inf


# ---------------------------------------------------------------------------
# Smoke test: every metric callable
# ---------------------------------------------------------------------------


class TestRegistrySmoke:
    """Every metric in the registry should be callable without error."""

    @pytest.mark.parametrize("metric_name", sorted(MetricsCalculator.METRIC_REGISTRY.keys()))
    def test_callable(self, metric_name):
        func = MetricsCalculator.METRIC_REGISTRY[metric_name]
        result = func(CM, 0)
        assert (
            isinstance(result, (float, np.floating, int, np.integer))
            or np.isnan(result)
            or np.isinf(result)
        )


# ---------------------------------------------------------------------------
# available_metrics()
# ---------------------------------------------------------------------------


class TestAvailableMetrics:
    def test_returns_sorted_list(self):
        metrics = MetricsCalculator.available_metrics()
        assert isinstance(metrics, list)
        assert metrics == sorted(metrics)
        assert len(metrics) == len(MetricsCalculator.METRIC_REGISTRY)


# ---------------------------------------------------------------------------
# Direct MetricsCalculator tests (Phase 4f)
# ---------------------------------------------------------------------------


class TestMetricsCalculatorDirect:
    def test_calculate_unknown_metric_direct(self):
        """Call MetricsCalculator.calculate(['bogus']) → ValueError."""
        storage = InMemoryStorage((2, 2))
        rng = np.random.default_rng(0)
        storage.add_samples(rng.random((10, 2, 2)) * 100)
        calc = MetricsCalculator(storage)
        with pytest.raises(ValueError, match="Unknown metric"):
            calc.calculate(["bogus"])

    def test_calculate_streaming_unavailable(self):
        """Streaming storage missing a metric → ValueError."""
        cm = np.array([[50, 10], [5, 35]], dtype=float)
        storage = StreamingStorage((2, 2), metrics=["sensitivity"])
        samples = np.tile(cm, (100, 1, 1))
        storage.add_samples(samples)

        calc = MetricsCalculator(storage)
        with pytest.raises(ValueError, match="not available"):
            calc.calculate(["specificity"])


# ---------------------------------------------------------------------------
# Issue 6: Mode computation in results
# ---------------------------------------------------------------------------


class TestModeComputation:
    """Verify that mode is computed and included in metric results."""

    def test_mode_present_in_storage_results(self):
        """Result dict should contain a 'mode' key."""
        storage = InMemoryStorage((2, 2))
        rng = np.random.default_rng(42)
        cm = np.array([[50, 10], [5, 35]], dtype=float)
        samples = np.tile(cm, (500, 1, 1)) + rng.normal(0, 1, (500, 2, 2))
        samples = np.maximum(samples, 0.01)
        storage.add_samples(samples)

        calc = MetricsCalculator(storage, class_names=["A", "B"])
        results = calc.calculate(["sensitivity"])

        assert "mode" in results["sensitivity"]["A"]
        assert "mode" in results["sensitivity"]["B"]
        assert isinstance(results["sensitivity"]["A"]["mode"], float)

    def test_mode_near_mean_for_unimodal(self):
        """For a typical unimodal posterior, mode should be near the mean."""
        storage = InMemoryStorage((2, 2))
        rng = np.random.default_rng(0)
        cm = np.array([[80, 20], [10, 90]], dtype=float)
        samples = np.tile(cm, (5000, 1, 1)) + rng.normal(0, 1, (5000, 2, 2))
        samples = np.maximum(samples, 0.01)
        storage.add_samples(samples)

        calc = MetricsCalculator(storage)
        results = calc.calculate(["sensitivity"])

        for cls in calc.class_names:
            mode = results["sensitivity"][cls]["mode"]
            mean = results["sensitivity"][cls]["mean"]
            # For a roughly symmetric unimodal posterior, mode ~ mean
            assert abs(mode - mean) < 0.1

    def test_mode_in_streaming_results(self):
        """Mode should also be present in streaming mode results."""
        cm = np.array([[50, 10], [5, 35]], dtype=float)
        storage = StreamingStorage((2, 2), metrics=["sensitivity"])
        rng = np.random.default_rng(42)
        samples = np.tile(cm, (500, 1, 1)) + rng.normal(0, 0.5, (500, 2, 2))
        samples = np.maximum(samples, 0.01)
        storage.add_samples(samples)

        calc = MetricsCalculator(storage, class_names=["A", "B"])
        results = calc.calculate(["sensitivity"])

        assert "mode" in results["sensitivity"]["A"]
        assert np.isfinite(results["sensitivity"]["A"]["mode"])


# ---------------------------------------------------------------------------
# One implementation per metric
# ---------------------------------------------------------------------------


class TestSingleImplementation:
    """The per-matrix methods and the sample-based path share one formula."""

    def test_vectorized_matches_scalar_methods(self):
        rng = np.random.default_rng(0)
        samples = rng.gamma(2.0, 10.0, size=(50, 3, 3))
        values = MetricsCalculator.compute_metric_values(
            samples, list(MetricsCalculator.CANONICAL_METRICS)
        )
        for metric in MetricsCalculator.CANONICAL_METRICS:
            func = MetricsCalculator.METRIC_REGISTRY[metric]
            for i in (0, 17, 49):
                for j in range(3):
                    np.testing.assert_allclose(
                        values[metric][i, j], func(samples[i], j), rtol=1e-12, equal_nan=True
                    )

    def test_storage_results_match_exact_values(self):
        """calculate() on copies of CM reproduces the hand-computed values."""
        storage = InMemoryStorage((2, 2))
        storage.add_samples(np.tile(CM, (200, 1, 1)))
        calc = MetricsCalculator(storage)
        results = calc.calculate(list(EXPECTED))
        for metric, (expected_0, _) in EXPECTED.items():
            mean = results[metric]["Class 0"]["mean"]
            if np.isnan(expected_0):
                assert np.isnan(mean)
            else:
                assert mean == pytest.approx(expected_0, rel=1e-10)

    def test_tiny_cells_are_not_cancelled(self):
        """FP/FN/TN are sums of cells, so tiny cells survive next to big ones."""
        cm = np.array([[[200.0, 1e-40], [1e-35, 200.0]]])
        values = MetricsCalculator.compute_metric_values(
            cm, ["false_positive_rate", "false_negative_rate", "false_discovery_rate"]
        )
        assert values["false_positive_rate"][0, 0] == pytest.approx(1e-35 / 200, rel=1e-9)
        assert values["false_negative_rate"][0, 0] == pytest.approx(1e-40 / 200, rel=1e-9)
        assert values["false_discovery_rate"][0, 0] == pytest.approx(1e-35 / 200, rel=1e-9)


# ---------------------------------------------------------------------------
# Metric names
# ---------------------------------------------------------------------------


class TestMetricNames:
    def test_resolve_metrics(self):
        assert MetricsCalculator.resolve_metrics(["recall", "sensitivity", "tnr"]) == [
            "sensitivity",
            "specificity",
        ]
        with pytest.raises(ValueError, match="Unknown metric"):
            MetricsCalculator.resolve_metrics(["sensitivty"])

    def test_canonical_metric_count(self):
        assert len(MetricsCalculator.CANONICAL_METRICS) == 23

    def test_metric_results_alias_lookup(self):
        from mcmetrics.metrics import MetricResults

        results = MetricResults({"sensitivity": 1})
        assert results["recall"] == 1
        assert "tpr" in results
        assert results.get("true_positive_rate") == 1
        assert "specificity" not in results
        stored_as_alias = MetricResults({"recall": 2})
        assert stored_as_alias["sensitivity"] == 2

    def test_results_keyed_canonically_in_both_modes(self):
        samples = np.tile(CM, (500, 1, 1)) + np.random.default_rng(0).random((500, 2, 2))
        memory = InMemoryStorage((2, 2))
        memory.add_samples(samples)
        streaming = StreamingStorage((2, 2), metrics=["recall"])
        streaming.add_samples(samples)
        for storage in (memory, streaming):
            calc = MetricsCalculator(storage)
            calc.calculate(["recall"])
            assert list(calc.results) == ["sensitivity"]
            assert calc.results["recall"] is calc.results["sensitivity"]


class TestManyClasses:
    """More than 12 classes use direct sums instead of a matrix product."""

    @pytest.mark.parametrize("k", [12, 13, 20])
    def test_matches_direct_computation(self, k):
        x = np.random.default_rng(k).gamma(2.0, 5.0, (500, k, k))
        metrics = list(MetricsCalculator.CANONICAL_METRICS)
        got = MetricsCalculator.compute_metric_values(x, metrics)
        tp = np.diagonal(x, axis1=1, axis2=2)
        fp = x.sum(axis=1) - tp
        fn = x.sum(axis=2) - tp
        total = x.sum(axis=(1, 2))[:, None]
        tn = total - tp - fp - fn
        for metric in metrics:
            expected = MetricsCalculator._vectorized_metric(metric, tp, fp, fn, tn, total)
            np.testing.assert_allclose(got[metric], expected, rtol=1e-9, equal_nan=True)

    def test_tiny_cells_many_classes(self):
        cm = np.zeros((1, 20, 20))
        np.fill_diagonal(cm[0], 1e-40)
        cm[0, 0, 0] = 500.0
        cm[0, 1, 0] = 1e-30
        values = MetricsCalculator.compute_metric_values(cm, ["tnr"])
        assert values["tnr"][0, 0] == pytest.approx(19e-40 / (19e-40 + 1e-30), rel=1e-9)

    def test_aliases_accepted(self):
        values = MetricsCalculator.compute_metric_values(np.tile(CM, (3, 1, 1)), ["recall", "tpr"])
        assert set(values) == {"recall", "tpr"}
        np.testing.assert_allclose(values["recall"][:, 0], TP0 / P0)


def test_log_scale_mode_matches_density():
    """Mode of a lognormal (exp(mu - sigma^2)) from samples."""
    from mcmetrics import utils

    values = np.random.default_rng(0).lognormal(1.0, 0.5, 200_000)
    assert utils.histogram_mode(values, log_scale=True) == pytest.approx(np.exp(0.75), rel=0.03)
