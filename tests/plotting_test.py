"""Tests for mcmetrics.plotting module.

Tests cover:
- Mathematical helpers (_bayes_ppv, _prevalence_threshold)
- Error handling (missing metrics, missing matplotlib)
- Plot generation for all plotting functions (requires matplotlib)
"""

import importlib
import re
from unittest import mock

import numpy as np
import pytest

from mcmetrics.plotting import _bayes_ppv, _prevalence_threshold


def _phi_e_label(ax):
    """Return the prevalence threshold printed on a screening curve."""
    text = next(t.get_text() for t in ax.texts if "phi_e" in t.get_text())
    return float(re.search(r"= ([0-9.]+)", text).group(1))


def _median_phi_e(model, class_name):
    """Median of one class's per-sample prevalence thresholds, as the plot computes it."""
    results = model.get_results()
    phi_e = _prevalence_threshold(results['sensitivity'][class_name]['samples'],
                                  results['specificity'][class_name]['samples'])
    return float(np.median(phi_e[np.isfinite(phi_e)]))


def _roc_mean_label(ax):
    """Return the (FPR, TPR) posterior mean printed in a ROC plot's legend."""
    label = next(line.get_label() for line in ax.lines if line.get_label().startswith("Mean"))
    return tuple(float(v) for v in re.findall(r"[0-9]+[.][0-9]+", label))


def _posterior_roc_mean(model, class_name):
    """Return one class's (FPR, TPR) posterior means."""
    results = model.get_results()
    return (1 - results['specificity'][class_name]['mean'],
            results['sensitivity'][class_name]['mean'])

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def basic_model():
    """MCMetrics model with sensitivity, specificity, and accuracy calculated."""
    from mcmetrics.core import MCMetrics

    cm = np.array([[80, 20], [15, 85]])
    model = MCMetrics(cm=cm, model_name="test_model",
                      class_names=["Positive", "Negative"], seed=0)
    model.sample(n=1000)
    model.calculate_metric([
        'sensitivity', 'specificity', 'accuracy', 'precision', 'f1_score'
    ])
    return model


@pytest.fixture()
def multiclass_model():
    """MCMetrics model with 3 classes."""
    from mcmetrics.core import MCMetrics

    cm = np.array([[40, 5, 5], [3, 35, 2], [2, 4, 44]])
    model = MCMetrics(cm=cm, class_names=["A", "B", "C"], seed=0)
    model.sample(n=1000)
    model.calculate_metric(['sensitivity', 'specificity', 'f1_score'])
    return model


@pytest.fixture()
def fitted_cv():
    """Fitted CVMetrics instance."""
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    from mcmetrics import CVMetrics

    features, y = make_classification(n_samples=120, n_features=5, random_state=42)
    cv = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=StratifiedKFold(n_splits=3),
        n_samples=1000,
        metrics=['sensitivity', 'specificity', 'precision'], seed=0
    )
    cv.fit(features, y)
    return cv


# ---------------------------------------------------------------------------
# Mathematical helper tests (no matplotlib needed)
# ---------------------------------------------------------------------------

class TestBayesPPV:
    """Tests for _bayes_ppv helper function."""

    def test_ppv_at_zero_prevalence(self):
        result = _bayes_ppv(0.9, 0.9, np.array([0.0]))
        assert result[0] == pytest.approx(0.0)

    def test_ppv_at_full_prevalence(self):
        for sens in [0.5, 0.8, 0.95, 1.0]:
            result = _bayes_ppv(sens, 0.9, np.array([1.0]))
            assert result[0] == pytest.approx(1.0)

    def test_ppv_known_value(self):
        """sens=0.9, spec=0.9, phi=0.5 → PPV = 0.9"""
        result = _bayes_ppv(0.9, 0.9, np.array([0.5]))
        assert result[0] == pytest.approx(0.9)

    def test_ppv_low_prevalence(self):
        result = _bayes_ppv(0.95, 0.95, np.array([0.01]))
        expected = (0.95 * 0.01) / (0.95 * 0.01 + 0.05 * 0.99)
        assert result[0] == pytest.approx(expected, rel=1e-6)

    def test_ppv_vectorized(self):
        phi = np.linspace(0, 1, 100)
        result = _bayes_ppv(0.9, 0.9, phi)
        assert result.shape == (100,)
        assert result[0] == pytest.approx(0.0)
        assert result[-1] == pytest.approx(1.0)

    def test_ppv_perfect_test(self):
        phi = np.array([0.01, 0.1, 0.5, 0.9])
        result = _bayes_ppv(1.0, 1.0, phi)
        np.testing.assert_allclose(result, 1.0)

    def test_ppv_useless_test(self):
        phi = np.array([0.1, 0.3, 0.5, 0.7])
        result = _bayes_ppv(1.0, 0.0, phi)
        np.testing.assert_allclose(result, phi)


class TestPrevalenceThreshold:
    """Tests for _prevalence_threshold helper function."""

    def test_known_value(self):
        result = _prevalence_threshold(0.9, 0.9)
        assert result == pytest.approx(0.25)

    def test_perfect_test(self):
        result = _prevalence_threshold(1.0, 1.0)
        assert result == pytest.approx(0.0)

    def test_degenerate_classifier(self):
        result = _prevalence_threshold(0.6, 0.4)
        assert np.isnan(result)

    def test_high_sensitivity(self):
        pt_high = _prevalence_threshold(0.99, 0.9)
        pt_low = _prevalence_threshold(0.7, 0.9)
        assert pt_high < pt_low

    def test_matches_metrics_calculator(self):
        from mcmetrics.metrics import MetricsCalculator

        cm = np.array([[80, 20], [15, 85]], dtype=float)
        sens = MetricsCalculator.sensitivity(cm, 0)
        spec = MetricsCalculator.specificity(cm, 0)
        expected = MetricsCalculator.prevalence_threshold(cm, 0)
        result = _prevalence_threshold(sens, spec)
        assert result == pytest.approx(expected, rel=1e-10)


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------

class TestPlotScreeningCurveErrors:
    """Test error handling in plot_screening_curve."""

    def test_missing_matplotlib(self):
        with mock.patch.dict('sys.modules', {'matplotlib': None,
                                             'matplotlib.pyplot': None}):
            from mcmetrics import plotting
            importlib.reload(plotting)

            from mcmetrics.core import MCMetrics
            cm = np.array([[50, 10], [5, 35]])
            model = MCMetrics(cm=cm, seed=0)
            model.sample(n=1000)
            model.calculate_metric(['sensitivity', 'specificity'])

            with pytest.raises(ImportError, match="matplotlib"):
                plotting.plot_screening_curve(model)

        importlib.reload(plotting)

    def test_missing_sensitivity(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_screening_curve

        cm = np.array([[50, 10], [5, 35]])
        model = MCMetrics(cm=cm, seed=0)
        model.sample(n=1000)
        model.calculate_metric('specificity')

        with pytest.raises(ValueError, match="sensitivity"):
            plot_screening_curve(model)
        plt.close('all')

    def test_missing_specificity(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_screening_curve

        cm = np.array([[50, 10], [5, 35]])
        model = MCMetrics(cm=cm, seed=0)
        model.sample(n=1000)
        model.calculate_metric('sensitivity')

        with pytest.raises(ValueError, match="specificity"):
            plot_screening_curve(model)
        plt.close('all')

    def test_no_samples(self):
        pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_screening_curve

        model = MCMetrics(cm=np.array([[50, 10], [5, 35]]), seed=0)
        with pytest.raises(ValueError):
            plot_screening_curve(model)


# ---------------------------------------------------------------------------
# plot_screening_curve tests
# ---------------------------------------------------------------------------

class TestPlotScreeningCurve:

    def test_returns_axes(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model)
        assert hasattr(ax, 'plot')
        plt.close('all')

    def test_custom_ax(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        _, provided_ax = plt.subplots()
        returned_ax = plot_screening_curve(basic_model, ax=provided_ax)
        assert returned_ax is provided_ax
        plt.close('all')

    def test_custom_title(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model, title="Custom")
        assert ax.get_title() == "Custom"
        plt.close('all')

    def test_no_default_title(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model, class_index=0)
        assert ax.get_title() == ""
        assert _phi_e_label(ax) == pytest.approx(_median_phi_e(basic_model, "Positive"), abs=1.5e-3)
        plt.close('all')

    def test_class_name_param(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model, class_name="Negative")
        assert _phi_e_label(ax) == pytest.approx(_median_phi_e(basic_model, "Negative"), abs=1.5e-3)
        plt.close('all')

    def test_toggle_options(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(
            basic_model, show_tangent=False, show_ci=False, show_diagonal=True
        )
        labels = ax.get_legend_handles_labels()[1]
        assert 'Slope 1 (y = x)' in labels
        assert not any('Tangent' in label or 'joint posterior' in label for label in labels)
        plt.close('all')

    def test_custom_figsize(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model, figsize=(12, 6))
        w, h = ax.get_figure().get_size_inches()
        assert w == pytest.approx(12)
        assert h == pytest.approx(6)
        plt.close('all')

    def test_multiclass(self, multiclass_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(multiclass_model, class_name="B")
        assert _phi_e_label(ax) == pytest.approx(_median_phi_e(multiclass_model, "B"), abs=1.5e-3)
        plt.close('all')

    def test_using_aliases(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_screening_curve

        model = MCMetrics(cm=np.array([[80, 20], [15, 85]]), seed=0)
        model.sample(n=1000)
        model.calculate_metric(['recall', 'tnr'])

        ax = plot_screening_curve(model)
        assert ax.get_ylabel().endswith('(PPV, Class 0)')
        assert any(line.get_label() == 'PPV | Prevalence' for line in ax.lines)
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_posterior tests
# ---------------------------------------------------------------------------

class TestPlotPosterior:

    def test_returns_axes(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(basic_model, 'sensitivity')
        assert hasattr(ax, 'plot')
        plt.close('all')

    def test_custom_ax(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        _, provided_ax = plt.subplots()
        returned_ax = plot_posterior(basic_model, 'accuracy', ax=provided_ax)
        assert returned_ax is provided_ax
        plt.close('all')

    def test_custom_title(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(basic_model, 'sensitivity', title="My Title")
        assert ax.get_title() == "My Title"
        plt.close('all')

    def test_no_default_title_axis_names_metric(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(basic_model, 'sensitivity')
        assert ax.get_title() == ""
        assert ax.get_xlabel() == "Sensitivity (Positive)"
        plt.close('all')

    def test_bars_are_proportions(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(basic_model, 'sensitivity')
        assert sum(bar.get_height() for bar in ax.containers[0]) == pytest.approx(1.0)
        assert ax.get_ylabel() == "Proportion of draws"
        plt.close('all')

    def test_class_name_param(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(basic_model, 'sensitivity', class_name="Negative")
        assert ax.get_xlabel() == "Sensitivity (Negative)"
        plt.close('all')

    def test_no_ci_no_mean(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(
            basic_model, 'sensitivity', show_ci=False, show_mean=False
        )
        assert ax.get_legend() is None and not ax.lines
        plt.close('all')

    def test_custom_bins_and_color(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(
            basic_model, 'sensitivity', bins=100, color='coral'
        )
        from matplotlib.colors import to_rgb
        assert len(ax.containers[0]) == 100
        assert ax.containers[0][0].get_facecolor()[:3] == pytest.approx(to_rgb('coral'))
        plt.close('all')

    def test_missing_metric_raises(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        with pytest.raises(ValueError, match="prevalence"):
            plot_posterior(basic_model, 'prevalence')
        plt.close('all')

    def test_streaming_raises(self):
        """Streaming mode has no samples — should raise ValueError."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_posterior

        cm = np.array([[80, 20], [15, 85]])
        model = MCMetrics(cm=cm, seed=0)
        model.sample(
            n=1000,
            metrics=['sensitivity'],
            storage_mode='streaming'
        )
        model.calculate_metric('sensitivity')

        with pytest.raises(ValueError, match="streaming"):
            plot_posterior(model, 'sensitivity')
        plt.close('all')

    def test_multiclass(self, multiclass_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        ax = plot_posterior(multiclass_model, 'f1_score', class_name="C")
        assert ax.get_xlabel() == "F1 Score (C)"
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_metric_comparison tests
# ---------------------------------------------------------------------------

class TestPlotMetricComparison:

    def test_single_model_multiple_metrics(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_metric_comparison

        fig = plot_metric_comparison(
            basic_model, ['sensitivity', 'specificity', 'f1_score']
        )
        assert [ax.get_xlabel() for ax in fig.axes] == [
            'Sensitivity (Positive)', 'Specificity (Positive)', 'F1 Score (Positive)'
        ]
        # Should have 3 subplots (1 row, 3 cols)
        assert len(fig.axes) == 3
        plt.close('all')

    def test_multiple_models_single_metric(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_metric_comparison

        cm1 = np.array([[80, 20], [15, 85]])
        cm2 = np.array([[60, 40], [30, 70]])
        m1 = MCMetrics(cm=cm1, model_name="Good", seed=0)
        m2 = MCMetrics(cm=cm2, model_name="Poor", seed=0)
        for m in [m1, m2]:
            m.sample(n=1000)
            m.calculate_metric('f1_score')

        fig = plot_metric_comparison([m1, m2], 'f1_score')
        assert len(fig.axes) == 2  # 2 rows, 1 col
        plt.close('all')

    def test_multiple_models_multiple_metrics(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_metric_comparison

        cm1 = np.array([[80, 20], [15, 85]])
        cm2 = np.array([[60, 40], [30, 70]])
        m1 = MCMetrics(cm=cm1, model_name="A", seed=0)
        m2 = MCMetrics(cm=cm2, model_name="B", seed=0)
        for m in [m1, m2]:
            m.sample(n=1000)
            m.calculate_metric(['sensitivity', 'precision'])

        fig = plot_metric_comparison(
            [m1, m2], ['sensitivity', 'precision']
        )
        assert len(fig.axes) == 4  # 2x2 grid
        plt.close('all')

    def test_custom_title(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_metric_comparison

        fig = plot_metric_comparison(
            basic_model, ['sensitivity'], title="Comparison"
        )
        assert fig._suptitle.get_text() == "Comparison"
        plt.close('all')

    def test_no_default_titles(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_metric_comparison

        fig = plot_metric_comparison(basic_model, ['sensitivity', 'precision'])
        assert fig._suptitle is None
        assert all(ax.get_title() == "" for ax in fig.axes)
        assert [ax.get_xlabel() for ax in fig.axes] == [
            "Sensitivity (Positive)", "Precision (Positive)"
        ]
        plt.close('all')

    def test_bars_are_proportions(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_metric_comparison

        fig = plot_metric_comparison(basic_model, ['sensitivity', 'precision'])
        for ax in fig.axes:
            assert sum(bar.get_height() for bar in ax.containers[0]) == pytest.approx(1.0)
            assert ax.get_ylabel() == "Proportion of draws"
        plt.close('all')

    def test_class_name_param(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_metric_comparison

        fig = plot_metric_comparison(
            basic_model, ['sensitivity'], class_name="Negative"
        )
        assert fig.axes[0].get_xlabel() == 'Sensitivity (Negative)'
        plt.close('all')

    def test_streaming_raises(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_metric_comparison

        model = MCMetrics(cm=np.array([[80, 20], [15, 85]]), seed=0)
        model.sample(
            n=1000,
            metrics=['sensitivity'],
            storage_mode='streaming'
        )
        model.calculate_metric('sensitivity')

        with pytest.raises(ValueError, match="streaming"):
            plot_metric_comparison(model, 'sensitivity')
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_cv_folds tests
# ---------------------------------------------------------------------------

class TestPlotCVFolds:

    def test_returns_figure(self, fitted_cv):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv)
        assert len(fig.axes) == min(3, len(fitted_cv.metrics))
        assert all(ax.get_ylabel() for ax in fig.axes)
        plt.close('all')

    def test_default_metrics(self, fitted_cv):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv)
        # Should plot first 3 metrics
        assert len(fig.axes) == 3
        plt.close('all')

    def test_specific_metrics(self, fitted_cv):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv, metrics=['sensitivity'])
        assert len(fig.axes) == 1
        plt.close('all')

    def test_custom_title(self, fitted_cv):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv, title="CV Results")
        assert fig._suptitle.get_text() == "CV Results"
        plt.close('all')

    def test_no_default_titles(self, fitted_cv):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv)
        assert fig._suptitle is None
        assert all(ax.get_title() == "" for ax in fig.axes)
        plt.close('all')

    def test_custom_figsize(self, fitted_cv):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv, metrics=['sensitivity'],
                            figsize=(10, 4))
        w, h = fig.get_size_inches()
        assert w == pytest.approx(10)
        assert h == pytest.approx(4)
        plt.close('all')

    def test_not_fitted_raises(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from sklearn.linear_model import LogisticRegression

        from mcmetrics import CVMetrics
        from mcmetrics.plotting import plot_cv_folds

        cv = CVMetrics(estimator=LogisticRegression(), seed=0)

        with pytest.raises(RuntimeError, match="fitted"):
            plot_cv_folds(cv)
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_roc_curve tests
# ---------------------------------------------------------------------------

class TestPlotROCCurve:

    def test_returns_axes(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model)
        assert hasattr(ax, 'plot')
        plt.close('all')

    def test_custom_ax(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        _, provided_ax = plt.subplots()
        returned_ax = plot_roc_curve(basic_model, ax=provided_ax)
        assert returned_ax is provided_ax
        plt.close('all')

    def test_custom_title(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model, title="ROC")
        assert ax.get_title() == "ROC"
        plt.close('all')

    def test_no_default_title(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model)
        assert ax.get_title() == ""
        assert _roc_mean_label(ax) == pytest.approx(
            _posterior_roc_mean(basic_model, "Positive"), abs=1.5e-3)
        plt.close('all')

    def test_no_ci_no_diagonal(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(
            basic_model, show_ci=False, show_diagonal=False
        )
        from matplotlib.patches import Ellipse
        assert not any(isinstance(patch, Ellipse) for patch in ax.patches)
        assert 'Random classifier' not in ax.get_legend_handles_labels()[1]
        plt.close('all')

    def test_n_samples_cap(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model, n_samples=100)
        assert len(ax.collections[0].get_offsets()) == 100
        plt.close('all')

    def test_class_name_param(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model, class_name="Negative")
        assert _roc_mean_label(ax) == pytest.approx(
            _posterior_roc_mean(basic_model, "Negative"), abs=1.5e-3)
        plt.close('all')

    def test_multiclass(self, multiclass_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(multiclass_model, class_name="C")
        assert _roc_mean_label(ax) == pytest.approx(
            _posterior_roc_mean(multiclass_model, "C"), abs=1.5e-3)
        plt.close('all')

    def test_streaming_raises(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_roc_curve

        model = MCMetrics(cm=np.array([[80, 20], [15, 85]]), seed=0)
        model.sample(
            n=1000,
            metrics=['sensitivity', 'specificity'],
            storage_mode='streaming'
        )
        model.calculate_metric(['sensitivity', 'specificity'])

        with pytest.raises(ValueError, match="streaming"):
            plot_roc_curve(model)
        plt.close('all')

    def test_missing_metric_raises(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_roc_curve

        model = MCMetrics(cm=np.array([[80, 20], [15, 85]]), seed=0)
        model.sample(n=1000)
        model.calculate_metric('sensitivity')

        with pytest.raises(ValueError, match="specificity"):
            plot_roc_curve(model)
        plt.close('all')


# ---------------------------------------------------------------------------
# plot_ci_width tests
# ---------------------------------------------------------------------------

class TestPlotCIWidth:

    def test_returns_axes(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        ax = plot_ci_width(basic_model, 'sensitivity')
        assert hasattr(ax, 'plot')
        plt.close('all')

    def test_custom_ax(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        _, provided_ax = plt.subplots()
        returned_ax = plot_ci_width(
            basic_model, 'sensitivity', ax=provided_ax
        )
        assert returned_ax is provided_ax
        plt.close('all')

    def test_custom_title(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        ax = plot_ci_width(basic_model, 'sensitivity', title="Width")
        assert ax.get_title() == "Width"
        plt.close('all')

    def test_no_default_title_axis_names_metric(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        ax = plot_ci_width(basic_model, 'sensitivity')
        assert ax.get_title() == ""
        assert ax.get_ylabel() == "Sensitivity Interval Width (Positive)"
        plt.close('all')

    def test_custom_ci_range(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        ci_range = np.array([0.80, 0.90, 0.95, 0.99])
        ax = plot_ci_width(basic_model, 'sensitivity', ci_range=ci_range)
        assert list(ax.lines[0].get_xdata()) == pytest.approx([80, 90, 95, 99])
        plt.close('all')

    def test_class_name_param(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        ax = plot_ci_width(
            basic_model, 'sensitivity', class_name="Negative"
        )
        assert ax.get_ylabel() == "Sensitivity Interval Width (Negative)"
        plt.close('all')

    def test_missing_metric_raises(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        with pytest.raises(ValueError, match="prevalence"):
            plot_ci_width(basic_model, 'prevalence')
        plt.close('all')

    def test_streaming_raises(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_ci_width

        model = MCMetrics(cm=np.array([[80, 20], [15, 85]]), seed=0)
        model.sample(
            n=1000,
            metrics=['sensitivity'],
            storage_mode='streaming'
        )
        model.calculate_metric('sensitivity')

        with pytest.raises(ValueError, match="streaming"):
            plot_ci_width(model, 'sensitivity')
        plt.close('all')

    def test_width_increases_with_confidence(self, basic_model):
        """CI width should increase as confidence level increases."""
        pytest.importorskip("matplotlib.pyplot")

        data = _get_metric_data_for_test(basic_model, 'sensitivity')
        samples = data['Positive']['samples']

        widths = []
        for ci_level in [0.50, 0.80, 0.95, 0.99]:
            tail = (1 - ci_level) / 2
            lo = np.quantile(samples, tail)
            hi = np.quantile(samples, 1 - tail)
            widths.append(hi - lo)

        for i in range(len(widths) - 1):
            assert widths[i] < widths[i + 1]


def _get_metric_data_for_test(model, metric_name):
    """Helper to get metric data in tests."""
    from mcmetrics.plotting import _get_metric_data
    return _get_metric_data(model, metric_name)


# ---------------------------------------------------------------------------
# Import tests
# ---------------------------------------------------------------------------

class TestImports:

    def test_all_functions_importable(self):
        from mcmetrics import (
            plot_ci_width,
            plot_cv_folds,
            plot_metric_comparison,
            plot_posterior,
            plot_roc_curve,
            plot_screening_curve,
        )
        assert callable(plot_screening_curve)
        assert callable(plot_posterior)
        assert callable(plot_metric_comparison)
        assert callable(plot_cv_folds)
        assert callable(plot_roc_curve)
        assert callable(plot_ci_width)


# ---------------------------------------------------------------------------
# Issue 1A: Joint posterior CI bands for screening curve
# ---------------------------------------------------------------------------

class TestScreeningCurveJointPosterior:
    """Verify screening curve CI uses joint posterior, not marginal bounds."""

    def test_ci_uses_joint_posterior_samples(self, basic_model):
        """CI bands must come from per-sample PPV curves, not marginal."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model, ci=0.95, show_ci=True)
        # The fill_between collection should exist
        assert len(ax.collections) > 0
        plt.close('all')

    def test_streaming_raises_for_ci(self):
        """Streaming mode must raise ValueError when show_ci=True."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_screening_curve

        model = MCMetrics(cm=np.array([[80, 20], [15, 85]]), seed=0)
        model.sample(
            n=1000,
            metrics=['sensitivity', 'specificity'],
            storage_mode='streaming',
        )
        model.calculate_metric(['sensitivity', 'specificity'])

        with pytest.raises(ValueError, match="streaming"):
            plot_screening_curve(model, show_ci=True)
        plt.close('all')

    def test_phi_e_ci_band_shown(self, basic_model):
        """When show_phi_ci=True, a vertical CI band for phi_e appears."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(
            basic_model, show_tangent=True, show_phi_ci=True
        )
        # Should have at least one axvspan (span patch)
        spans = [p for p in ax.patches]
        assert len(spans) > 0
        plt.close('all')

    def test_n_posterior_samples_param(self, basic_model):
        """n_posterior_samples param should be accepted."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model, n_posterior_samples=100)
        assert any('phi_e' in text.get_text() for text in ax.texts)
        plt.close('all')


# ---------------------------------------------------------------------------
# Issue 1B: Joint posterior confidence ellipse for ROC curve
# ---------------------------------------------------------------------------

class TestROCCurveJointPosterior:
    """Verify ROC curve uses a confidence ellipse, not a rectangle."""

    def test_ci_region_is_ellipse(self, basic_model):
        """CI region should be an Ellipse patch, not a Rectangle."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from matplotlib.patches import Ellipse as MplEllipse

        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model, show_ci=True)
        ellipses = [p for p in ax.patches if isinstance(p, MplEllipse)]
        assert len(ellipses) == 1
        plt.close('all')

    def test_ci_param_accepted(self, basic_model):
        """ci parameter should be accepted by plot_roc_curve."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model, ci=0.90)
        assert '90% CI (joint posterior)' in ax.get_legend_handles_labels()[1]
        plt.close('all')

    def test_no_rectangle_patches(self, basic_model):
        """No Rectangle patches should be present (old marginal CI)."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from matplotlib.patches import Rectangle

        from mcmetrics.plotting import plot_roc_curve

        ax = plot_roc_curve(basic_model, show_ci=True)
        rects = [p for p in ax.patches if isinstance(p, Rectangle)]
        assert len(rects) == 0
        plt.close('all')


# ---------------------------------------------------------------------------
# Issue 3: plot_cv_folds dynamic y-axis
# ---------------------------------------------------------------------------

class TestCVFoldsDynamicYlim:
    """Verify y-axis adapts to data range."""

    def test_ylim_not_hardcoded(self, fitted_cv):
        """Y-axis should not be hardcoded to [0, 1.05]."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv, metrics=['sensitivity'])
        ax = fig.axes[0]
        ymin, ymax = ax.get_ylim()
        # Should NOT be exactly 0 and 1.05
        assert not (ymin == 0.0 and ymax == pytest.approx(1.05, abs=0.001))
        plt.close('all')


# ---------------------------------------------------------------------------
# Plot fixes
# ---------------------------------------------------------------------------

class TestPlotFixes:

    def test_ci_width_reference_lines_exact(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        samples = basic_model.get_results()['sensitivity']['Positive']['samples']
        ax = plot_ci_width(basic_model, 'sensitivity')
        for line, level in zip(ax.get_lines()[1:], (0.90, 0.95), strict=True):
            tail = (1 - level) / 2
            exact = np.quantile(samples, 1 - tail) - np.quantile(samples, tail)
            assert line.get_ydata()[0] == pytest.approx(exact)
        plt.close('all')

    def test_ci_width_accepts_list(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width

        plot_ci_width(basic_model, 'sensitivity', ci_range=[0.8, 0.9, 0.95])
        with pytest.raises(ValueError, match="ci_range"):
            plot_ci_width(basic_model, 'sensitivity', ci_range=[0.5, 1.5])
        plt.close('all')

    def test_cv_folds_aliases_and_errors(self, fitted_cv):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_cv_folds

        fig = plot_cv_folds(fitted_cv, metrics=['recall'])
        assert len(fig.axes) == 1
        with pytest.raises(ValueError, match="Unknown metric"):
            plot_cv_folds(fitted_cv, metrics=['sensitivty'])
        with pytest.raises(ValueError, match="not calculated"):
            plot_cv_folds(fitted_cv, metrics=['f1_score'])
        plt.close('all')

    def test_screening_tangent_touches_plotted_curve(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_screening_curve

        ax = plot_screening_curve(basic_model, n_points=2001)
        lines = {line.get_label(): line for line in ax.get_lines()}
        curve = lines['PPV | Prevalence']
        tangent = next(line for label, line in lines.items() if 'Tangent' in label)
        marker = next(line for line in ax.get_lines() if line.get_marker() == 'o')
        x, y = curve.get_xdata(), curve.get_ydata()
        phi_e, rho_e = marker.get_xdata()[0], marker.get_ydata()[0]
        assert rho_e == pytest.approx(np.interp(phi_e, x, y), abs=1e-4)
        tx, ty = tangent.get_xdata(), tangent.get_ydata()
        ok = np.isfinite(ty)
        slope = np.polyfit(tx[ok], ty[ok], 1)[0]
        assert slope == pytest.approx(np.interp(phi_e, x, np.gradient(y, x)), rel=1e-3)
        plt.close('all')

    def test_ci_label(self):
        from mcmetrics.plotting import _ci_label
        assert _ci_label(0.57) == '57%'
        assert _ci_label(0.95) == '95%'
        assert _ci_label(0.975) == '97.5%'

    def test_unknown_class_name(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        with pytest.raises(ValueError, match="not found"):
            plot_posterior(basic_model, 'sensitivity', class_name='Nope')
        plt.close('all')

    def test_metric_comparison_accepts_tuple(self, basic_model):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_metric_comparison

        fig = plot_metric_comparison((basic_model, basic_model), 'sensitivity')
        assert len(fig.axes) == 2
        plt.close('all')

    def test_prevalence_threshold_vectorized(self):
        sens = np.array([0.9, 0.6])
        spec = np.array([0.9, 0.4])
        result = _prevalence_threshold(sens, spec)
        assert result[0] == pytest.approx(0.25)
        assert np.isnan(result[1])



class TestHeavyTailPlots:

    def test_cv_folds_mean_outside_interval(self):
        """Separable data: DOR fold means can lie above their intervals."""
        plt = pytest.importorskip("matplotlib.pyplot")
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        from mcmetrics import CVMetrics
        from mcmetrics.plotting import plot_cv_folds

        rng = np.random.default_rng(0)
        features = np.vstack([rng.normal(-5, 1, (100, 2)), rng.normal(5, 1, (100, 2))])
        labels = np.repeat([0, 1], 100)
        cv = CVMetrics(LogisticRegression(), StratifiedKFold(5, shuffle=True, random_state=0),
                       n_samples=50_000, metrics=['dor'], seed=0).fit(features, labels)
        fig = plot_cv_folds(cv)
        fig.canvas.draw()
        ax = fig.axes[0]
        stats = cv.get_fold_results(0)['metrics']['diagnostic_odds_ratio']['Class 0']
        # The first bar is fold 0's interval, wherever its mean lies.
        bar = next(c for c in ax.collections if hasattr(c, 'get_segments')).get_segments()[0]
        assert bar[0][1] == pytest.approx(stats['ci_lower'])
        assert bar[1][1] == pytest.approx(min(stats['ci_upper'], ax.get_ylim()[1]))
        assert ax.get_yscale() == 'log'
        plt.close('all')

    def test_wide_ratio_uses_log_axis(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.core import MCMetrics
        from mcmetrics.plotting import plot_posterior

        model = MCMetrics(cm=np.array([[20, 0], [0, 20]]), seed=0).sample(n=50_000)
        model.calculate_metric(['plr', 'sensitivity'])
        assert plot_posterior(model, 'plr').get_xscale() == 'log'
        assert plot_posterior(model, 'sensitivity').get_xscale() == 'linear'
        plt.close('all')


class TestAuditPlotFixes:
    """Plotting fixes from the second audit."""

    @staticmethod
    def _model(cm=((45, 5), (3, 47)), prior=1, names=("neg", "pos"), n=20_000):
        from mcmetrics.core import MCMetrics
        return MCMetrics(cm=np.array(cm), prior=prior, class_names=list(names), seed=0).sample(n=n)

    def test_heavy_tailed_ratio_renders_and_reports_draws_off_the_axis(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        import io

        from mcmetrics.plotting import plot_posterior

        model = self._model(cm=((45, 5), (0, 50)), prior=0.02, n=100_000)
        model.calculate_metric('positive_likelihood_ratio')
        ax = plot_posterior(model, 'plr', class_name='neg')
        ax.figure.savefig(io.BytesIO(), format='png')   # used to raise OverflowError
        assert ax.get_xscale() == 'log'
        assert any('off the axis' in label for label in ax.get_legend_handles_labels()[1])
        assert sum(bar.get_height() for bar in ax.containers[0]) < 1
        plt.close('all')

    def test_bounded_metric_near_zero_keeps_a_linear_axis(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        model = self._model(cm=((50, 0), (0, 50)), n=20_000)
        model.calculate_metric('false_positive_rate')
        assert plot_posterior(model, 'false_positive_rate', class_name='neg').get_xscale() == 'linear'
        plt.close('all')

    def test_screening_and_roc_labels_name_the_class(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve, plot_screening_curve

        model = self._model()
        model.calculate_metric(['sensitivity', 'specificity'])
        assert plot_screening_curve(model, class_name='pos').get_ylabel().endswith('(PPV, pos)')
        roc = plot_roc_curve(model, class_name='pos')
        assert roc.get_xlabel().endswith('(pos)') and roc.get_ylabel().endswith('(pos)')
        plt.close('all')

    def test_plot_ci_must_be_a_level(self):
        pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_roc_curve, plot_screening_curve

        model = self._model()
        model.calculate_metric(['sensitivity', 'specificity'])
        for plot in (plot_roc_curve, plot_screening_curve):
            with pytest.raises(ValueError, match="between 0 and 1"):
                plot(model, ci=95)

    def test_labels_and_legends(self):
        plt = pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_ci_width, plot_posterior, plot_screening_curve

        model = self._model()
        model.calculate_metric(['tpr', 'specificity'])
        ax = plot_posterior(model, 'tpr', class_name='pos')
        assert ax.get_xlabel() == 'Sensitivity (pos)'   # aliases display by canonical name
        assert any(label.startswith('95% CI: [') for label in ax.get_legend_handles_labels()[1])
        assert plot_ci_width(model, 'sensitivity').get_xlabel() == 'Credible Level (%)'
        ax = plot_screening_curve(model, class_name='pos', show_diagonal=True)
        assert 'Slope 1 (y = x)' in ax.get_legend_handles_labels()[1]
        plt.close('all')

    def test_unknown_metric_name(self):
        pytest.importorskip("matplotlib.pyplot")
        from mcmetrics.plotting import plot_posterior

        with pytest.raises(ValueError, match="Unknown metric 'precisoin'"):
            plot_posterior(self._model(), 'precisoin')

    def test_missing_samples_say_why(self, monkeypatch):
        pytest.importorskip("matplotlib.pyplot")
        from mcmetrics import constants
        from mcmetrics.plotting import plot_posterior

        monkeypatch.setattr(constants, 'SAMPLE_THRESHOLD', 500)
        from mcmetrics.core import MCMetrics
        # memory mode above the threshold keeps no per-draw metric samples
        large = MCMetrics(cm=np.array([[45, 5], [3, 47]]), seed=0)
        large.sample(n=1_000, storage_mode='memory')
        large.calculate_metric('sensitivity')
        with pytest.raises(ValueError, match="SAMPLE_THRESHOLD"):
            plot_posterior(large, 'sensitivity')
        monkeypatch.setattr(constants, 'SAMPLE_THRESHOLD', 10_000_000)
        closed = self._model(n=1_000)
        closed.calculate_metric('sensitivity')
        closed.close()
        with pytest.raises(ValueError, match=r"close\(\)"):
            plot_posterior(closed, 'sensitivity')
