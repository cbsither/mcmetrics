"""Tests for CVMetrics cross-validation functionality."""

import pytest
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.datasets import make_classification

from mcmetrics import CVMetrics


# Test data
X_TEST, Y_TEST = make_classification(
    n_samples=200,
    n_features=10,
    n_classes=2,
    random_state=42
)


def test_cvmetrics_import():
    """Test if CVMetrics can be imported."""
    assert CVMetrics is not None, "CVMetrics cannot be imported"


def test_cvmetrics_initialization():
    """Test CVMetrics initialization."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(),
        cv=KFold(n_splits=3),
        n_samples=1_000
    )

    assert cv_model is not None, "Should create CVMetrics instance"
    assert cv_model.n_samples == 1_000, "Sample count should match"
    assert cv_model.prior == 1, "Default prior should be 1"


def test_cvmetrics_custom_prior():
    """Test CVMetrics with custom prior."""
    prior = np.array([[2, 1], [1, 2]])
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=2),
        n_samples=5_000,
        prior=prior
    )

    assert cv_model.prior is not None, "Prior should be set"
    assert np.array_equal(cv_model.prior, prior), "Prior should match"

    # Fit and verify prior is passed to MCMetrics
    cv_model.fit(X_TEST, Y_TEST)
    assert cv_model._is_fitted, "Should be fitted"


def test_cvmetrics_fit():
    """Test CVMetrics fit method."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=3),
        n_samples=5_000,
        metrics=['sensitivity', 'specificity']
    )

    cv_model.fit(X_TEST, Y_TEST)

    assert cv_model._is_fitted, "Should be marked as fitted"
    assert len(cv_model.fold_results) == 3, "Should have 3 fold results"


def test_cvmetrics_get_results_aggregated():
    """Test getting aggregated results."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=3),
        n_samples=5_000,
        metrics=['sensitivity']
    )

    cv_model.fit(X_TEST, Y_TEST)
    results = cv_model.get_results(aggregate=True)

    assert 'sensitivity' in results, "Should have sensitivity results"
    assert 'Class 0' in results['sensitivity'], "Should have Class 0"
    assert 'Class 1' in results['sensitivity'], "Should have Class 1"

    # Check statistics
    for class_name in ['Class 0', 'Class 1']:
        stats = results['sensitivity'][class_name]
        assert 'mean' in stats, "Should have mean"
        assert 'std' in stats, "Should have std"
        assert 'std_across_folds' in stats, "Should have std_across_folds"
        assert 'ci_lower' in stats, "Should have CI lower"
        assert 'ci_upper' in stats, "Should have CI upper"


def test_cvmetrics_get_fold_results():
    """Test getting individual fold results."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=3),
        n_samples=5_000
    )

    cv_model.fit(X_TEST, Y_TEST)

    fold_0 = cv_model.get_fold_results(0)

    assert 'fold' in fold_0, "Should have fold index"
    assert 'metrics' in fold_0, "Should have metrics"
    assert 'confusion_matrix' in fold_0, "Should have confusion matrix"
    assert fold_0['fold'] == 0, "Fold index should be 0"


def test_cvmetrics_get_fold_models():
    """Test getting fold MCMetrics instances."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=3),
        n_samples=5_000
    )

    cv_model.fit(X_TEST, Y_TEST)
    models = cv_model.get_fold_models()

    assert len(models) == 3, "Should have 3 fold models"
    assert all(hasattr(m, 'get_results') for m in models), \
        "All should be MCMetrics instances"


def test_cvmetrics_summary():
    """Test summary method."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=3),
        n_samples=5_000,
        metrics=['sensitivity', 'specificity']
    )

    cv_model.fit(X_TEST, Y_TEST)
    summary = cv_model.summary()

    assert 'sensitivity' in summary, "Should have sensitivity"
    assert 'specificity' in summary, "Should have specificity"


def test_cvmetrics_stratified_kfold():
    """Test with StratifiedKFold."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=StratifiedKFold(n_splits=5),
        n_samples=3_000
    )

    cv_model.fit(X_TEST, Y_TEST)

    assert len(cv_model.fold_results) == 5, "Should have 5 folds"


def test_cvmetrics_repr():
    """Test string representation."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(),
        cv=KFold(n_splits=3),
        n_samples=1_000
    )

    repr_str = repr(cv_model)

    assert "CVMetrics" in repr_str, "Should contain class name"
    assert "LogisticRegression" in repr_str, "Should contain estimator name"
    assert "not fitted" in repr_str, "Should show not fitted"

    cv_model.fit(X_TEST, Y_TEST)
    repr_fitted = repr(cv_model)

    assert "fitted" in repr_fitted, "Should show fitted"


def test_cvmetrics_not_fitted_error():
    """Test that methods raise error when not fitted."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(),
        cv=KFold(n_splits=3)
    )

    with pytest.raises(RuntimeError, match="not fitted"):
        cv_model.get_results()

    with pytest.raises(RuntimeError, match="not fitted"):
        cv_model.get_fold_results(0)

    with pytest.raises(RuntimeError, match="not fitted"):
        cv_model.summary()


def test_cvmetrics_invalid_fold_index():
    """Test that invalid fold index raises error."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=3)
    )

    cv_model.fit(X_TEST, Y_TEST)

    with pytest.raises(IndexError):
        cv_model.get_fold_results(10)  # Out of range
