"""Tests for CVMetrics cross-validation functionality."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from mcmetrics import CVMetrics, list_metrics

# Test data
X_TEST, Y_TEST = make_classification(n_samples=200, n_features=10, n_classes=2, random_state=42)


def test_cvmetrics_import():
    """Test if CVMetrics can be imported."""
    assert CVMetrics is not None, "CVMetrics cannot be imported"


def test_cvmetrics_initialization():
    """Test CVMetrics initialization."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(), cv=KFold(n_splits=3), n_samples=1_000, seed=0
    )

    assert cv_model is not None, "Should create CVMetrics instance"
    assert cv_model.n_samples == 1_000, "Sample count should match"
    assert cv_model.prior is None, "The default depends on the classes, which fit() sees"


def test_cvmetrics_custom_prior():
    """Test CVMetrics with custom prior."""
    prior = np.array([[2, 1], [1, 2]])
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=2),
        n_samples=5_000,
        prior=prior,
        seed=0,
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
        metrics=["sensitivity", "specificity"],
        seed=0,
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
        metrics=["sensitivity"],
        seed=0,
    )

    cv_model.fit(X_TEST, Y_TEST)
    results = cv_model.get_results(aggregate=True)

    assert "sensitivity" in results, "Should have sensitivity results"
    assert "Class 0" in results["sensitivity"], "Should have Class 0"
    assert "Class 1" in results["sensitivity"], "Should have Class 1"

    # Check statistics
    for class_name in ["Class 0", "Class 1"]:
        stats = results["sensitivity"][class_name]
        assert "mean" in stats, "Should have mean"
        assert "std" in stats, "Should have std"
        assert "std_across_folds" in stats, "Should have std_across_folds"
        assert "ci_lower" in stats, "Should have CI lower"
        assert "ci_upper" in stats, "Should have CI upper"


def test_cvmetrics_get_fold_results():
    """Test getting individual fold results."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42), cv=KFold(n_splits=3), n_samples=5_000, seed=0
    )

    cv_model.fit(X_TEST, Y_TEST)

    fold_0 = cv_model.get_fold_results(0)

    assert "fold" in fold_0, "Should have fold index"
    assert "metrics" in fold_0, "Should have metrics"
    assert "confusion_matrix" in fold_0, "Should have confusion matrix"
    assert fold_0["fold"] == 0, "Fold index should be 0"


def test_cvmetrics_get_fold_models():
    """Test getting fold MCMetrics instances."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42), cv=KFold(n_splits=3), n_samples=5_000, seed=0
    )

    cv_model.fit(X_TEST, Y_TEST)
    models = cv_model.get_fold_models()

    assert len(models) == 3, "Should have 3 fold models"
    assert all(hasattr(m, "get_results") for m in models), "All should be MCMetrics instances"


def test_cvmetrics_summary():
    """Test summary method."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=KFold(n_splits=3),
        n_samples=5_000,
        metrics=["sensitivity", "specificity"],
        seed=0,
    )

    cv_model.fit(X_TEST, Y_TEST)
    summary = cv_model.summary()

    assert "sensitivity" in summary, "Should have sensitivity"
    assert "specificity" in summary, "Should have specificity"


def test_cvmetrics_stratified_kfold():
    """Test with StratifiedKFold."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42),
        cv=StratifiedKFold(n_splits=5),
        n_samples=3_000,
        seed=0,
    )

    cv_model.fit(X_TEST, Y_TEST)

    assert len(cv_model.fold_results) == 5, "Should have 5 folds"


def test_cvmetrics_repr():
    """Test string representation."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(), cv=KFold(n_splits=3), n_samples=1_000, seed=0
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
    cv_model = CVMetrics(estimator=LogisticRegression(), cv=KFold(n_splits=3), seed=0)

    with pytest.raises(RuntimeError, match="not fitted"):
        cv_model.get_results()

    with pytest.raises(RuntimeError, match="not fitted"):
        cv_model.get_fold_results(0)

    with pytest.raises(RuntimeError, match="not fitted"):
        cv_model.summary()


def test_cvmetrics_invalid_fold_index():
    """Test that invalid fold index raises error."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42), cv=KFold(n_splits=3), seed=0
    )

    cv_model.fit(X_TEST, Y_TEST)

    with pytest.raises(IndexError):
        cv_model.get_fold_results(10)  # Out of range


# =========================================================================
# New tests (Phase 4g)
# =========================================================================


def test_get_fold_models_not_fitted():
    """get_fold_models before fit → RuntimeError."""
    cv_model = CVMetrics(estimator=LogisticRegression(), cv=KFold(n_splits=3), seed=0)
    with pytest.raises(RuntimeError, match="not fitted"):
        cv_model.get_fold_models()


def test_negative_fold_index():
    """Negative fold index → IndexError."""
    cv_model = CVMetrics(
        estimator=LogisticRegression(random_state=42), cv=KFold(n_splits=3), n_samples=1_000, seed=0
    )
    cv_model.fit(X_TEST, Y_TEST)

    with pytest.raises(IndexError):
        cv_model.get_fold_results(-1)


def test_list_metrics():
    """list_metrics() returns sorted list from public API."""
    result = list_metrics()
    assert isinstance(result, list)
    assert result == sorted(result)
    assert len(result) > 0
    assert "sensitivity" in result


def test_cvmetrics_invalid_metric_init():
    """CVMetrics with invalid metric name in constructor → ValueError."""
    with pytest.raises(ValueError, match="Unknown metric"):
        CVMetrics(
            estimator=LogisticRegression(), cv=KFold(n_splits=3), metrics=["bogus_metric"], seed=0
        )


# =========================================================================
# Fixes: labels across folds, splitters, inputs, aggregation, seeds
# =========================================================================


def _sorted_three_class_data():
    """3-class data sorted by label: unshuffled KFold leaves classes out of folds."""
    features, labels = make_classification(
        n_samples=90, n_features=6, n_informative=4, n_classes=3, random_state=0
    )
    order = np.argsort(labels, kind="stable")
    return features[order], labels[order]


def test_fit_keyword_arguments():
    """fit(X=..., y=...) works, as for sklearn estimators."""
    cv_model = CVMetrics(LogisticRegression(), cv=KFold(3), n_samples=1_000, seed=0)
    cv_model.fit(X=X_TEST, y=Y_TEST)
    assert cv_model._is_fitted


def test_class_missing_from_folds():
    features, labels = _sorted_three_class_data()
    cv_model = CVMetrics(
        LogisticRegression(max_iter=500),
        cv=KFold(n_splits=3),
        n_samples=1_000,
        metrics=["sensitivity"],
        seed=0,
    )
    cv_model.fit(features, labels)
    assert all(f["confusion_matrix"].shape == (3, 3) for f in cv_model.fold_results)
    assert list(cv_model.get_results()["sensitivity"]) == ["Class 0", "Class 1", "Class 2"]


def test_class_missing_from_folds_with_class_names():
    features, labels = _sorted_three_class_data()
    cv_model = CVMetrics(
        LogisticRegression(max_iter=500),
        cv=KFold(n_splits=3),
        n_samples=1_000,
        metrics=["sensitivity"],
        class_names=["a", "b", "c"],
        seed=0,
    )
    cv_model.fit(features, labels)
    assert list(cv_model.get_results()["sensitivity"]) == ["a", "b", "c"]


@pytest.mark.filterwarnings("ignore:The least populated class")
def test_rare_class_stratified():
    """A class with 4 members: one stratified fold lacks it."""
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    labels = np.array([0] * 50 + [1] * 50 + [2] * 4)
    features = rng.normal(size=(len(labels), 3)) + labels[:, None]
    cv_model = CVMetrics(
        RandomForestClassifier(n_estimators=10, random_state=0),
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
        n_samples=1_000,
        metrics=["sensitivity"],
        seed=0,
    )
    cv_model.fit(features, labels)
    assert len(cv_model.get_results()["sensitivity"]) == 3


def test_class_names_count_checked_before_fitting():
    cv_model = CVMetrics(
        LogisticRegression(), cv=KFold(3), n_samples=1_000, class_names=["a", "b", "c"], seed=0
    )
    with pytest.raises(ValueError, match="class names"):
        cv_model.fit(X_TEST, Y_TEST)


def test_labels_argument():
    cv_model = CVMetrics(
        LogisticRegression(), cv=KFold(3), n_samples=1_000, labels=[0, 1, 2], seed=0
    )
    cv_model.fit(X_TEST, Y_TEST)
    assert cv_model.fold_results[0]["confusion_matrix"].shape == (3, 3)

    bad = CVMetrics(LogisticRegression(), cv=KFold(3), n_samples=1_000, labels=[0], seed=0)
    with pytest.raises(ValueError, match="labels must list every class"):
        bad.fit(X_TEST, Y_TEST)


def test_leave_one_out_and_repr():
    from sklearn.model_selection import LeaveOneOut

    cv_model = CVMetrics(
        LogisticRegression(), cv=LeaveOneOut(), n_samples=200, metrics=["sensitivity"], seed=0
    )
    assert "LeaveOneOut" in repr(cv_model)
    cv_model.fit(X_TEST[:20], Y_TEST[:20])
    assert len(cv_model.fold_results) == 20
    assert "20 folds" in repr(cv_model)


def test_group_kfold():
    from sklearn.model_selection import GroupKFold

    groups = np.arange(len(Y_TEST)) % 4
    cv_model = CVMetrics(LogisticRegression(), cv=GroupKFold(n_splits=4), n_samples=1_000, seed=0)
    cv_model.fit(X_TEST, Y_TEST, groups=groups)
    assert len(cv_model.fold_results) == 4


def test_list_inputs_and_tuple_metrics():
    cv_model = CVMetrics(
        LogisticRegression(),
        cv=KFold(3),
        n_samples=1_000,
        metrics=("sensitivity", "recall"),
        seed=0,
    )
    cv_model.fit(X_TEST.tolist(), Y_TEST.tolist())
    assert list(cv_model.get_results()) == ["sensitivity"]


def test_aggregation_pools_fold_samples():
    """std and the interval come from the pooled fold posteriors."""
    cv_model = CVMetrics(
        LogisticRegression(), cv=KFold(3), n_samples=2_000, metrics=["sensitivity"], seed=0
    )
    cv_model.fit(X_TEST, Y_TEST)
    agg = cv_model.get_results()["sensitivity"]["Class 0"]
    pooled = np.concatenate(
        [f["metrics"]["sensitivity"]["Class 0"]["samples"] for f in cv_model.fold_results]
    )
    assert agg["mean"] == pytest.approx(np.mean(pooled))
    assert agg["std"] == pytest.approx(np.std(pooled, ddof=1))
    assert agg["ci_lower"] == pytest.approx(np.quantile(pooled, 0.025))
    assert agg["ci_upper"] == pytest.approx(np.quantile(pooled, 0.975))
    assert agg["std_across_folds"] == pytest.approx(np.std(agg["fold_means"], ddof=1))


def test_single_split_no_warning():
    import warnings

    from sklearn.model_selection import ShuffleSplit

    cv_model = CVMetrics(
        LogisticRegression(),
        cv=ShuffleSplit(n_splits=1, random_state=0),
        n_samples=1_000,
        metrics=["sensitivity"],
        seed=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cv_model.fit(X_TEST, Y_TEST)
    stats = cv_model.get_results()["sensitivity"]["Class 0"]
    assert np.isnan(stats["std_across_folds"])
    assert np.isfinite(stats["std"])


def test_seed_reproducible():
    results = []
    for _ in range(2):
        cv_model = CVMetrics(
            LogisticRegression(), cv=KFold(3), n_samples=1_000, metrics=["sensitivity"], seed=11
        )
        cv_model.fit(X_TEST, Y_TEST)
        results.append(cv_model.summary())
    assert results[0] == results[1]


def test_aliases_in_results():
    cv_model = CVMetrics(
        LogisticRegression(), cv=KFold(3), n_samples=1_000, metrics=["sensitivity"], seed=0
    )
    cv_model.fit(X_TEST, Y_TEST)
    assert cv_model.get_results()["recall"] is cv_model.get_results()["sensitivity"]
    assert "tpr" in cv_model.get_fold_results(0)["metrics"]


def test_n_samples_limit(monkeypatch):
    from mcmetrics import constants

    monkeypatch.setattr(constants, "SAMPLE_THRESHOLD", 10_000)
    with pytest.raises(ValueError, match="n_samples"):
        CVMetrics(LogisticRegression(), n_samples=20_000, seed=0)


def test_integer_cv():
    cv_model = CVMetrics(
        LogisticRegression(), cv=4, n_samples=1_000, metrics=["sensitivity"], seed=0
    )
    cv_model.fit(X_TEST, Y_TEST)
    assert len(cv_model.fold_results) == 4
    assert "4-fold" in repr(cv_model)


def test_seed_sequence_not_changed():
    seeds = np.random.SeedSequence(42)
    results = []
    for _ in range(2):
        cv_model = CVMetrics(
            LogisticRegression(), cv=KFold(3), n_samples=1_000, metrics=["sensitivity"], seed=seeds
        )
        results.append(cv_model.fit(X_TEST, Y_TEST).summary())
    assert results[0] == results[1]
    assert seeds.n_children_spawned == 0


# ---------------------------------------------------------------------------
# Input handling from the second audit
# ---------------------------------------------------------------------------


def _cv(estimator=None, **kwargs):
    kwargs.setdefault("n_samples", 2_000)
    kwargs.setdefault("seed", 0)
    return CVMetrics(
        estimator if estimator is not None else LogisticRegression(),
        cv=kwargs.pop("cv", 3),
        **kwargs,
    )


def test_coo_sparse_features_work_like_dense():
    sparse = pytest.importorskip("scipy.sparse")
    dense_result = _cv().fit(X_TEST, Y_TEST).get_results()["accuracy"]["Class 1"]["mean"]
    coo_result = (
        _cv().fit(sparse.coo_matrix(X_TEST), Y_TEST).get_results()["accuracy"]["Class 1"]["mean"]
    )
    assert coo_result == dense_result


def test_continuous_target_is_rejected():
    with pytest.raises(ValueError, match="needs class labels"):
        _cv().fit(X_TEST, np.linspace(0, 1, len(Y_TEST)))


def test_regressor_is_rejected_or_warned():
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor

    with (
        pytest.warns(UserWarning, match="not a scikit-learn classifier"),
        pytest.raises(ValueError, match="not class labels"),
    ):
        _cv(LinearRegression()).fit(X_TEST, Y_TEST)
    with pytest.warns(UserWarning, match="not a scikit-learn classifier"):
        _cv(DecisionTreeRegressor(random_state=0)).fit(X_TEST, Y_TEST)


def test_number_of_folds_is_stratified_even_for_unrecognised_classifiers():
    from sklearn.base import BaseEstimator

    class Wrapper(BaseEstimator):  # a classifier sklearn does not recognise as one
        def fit(self, features, y):
            self.model_ = LogisticRegression().fit(features, y)
            return self

        def predict(self, features):
            return self.model_.predict(features)

    order = np.argsort(Y_TEST)  # sorted labels: unstratified folds would hold one class
    with pytest.warns(UserWarning, match="not a scikit-learn classifier"):
        cv_model = _cv(Wrapper(), cv=5).fit(X_TEST[order], Y_TEST[order])
    for fold in cv_model.fold_results:
        assert fold["confusion_matrix"][1].sum() > 0  # every test fold has positives


def test_default_prior_is_one_over_the_number_of_classes():
    y = np.repeat([0, 1, 2], [90, 90, 20])  # in this order, every test fold lacks a class
    cv_model = _cv(cv=KFold(n_splits=3), metrics="accuracy").fit(X_TEST, y)
    for model in cv_model.get_fold_models():
        assert (model.confusion_matrix.sum(axis=1) == 0).any()
        np.testing.assert_array_equal(model.prior, np.full((3, 3), 1 / 3))
    assert cv_model.prior is None


def test_prior_is_checked_before_any_training():
    from sklearn.base import BaseEstimator, ClassifierMixin

    class MustNotTrain(ClassifierMixin, BaseEstimator):
        def fit(self, features, y):
            raise AssertionError("trained before the prior was checked")

    with pytest.raises(ValueError, match="positive"):
        _cv(prior=-1)
    with pytest.raises(ValueError, match="must match the 2 classes"):
        _cv(MustNotTrain(), prior=np.ones((3, 3))).fit(X_TEST, Y_TEST)


def test_sample_limit_is_checked_again_in_fit(monkeypatch):
    from mcmetrics import constants

    cv_model = _cv()
    monkeypatch.setattr(constants, "SAMPLE_THRESHOLD", 1_000)
    with pytest.raises(ValueError, match="SAMPLE_THRESHOLD"):
        cv_model.fit(X_TEST, Y_TEST)


def test_failed_refit_keeps_the_previous_results(monkeypatch):
    from mcmetrics.core import MCMetrics

    cv_model = _cv().fit(X_TEST, Y_TEST)
    before = cv_model.get_results()["accuracy"]["Class 1"]["mean"]

    def broken(self, *args, **kwargs):
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(MCMetrics, "sample", broken)
    with pytest.raises(RuntimeError, match="sampling failed"):
        cv_model.fit(X_TEST, Y_TEST)
    assert cv_model.get_results()["accuracy"]["Class 1"]["mean"] == before
    assert len(cv_model.fold_results) == 3
