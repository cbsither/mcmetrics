"""Cross-validation integration for MCMetrics.

This module provides CVMetrics class for integrating Bayesian metric uncertainty
quantification with scikit-learn cross-validation workflows.
"""

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.model_selection import StratifiedKFold, check_cv
from sklearn.utils import indexable
from sklearn.utils.multiclass import type_of_target, unique_labels

from mcmetrics import constants, utils
from mcmetrics.core import MCMetrics, _format_bytes
from mcmetrics.metrics import MetricResults, MetricsCalculator
from mcmetrics.sampler import SeedLike, _child_seed, _seed_sequence

__all__ = ["CVMetrics"]


def _take(data: Any, indices: np.ndarray) -> Any:
    """Rows of data at the given indices (arrays, sparse matrices, DataFrames, lists)."""
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    if isinstance(data, (list, tuple)):
        return [data[i] for i in indices]
    return data[indices]


class CVMetrics:
    """Cross-validation with Bayesian metric uncertainty quantification.

    This class integrates sklearn cross-validation with MCMetrics to provide
    uncertainty quantification for metrics across CV folds. For each fold,
    posterior samples are generated and metrics are calculated with credible
    intervals.

    Every fold uses the same class labels (all classes in ``y``, or
    ``labels``), so folds where a class is missing still line up.

    Supported CV strategies (any sklearn CV splitter):
    - KFold, StratifiedKFold
    - LeaveOneOut, LeavePOut
    - ShuffleSplit (Monte Carlo CV)
    - TimeSeriesSplit
    - GroupKFold and other group splitters (pass ``groups`` to ``fit``)
    - Any custom BaseCrossValidator

    Attributes:
        estimator: Sklearn estimator to evaluate.
        cv: Cross-validation splitter.
        n_samples: Number of posterior samples per fold.
        metrics: List of metrics to calculate.
        fold_results: Results for each fold.
        aggregated_results: Aggregated results across folds.

    Example:
        >>> from sklearn.linear_model import LogisticRegression
        >>> from sklearn.model_selection import StratifiedKFold
        >>>
        >>> cv_model = CVMetrics(
        ...     estimator=LogisticRegression(),
        ...     cv=StratifiedKFold(n_splits=5),
        ...     n_samples=100_000,
        ...     metrics=['sensitivity', 'specificity']
        ... )
        >>> cv_model.fit(X, y)
        >>> results = cv_model.get_results()
    """

    def __init__(
        self,
        estimator: BaseEstimator,
        cv: Any = None,
        n_samples: int = 100_000,
        metrics: str | Sequence[str] | None = None,
        class_names: list[str] | None = None,
        n_threads: int | None = None,
        prior: float | int | np.ndarray | None = None,
        labels: Sequence | np.ndarray | None = None,
        seed: SeedLike = None,
    ):
        """Initialize CVMetrics.

        Args:
            estimator: Sklearn estimator (must implement fit/predict).
            cv: A scikit-learn splitter (any KFold, ShuffleSplit or group
                splitter), a number of folds, or an iterable of (train, test)
                index arrays. A number of folds, and the default, give
                stratified folds (5 by default).
            n_samples: Posterior samples per fold (default: 100,000; at most
                ``constants.SAMPLE_THRESHOLD``, because the folds' samples
                are pooled).
            metrics: Metrics to calculate (default: accuracy, sensitivity,
                specificity).
            class_names: List of class names (optional), one per class.
            n_threads: Number of threads for sampling (default: auto).
            prior: Dirichlet prior added to every cell in every fold (scalar
                or array, default: 1 / number of classes).
            labels: Every class label, in matrix order (optional; default:
                the classes found in ``y``).
            seed: Seed for reproducible sampling. An int or SeedSequence
                gives the same samples on every ``fit``, like sklearn's
                ``random_state``; None gives different samples each time.

        Example:
            >>> cv_model = CVMetrics(
            ...     estimator=RandomForestClassifier(),
            ...     cv=StratifiedKFold(n_splits=10),
            ...     n_samples=50_000,
            ...     metrics=['sensitivity', 'specificity', 'ppv']
            ... )
        """
        self.estimator = estimator
        self.cv = cv if cv is not None else StratifiedKFold(n_splits=5)
        self.n_samples = utils.validate_sample_size(n_samples)
        if self.n_samples > constants.SAMPLE_THRESHOLD:
            raise ValueError(
                f"n_samples must be at most {constants.SAMPLE_THRESHOLD:,} for CVMetrics: "
                "every fold keeps its samples so they can be pooled across folds."
            )
        if n_threads is not None:
            utils.get_optimal_thread_count(1, n_threads)  # validates n_threads
        self.n_threads = n_threads
        if class_names is not None:
            utils.validate_class_names(class_names, len(class_names))
        self.class_names = class_names
        self.prior = self._check_prior(prior)
        self.labels = utils.validate_labels(labels) if labels is not None else None
        self.seed = seed

        # Metric names as given (validated); results use canonical names
        if metrics is None:
            metrics = ["accuracy", "sensitivity", "specificity"]
        self.metrics = utils.validate_metrics_list(metrics)
        self._canonical_metrics = MetricsCalculator.resolve_metrics(self.metrics)

        # Results storage
        self.fold_results: list[dict[str, Any]] = []
        self.aggregated_results: MetricResults = MetricResults()
        self._is_fitted = False

    def fit(
        self,
        X: Any,  # noqa: N803 (sklearn convention)
        y: Any,
        ci: float | None = None,
        groups: Any = None,
    ) -> "CVMetrics":
        """Fit estimator with cross-validation and calculate metrics.

        For each CV fold:
        1. Train estimator on training data
        2. Predict on test data
        3. Generate confusion matrix (over all classes)
        4. Sample posterior distribution
        5. Calculate metrics with credible intervals

        Args:
            X: Feature matrix (array, sparse matrix, DataFrame or list).
            y: Target labels.
            ci: Credible interval level (default: ``constants.DEFAULT_CI``).
            groups: Group labels for group splitters such as GroupKFold.

        Returns:
            Self for method chaining.

        Example:
            >>> cv_model.fit(X_train, y_train)
            >>> results = cv_model.get_fold_results(fold=0)
        """
        X, y, groups = indexable(X, y, groups)  # noqa: N806 (sparse matrices become CSR)
        y_arr = np.asarray(y)
        ci = constants.DEFAULT_CI if ci is None else ci
        utils.calculate_ci_bounds(ci)  # validate before any work
        if self.n_samples > constants.SAMPLE_THRESHOLD:
            raise ValueError(
                f"n_samples ({self.n_samples:,}) must be at most constants.SAMPLE_THRESHOLD "
                f"({constants.SAMPLE_THRESHOLD:,}) for CVMetrics: every fold keeps its "
                "samples so they can be pooled across folds."
            )
        target_type = type_of_target(y_arr)
        if target_type not in ("binary", "multiclass"):
            raise ValueError(
                f"CVMetrics needs class labels in y, but y is {target_type}. "
                "Use a classifier and the class labels it should predict."
            )
        if not is_classifier(self.estimator):
            warnings.warn(
                f"{type(self.estimator).__name__} is not a scikit-learn classifier; "
                "CVMetrics treats its predictions as class labels.",
                UserWarning,
                stacklevel=2,
            )

        present = unique_labels(y_arr).tolist()
        if self.labels is None:
            labels = present
        else:
            labels = self.labels
            missing = [label for label in present if label not in set(labels)]
            if missing:
                raise ValueError(
                    "labels must list every class. These values occur in y but are "
                    f"not in labels: {missing}"
                )
        if self.class_names is not None and len(self.class_names) != len(labels):
            raise ValueError(
                f"Number of class names ({len(self.class_names)}) must match the "
                f"number of classes ({len(labels)}: {labels})"
            )

        prior_shape = np.shape(self.prior)
        if prior_shape and prior_shape != (len(labels), len(labels)):
            raise ValueError(
                f"Prior array shape {prior_shape} must match the {len(labels)} classes "
                f"({len(labels)}x{len(labels)})."
            )
        # CVMetrics is for classifiers, so a number of folds is always stratified.
        splitter = check_cv(self.cv, y_arr, classifier=True)
        self._warn_if_memory_heavy(splitter, X, y_arr, groups, len(labels))
        seeds = _seed_sequence(self.seed)
        fold_results = []

        for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X, y_arr, groups)):
            X_train, X_test = _take(X, train_idx), _take(X, test_idx)  # noqa: N806
            y_train, y_test = y_arr[train_idx], y_arr[test_idx]

            estimator_clone = clone(self.estimator)
            estimator_clone.fit(X_train, y_train)
            y_pred = estimator_clone.predict(X_test)
            pred_type = type_of_target(y_pred)
            if pred_type not in ("binary", "multiclass"):
                raise ValueError(
                    f"The estimator's predictions in fold {fold_idx} are {pred_type}, "
                    "not class labels; CVMetrics needs a classifier."
                )

            fold_model = MCMetrics(
                model_name=f"fold_{fold_idx}",
                y_true=y_test,
                y_pred=y_pred,
                labels=labels,
                class_names=self.class_names,
                prior=self.prior,
                seed=_child_seed(seeds, fold_idx),
            )
            fold_model.sample(
                n=self.n_samples,
                metrics=self._canonical_metrics,
                storage_mode="memory",
                n_threads=self.n_threads,
            )
            fold_model.calculate_metric(self._canonical_metrics, ci=ci)

            fold_results.append(
                {
                    "fold": fold_idx,
                    "train_size": len(train_idx),
                    "test_size": len(test_idx),
                    "confusion_matrix": fold_model.confusion_matrix,
                    "metrics": fold_model.get_results(),
                    "model": fold_model,
                }
            )

        if not fold_results:
            raise ValueError("The cross-validation splitter produced no folds.")

        # Replace the previous fit only once this one has fully succeeded.
        previous = (self.fold_results, self.aggregated_results, self._is_fitted)
        self.fold_results = fold_results
        try:
            self._aggregate_results(ci)
        except BaseException:
            self.fold_results, self.aggregated_results, self._is_fitted = previous
            raise
        self._is_fitted = True
        return self

    @staticmethod
    def _check_prior(prior: Any) -> Any:
        """Check a prior before any fold is trained (its shape is checked in fit)."""
        if prior is None:  # 1 / number of classes, known when fit sees the classes
            return None
        try:
            shape = np.shape(prior)
        except ValueError:  # ragged nested lists
            raise ValueError(
                "Prior must be a number or a square array, one row and column per class"
            ) from None
        if shape and (len(shape) != 2 or shape[0] != shape[1]):
            raise ValueError(f"Prior array must be square, got shape {shape}")
        utils.validate_prior(prior, shape if shape else (2, 2))
        return prior

    def _warn_if_memory_heavy(
        self, splitter: Any, features: Any, y: np.ndarray, groups: Any, n_classes: int
    ) -> None:
        """Warn when the folds together would keep a lot of samples in RAM."""
        try:
            n_folds = splitter.get_n_splits(features, y, groups)
        except (TypeError, ValueError):
            return
        per_sample = 8 * (n_classes * n_classes + n_classes * len(self._canonical_metrics))
        expected = n_folds * self.n_samples * per_sample
        if expected > constants.MEMORY_WARNING_BYTES:
            warnings.warn(
                f"{n_folds} folds x {self.n_samples:,} posterior samples will keep about "
                f"{_format_bytes(expected)} in RAM. Reduce n_samples if memory runs short.",
                UserWarning,
                stacklevel=3,
            )

    def _aggregate_results(self, ci: float) -> None:
        """Aggregate metric results across all folds.

        The folds' posteriors are pooled with equal weight (every fold has
        ``n_samples`` samples). For each metric and class this gives:
        - ``mean``: mean of the pooled samples (= mean of the fold means)
        - ``std``: standard deviation of the pooled samples, which includes
          both within-fold uncertainty and fold-to-fold variation
        - ``ci_lower``/``ci_upper``: credible interval of the pooled samples
        - ``std_across_folds``: standard deviation of the fold means (NaN
          with a single fold)
        - ``min``/``max``: smallest and largest fold mean
        - ``fold_means``/``fold_stds``: the per-fold values
        """
        cil, ciu = utils.calculate_ci_bounds(ci)
        self.aggregated_results = MetricResults()

        class_names = list(self.fold_results[0]["metrics"][self._canonical_metrics[0]])

        for metric_name in self._canonical_metrics:
            metric_aggregated = {}
            for class_name in class_names:
                fold_stats = [
                    fold["metrics"][metric_name][class_name] for fold in self.fold_results
                ]
                means = [float(s["mean"]) for s in fold_stats]
                stds = [float(s["std"]) for s in fold_stats]
                pooled = np.concatenate([np.asarray(s["samples"]) for s in fold_stats])
                stats, _ = utils.summarize_samples(pooled, cil, ciu)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    across = float(np.std(means, ddof=1)) if len(means) > 1 else float("nan")

                metric_aggregated[class_name] = {
                    "mean": stats["mean"],
                    "std": stats["std"],
                    "std_across_folds": across,
                    "min": float(np.min(means)),
                    "max": float(np.max(means)),
                    "ci_lower": stats["ci_lower"],
                    "ci_upper": stats["ci_upper"],
                    "fold_means": means,
                    "fold_stds": stds,
                }

            self.aggregated_results[metric_name] = metric_aggregated

    def get_results(self, aggregate: bool = True) -> MetricResults | list[dict[str, Any]]:
        """Get cross-validation results.

        Args:
            aggregate: If True, return aggregated results across folds.
                      If False, return individual fold results.

        Returns:
            Aggregated results (metric → class → statistics), or a list with
            one result dict per fold.

        Raises:
            RuntimeError: If fit() hasn't been called yet.

        Example:
            >>> # Aggregated results
            >>> agg_results = cv_model.get_results(aggregate=True)
            >>> print(agg_results['sensitivity']['Class 0']['mean'])
            >>>
            >>> # Individual fold results
            >>> fold_results = cv_model.get_results(aggregate=False)
            >>> print(fold_results[0]['metrics']['sensitivity'])
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, y) first.")

        if aggregate:
            return self.aggregated_results
        return self.fold_results

    def get_fold_results(self, fold: int) -> dict[str, Any]:
        """Get results for a specific fold.

        Args:
            fold: Fold index (0-indexed).

        Returns:
            Dictionary with fold results.

        Raises:
            IndexError: If fold index is invalid.

        Example:
            >>> fold_0_results = cv_model.get_fold_results(0)
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, y) first.")

        if fold < 0 or fold >= len(self.fold_results):
            raise IndexError(
                f"Fold {fold} out of range. Valid range: 0-{len(self.fold_results) - 1}"
            )

        return self.fold_results[fold]

    def get_fold_models(self) -> list[MCMetrics]:
        """Get MCMetrics instances for all folds.

        Returns:
            List of MCMetrics instances, one per fold.

        Example:
            >>> models = cv_model.get_fold_models()
            >>> model_fold_0 = models[0]
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, y) first.")

        return [fold["model"] for fold in self.fold_results]

    def summary(self) -> dict[str, dict[str, dict[str, float]]]:
        """Get concise summary of aggregated results.

        Returns:
            Dictionary with metric → class → summary statistics.

        Example:
            >>> summary = cv_model.summary()
            >>> sens_class0 = summary['sensitivity']['Class 0']
            >>> print(f"{sens_class0['mean']:.3f} ± {sens_class0['std']:.3f}")
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, y) first.")

        summary = MetricResults()

        for metric_name, metric_data in self.aggregated_results.items():
            summary[metric_name] = {}

            for class_name, class_stats in metric_data.items():
                summary[metric_name][class_name] = {
                    "mean": class_stats["mean"],
                    "std": class_stats["std"],
                    "std_across_folds": class_stats["std_across_folds"],
                    "ci_lower": class_stats["ci_lower"],
                    "ci_upper": class_stats["ci_upper"],
                }

        return summary

    def __repr__(self) -> str:
        """String representation."""
        status = f"fitted, {len(self.fold_results)} folds" if self._is_fitted else "not fitted"

        cv_text = f"{self.cv}-fold" if isinstance(self.cv, int) else self.cv.__class__.__name__
        return (
            f"CVMetrics(estimator={self.estimator.__class__.__name__}, "
            f"cv={cv_text}, "
            f"n_samples={self.n_samples:,}, "
            f"metrics={len(self.metrics)}, "
            f"status={status})"
        )
