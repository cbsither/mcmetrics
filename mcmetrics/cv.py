"""Cross-validation integration for MCMetrics.

This module provides CVMetrics class for integrating Bayesian metric uncertainty
quantification with scikit-learn cross-validation workflows.
"""

from typing import Optional, Union, List, Dict, Any
import numpy as np
from sklearn.model_selection import StratifiedKFold, BaseCrossValidator
from sklearn.base import BaseEstimator, clone

from mcmetrics import constants
from mcmetrics.core import MCMetrics


class CVMetrics:
    """Cross-validation with Bayesian metric uncertainty quantification.

    This class integrates sklearn cross-validation with MCMetrics to provide
    uncertainty quantification for metrics across CV folds. For each fold,
    posterior samples are generated and metrics are calculated with credible
    intervals.

    Supported CV strategies (any sklearn CV splitter):
    - KFold, StratifiedKFold
    - LeaveOneOut, LeavePOut
    - ShuffleSplit (Monte Carlo CV)
    - TimeSeriesSplit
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

    def __init__(self,
                 estimator: BaseEstimator,
                 cv: Optional[BaseCrossValidator] = None,
                 n_samples: int = 100_000,
                 metrics: Optional[Union[str, List[str]]] = None,
                 class_names: Optional[List[str]] = None,
                 n_threads: int = -1,
                 prior: Union[float, int, np.ndarray] = 1):
        """Initialize CVMetrics.

        Args:
            estimator: Sklearn estimator (must implement fit/predict).
            cv: Cross-validation splitter (default: 5-fold).
            n_samples: Posterior samples per fold (default: 100,000).
            metrics: Metrics to calculate (required for large n_samples).
            class_names: List of class names (optional).
            n_threads: Number of threads for sampling (default: auto).
            prior: Prior distribution (scalar or array, default: 1).

        Example:
            >>> cv_model = CVMetrics(
            ...     estimator=RandomForestClassifier(),
            ...     cv=StratifiedKFold(n_splits=10),
            ...     n_samples=50_000,
            ...     metrics=['sensitivity', 'specificity', 'ppv'],
            ...     prior=1  # Uniform prior
            ... )
        """
        self.estimator = estimator
        self.cv = cv if cv is not None else StratifiedKFold(n_splits=5)
        self.n_samples = n_samples
        self.n_threads = n_threads
        self.class_names = class_names
        self.prior = prior

        # Convert metrics to list
        if metrics is None:
            self.metrics = ['accuracy', 'sensitivity', 'specificity']
        elif isinstance(metrics, str):
            self.metrics = [metrics]
        else:
            self.metrics = metrics

        # Results storage
        self.fold_results: List[Dict[str, Any]] = []
        self.aggregated_results: Dict[str, Any] = {}
        self._is_fitted = False

    def fit(self,  # pylint: disable=invalid-name
            X: np.ndarray,
            y: np.ndarray,
            ci: float = constants.DEFAULT_CI) -> 'CVMetrics':
        """Fit estimator with cross-validation and calculate metrics.

        For each CV fold:
        1. Train estimator on training data
        2. Predict on test data
        3. Generate confusion matrix
        4. Sample posterior distribution
        5. Calculate metrics with credible intervals

        Args:
            X: Feature matrix.
            y: Target labels.
            ci: Credible interval level (default: 0.95).

        Returns:
            Self for method chaining.

        Example:
            >>> cv_model.fit(X_train, y_train)
            >>> results = cv_model.get_fold_results(fold=0)
        """
        self.fold_results = []

        # Iterate through CV splits
        for fold_idx, (train_idx, test_idx) in enumerate(self.cv.split(X, y)):
            # Split data
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Clone and fit estimator
            estimator_clone = clone(self.estimator)
            estimator_clone.fit(X_train, y_train)

            # Predict
            y_pred = estimator_clone.predict(X_test)

            # Create MCMetrics instance for this fold
            fold_model = MCMetrics(
                model_name=f"fold_{fold_idx}",
                y_true=y_test,
                y_pred=y_pred,
                class_names=self.class_names,
                prior=self.prior
            )

            # Generate samples and calculate metrics
            fold_model.sample(n=self.n_samples, metrics=self.metrics, n_threads=self.n_threads)
            fold_model.calculate_metric(self.metrics, ci=ci)

            # Store results
            fold_results = {
                'fold': fold_idx,
                'train_size': len(train_idx),
                'test_size': len(test_idx),
                'confusion_matrix': fold_model.confusion_matrix,
                'metrics': fold_model.get_results(),
                'model': fold_model
            }

            self.fold_results.append(fold_results)

        # Aggregate results across folds
        self._aggregate_results()

        self._is_fitted = True

        return self

    def _aggregate_results(self) -> None:
        """Aggregate metric results across all folds.

        For each metric and class, computes:
        - Mean of fold means
        - Pooled standard deviation
        - Minimum/maximum values across folds
        - Fold-to-fold variability
        """
        if not self.fold_results:
            return

        self.aggregated_results = {}

        # Get all metrics calculated
        first_fold_metrics = self.fold_results[0]['metrics']

        for metric_name in first_fold_metrics:
            metric_aggregated = {}

            # Get all class names
            class_names = list(first_fold_metrics[metric_name].keys())

            for class_name in class_names:
                # Collect values across folds
                means = []
                stds = []
                ci_lowers = []
                ci_uppers = []

                for fold in self.fold_results:
                    class_stats = fold['metrics'][metric_name][class_name]
                    means.append(class_stats['mean'])
                    stds.append(class_stats['std'])
                    ci_lowers.append(class_stats['ci_lower'])
                    ci_uppers.append(class_stats['ci_upper'])

                # Aggregate statistics
                metric_aggregated[class_name] = {
                    'mean': np.mean(means),
                    'std': np.mean(stds),  # Average within-fold std
                    'std_across_folds': np.std(means),  # Between-fold variability
                    'min': np.min(means),
                    'max': np.max(means),
                    'ci_lower': np.mean(ci_lowers),
                    'ci_upper': np.mean(ci_uppers),
                    'fold_means': means,
                    'fold_stds': stds
                }

            self.aggregated_results[metric_name] = metric_aggregated

    def get_results(self,
                   aggregate: bool = True) -> Dict[str, Any]:
        """Get cross-validation results.

        Args:
            aggregate: If True, return aggregated results across folds.
                      If False, return individual fold results.

        Returns:
            Dictionary with results.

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

    def get_fold_results(self, fold: int) -> Dict[str, Any]:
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
                f"Fold {fold} out of range. "
                f"Valid range: 0-{len(self.fold_results) - 1}"
            )

        return self.fold_results[fold]

    def get_fold_models(self) -> List[MCMetrics]:
        """Get MCMetrics instances for all folds.

        Returns:
            List of MCMetrics instances, one per fold.

        Example:
            >>> models = cv_model.get_fold_models()
            >>> model_fold_0 = models[0]
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit(X, y) first.")

        return [fold['model'] for fold in self.fold_results]

    def summary(self) -> Dict[str, Dict[str, Dict[str, float]]]:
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

        summary = {}

        for metric_name, metric_data in self.aggregated_results.items():
            summary[metric_name] = {}

            for class_name, class_stats in metric_data.items():
                summary[metric_name][class_name] = {
                    'mean': class_stats['mean'],
                    'std': class_stats['std'],
                    'std_across_folds': class_stats['std_across_folds'],
                    'ci_lower': class_stats['ci_lower'],
                    'ci_upper': class_stats['ci_upper']
                }

        return summary

    def __repr__(self) -> str:
        """String representation."""
        n_folds = self.cv.get_n_splits() if hasattr(self.cv, 'get_n_splits') else "?"
        status = "fitted" if self._is_fitted else "not fitted"

        return (
            f"CVMetrics(estimator={self.estimator.__class__.__name__}, "
            f"cv={n_folds}-fold, "
            f"n_samples={self.n_samples:,}, "
            f"metrics={len(self.metrics)}, "
            f"status={status})"
        )
