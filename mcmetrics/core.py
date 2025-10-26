"""Core MCMetrics class for Bayesian metric uncertainty quantification.

This module provides the main user-facing MCMetrics class that orchestrates
sampling, storage, and metric calculation.
"""

from typing import Optional, Union, List, Dict, Any
import pickle
import numpy as np
from sklearn.metrics import confusion_matrix as sklearn_cm

from mcmetrics import constants
from mcmetrics import utils
from mcmetrics.storage import StorageFactory, SampleStorage
from mcmetrics.sampler import Sampler
from mcmetrics.metrics import MetricsCalculator


class MCMetrics:
    """Monte Carlo Metrics for Bayesian uncertainty quantification.

    This class generates posterior samples from a confusion matrix using
    Bayesian inference with a Dirichlet prior, then calculates performance
    metrics with credible intervals.

    The class automatically handles different sample sizes:
    - Small samples (≤10M): Stored in memory, full flexibility
    - Large samples (>10M): Streaming mode, metrics specified a priori

    Attributes:
        model_name: Name identifier for the model.
        confusion_matrix: Observed confusion matrix.
        prior: Prior distribution parameters.
        class_names: List of class names.
        storage: Storage backend for samples.
        sampler: Sampler for generating posterior samples.
        calculator: Calculator for computing metrics.

    Example:
        >>> # Simple usage
        >>> model = MCMetrics(cm=confusion_matrix, model_name="my_model")
        >>> model.sample(n=100_000)
        >>> model.calculate_metric('sensitivity')
        >>> results = model.get_results('sensitivity')

        >>> # Large sample with pre-specified metrics
        >>> model = MCMetrics(cm=confusion_matrix)
        >>> model.sample(n=50_000_000, metrics=['sensitivity', 'specificity'])
        >>> results = model.get_results()
    """

    def __init__(self,
                 model_name: str = "model",
                 cm: Optional[np.ndarray] = None,
                 y_true: Optional[np.ndarray] = None,
                 y_pred: Optional[np.ndarray] = None,
                 prior: Union[float, int, np.ndarray] = 1,
                 class_names: Optional[List[str]] = None):
        """Initialize MCMetrics.

        Args:
            model_name: Name for the model (default: "model").
            cm: Confusion matrix array (rows=actual, cols=predicted).
            y_true: True labels (alternative to cm).
            y_pred: Predicted labels (alternative to cm).
            prior: Prior distribution (scalar or array, default: 1).
            class_names: List of class names (optional).

        Raises:
            ValueError: If neither cm nor (y_true, y_pred) provided.
        """
        # Get confusion matrix
        if cm is not None:
            self.confusion_matrix = np.array(cm).astype('float64')
        elif y_true is not None and y_pred is not None:
            self.confusion_matrix = sklearn_cm(y_true, y_pred).astype('float64')
        else:
            raise ValueError(
                "Either confusion matrix (cm) or true and predicted labels "
                "(y_true, y_pred) must be provided."
            )

        # Validate confusion matrix
        utils.validate_confusion_matrix(self.confusion_matrix)

        # Store model name
        self.model_name = model_name

        # Validate and store prior
        self.prior = utils.validate_prior(prior, self.confusion_matrix.shape)

        # Matrix dimensions
        self.matrix_size = self.confusion_matrix.shape[0]
        self.matrix_shape = self.confusion_matrix.shape

        # Validate and store class names
        if class_names is None:
            self.class_names = [f"Class {i}" for i in range(self.matrix_size)]
        else:
            utils.validate_class_names(class_names, self.matrix_size)
            self.class_names = class_names

        # Components (initialized during sampling)
        self.storage: Optional[SampleStorage] = None
        self.sampler: Optional[Sampler] = None
        self.calculator: Optional[MetricsCalculator] = None

        # Tracking
        self._sample_count = 0
        self._is_streaming = False
        self._streaming_metrics = None

    def sample(self,
               n: int,
               metrics: Optional[Union[str, List[str]]] = None,
               storage_mode: str = 'auto',
               n_threads: int = -1,
               resample: bool = False) -> 'MCMetrics':
        """Generate posterior confusion matrix samples.

        For n ≤ SAMPLE_THRESHOLD (default 10M): Samples are stored, allowing
        flexible metric calculation afterward.

        For n > SAMPLE_THRESHOLD: Streaming mode is used, requiring metrics
        to be specified a priori. Summary statistics are computed on-the-fly.

        Args:
            n: Number of samples to generate.
            metrics: Metrics to calculate (required for large n).
            storage_mode: Storage mode ('auto', 'memory', 'disk', 'streaming').
            n_threads: Number of threads (-1 for auto-detect).
            resample: If True, regenerate samples (discards existing).

        Returns:
            Self for method chaining.

        Raises:
            ValueError: If metrics not specified for large sample sizes.

        Example:
            >>> model.sample(n=100_000)  # Small, exploratory
            >>> model.sample(n=50_000_000, metrics=['sensitivity', 'specificity'])
        """
        utils.validate_sample_size(n)

        # Check if streaming mode required
        if storage_mode == 'auto' and n > constants.SAMPLE_THRESHOLD:
            storage_mode = 'streaming'

        if storage_mode == 'streaming' and metrics is None:
            raise ValueError(
                f"For sample sizes > {constants.SAMPLE_THRESHOLD:,}, "
                f"metrics must be specified a priori. "
                f"Example: model.sample(n={n}, metrics=['sensitivity', 'specificity'])"
            )

        # Convert metrics to list
        if metrics is not None:
            metrics = utils.validate_metrics_list(metrics)

        # Initialize or reset storage
        if self.storage is None or resample:
            self.storage = StorageFactory.create(
                n_samples=n,
                matrix_shape=self.matrix_shape,
                mode=storage_mode,
                metrics=metrics
            )
            self._sample_count = 0
            self._is_streaming = (storage_mode == 'streaming')
            self._streaming_metrics = metrics

        # Initialize sampler
        if self.sampler is None or resample:
            self.sampler = Sampler(
                confusion_matrix=self.confusion_matrix,
                prior=self.prior,
                n_threads=n_threads
            )

        # Generate samples
        self.sampler.generate(n, self.storage)
        self._sample_count = self.storage.get_sample_count()

        # Initialize calculator
        self.calculator = MetricsCalculator(
            storage=self.storage,
            class_names=self.class_names
        )

        return self  # Allow method chaining

    def calculate_metric(self,
                        metric: Union[str, List[str]],
                        ci: float = constants.DEFAULT_CI,
                        cil: Optional[float] = None,
                        ciu: Optional[float] = None) -> 'MCMetrics':
        """Calculate metrics from posterior samples.

        Args:
            metric: Metric name(s) to calculate.
            ci: Credible interval level (default: 0.95).
            cil: Lower CI bound (optional).
            ciu: Upper CI bound (optional).

        Returns:
            Self for method chaining.

        Raises:
            RuntimeError: If samples haven't been generated yet.
            ValueError: If metric unavailable in streaming mode.

        Example:
            >>> model.calculate_metric('sensitivity')
            >>> model.calculate_metric(['sensitivity', 'specificity'], ci=0.90)
        """
        if self.calculator is None:
            raise RuntimeError(
                "Samples must be generated first. Call model.sample(n) first."
            )

        # Convert to list
        metrics = utils.validate_metrics_list(metric)

        # Check streaming mode restrictions
        if self._is_streaming:
            unavailable = set(metrics) - set(self._streaming_metrics or [])
            if unavailable:
                raise ValueError(
                    f"Metrics {unavailable} not available in streaming mode. "
                    f"Available metrics: {self._streaming_metrics}"
                )

        # Calculate metrics
        self.calculator.calculate(metrics, ci, cil, ciu)

        return self  # Allow method chaining

    def get_results(self,
                   metric: Optional[Union[str, List[str]]] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Get calculated metric results.

        Args:
            metric: Specific metric(s) to retrieve (None = all calculated).

        Returns:
            Dictionary mapping metric → class → statistics.
            Statistics include: mean, std, ci_lower, ci_upper.

        Raises:
            RuntimeError: If calculator not initialized.
            ValueError: If requested metric hasn't been calculated.

        Example:
            >>> results = model.get_results('sensitivity')
            >>> print(results['sensitivity']['Class 0']['mean'])
            >>> all_results = model.get_results()  # All calculated metrics
        """
        if self.calculator is None:
            raise RuntimeError(
                "No metrics calculated yet. Call model.calculate_metric() first."
            )

        if metric is None:
            # Return all calculated metrics
            return self.calculator.results

        # Get specific metrics
        metrics = utils.validate_metrics_list(metric)
        results = {}

        for m in metrics:
            if m not in self.calculator.results:
                raise ValueError(
                    f"Metric '{m}' has not been calculated. "
                    f"Call model.calculate_metric('{m}') first."
                )
            results[m] = self.calculator.results[m]

        return results

    def get_summary(self,
                   metric: str,
                   class_name: Optional[str] = None) -> Dict[str, Any]:
        """Get summary statistics for a metric and class.

        Args:
            metric: Metric name.
            class_name: Class name (None = all classes).

        Returns:
            Dictionary with summary statistics.

        Example:
            >>> summary = model.get_summary('sensitivity', 'Class 0')
            >>> print(f"Mean: {summary['mean']:.3f} ± {summary['std']:.3f}")
        """
        results = self.get_results(metric)

        if class_name is not None:
            if class_name not in results[metric]:
                raise ValueError(f"Class '{class_name}' not found")
            return results[metric][class_name]

        return results[metric]

    def save(self, filepath: str) -> None:
        """Save MCMetrics object to file using pickle.

        Args:
            filepath: Path to save file.

        Note:
            Large HDF5 storage backends are NOT saved by pickle.
            For large datasets, save results separately.

        Example:
            >>> model.save('my_model.pkl')
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filepath: str) -> 'MCMetrics':
        """Load MCMetrics object from file.

        Args:
            filepath: Path to saved file.

        Returns:
            Loaded MCMetrics instance.

        Example:
            >>> model = MCMetrics.load('my_model.pkl')
        """
        with open(filepath, 'rb') as f:
            return pickle.load(f)

    def close(self) -> None:
        """Clean up resources (close storage, delete temp files)."""
        if self.storage is not None:
            self.storage.close()

    def __enter__(self) -> 'MCMetrics':
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - clean up resources."""
        self.close()

    def __repr__(self) -> str:
        """String representation."""
        samples_info = f"{self._sample_count:,} samples" if self._sample_count > 0 else "no samples"
        mode = "streaming" if self._is_streaming else "storage"
        return (
            f"MCMetrics(model='{self.model_name}', "
            f"classes={self.matrix_size}, "
            f"{samples_info}, "
            f"mode={mode})"
        )

    # Convenience properties
    @property
    def n_samples(self) -> int:
        """Number of generated samples."""
        return self._sample_count

    @property
    def n_classes(self) -> int:
        """Number of classes."""
        return self.matrix_size

    @property
    def is_streaming(self) -> bool:
        """Whether in streaming mode."""
        return self._is_streaming


# Convenience factory functions (for backward compatibility / ease of use)
def mcmetrics(*args, **kwargs) -> MCMetrics:
    """Factory function to create MCMetrics instance.

    Alias for MCMetrics() constructor.

    Returns:
        MCMetrics instance.

    Example:
        >>> model = mcmetrics(cm=my_cm, model_name="test")
    """
    return MCMetrics(*args, **kwargs)


def mc(*args, **kwargs) -> MCMetrics:
    """Short alias for creating MCMetrics instance.

    Returns:
        MCMetrics instance.

    Example:
        >>> model = mc(cm=my_cm)
    """
    return MCMetrics(*args, **kwargs)
