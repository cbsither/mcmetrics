"""Core MCMetrics class for Bayesian metric uncertainty quantification.

This module provides the main user-facing MCMetrics class that orchestrates
sampling, storage, and metric calculation.
"""

import copy
import os
import pickle
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix as sklearn_cm
from sklearn.utils.multiclass import unique_labels

from mcmetrics import constants, utils
from mcmetrics.hierarchy import Hierarchy, weak_points
from mcmetrics.metrics import MetricResults, MetricsCalculator
from mcmetrics.sampler import Sampler, SeedLike, WeightedSampler
from mcmetrics.storage import SampleStorage, StorageFactory

__all__ = ["MCMetrics", "mcmetrics", "mc"]


def _format_bytes(n_bytes: float) -> str:
    """Format a byte count as MB or GB."""
    return f"{n_bytes / 1e9:.1f} GB" if n_bytes >= 1e9 else f"{n_bytes / 1e6:.0f} MB"


class MCMetrics:
    """Monte Carlo Metrics for Bayesian uncertainty quantification.

    This class generates posterior samples from a confusion matrix using
    Bayesian inference with a Dirichlet prior, then calculates performance
    metrics with credible intervals.

    All samples live in RAM. The class handles different sample sizes:
    - Up to ``constants.SAMPLE_THRESHOLD`` (10M) samples: every sample is
      kept, so any metric can be calculated afterwards. A warning is issued
      when this could use a lot of memory.
    - Larger runs: streaming mode keeps only summaries of metrics chosen
      before sampling, so memory use does not grow with the number of samples.

    Attributes:
        model_name: Name identifier for the model.
        confusion_matrix: Observed confusion matrix.
        prior: Prior distribution parameters.
        labels: Class labels, in confusion matrix order.
        class_names: List of class names.
        hierarchy: Groups of test cases that belong together (None = all test
            cases are independent).
        storage: Storage backend for samples.
        sampler: Sampler for generating posterior samples.
        calculator: Calculator for computing metrics.

    Example:
        >>> # Simple usage
        >>> model = MCMetrics(cm=confusion_matrix, model_name="my_model", seed=0)
        >>> model.sample(n=100_000)
        >>> model.calculate_metric('sensitivity')
        >>> results = model.get_results('sensitivity')

        >>> # Large sample with pre-specified metrics
        >>> model = MCMetrics(cm=confusion_matrix)
        >>> model.sample(n=50_000_000, metrics=['sensitivity', 'specificity'])
        >>> model.calculate_metric(['sensitivity', 'specificity'])
        >>> results = model.get_results()

        >>> # Test cases from the same place are more alike than others
        >>> model = MCMetrics(y_true=y_true, y_pred=y_pred, hierarchy=places)
    """

    hierarchy: Hierarchy | None = None  # for models saved by versions without hierarchies

    def __init__(
        self,
        model_name: str = "model",
        cm: Any = None,
        y_true: Any = None,
        y_pred: Any = None,
        prior: float | int | np.ndarray | None = None,
        class_names: list[str] | None = None,
        labels: Sequence | np.ndarray | None = None,
        seed: SeedLike = None,
        hierarchy: Any = None,
        method: str = "weights",
    ):
        """Initialize MCMetrics.

        Args:
            model_name: Name for the model (default: "model").
            cm: Confusion matrix array (rows=actual, cols=predicted). Counts
                may be fractional, for example for weighted data.
            y_true: True labels (alternative to cm).
            y_pred: Predicted labels (alternative to cm).
            prior: Dirichlet prior added to every cell (scalar or array,
                default: 1, a flat prior over the confusion matrix cells;
                with a hierarchy, 1 / number of classes).
            class_names: List of class names (optional). Must have one name
                per class.
            labels: Every class label, in the order wanted for the matrix
                (optional). With y_true/y_pred, every value they contain must
                be listed; listed classes that do not occur get zero rows and
                columns. Without it, the classes are the values that occur.
                With cm, gives one label per row.
            seed: Seed for reproducible sampling (int, SeedSequence or
                Generator; default None = different samples each run).
            hierarchy: Groups of test cases that belong together, such as the
                place, family or patient that each one comes from. One label
                per test case, several levels of labels with the widest
                first, or a ``Hierarchy``. Needs y_true and y_pred. By
                default all test cases are independent.
            method: How to account for the hierarchy. The only method so far
                is 'weights': random weights for whole groups.

        Raises:
            ValueError: If neither cm nor (y_true, y_pred) provided, or the
                inputs are inconsistent.
        """
        if not isinstance(model_name, str):
            raise TypeError(
                f"model_name must be a string, got {type(model_name).__name__}. "
                "Pass the confusion matrix by keyword: MCMetrics(cm=...)."
            )
        if method != "weights":
            raise ValueError(f"method must be 'weights', got {method!r}")
        from_predictions = cm is None
        if cm is not None:
            if y_true is not None or y_pred is not None:
                raise ValueError("Pass either cm or y_true and y_pred, not both.")
            if hierarchy is not None:
                raise ValueError(
                    "hierarchy needs y_true and y_pred, because a confusion matrix does not "
                    "show which test case is in which group."
                )
            raw = np.asarray(cm)
            if raw.dtype.kind not in "iuf":
                raise TypeError(f"Confusion matrix must contain numbers, got dtype {raw.dtype}")
            confusion = raw.astype(float)
            utils.validate_confusion_matrix(confusion)
            if labels is not None:
                labels = utils.validate_labels(labels)
                if len(labels) != confusion.shape[0]:
                    raise ValueError(
                        f"labels has {len(labels)} entries but the confusion matrix has "
                        f"{confusion.shape[0]} classes; give one label per row."
                    )
        elif y_true is not None and y_pred is not None:
            confusion, labels = self._matrix_from_predictions(y_true, y_pred, labels)
            if hierarchy is not None:
                self._cells = self._cell_of_every_case(y_true, y_pred, labels)
                self.hierarchy = self._check_hierarchy(hierarchy, len(self._cells))
        else:
            raise ValueError(
                "Either confusion matrix (cm) or true and predicted labels "
                "(y_true, y_pred) must be provided."
            )

        self.confusion_matrix = confusion
        self.model_name = model_name
        if prior is None:
            prior = 1 if self.hierarchy is None else 1 / len(confusion)
        self.prior = utils.validate_prior(prior, confusion.shape)

        # Matrix dimensions
        self.matrix_size = int(confusion.shape[0])
        self.matrix_shape = confusion.shape
        self.labels: list = list(labels) if labels is not None else list(range(self.matrix_size))

        # Validate and store class names
        if class_names is None:
            self.class_names = utils.default_class_names(self.labels)
        else:
            try:
                utils.validate_class_names(class_names, self.matrix_size)
            except ValueError as exc:
                if (
                    from_predictions
                    and isinstance(class_names, list)
                    and len(class_names) != self.matrix_size
                ):
                    raise ValueError(
                        f"{exc}. The classes found in y_true and y_pred are "
                        f"{self.labels}; if some classes do not occur in this data, "
                        "pass labels=[...] listing all of them."
                    ) from None
                raise
            self.class_names = list(class_names)

        if self.hierarchy is not None:
            actual = self._cells // self.matrix_size
            for weak_point in weak_points(self.hierarchy, actual, self.class_names):
                warnings.warn(weak_point, UserWarning, stacklevel=2)

        # The sampler (created by the first sample() call) owns the random
        # stream; later calls continue it.
        self.seed = seed

        # Components (initialized during sampling)
        self.storage: SampleStorage | None = None
        self.sampler: Sampler | None = None
        self.calculator: MetricsCalculator | None = None

        # Tracking
        self._sample_count = 0
        self._is_streaming = False
        self._streaming_metrics: list[str] | None = None

    @staticmethod
    def _matrix_from_predictions(y_true: Any, y_pred: Any, labels: Any) -> tuple[np.ndarray, list]:
        """Build the confusion matrix and the label list from predictions."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.size == 0 or y_pred.size == 0:
            raise ValueError("y_true and y_pred must not be empty.")
        present = unique_labels(y_true, y_pred).tolist()
        if labels is None:
            labels = present
        else:
            labels = utils.validate_labels(labels)
            listed = set(labels)
            missing = [label for label in present if label not in listed]
            if missing:
                raise ValueError(
                    "labels must list every class. These values occur in y_true "
                    f"or y_pred but are not in labels: {missing}"
                )
        if len(labels) < 2:
            raise ValueError(
                f"y_true and y_pred contain only one class ({labels[0]!r}). "
                "Pass labels=[...] listing every class (at least 2)."
            )
        confusion = sklearn_cm(y_true, y_pred, labels=labels).astype(float)
        utils.validate_confusion_matrix(confusion)
        return confusion, labels

    @staticmethod
    def _cell_of_every_case(y_true: Any, y_pred: Any, labels: list) -> np.ndarray:
        """Matrix cell of every test case, counted row by row."""
        position = {label: i for i, label in enumerate(labels)}
        actual, predicted = (
            np.array([position[label] for label in np.ravel(y).tolist()]) for y in (y_true, y_pred)
        )
        cells: np.ndarray = actual * len(labels) + predicted
        return cells

    @staticmethod
    def _check_hierarchy(groups: Any, n_cases: int) -> Hierarchy:
        """The hierarchy as a ``Hierarchy`` of n_cases test cases."""
        hierarchy = groups if isinstance(groups, Hierarchy) else Hierarchy(groups)
        if len(hierarchy) != n_cases:
            raise ValueError(
                f"hierarchy must have one label per test case, but it has {len(hierarchy)} for "
                f"{n_cases} test cases."
            )
        return hierarchy

    def sample(
        self,
        n: int,
        metrics: str | list[str] | None = None,
        storage_mode: str = "auto",
        n_threads: int | None = None,
        resample: bool = False,
    ) -> "MCMetrics":
        """Generate posterior confusion matrix samples.

        For n ≤ SAMPLE_THRESHOLD (default 10M): Samples are stored, allowing
        flexible metric calculation afterward.

        For n > SAMPLE_THRESHOLD: Streaming mode is used, requiring metrics
        to be specified a priori. Summary statistics are computed on-the-fly.

        Calling ``sample()`` again adds n more samples to the existing ones
        (in the same storage mode) and recalculates the metrics already
        calculated. Pass ``resample=True`` to discard everything and start
        over, for example to change the storage mode or streamed metrics.

        Args:
            n: Number of samples to generate (whole floats like 1e6 accepted).
            metrics: Metrics to track. Required for streaming mode; with
                in-memory storage any metric can be calculated later, and
                this only checks the names and sizes the memory warning.
            storage_mode: 'auto', 'memory' or 'streaming'.
            n_threads: Threads for this call (-1 = CPU count - 1,
                0 = all CPUs; default ``constants.DEFAULT_THREADS``).
                Results do not depend on the thread count.
            resample: If True, discard existing samples and results first.

        Returns:
            Self for method chaining.

        Raises:
            ValueError: If metrics are missing for streaming mode, or the
                arguments conflict with the samples being added to.

        Example:
            >>> model.sample(n=100_000)  # Small, exploratory
            >>> model.sample(n=50_000_000, metrics=['sensitivity', 'specificity'])
        """
        n = utils.validate_sample_size(n)
        canonical = MetricsCalculator.resolve_metrics(metrics) if metrics is not None else None
        n_threads = constants.DEFAULT_THREADS if n_threads is None else n_threads
        utils.get_optimal_thread_count(1, n_threads)  # validates n_threads

        appending = self.storage is not None and not resample
        if appending:
            mode = self._check_append_arguments(storage_mode, canonical)
        else:
            mode = StorageFactory.resolve_mode(n, storage_mode)
            if mode == "streaming" and canonical is None:
                reason = (
                    f"For sample sizes > {constants.SAMPLE_THRESHOLD:,}, auto mode "
                    "streams, and in streaming mode "
                )
                raise ValueError(
                    (reason if storage_mode == "auto" else "In streaming mode ")
                    + "metrics must be specified a priori, because only their summaries "
                    f"are kept. Example: model.sample(n={n}, "
                    "metrics=['sensitivity', 'specificity'])"
                )

        if mode == "memory":
            existing = self._sample_count if appending else 0
            n_recalculated = (
                len(self.calculator._ci_bounds) if appending and self.calculator is not None else 0
            )
            self._warn_if_memory_heavy(n + existing, canonical, existing, n_recalculated)

        if not appending and self.storage is not None:
            # resample: discard the old samples and results first, so their
            # memory is free; if this call then fails, the model is empty.
            self.close()
            self.calculator = None

        # If sampling fails or is interrupted, the model is left as it was
        # before this call. Streaming storage is updated chunk by chunk, so a
        # copy of its small summaries is kept. In-memory storage and results
        # are too large to copy, so their sample count, results and CI
        # settings are noted and restored. The sampler's chunk count is
        # restored too, so a seeded retry gives the same samples.
        saved = dict(self.__dict__)
        spawned = self.sampler._n_spawned if self.sampler is not None else 0
        memory_state = None
        if appending and self._is_streaming:
            saved.update(copy.deepcopy({"storage": self.storage, "calculator": self.calculator}))
        elif appending:
            assert self.storage is not None and self.calculator is not None
            memory_state = (
                self.storage.get_sample_count(),
                MetricResults(self.calculator.results),
                dict(self.calculator._ci_bounds),
            )
        try:
            self._generate(n, mode, canonical, n_threads, appending)
        except BaseException:
            self.__dict__.update(saved)
            if self.sampler is not None:
                self.sampler._n_spawned = spawned
            if memory_state is not None:
                count, results, ci_bounds = memory_state
                self.storage.truncate(count)  # type: ignore[union-attr]
                self.calculator.results = results  # type: ignore[union-attr]
                self.calculator._ci_bounds = ci_bounds  # type: ignore[union-attr]
            raise
        return self  # Allow method chaining

    def _generate(
        self, n: int, mode: str, canonical: list[str] | None, n_threads: int, appending: bool
    ) -> None:
        """Create the storage if needed, then draw n samples into it."""
        if not appending:
            self.storage = StorageFactory.create(
                n_samples=n,
                matrix_shape=self.matrix_shape,
                mode=mode,
                metrics=canonical,
            )
            if self.sampler is None:
                self.sampler = self._new_sampler(n_threads)
            self.calculator = MetricsCalculator(
                storage=self.storage,
                class_names=self.class_names,
            )
            self._sample_count = 0
            self._is_streaming = mode == "streaming"
            self._streaming_metrics = canonical if self._is_streaming else None

        assert self.sampler is not None and self.storage is not None
        assert self.calculator is not None
        self.sampler.generate(n, self.storage, n_threads=n_threads)
        self._sample_count = self.storage.get_sample_count()

        if appending:
            self.calculator.recalculate()

    def _new_sampler(self, n_threads: int) -> Sampler:
        """The sampler for independent test cases, or the one for a hierarchy."""
        if self.hierarchy is None:
            return Sampler(
                confusion_matrix=self.confusion_matrix,
                prior=self.prior,
                n_threads=n_threads,
                seed=self.seed,
            )
        return WeightedSampler(
            cells=self._cells,
            hierarchy=self.hierarchy,
            confusion_matrix=self.confusion_matrix,
            prior=self.prior,
            n_threads=n_threads,
            seed=self.seed,
        )

    def _check_append_arguments(self, storage_mode: str, canonical: list[str] | None) -> str:
        """Check that arguments fit the samples being added to; return the mode."""
        current = "streaming" if self._is_streaming else "memory"
        StorageFactory.resolve_mode(1, storage_mode)  # rejects invalid modes
        if storage_mode not in ("auto", current):
            raise ValueError(
                f"The existing {self._sample_count:,} samples use {current} storage, so "
                f"more samples cannot be added with storage_mode='{storage_mode}'. "
                "Pass resample=True to discard them and start over."
            )
        if self._is_streaming and canonical is not None:
            untracked = [m for m in canonical if m not in (self._streaming_metrics or [])]
            if untracked:
                raise ValueError(
                    f"This streaming run tracks {self._streaming_metrics}, so samples for "
                    f"{untracked} cannot be added. Pass resample=True to start a new run "
                    "that tracks them."
                )
        return current

    def _warn_if_memory_heavy(
        self, n_total: int, metrics: list[str] | None, n_existing: int = 0, n_recalculated: int = 0
    ) -> None:
        """Warn when keeping n_total samples (and their metrics) needs a lot of RAM.

        When n_existing samples are being added to, the estimate covers the
        peak: the old and new samples and metric values are held together
        while the n_recalculated metrics are recalculated.
        """
        k = self.matrix_size
        matrix_bytes = n_total * k * k * 8
        metric_bytes = n_total * k * 8
        n_all = len(MetricsCalculator.CANONICAL_METRICS)
        if n_total <= constants.SAMPLE_THRESHOLD:
            steady = matrix_bytes + metric_bytes * (len(metrics) if metrics else n_all)
            per_metric_peak = (n_existing + n_total) * k * 8
        else:  # metric samples are not kept; one metric is computed at a time
            steady = matrix_bytes + metric_bytes
            per_metric_peak = metric_bytes
            n_recalculated = min(n_recalculated, 1)
        peak_bytes = 2 * matrix_bytes + per_metric_peak * n_recalculated if n_existing else 0
        if max(steady, peak_bytes) <= constants.MEMORY_WARNING_BYTES:
            return
        peak = (
            f" Adding these samples briefly needs about {_format_bytes(peak_bytes)}, because "
            "the old and new values are held together while the metrics are recalculated."
            if peak_bytes > steady
            else ""
        )
        warnings.warn(
            f"Keeping {n_total:,} posterior samples of a {k}x{k} confusion matrix in "
            f"RAM needs about {_format_bytes(matrix_bytes)}, plus about "
            f"{_format_bytes(metric_bytes)} for each metric calculated "
            f"({_format_bytes(matrix_bytes + metric_bytes * n_all)} with all {n_all})."
            f"{peak} If memory runs short, use storage_mode='streaming' with metrics=[...]; "
            "it keeps only summaries, so its memory use does not grow with n.",
            UserWarning,
            stacklevel=3,
        )

    def calculate_metric(
        self,
        metric: str | list[str],
        ci: float | None = None,
        cil: float | None = None,
        ciu: float | None = None,
    ) -> "MCMetrics":
        """Calculate metrics from posterior samples.

        Args:
            metric: Metric name(s) to calculate (aliases such as 'recall'
                and 'sensitivity' are interchangeable).
            ci: Credible interval level (default: ``constants.DEFAULT_CI``).
            cil: Lower CI quantile (optional; 0 allowed).
            ciu: Upper CI quantile (optional; 1 allowed).

        Returns:
            Self for method chaining.

        Raises:
            RuntimeError: If samples haven't been generated yet.
            ValueError: If metric unknown or unavailable in streaming mode,
                or the CI parameters are invalid.

        Example:
            >>> model.calculate_metric('sensitivity')
            >>> model.calculate_metric(['sensitivity', 'specificity'], ci=0.90)
        """
        if self.storage is None or self.calculator is None:
            raise RuntimeError("Samples must be generated first. Call model.sample(n) first.")

        canonical = MetricsCalculator.resolve_metrics(metric)

        if self._is_streaming:
            unavailable = [m for m in canonical if m not in (self._streaming_metrics or [])]
            if unavailable:
                raise ValueError(
                    f"Metrics {unavailable} not available in streaming mode. "
                    f"Available metrics: {self._streaming_metrics} (or their aliases). "
                    "Streaming mode only tracks the metrics given to sample()."
                )

        self.calculator.calculate(canonical, ci, cil, ciu)
        return self  # Allow method chaining

    def get_results(self, metric: str | list[str] | None = None) -> MetricResults:
        """Get calculated metric results.

        Args:
            metric: Specific metric(s) to retrieve (None = all calculated).

        Returns:
            Dictionary mapping metric → class → statistics. Statistics
            include: mean, std, mode, ci_lower, ci_upper (and the metric's
            posterior samples in memory mode). Any alias of a metric works
            as a key, e.g. ``results['recall']`` and ``results['sensitivity']``.

        Raises:
            RuntimeError: If calculator not initialized.
            ValueError: If requested metric hasn't been calculated.

        Example:
            >>> results = model.get_results('sensitivity')
            >>> print(results['sensitivity']['Class 0']['mean'])
            >>> all_results = model.get_results()  # All calculated metrics
        """
        if self.calculator is None:
            raise RuntimeError("No metrics calculated yet. Call model.calculate_metric() first.")

        if metric is None:
            return self.calculator.results

        results = MetricResults()
        for name in utils.validate_metrics_list(metric):
            canonical = MetricsCalculator.resolve_metrics(name)[0]
            if canonical not in self.calculator.results:
                raise ValueError(
                    f"Metric '{name}' has not been calculated. "
                    f"Call model.calculate_metric('{name}') first."
                )
            results[name] = self.calculator.results[canonical]

        return results

    def get_summary(self, metric: str, class_name: str | None = None) -> dict[str, Any]:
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
        metric_data: dict[str, Any] = self.get_results(metric)[metric]

        if class_name is not None:
            if class_name not in metric_data:
                raise ValueError(f"Class '{class_name}' not found. Classes: {list(metric_data)}")
            class_data: dict[str, Any] = metric_data[class_name]
            return class_data

        return metric_data

    def save(self, filepath: str | os.PathLike) -> None:
        """Save the model to a file with pickle.

        Everything is saved: the confusion matrix, prior and settings, the
        posterior samples (or streaming summaries), the random number
        generator state and the calculated results. A loaded model can
        calculate more metrics or add more samples.

        Args:
            filepath: Path to save file.

        Example:
            >>> model.save('my_model.pkl')
        """
        with open(filepath, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(filepath: str | os.PathLike) -> "MCMetrics":
        """Load MCMetrics object from file.

        Warning:
            Pickle can execute arbitrary code. Only load files you trust.

        Args:
            filepath: Path to saved file.

        Returns:
            Loaded MCMetrics instance.

        Raises:
            TypeError: If the file does not contain an MCMetrics object.

        Example:
            >>> model = MCMetrics.load('my_model.pkl')
        """
        with open(filepath, "rb") as f:
            obj = pickle.load(f)  # noqa: S301
        if not isinstance(obj, MCMetrics):
            raise TypeError(
                f"{os.fspath(filepath)!r} does not contain an MCMetrics object "
                f"(found {type(obj).__name__})"
            )
        return obj

    def close(self) -> None:
        """Release the posterior samples, including the metrics' samples.

        Calculated results keep their summary statistics (mean, std, mode
        and interval).
        """
        if self.storage is not None:
            self.storage.close()
        if self.calculator is not None:
            for per_class in self.calculator.results.values():
                for stats in per_class.values():
                    stats.pop("samples", None)
        self.storage = None
        self._sample_count = 0
        self._is_streaming = False
        self._streaming_metrics = None

    def __enter__(self) -> "MCMetrics":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit - release the samples."""
        self.close()

    def __repr__(self) -> str:
        """String representation."""
        samples_info = f"{self._sample_count:,} samples" if self._sample_count > 0 else "no samples"
        mode = "streaming" if self._is_streaming else "memory"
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
def mcmetrics(*args: Any, **kwargs: Any) -> MCMetrics:
    """Factory function to create MCMetrics instance.

    Alias for MCMetrics() constructor.

    Returns:
        MCMetrics instance.

    Example:
        >>> model = mcmetrics(cm=my_cm, model_name="test")
    """
    return MCMetrics(*args, **kwargs)


def mc(*args: Any, **kwargs: Any) -> MCMetrics:
    """Short alias for creating MCMetrics instance.

    Returns:
        MCMetrics instance.

    Example:
        >>> model = mc(cm=my_cm)
    """
    return MCMetrics(*args, **kwargs)
