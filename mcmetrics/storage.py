"""Storage backends for confusion matrix posterior samples.

Everything is kept in RAM. Two backends are available:

- InMemoryStorage: keeps every sample, so any metric can be calculated later.
- StreamingStorage: keeps only running summaries of pre-selected metrics
  (moments and fine histograms), so its memory use does not grow with the
  number of samples.

Both implement the same interface.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from mcmetrics import constants, utils
from mcmetrics.metrics import MetricsCalculator

__all__ = [
    'SampleStorage',
    'InMemoryStorage',
    'StreamingStorage',
    'StorageFactory',
]


class SampleStorage(ABC):
    """Abstract base class for sample storage backends.

    All storage backends must implement this interface to ensure consistent
    behavior across different storage strategies.

    Note:
        Not all backends support ``get_samples()``. Streaming backends raise
        ``NotImplementedError`` because individual samples are discarded after
        online statistics are updated. Use the ``supports_sample_retrieval``
        property to check before calling ``get_samples()``.
    """

    @abstractmethod
    def add_samples(self, samples: np.ndarray) -> None:
        """Add confusion matrix samples to storage.

        Args:
            samples: Array of confusion matrix samples with shape
                (n_samples, n_classes, n_classes).
        """

    @abstractmethod
    def get_samples(self,
                    start: int | None = None,
                    end: int | None = None) -> np.ndarray:
        """Retrieve stored samples.

        Args:
            start: Starting index (inclusive).
            end: Ending index (exclusive).

        Returns:
            Array of confusion matrix samples.

        Raises:
            NotImplementedError: If the backend does not store individual
                samples (e.g. ``StreamingStorage``).
        """

    @abstractmethod
    def get_sample_count(self) -> int:
        """Get total number of stored samples.

        Returns:
            Number of samples currently stored.
        """

    @abstractmethod
    def get_matrix_shape(self) -> tuple[int, int]:
        """Get shape of confusion matrices.

        Returns:
            Tuple of (n_classes, n_classes).
        """

    @abstractmethod
    def close(self) -> None:
        """Release the stored data."""

    @property
    def supports_sample_retrieval(self) -> bool:
        """Whether this backend supports ``get_samples()``.

        Returns:
            True for storage backends, False for streaming backends.
        """
        return True


class InMemoryStorage(SampleStorage):
    """In-memory storage for confusion matrix samples.

    Samples added in several blocks are joined into one array the first time
    they are read, and only the joined array is kept afterwards.
    """

    def __init__(self, matrix_shape: tuple[int, int]):
        """Initialize in-memory storage.

        Args:
            matrix_shape: Shape of confusion matrices (n_classes, n_classes).
        """
        self._matrix_shape = tuple(matrix_shape)
        self._chunks: list[np.ndarray] = []
        self._sample_count = 0

    def add_samples(self, samples: np.ndarray) -> None:
        """Add samples to in-memory storage (the array is kept, not copied).

        Args:
            samples: Array with shape (n_samples, n_classes, n_classes).
        """
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 3 or samples.shape[1:] != self._matrix_shape:
            raise ValueError(
                f"Samples must have shape (n, {self._matrix_shape[0]}, "
                f"{self._matrix_shape[1]}), got {samples.shape}"
            )
        self._chunks.append(samples)
        self._sample_count += samples.shape[0]

    def get_samples(self,
                    start: int | None = None,
                    end: int | None = None) -> np.ndarray:
        """Retrieve samples from memory.

        Args:
            start: Starting index (default: 0).
            end: Ending index (default: all samples).

        Returns:
            Requested samples array.
        """
        if not self._chunks:
            return np.empty((0, *self._matrix_shape))

        if len(self._chunks) > 1:
            # Keep only the joined copy so the samples are not held twice.
            self._chunks = [np.concatenate(self._chunks, axis=0)]

        return self._chunks[0][start:end]

    def get_sample_count(self) -> int:
        """Get number of stored samples."""
        return self._sample_count

    def truncate(self, n: int) -> None:
        """Keep only the first n samples (used to undo an interrupted append)."""
        if n >= self._sample_count:
            return
        kept: list[np.ndarray] = []
        remaining = n
        for chunk in self._chunks:
            if remaining <= 0:
                break
            if chunk.shape[0] <= remaining:
                kept.append(chunk)
                remaining -= chunk.shape[0]
            else:
                kept.append(chunk[:remaining].copy())  # a copy frees the dropped tail
                remaining = 0
        self._chunks = kept
        self._sample_count = n

    def get_matrix_shape(self) -> tuple[int, int]:
        """Get confusion matrix shape."""
        return self._matrix_shape  # type: ignore[return-value]

    def close(self) -> None:
        """Release the samples."""
        self._chunks = []
        self._sample_count = 0


class _MetricAccumulator:
    """Running summary of one metric for every class.

    Keeps exact moments (count, mean, sum of squared deviations), counts of
    special values, the range of the values, and a fine histogram. Values are
    binned on a scale that spreads them out near the metric's bounds: logit
    within the bounds for bounded metrics (log(x / (1 - x)) on [0, 1]) and log
    for the unbounded ratios, so intervals stay precise when a metric is
    squeezed against a bound. The bin range is set from the first values seen
    and widened if later values fall outside it.
    """

    def __init__(self, n_classes: int, n_bins: int,
                 bounds: tuple[float, float] = (0.0, 1.0), log_mode: bool = False):
        self.n_bins = n_bins
        self.lower, self.upper = float(bounds[0]), float(bounds[1])
        self.log_mode = log_mode                            # mode on a log scale
        self.count = np.zeros(n_classes, dtype=np.int64)   # finite values
        self.mean = np.zeros(n_classes)
        self.m2 = np.zeros(n_classes)
        self.n_nan = np.zeros(n_classes, dtype=np.int64)
        self.n_posinf = np.zeros(n_classes, dtype=np.int64)
        self.n_neginf = np.zeros(n_classes, dtype=np.int64)
        self.n_low = np.zeros(n_classes, dtype=np.int64)   # finite values at/below the lower bound
        self.n_high = np.zeros(n_classes, dtype=np.int64)  # finite values at/above the upper bound
        self.vmin = np.full(n_classes, np.inf)              # finite values
        self.vmax = np.full(n_classes, -np.inf)
        self.hmin = np.full(n_classes, np.inf)              # values in the histogram
        self.hmax = np.full(n_classes, -np.inf)
        self.lo = np.full(n_classes, np.nan)                # histogram range (binning scale)
        self.width = np.full(n_classes, np.nan)
        # Column 0: below range, 1..n_bins: bins, n_bins + 1: above range.
        # Counts are floats because widening the range redistributes them.
        self.hist = np.zeros((n_classes, n_bins + 2))

    # -- transforms ---------------------------------------------------------

    def _to_scale(self, values: Any) -> np.ndarray:
        """Binning scale: logit within (lower, upper), or log(x - lower)."""
        values = np.asarray(values, dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            scaled = np.log(values - self.lower)
            if np.isfinite(self.upper):
                scaled = scaled - np.log(self.upper - values)
        return np.asarray(scaled)

    def _from_scale(self, scaled: Any) -> Any:
        scaled = np.asarray(scaled, dtype=float)
        if not np.isfinite(self.upper):
            return self.lower + np.exp(scaled)
        with np.errstate(over='ignore', invalid='ignore'):
            share = np.where(scaled >= 0, 1.0 / (1.0 + np.exp(-scaled)),
                             np.exp(scaled) / (1.0 + np.exp(scaled)))
        return self.lower + (self.upper - self.lower) * share

    # -- updating -----------------------------------------------------------

    def update(self, values: np.ndarray) -> None:
        """Add a batch of metric values with shape (n_classes, n)."""
        # Astronomically large finite ratios may overflow the moments to inf;
        # that is the right answer, so the warnings are not useful.
        with np.errstate(over='ignore', invalid='ignore'):
            self._update(values)

    def _update(self, values: np.ndarray) -> None:
        finite = np.isfinite(values)
        all_finite = bool(finite.all())
        if all_finite:
            fvals = values
            count_b = np.full(values.shape[0], values.shape[1], dtype=np.int64)
            batch_min = values.min(axis=1)
            batch_max = values.max(axis=1)
        else:
            self.n_nan += np.isnan(values).sum(axis=1)
            self.n_posinf += (values == np.inf).sum(axis=1)
            self.n_neginf += (values == -np.inf).sum(axis=1)
            fvals = np.where(finite, values, 0.0)
            count_b = finite.sum(axis=1)
            batch_min = np.where(finite, values, np.inf).min(axis=1)
            batch_max = np.where(finite, values, -np.inf).max(axis=1)

        # Moments of the finite values (Chan et al. parallel update)
        mean_b = fvals.sum(axis=1) / np.maximum(count_b, 1)
        dev = fvals - mean_b[:, np.newaxis]
        if not all_finite:
            dev[~finite] = 0.0
        m2_b = np.einsum('ij,ij->i', dev, dev)

        count_ab = self.count + count_b
        safe_ab = np.maximum(count_ab, 1)
        delta = mean_b - self.mean
        self.mean = self.mean + delta * count_b / safe_ab
        self.m2 = self.m2 + m2_b + np.where(
            self.count > 0, delta ** 2 * self.count * count_b / safe_ab, 0.0
        )
        self.count = count_ab

        self.vmin = np.minimum(self.vmin, batch_min)
        self.vmax = np.maximum(self.vmax, batch_max)

        self._update_histogram(values, finite, all_finite, batch_min, batch_max)

    def _update_histogram(self, values: np.ndarray, finite: np.ndarray, all_finite: bool,
                          batch_min: np.ndarray, batch_max: np.ndarray) -> None:
        all_in = (all_finite and float(batch_min.min()) > self.lower
                  and float(batch_max.max()) < self.upper)
        if all_in:
            in_hist = finite
            h_lo, h_hi = batch_min, batch_max
        else:
            low = finite & (values <= self.lower)
            high = finite & (values >= self.upper)
            self.n_low += low.sum(axis=1)
            self.n_high += high.sum(axis=1)
            in_hist = finite & ~low & ~high
            h_lo = np.where(in_hist, values, np.inf).min(axis=1)
            h_hi = np.where(in_hist, values, -np.inf).max(axis=1)
        has_values = h_lo <= h_hi
        scaled = self._to_scale(values)
        t_lo, t_hi = self._to_scale(h_lo), self._to_scale(h_hi)
        n_bins = self.n_bins

        for j in (int(i) for i in np.flatnonzero(has_values)):
            if np.isnan(self.lo[j]):
                # The first values of a class set its bin range.
                self._set_range(j, float(t_lo[j]), float(t_hi[j]))
            elif t_lo[j] < self.lo[j] or t_hi[j] >= self.lo[j] + self.width[j] * n_bins:
                row = scaled[j] if all_in else scaled[j, in_hist[j]]
                hi_edge = self.lo[j] + self.width[j] * n_bins
                n_out = int(np.count_nonzero((row < self.lo[j]) | (row >= hi_edge)))
                outside = self.hist[j, 0] + self.hist[j, -1] + n_out
                if outside > max(10.0, 1e-4 * (self.hist[j].sum() + len(row))):
                    self._widen(j, float(t_lo[j]), float(t_hi[j]))

        self.hmin = np.where(has_values, np.minimum(self.hmin, h_lo), self.hmin)
        self.hmax = np.where(has_values, np.maximum(self.hmax, h_hi), self.hmax)

        n_cols = n_bins + 3  # extra column collects values that are not binned
        n_classes = values.shape[0]
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
            idx = (scaled - self.lo[:, np.newaxis]) / self.width[:, np.newaxis]
            np.floor(idx, out=idx)
        idx += 1.0
        np.clip(idx, 0, n_bins + 1, out=idx)
        if not all_in:
            idx[~in_hist] = n_bins + 2
        flat = idx.astype(np.int64)
        flat += (np.arange(n_classes) * n_cols)[:, np.newaxis]
        counts = np.bincount(flat.ravel(), minlength=n_classes * n_cols)
        self.hist += counts.reshape(n_classes, n_cols)[:, :n_bins + 2]

    def _set_range(self, j: int, t_min: float, t_max: float) -> None:
        """Bins covering [t_min, t_max] with a 50% margin on each side."""
        span = t_max - t_min
        if not span > 0:
            span = max(abs(t_min), 1.0)
        lo = t_min - 0.5 * span
        hi = t_max + 0.5 * span
        self.lo[j] = lo
        self.width[j] = (hi - lo) / self.n_bins

    def _widen(self, j: int, t_min: float, t_max: float) -> None:
        """Re-bin class j over a range that also covers [t_min, t_max]."""
        edges = self._edges(j)
        cum = np.concatenate([[0.0], np.cumsum(self.hist[j])])
        self._set_range(j, min(t_min, float(edges[0])), max(t_max, float(edges[-1])))
        inner = self.lo[j] + self.width[j] * np.arange(self.n_bins + 1)
        new_cum = np.interp(inner, edges, cum)
        self.hist[j, 0] = new_cum[0]
        self.hist[j, 1:self.n_bins + 1] = np.diff(new_cum)
        self.hist[j, -1] = cum[-1] - new_cum[-1]

    # -- reading ------------------------------------------------------------

    def _edges(self, j: int) -> np.ndarray:
        """Bin edges of class j on the binning scale (n_bins + 3 values)."""
        lo, width = self.lo[j], self.width[j]
        inner = lo + width * np.arange(self.n_bins + 1)
        t_min = float(self._to_scale(np.array(self.hmin[j])))
        t_max = float(self._to_scale(np.array(self.hmax[j])))
        return np.concatenate([[min(t_min, inner[0])], inner, [max(t_max, inner[-1])]])

    def _hist_value(self, j: int, position: float) -> float:
        """Value at a 0-based position among the values in the histogram."""
        n_hist = float(self.hist[j].sum())
        if position <= 0:
            return float(self.hmin[j])
        if position >= n_hist - 1:
            return float(self.hmax[j])
        target = position + 0.5
        cum = np.cumsum(self.hist[j])
        k = min(int(np.searchsorted(cum, target, side='left')), len(cum) - 1)
        before = cum[k - 1] if k > 0 else 0.0
        frac = (target - before) / self.hist[j, k] if self.hist[j, k] > 0 else 0.5
        edges = self._edges(j)
        scaled = edges[k] + frac * (edges[k + 1] - edges[k])
        value = float(self._from_scale(scaled))
        return float(np.clip(value, self.hmin[j], self.hmax[j]))

    def quantile(self, j: int, q: float) -> float:
        """q-quantile of class j.

        Values are ordered -inf, values at the lower bound, binned values,
        values at the upper bound, +inf; the position is ``q * (n - 1)`` as
        in ``np.quantile``.
        """
        n_hist = float(self.hist[j].sum())
        below_bins = int(self.n_neginf[j]) + int(self.n_low[j])
        below_top = below_bins + n_hist + int(self.n_high[j])
        n_valid = below_top + int(self.n_posinf[j])
        if n_valid == 0:
            return float('nan')
        position = q * (n_valid - 1)
        if position < self.n_neginf[j]:
            return float('-inf')
        if position < below_bins:
            return self.lower
        if n_hist > 0 and position <= below_bins + n_hist - 1:
            return self._hist_value(j, position - below_bins)
        if self.n_high[j] and position < below_top:
            return self.upper
        return float('inf')

    def _hist_cdf(self, j: int, scaled: np.ndarray) -> np.ndarray:
        """Number of binned values at or below each point of the binning scale."""
        cum = np.concatenate([[0.0], np.cumsum(self.hist[j])])
        return np.asarray(np.interp(scaled, self._edges(j), cum))

    def finite_cdf(self, j: int, x: np.ndarray) -> np.ndarray:
        """Number of finite values <= x for class j (piecewise-linear)."""
        x = np.asarray(x, dtype=float)
        result = (np.where(x >= self.lower, float(self.n_low[j]), 0.0)
                  + np.where(x >= self.upper, float(self.n_high[j]), 0.0))
        if self.hist[j].sum() > 0:
            result = result + self._hist_cdf(j, self._to_scale(np.clip(x, self.lower, self.upper)))
        return result

    def mode(self, j: int) -> float:
        """Mode estimate of class j, computed like utils.histogram_mode."""
        n_finite = int(self.count[j])
        if n_finite == 0:
            return float('nan')
        n_hist = float(self.hist[j].sum())
        if self.log_mode and n_hist > 0:
            # Same as utils.histogram_mode(..., log_scale=True): values above
            # the lower bound (0), on a log scale.
            t_min = float(self._to_scale(self.hmin[j]))
            t_max = float(self._to_scale(self.hmax[j]))
            if not t_max > t_min:
                return float(self.hmin[j])
            n_bins = utils.mode_bin_count(int(round(n_hist)))
            edges = np.linspace(t_min, t_max, n_bins + 1)
            cdf = self._hist_cdf(j, edges)
            cdf[0], cdf[-1] = 0.0, n_hist
            counts = np.diff(np.maximum.accumulate(cdf))
            return utils.mode_from_log_histogram(counts, edges)
        lo, hi = float(self.vmin[j]), float(self.vmax[j])
        if n_finite == 1 or lo == hi:
            return lo
        edges = np.linspace(lo, hi, utils.mode_bin_count(n_finite) + 1)
        cdf = self.finite_cdf(j, edges)
        cdf[0] = 0.0
        cdf[-1] = n_finite
        counts = np.diff(np.maximum.accumulate(cdf))
        return utils.mode_from_histogram(counts, edges)

    def moments(self, j: int) -> tuple[float, float]:
        """Mean and standard deviation (ddof=1), with utils.moments_with_inf rules."""
        n_pos, n_neg = int(self.n_posinf[j]), int(self.n_neginf[j])
        count = int(self.count[j])
        if n_pos or n_neg or count == 0:
            return utils.moments_with_inf(np.empty(0), n_pos, n_neg)
        std = float(np.sqrt(self.m2[j] / (count - 1))) if count > 1 else float('nan')
        return float(self.mean[j]), std


class StreamingStorage(SampleStorage):
    """Streaming storage that keeps summaries of chosen metrics, not samples.

    For every chosen metric and class it keeps exact running moments (for
    the mean and standard deviation) and a fine histogram (for credible
    intervals and the mode), binned on a logit (or log) scale within the
    metric's bounds. Interval bounds get more precise as more samples are
    added, and memory use does not depend on the number of samples.

    Note: Metrics must be specified a priori for streaming mode.
    """

    def __init__(self,
                 matrix_shape: tuple[int, int],
                 metrics: list[str] | None = None,
                 n_bins: int | None = None):
        """Initialize streaming storage.

        Args:
            matrix_shape: Shape of confusion matrices (n_classes, n_classes).
            metrics: Metrics to track (names or aliases; required).
            n_bins: Histogram bins per metric and class
                (default: ``constants.STREAMING_BINS``).

        Raises:
            ValueError: If metrics not provided or unknown.
        """
        if not metrics:
            raise ValueError(
                "Streaming mode requires metrics to be specified a priori"
            )

        self._matrix_shape = tuple(matrix_shape)
        self._metrics = MetricsCalculator.resolve_metrics(metrics)
        self._sample_count = 0
        n_bins = constants.STREAMING_BINS if n_bins is None else int(n_bins)
        if n_bins < 10:
            raise ValueError(f"n_bins must be at least 10, got {n_bins}")
        n_classes = self._matrix_shape[0]
        self._stats: dict[str, _MetricAccumulator] = {
            metric: _MetricAccumulator(
                n_classes, n_bins,
                bounds=MetricsCalculator.metric_bounds(metric),
                log_mode=metric in MetricsCalculator.LOG_SCALE_METRICS,
            )
            for metric in self._metrics
        }

    @property
    def metrics(self) -> list[str]:
        """Canonical names of the tracked metrics."""
        return list(self._metrics)

    def add_samples(self, samples: np.ndarray) -> None:
        """Compute the tracked metrics for a batch and update the summaries.

        Args:
            samples: Array with shape (n_samples, n_classes, n_classes).
        """
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 3 or samples.shape[1:] != self._matrix_shape:
            raise ValueError(
                f"Samples must have shape (n, {self._matrix_shape[0]}, "
                f"{self._matrix_shape[1]}), got {samples.shape}"
            )
        if samples.shape[0] == 0:
            return
        values = MetricsCalculator._class_major_values(samples, self._metrics)
        for metric, accumulator in self._stats.items():
            accumulator.update(values[metric])
        self._sample_count += samples.shape[0]

    def get_samples(self,
                    start: int | None = None,
                    end: int | None = None) -> np.ndarray:
        """Streaming storage does not provide individual samples.

        Raises:
            NotImplementedError: Samples are not stored in streaming mode.
        """
        raise NotImplementedError(
            "Individual samples not available in streaming mode. "
            "Use get_statistics() instead."
        )

    @property
    def supports_sample_retrieval(self) -> bool:
        """Streaming storage does not support sample retrieval."""
        return False

    def get_statistics(self,
                       ci: float | None = None,
                       cil: float | None = None,
                       ciu: float | None = None,
                       metrics: list[str] | None = None) -> dict[str, dict[str, Any]]:
        """Get computed statistics for the tracked metrics.

        Args:
            ci: Credible interval level (default: ``constants.DEFAULT_CI``).
            cil: Custom lower CI bound (optional).
            ciu: Custom upper CI bound (optional).
            metrics: Metrics to report (default: all tracked metrics).

        Returns:
            Dictionary mapping canonical metric names to arrays (one value
            per class) of mean, std, variance, ci_lower, ci_upper and mode,
            plus ``n_nan``, the number of NaN values left out.
        """
        ci = constants.DEFAULT_CI if ci is None else ci
        cil_val, ciu_val = utils.calculate_ci_bounds(ci, cil, ciu)
        n_classes = self._matrix_shape[0]
        wanted = self._metrics if metrics is None else MetricsCalculator.resolve_metrics(metrics)

        results = {}
        for metric in wanted:
            acc = self._stats[metric]
            means, stds, lowers, uppers, modes = (np.full(n_classes, np.nan) for _ in range(5))
            for j in range(n_classes):
                means[j], stds[j] = acc.moments(j)
                lowers[j] = acc.quantile(j, cil_val)
                uppers[j] = acc.quantile(j, ciu_val)
                modes[j] = acc.mode(j)
            results[metric] = {
                'mean': means,
                'std': stds,
                'variance': stds ** 2,
                'ci_lower': lowers,
                'ci_upper': uppers,
                'mode': modes,
                'n_nan': acc.n_nan.copy(),
            }

        return results

    def get_sample_count(self) -> int:
        """Get number of processed samples."""
        return self._sample_count

    def get_matrix_shape(self) -> tuple[int, int]:
        """Get confusion matrix shape."""
        return self._matrix_shape  # type: ignore[return-value]

    def close(self) -> None:
        """Release the streaming statistics."""
        self._stats = {}
        self._sample_count = 0


class StorageFactory:
    """Factory for creating appropriate storage backend based on sample size."""

    MODES = ('auto', 'memory', 'streaming')

    @staticmethod
    def resolve_mode(n_samples: int, mode: str = 'auto') -> str:
        """Return the storage mode used for a run of n_samples.

        Args:
            n_samples: Number of samples in the run.
            mode: Requested mode ('auto', 'memory' or 'streaming').

        Returns:
            'memory' or 'streaming'.

        Raises:
            ValueError: If mode is invalid.
        """
        if mode == 'disk':
            raise ValueError(
                "storage_mode='disk' has been removed: samples are always kept in RAM. "
                "Use 'memory' (keeps every sample) or 'streaming' (keeps summaries of "
                "the metrics you choose; memory use does not grow with n)."
            )
        if mode not in StorageFactory.MODES:
            raise ValueError(
                f"Invalid storage mode '{mode}'. "
                f"Must be one of: {', '.join(StorageFactory.MODES)}"
            )
        if mode == 'auto':
            return 'streaming' if n_samples > constants.SAMPLE_THRESHOLD else 'memory'
        return mode

    @staticmethod
    def create(n_samples: int,
               matrix_shape: tuple[int, int],
               mode: str = 'auto',
               metrics: list | None = None) -> SampleStorage:
        """Create appropriate storage backend.

        Args:
            n_samples: Expected number of samples.
            matrix_shape: Shape of confusion matrices.
            mode: Storage mode ('auto', 'memory', 'streaming').
            metrics: List of metrics (required for streaming mode).

        Returns:
            Appropriate storage backend instance.

        Raises:
            ValueError: If mode is invalid or parameters are missing.
        """
        mode = StorageFactory.resolve_mode(n_samples, mode)
        if mode == 'memory':
            return InMemoryStorage(matrix_shape)
        return StreamingStorage(matrix_shape, metrics=metrics)
