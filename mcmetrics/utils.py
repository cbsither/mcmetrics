"""Utility functions for MCMetrics.

This module contains helper functions used throughout the MCMetrics library
for validation, statistical calculations, and data processing.
"""

import multiprocessing
import numbers
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from mcmetrics import constants

__all__ = [
    'validate_confusion_matrix',
    'validate_prior',
    'validate_sample_size',
    'validate_class_names',
    'validate_labels',
    'default_class_names',
    'calculate_ci_bounds',
    'get_optimal_thread_count',
    'smooth_histogram',
    'histogram_mode',
    'summarize_samples',
    'validate_metrics_list',
]


def validate_confusion_matrix(cm: np.ndarray) -> None:
    """Validate confusion matrix format and values.

    Args:
        cm: Confusion matrix array.

    Raises:
        ValueError: If confusion matrix is invalid.
    """
    if cm.ndim != 2:
        raise ValueError(
            f"Confusion matrix must be 2-dimensional, got {cm.ndim} dimensions"
        )

    if cm.shape[0] != cm.shape[1]:
        raise ValueError(
            f"Confusion matrix must be square, got shape {cm.shape}"
        )

    if cm.shape[0] < 2:
        raise ValueError(
            f"Confusion matrix must have at least 2 classes, got shape {cm.shape}. "
            "If y_true/y_pred contain only one class, pass labels=[...] "
            "listing every class."
        )

    if not np.all(np.isfinite(cm)):
        raise ValueError("Confusion matrix cannot contain NaN or infinite values")

    if np.any(cm < 0):
        raise ValueError("Confusion matrix cannot contain negative values")

    if np.sum(cm) == 0:
        raise ValueError("Confusion matrix cannot be all zeros")


def validate_prior(prior: float | int | np.ndarray | list,
                   cm_shape: tuple[int, ...]) -> np.ndarray:
    """Validate and convert prior to array format.

    Args:
        prior: Prior value(s) - a positive number, or an array (or nested
            list) matching the confusion matrix shape.
        cm_shape: Shape of confusion matrix.

    Returns:
        Prior as a new float64 array matching the confusion matrix shape.

    Raises:
        TypeError: If prior is not a number or array.
        ValueError: If prior is invalid.
    """
    if isinstance(prior, np.ndarray) and prior.ndim == 0:
        prior = prior.item()
    if isinstance(prior, bool):
        raise TypeError("Prior must be a number or numpy array, got bool")

    if isinstance(prior, numbers.Real):
        value = float(prior)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Prior must be a positive finite number, got {prior}")
        if value > constants.MAX_PRIOR_VALUE:
            raise ValueError(
                f"Prior value {prior} exceeds maximum {constants.MAX_PRIOR_VALUE}"
            )
        return np.full(cm_shape, value)

    if isinstance(prior, (list, tuple, np.ndarray)):
        try:
            raw = np.asarray(prior)
        except ValueError:  # ragged nested lists
            raise ValueError(
                f"Prior must be a number or an array of shape {tuple(cm_shape)}"
            ) from None
        if raw.dtype.kind not in 'iuf':
            raise TypeError(f"Prior array must contain numbers, got dtype {raw.dtype}")
        arr = raw.astype(float)  # always a new array
        if arr.shape != tuple(cm_shape):
            raise ValueError(
                f"Prior array shape {arr.shape} must match "
                f"confusion matrix shape {tuple(cm_shape)}"
            )
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError("All prior values must be positive finite numbers")
        if np.any(arr > constants.MAX_PRIOR_VALUE):
            raise ValueError(
                f"Prior values exceed maximum {constants.MAX_PRIOR_VALUE}"
            )
        return arr

    raise TypeError(
        f"Prior must be a number or numpy array, got {type(prior)}"
    )


def validate_sample_size(n: Any) -> int:
    """Validate the number of samples and return it as an int.

    Whole-number floats such as ``1e6`` are accepted.

    Args:
        n: Number of samples to generate.

    Returns:
        The sample size as an int.

    Raises:
        TypeError: If ``n`` is not a whole number.
        ValueError: If ``n`` is outside the allowed range.
    """
    if isinstance(n, bool):
        raise TypeError("Sample size must be integer, got bool")

    if isinstance(n, numbers.Integral):
        size = int(n)
    elif isinstance(n, numbers.Real) and float(n).is_integer():
        size = int(float(n))
    else:
        raise TypeError(f"Sample size must be integer, got {n!r} ({type(n).__name__})")

    if size < constants.MIN_SAMPLE_SIZE:
        raise ValueError(
            f"Sample size {size} below minimum {constants.MIN_SAMPLE_SIZE}"
        )

    if size > constants.MAX_SAMPLE_SIZE:
        raise ValueError(
            f"Sample size {size:,} exceeds maximum {constants.MAX_SAMPLE_SIZE:,}"
        )

    return size


def validate_class_names(class_names: list,
                         matrix_size: int) -> None:
    """Validate class names list.

    Args:
        class_names: List of class name strings.
        matrix_size: Number of classes in confusion matrix.

    Raises:
        TypeError: If class names are not a list.
        ValueError: If class names are invalid.
    """
    if not isinstance(class_names, list):
        raise TypeError(
            f"Class names must be list, got {type(class_names)}"
        )

    if not all(isinstance(name, str) for name in class_names):
        raise ValueError("All class names must be strings")

    if len(set(class_names)) != len(class_names):
        raise ValueError(f"Class names must be unique, got {class_names}")

    if len(class_names) != matrix_size:
        raise ValueError(
            f"Number of class names ({len(class_names)}) must match "
            f"the number of classes ({matrix_size})"
        )


def validate_labels(labels: Any) -> list:
    """Validate a list of class labels and return it as a list.

    Args:
        labels: Sequence of class labels (the values used in y_true/y_pred),
            in the order wanted for the confusion matrix.

    Returns:
        The labels as a list.

    Raises:
        TypeError: If labels is not a sequence.
        ValueError: If labels is empty or has duplicates.
    """
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Iterable):
        raise TypeError(
            f"labels must be a list or array of class labels, got {type(labels)}"
        )
    # A list keeps each label's own type (np.asarray would turn [1, 'a'] into
    # strings); numpy scalars become the equivalent Python values.
    result: list = [label.item() if isinstance(label, np.generic) else label for label in labels]
    if len(result) == 0:
        raise ValueError("labels must contain at least one class label")
    try:
        n_unique = len(set(result))
    except TypeError:
        raise TypeError("labels must be hashable values such as numbers or strings") from None
    if n_unique != len(result):
        raise ValueError(f"labels must be unique, got {result}")
    return result


def default_class_names(labels: Sequence) -> list[str]:
    """Build default class names from class labels.

    String labels are used as they are; other labels become ``'Class <label>'``.

    Args:
        labels: Class labels in confusion matrix order.

    Returns:
        List of class name strings.
    """
    return [label if isinstance(label, str) else f"Class {label}" for label in labels]


def _check_quantile_level(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a number, got {type(value)}")
    level = float(value)
    if not 0 <= level <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {level}")
    return level


def calculate_ci_bounds(ci: float,
                        cil: float | None = None,
                        ciu: float | None = None) -> tuple[float, float]:
    """Calculate credible interval bounds.

    Converts CI level to lower and upper quantile bounds. Supports both
    symmetric CIs (e.g., 95% → [0.025, 0.975]) and asymmetric CIs with
    custom bounds.

    Note:
        When ``cil`` and/or ``ciu`` are provided, ``ci`` is ignored.
        Custom bounds take full precedence:
        - ``cil`` only → ``ciu = 1 - cil`` (so ``cil`` must be below 0.5)
        - ``ciu`` only → ``cil = 1 - ciu`` (so ``ciu`` must be above 0.5)
        - Both → used directly (asymmetric). 0 and 1 are allowed, so
          ``cil=0.05, ciu=1.0`` gives a one-sided interval whose upper end
          is the largest sample.

    Args:
        ci: Credible interval level (e.g., 0.95 for 95% CI).
            Only used when neither ``cil`` nor ``ciu`` is provided.
        cil: Custom lower quantile bound (optional).
        ciu: Custom upper quantile bound (optional).

    Returns:
        Tuple of (lower_bound, upper_bound) quantiles.

    Raises:
        ValueError: If CI parameters are invalid.
    """
    if cil is None and ciu is None:
        if isinstance(ci, np.ndarray) and ci.ndim == 0:
            ci = ci.item()
        if isinstance(ci, bool) or not isinstance(ci, numbers.Real):
            raise TypeError(f"ci must be a number between 0 and 1, got {ci!r}")
        if not 0 < ci < 1:
            raise ValueError(f"CI must be between 0 and 1, got {ci}")
        lower = (1 - float(ci)) / 2
        return lower, 1 - lower

    if ciu is None:
        try:
            lower = _check_quantile_level(cil, "Lower CI bound (cil)")
        except ValueError:
            raise ValueError(f"Lower CI bound must be between 0 and 1, got {cil}") from None
        upper = 1 - lower
        if not lower < upper:
            raise ValueError(
                f"cil={lower:g} without ciu gives ciu = 1 - cil = {upper:g}, which is not "
                "above cil. Use cil < 0.5, or pass ciu as well."
            )
        return lower, upper

    if cil is None:
        try:
            upper = _check_quantile_level(ciu, "Upper CI bound (ciu)")
        except ValueError:
            raise ValueError(f"Upper CI bound must be between 0 and 1, got {ciu}") from None
        lower = 1 - upper
        if not lower < upper:
            raise ValueError(
                f"ciu={upper:g} without cil gives cil = 1 - ciu = {lower:g}, which is not "
                "below ciu. Use ciu > 0.5, or pass cil as well."
            )
        return lower, upper

    lower = _check_quantile_level(cil, "cil")
    upper = _check_quantile_level(ciu, "ciu")
    if not lower < upper:
        raise ValueError(
            f"CI bounds must satisfy 0 <= cil < ciu <= 1, "
            f"got cil={cil}, ciu={ciu}"
        )
    return lower, upper


def get_optimal_thread_count(n_samples: int,
                             requested_threads: int = -1) -> int:
    """Determine optimal number of threads for parallel processing.

    Args:
        n_samples: Number of samples to process.
        requested_threads: Requested thread count. -1 = CPU count - 1,
            0 = all CPUs, a positive number = at most that many threads.

    Returns:
        Optimal number of threads to use.

    Raises:
        ValueError: If ``requested_threads`` is not an int >= -1.
    """
    if (isinstance(requested_threads, bool)
            or not isinstance(requested_threads, numbers.Integral)
            or requested_threads < -1):
        raise ValueError(
            "n_threads must be -1 (CPU count - 1), 0 (all CPUs) or a positive "
            f"integer, got {requested_threads!r}"
        )

    cpu_count = multiprocessing.cpu_count()

    if requested_threads == -1:
        optimal = max(1, cpu_count - 1)
    elif requested_threads == 0:
        optimal = cpu_count
    else:
        optimal = min(int(requested_threads), cpu_count)

    # Don't use multithreading if samples per thread too small
    if n_samples < constants.MIN_SAMPLES_PER_THREAD * optimal:
        optimal = max(1, n_samples // constants.MIN_SAMPLES_PER_THREAD)

    return max(1, optimal)


def _savgol_coeffs(window: int, polyorder: int) -> np.ndarray:
    """Savitzky-Golay smoothing coefficients for an odd window."""
    half = window // 2
    positions = np.arange(-half, window - half, dtype=float)
    design = positions ** np.arange(polyorder + 1).reshape(-1, 1)
    target = np.zeros(polyorder + 1)
    target[0] = 1.0
    coeffs, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coeffs


def smooth_histogram(hist: np.ndarray,
                     window: int = 51,
                     polyorder: int = 3) -> np.ndarray:
    """Smooth histogram counts with a Savitzky-Golay filter.

    Pure numpy; gives the same result as
    ``scipy.signal.savgol_filter(hist, window, polyorder)``
    (its default ``mode='interp'`` edge handling).

    Args:
        hist: Histogram values.
        window: Window size (made odd, and shrunk to fit short input).
        polyorder: Polynomial order for smoothing.

    Returns:
        Smoothed histogram values (a new array).
    """
    hist = np.asarray(hist, dtype=float)
    n = len(hist)

    if window % 2 == 0:
        window += 1
    if n < window:
        window = n if n % 2 == 1 else n - 1
    if window <= polyorder:
        return hist.copy()

    coeffs = _savgol_coeffs(window, polyorder)
    smoothed = np.convolve(hist, coeffs[::-1], mode='same')

    # Edges: evaluate the polynomial fitted to the first/last `window` points.
    half = window // 2
    positions = np.arange(window, dtype=float)
    left = np.polyfit(positions, hist[:window], polyorder)
    smoothed[:half] = np.polyval(left, positions[:half])
    right = np.polyfit(positions, hist[n - window:], polyorder)
    smoothed[n - half:] = np.polyval(right, positions[window - half:])
    return smoothed


def mode_from_histogram(counts: np.ndarray, edges: np.ndarray) -> float:
    """Mode estimate: centre of the highest bin of the smoothed histogram.

    Args:
        counts: Histogram counts.
        edges: Bin edges (one more than counts).

    Returns:
        The mode estimate.
    """
    smoothed = smooth_histogram(
        counts,
        window=constants.MODE_SMOOTH_WINDOW,
        polyorder=constants.MODE_POLY_ORDER,
    )
    idx = int(np.argmax(smoothed))
    return float((edges[idx] + edges[idx + 1]) / 2)


def mode_from_log_histogram(counts: np.ndarray, log_edges: np.ndarray) -> float:
    """Mode of a positive variable from a histogram of its logarithm.

    The histogram of t = log(x) is smoothed, then turned into the density of
    x (density of t divided by x) before taking the highest point. Bins below
    1% of the highest smoothed count are ignored, so sparse tails cannot win.

    Args:
        counts: Histogram counts of log(x).
        log_edges: Bin edges on the log scale (one more than counts).

    Returns:
        The mode estimate of x.
    """
    smoothed = smooth_histogram(
        counts,
        window=constants.MODE_SMOOTH_WINDOW,
        polyorder=constants.MODE_POLY_ORDER,
    )
    centers = (log_edges[:-1] + log_edges[1:]) / 2
    eligible = smoothed >= 0.01 * smoothed.max()
    with np.errstate(over='ignore', under='ignore'):
        density = np.where(eligible, smoothed * np.exp(-(centers - centers[0])), -np.inf)
    return float(np.exp(centers[int(np.argmax(density))]))


def mode_bin_count(n_values: int) -> int:
    """Number of histogram bins used to estimate the mode of n values."""
    return min(constants.MODE_HISTOGRAM_BINS, max(10, n_values // 5))


def histogram_mode(values: np.ndarray, log_scale: bool = False) -> float:
    """Estimate the mode of finite samples from a smoothed histogram.

    Args:
        values: Finite sample values.
        log_scale: Use a histogram of log(values) (for positive, heavy-tailed
            quantities such as likelihood ratios); zeros are left out.

    Returns:
        The mode estimate (NaN if there are no values).
    """
    if log_scale:
        positive = values[values > 0]
        if len(positive) > 1:
            logs = np.log(positive)
            lo, hi = float(logs.min()), float(logs.max())
            if hi > lo:
                counts, edges = np.histogram(logs, bins=mode_bin_count(len(logs)), range=(lo, hi))
                return mode_from_log_histogram(counts, edges)
            return float(positive[0])
    if len(values) == 0:
        return float('nan')
    lo, hi = float(np.min(values)), float(np.max(values))
    if len(values) == 1 or lo == hi:
        return lo
    counts, edges = np.histogram(values, bins=mode_bin_count(len(values)), range=(lo, hi))
    return mode_from_histogram(counts, edges)


def moments_with_inf(finite: np.ndarray,
                     n_posinf: int,
                     n_neginf: int) -> tuple[float, float]:
    """Mean and standard deviation (ddof=1) of samples that may include ±inf.

    Any infinite sample makes the mean infinite and the standard deviation
    infinite; samples at both +inf and -inf make both NaN.

    Args:
        finite: The finite samples.
        n_posinf: Number of +inf samples.
        n_neginf: Number of -inf samples.

    Returns:
        Tuple of (mean, std).
    """
    if n_posinf and n_neginf:
        return float('nan'), float('nan')
    if n_posinf:
        return float('inf'), float('inf')
    if n_neginf:
        return float('-inf'), float('inf')
    if len(finite) == 0:
        return float('nan'), float('nan')
    with np.errstate(over='ignore', invalid='ignore'):
        mean = float(np.mean(finite))
        std = float(np.std(finite, ddof=1)) if len(finite) > 1 else float('nan')
    return mean, std


def quantile_rank_position(q: float, n_valid: int, n_neginf: int) -> float:
    """Position among the finite samples of the q-quantile (linear method).

    Samples are ordered -inf first, then finite values, then +inf, and the
    quantile sits at position ``q * (n_valid - 1)`` as in ``np.quantile``.

    Args:
        q: Quantile level in [0, 1].
        n_valid: Number of samples, excluding NaN.
        n_neginf: Number of -inf samples.

    Returns:
        The position counted from the first finite sample. Below 0 means
        the quantile is -inf; above (number of finite samples - 1) means +inf.
    """
    return q * (n_valid - 1) - n_neginf


def quantiles_with_inf(finite: np.ndarray,
                       n_posinf: int,
                       n_neginf: int,
                       levels: Sequence[float]) -> list[float]:
    """Quantiles (linear interpolation) of samples that may include ±inf.

    Gives the values ``np.quantile`` would give, except that interpolating
    next to an infinite sample returns that infinity instead of NaN.

    Args:
        finite: The finite samples.
        n_posinf: Number of +inf samples.
        n_neginf: Number of -inf samples.
        levels: Quantile levels in [0, 1].

    Returns:
        One quantile per level.
    """
    n_fin = len(finite)
    n_valid = n_fin + n_posinf + n_neginf
    if n_valid == 0:
        return [float('nan')] * len(levels)
    if n_posinf == 0 and n_neginf == 0:
        return [float(v) for v in np.quantile(finite, levels)]

    results = []
    for q in levels:
        pos = quantile_rank_position(q, n_valid, n_neginf)
        if pos < 0:
            results.append(float('-inf'))
        elif pos > n_fin - 1:
            results.append(float('inf'))
        elif n_fin == 1:
            results.append(float(finite[0]))
        else:
            results.append(float(np.quantile(finite, pos / (n_fin - 1))))
    return results


def summarize_samples(values: np.ndarray,
                      cil: float,
                      ciu: float,
                      log_scale: bool = False) -> tuple[dict[str, float], int]:
    """Summary statistics of posterior samples of one metric.

    NaN samples (undefined metric values) are left out. Infinite samples are
    kept: they make the mean and standard deviation infinite and are ordered
    at the ends for the credible interval.

    Args:
        values: Posterior samples of the metric.
        cil: Lower quantile level of the credible interval.
        ciu: Upper quantile level of the credible interval.
        log_scale: Estimate the mode on a log scale (heavy-tailed ratios).

    Returns:
        Tuple of (statistics dict with mean, std, mode, ci_lower and ci_upper;
        number of NaN samples left out).
    """
    values = np.asarray(values, dtype=float)
    nan_mask = np.isnan(values)
    n_nan = int(np.count_nonzero(nan_mask))
    valid = values[~nan_mask] if n_nan else values

    finite_mask = np.isfinite(valid)
    if finite_mask.all():
        finite, n_posinf, n_neginf = valid, 0, 0
    else:
        finite = valid[finite_mask]
        n_posinf = int(np.count_nonzero(valid == np.inf))
        n_neginf = int(np.count_nonzero(valid == -np.inf))

    mean, std = moments_with_inf(finite, n_posinf, n_neginf)
    ci_lower, ci_upper = quantiles_with_inf(finite, n_posinf, n_neginf, [cil, ciu])

    stats = {
        'mean': mean,
        'std': std,
        'mode': histogram_mode(finite, log_scale=log_scale),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
    }
    return stats, n_nan


def validate_metrics_list(metrics: str | Sequence[str]) -> list[str]:
    """Validate and convert metrics parameter to list.

    Args:
        metrics: Single metric string, or a list or tuple of metric strings.

    Returns:
        List of metric strings.

    Raises:
        TypeError: If metrics parameter is invalid type.
        ValueError: If no metric is given.
    """
    if isinstance(metrics, str):
        return [metrics]

    if isinstance(metrics, (list, tuple)):
        if not all(isinstance(m, str) for m in metrics):
            raise TypeError("All metrics must be strings")
        if len(metrics) == 0:
            raise ValueError("At least one metric must be given")
        return list(metrics)

    raise TypeError(
        f"Metrics must be string or list of strings, got {type(metrics)}"
    )
