"""Utility functions for MCMetrics.

This module contains helper functions used throughout the MCMetrics library
for validation, statistical calculations, and data processing.
"""

from typing import Optional, Tuple, Union
import os
import multiprocessing
import numpy as np

# Optional scipy dependency for advanced smoothing
try:
    from scipy.signal import savgol_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from mcmetrics import constants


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

    if np.any(cm < 0):
        raise ValueError("Confusion matrix cannot contain negative values")

    if np.sum(cm) == 0:
        raise ValueError("Confusion matrix cannot be all zeros")


def validate_prior(prior: Union[float, int, np.ndarray],
                   cm_shape: Tuple[int, int]) -> np.ndarray:
    """Validate and convert prior to array format.

    Args:
        prior: Prior value(s) - scalar or array matching confusion matrix shape.
        cm_shape: Shape of confusion matrix.

    Returns:
        Prior as numpy array matching confusion matrix shape.

    Raises:
        ValueError: If prior is invalid.
    """
    if isinstance(prior, (int, float)):
        if prior <= 0:
            raise ValueError(f"Prior must be positive, got {prior}")
        if prior > constants.MAX_PRIOR_VALUE:
            raise ValueError(
                f"Prior value {prior} exceeds maximum {constants.MAX_PRIOR_VALUE}"
            )
        return np.ones(cm_shape) * prior

    if isinstance(prior, np.ndarray):
        if prior.shape != cm_shape:
            raise ValueError(
                f"Prior array shape {prior.shape} must match "
                f"confusion matrix shape {cm_shape}"
            )
        if np.any(prior <= 0):
            raise ValueError("All prior values must be positive")
        if np.any(prior > constants.MAX_PRIOR_VALUE):
            raise ValueError(
                f"Prior values exceed maximum {constants.MAX_PRIOR_VALUE}"
            )
        return prior

    raise TypeError(
        f"Prior must be scalar or numpy array, got {type(prior)}"
    )


def validate_sample_size(n: int) -> None:
    """Validate sample size parameter.

    Args:
        n: Number of samples to generate.

    Raises:
        ValueError: If sample size is invalid.
    """
    if not isinstance(n, int):
        raise TypeError(f"Sample size must be integer, got {type(n)}")

    if n < constants.MIN_SAMPLE_SIZE:
        raise ValueError(
            f"Sample size {n} below minimum {constants.MIN_SAMPLE_SIZE}"
        )


def validate_class_names(class_names: list,
                         matrix_size: int) -> None:
    """Validate class names list.

    Args:
        class_names: List of class name strings.
        matrix_size: Number of classes in confusion matrix.

    Raises:
        ValueError: If class names are invalid.
    """
    if not isinstance(class_names, list):
        raise TypeError(
            f"Class names must be list, got {type(class_names)}"
        )

    if not all(isinstance(name, str) for name in class_names):
        raise ValueError("All class names must be strings")

    if len(class_names) != matrix_size:
        raise ValueError(
            f"Number of class names ({len(class_names)}) must match "
            f"matrix size ({matrix_size})"
        )


def calculate_ci_bounds(ci: float,
                        cil: Optional[float] = None,
                        ciu: Optional[float] = None) -> Tuple[float, float]:
    """Calculate credible interval bounds.

    Converts CI level to lower and upper quantile bounds. Supports both
    symmetric CIs (e.g., 95% → [0.025, 0.975]) and asymmetric CIs with
    custom bounds.

    Args:
        ci: Credible interval level (e.g., 0.95 for 95% CI).
        cil: Custom lower bound (optional).
        ciu: Custom upper bound (optional).

    Returns:
        Tuple of (lower_bound, upper_bound) quantiles.

    Raises:
        ValueError: If CI parameters are invalid.
    """
    if cil is None and ciu is None:
        # Symmetric CI
        if not 0 < ci < 1:
            raise ValueError(f"CI must be between 0 and 1, got {ci}")
        cil = (1 - ci) / 2
        ciu = 1 - cil
    elif cil is None and ciu is not None:
        # Upper bound specified, calculate lower
        if not 0 < ciu < 1:
            raise ValueError(f"Upper CI bound must be between 0 and 1, got {ciu}")
        cil = 1 - ciu
    elif cil is not None and ciu is None:
        # Lower bound specified, calculate upper
        if not 0 < cil < 1:
            raise ValueError(f"Lower CI bound must be between 0 and 1, got {cil}")
        ciu = 1 - cil
    else:
        # Both bounds specified
        if not 0 < cil < ciu < 1:
            raise ValueError(
                f"CI bounds must satisfy 0 < cil < ciu < 1, "
                f"got cil={cil}, ciu={ciu}"
            )

    return cil, ciu


def get_optimal_thread_count(n_samples: int,
                              requested_threads: int = -1) -> int:
    """Determine optimal number of threads for parallel processing.

    Args:
        n_samples: Number of samples to process.
        requested_threads: Requested thread count (-1 for auto-detect).

    Returns:
        Optimal number of threads to use.
    """
    cpu_count = multiprocessing.cpu_count()

    if requested_threads == -1:
        # Auto-detect: use CPU count - 1
        optimal = max(1, cpu_count - 1)
    elif requested_threads == 0:
        # 0 means use all CPUs
        optimal = cpu_count
    else:
        # Use requested count, capped at CPU count
        optimal = min(requested_threads, cpu_count)

    # Don't use multithreading if samples per thread too small
    if n_samples < constants.MIN_SAMPLES_PER_THREAD * optimal:
        optimal = max(1, n_samples // constants.MIN_SAMPLES_PER_THREAD)

    return max(1, optimal)


def smooth_histogram(hist: np.ndarray,
                     window: int = 51,
                     polyorder: int = 3) -> np.ndarray:
    """Smooth histogram using Savitzky-Golay filter or simple moving average.

    Args:
        hist: Histogram values.
        window: Window size (must be odd).
        polyorder: Polynomial order for smoothing (only used if scipy available).

    Returns:
        Smoothed histogram values.

    Note:
        Uses scipy's Savitzky-Golay filter if available, otherwise falls back
        to simple moving average.
    """
    if HAS_SCIPY:
        # Use scipy's Savitzky-Golay filter
        if window % 2 == 0:
            window += 1  # Ensure window is odd

        if len(hist) < window:
            window = len(hist) if len(hist) % 2 == 1 else len(hist) - 1

        return savgol_filter(hist, window, polyorder)

    # Fallback: simple moving average
    if window % 2 == 0:
        window += 1

    if len(hist) < window:
        return hist

    # Use numpy convolution for moving average
    kernel = np.ones(window) / window
    smoothed = np.convolve(hist, kernel, mode='same')
    return smoothed


def get_temp_file_path(prefix: str = 'mcmetrics',
                       suffix: str = '.h5') -> str:
    """Generate temporary file path for storage.

    Args:
        prefix: File name prefix.
        suffix: File extension.

    Returns:
        Path to temporary file.
    """
    import tempfile

    temp_dir = constants.DEFAULT_STORAGE_DIR or tempfile.gettempdir()
    fd, path = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=temp_dir)
    os.close(fd)  # Close file descriptor

    return path


def validate_metrics_list(metrics: Union[str, list]) -> list:
    """Validate and convert metrics parameter to list.

    Args:
        metrics: Single metric string or list of metric strings.

    Returns:
        List of metric strings.

    Raises:
        TypeError: If metrics parameter is invalid type.
    """
    if isinstance(metrics, str):
        return [metrics]

    if isinstance(metrics, list):
        if not all(isinstance(m, str) for m in metrics):
            raise TypeError("All metrics must be strings")
        return metrics

    raise TypeError(
        f"Metrics must be string or list of strings, got {type(metrics)}"
    )


def format_class_name(class_index: int, class_names: Optional[list]) -> str:
    """Format class name for output.

    Args:
        class_index: Index of the class.
        class_names: Optional list of class names.

    Returns:
        Formatted class name string.
    """
    if class_names is not None:
        return class_names[class_index]
    return f'Class {class_index}'
