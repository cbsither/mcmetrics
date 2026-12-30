"""Monte Carlo Metrics - Bayesian uncertainty quantification for ML metrics.

MCMetrics uses Bayesian inference to calculate conditional performance metric
uncertainty with respect to sample size. It provides credible intervals for
machine learning classification metrics using Dirichlet posterior distributions.

Example:
    >>> from mcmetrics import MCMetrics
    >>> model = MCMetrics(cm=confusion_matrix, model_name="my_model")
    >>> model.sample(n=100_000)
    >>> model.calculate_metric('sensitivity')
    >>> results = model.get_results('sensitivity')
"""

from importlib.metadata import PackageNotFoundError, version

# Configuration
from . import constants

# Core classes
from .core import MCMetrics, mc, mcmetrics
from .cv import CVMetrics
from .hierarchy import Hierarchy
from .metrics import MetricResults, MetricsCalculator

# Plotting
from .plotting import (
    plot_ci_width,
    plot_cv_folds,
    plot_metric_comparison,
    plot_posterior,
    plot_roc_curve,
    plot_screening_curve,
)

# Component classes (for advanced users)
from .sampler import Sampler
from .storage import InMemoryStorage, SampleStorage, StorageFactory, StreamingStorage


def list_metrics() -> list:
    """Return a sorted list of all available metric names.

    Returns:
        Sorted list of metric name strings (includes aliases).

    Example:
        >>> from mcmetrics import list_metrics
        >>> print(list_metrics())
    """
    return MetricsCalculator.available_metrics()


# Version string
try:
    __version__ = version(__name__)
except PackageNotFoundError:
    __version__ = "1.0.1"  # Fallback for development

# Public API
__all__ = [
    # Main classes
    "MCMetrics",
    "CVMetrics",
    "Hierarchy",
    # Convenience functions
    "mcmetrics",
    "mc",
    "list_metrics",
    # Component classes
    "Sampler",
    "MetricsCalculator",
    "MetricResults",
    "SampleStorage",
    "InMemoryStorage",
    "StreamingStorage",
    "StorageFactory",
    # Plotting
    "plot_screening_curve",
    "plot_posterior",
    "plot_metric_comparison",
    "plot_cv_folds",
    "plot_roc_curve",
    "plot_ci_width",
    # Configuration
    "constants",
    # Version
    "__version__",
]
