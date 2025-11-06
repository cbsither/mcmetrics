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

from importlib.metadata import version, PackageNotFoundError

# Core classes
from .core import MCMetrics, mcmetrics, mc
from .cv import CVMetrics

# Component classes (for advanced users)
from .sampler import Sampler
from .metrics import MetricsCalculator
from .storage import (
    SampleStorage,
    InMemoryStorage,
    HDF5Storage,
    StreamingStorage,
    StorageFactory
)

# Configuration
from . import constants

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
    # Convenience functions
    "mcmetrics",
    "mc",
    # Component classes
    "Sampler",
    "MetricsCalculator",
    "SampleStorage",
    "InMemoryStorage",
    "HDF5Storage",
    "StreamingStorage",
    "StorageFactory",
    # Configuration
    "constants",
    # Version
    "__version__",
]
