"""Configuration constants for MCMetrics.

This module contains configurable thresholds and default values used throughout
the MCMetrics library. Users can modify these values to customize behavior.

Attributes:
    SAMPLE_THRESHOLD: Threshold for switching between storage and streaming modes.
        Samples ≤ this value are stored; samples > this value use streaming.
    MEMORY_THRESHOLD: Threshold for switching between in-memory and disk storage.
        Samples ≤ this value stored in RAM; samples > this value use HDF5.
    DEFAULT_CI: Default credible interval level (0.95 = 95% CI).
    DEFAULT_THREADS: Default number of threads for multithreading.
        -1 = auto-detect (CPU count - 1), 1 = single-threaded.
    HDF5_CHUNK_SIZE: Number of samples per HDF5 chunk for disk storage.
    STREAMING_CHUNK_SIZE: Number of samples per chunk in streaming mode.
    DEFAULT_COMPRESSION: HDF5 compression algorithm.
    COMPRESSION_LEVEL: HDF5 compression level (0-9, higher = more compression).
"""

# Sample size thresholds
SAMPLE_THRESHOLD = 10_000_000  # 10 million samples
MEMORY_THRESHOLD = 10_000_000  # 10 million samples

# Default statistical parameters
DEFAULT_CI = 0.95  # 95% credible interval
DEFAULT_CIL = None  # Lower bound (auto-calculated if None)
DEFAULT_CIU = None  # Upper bound (auto-calculated if None)

# Multithreading configuration
DEFAULT_THREADS = -1  # -1 = auto-detect (CPU count - 1)
MIN_SAMPLES_PER_THREAD = 10_000  # Minimum samples to justify threading overhead

# Storage configuration
HDF5_CHUNK_SIZE = 1_000_000  # 1 million samples per chunk
STREAMING_CHUNK_SIZE = 1_000_000  # 1 million samples per chunk
DEFAULT_COMPRESSION = 'gzip'  # HDF5 compression algorithm
COMPRESSION_LEVEL = 4  # Balance between speed and compression ratio

# File I/O configuration
DEFAULT_STORAGE_DIR = None  # None = use temp directory
HDF5_FILE_SUFFIX = '_mcmetrics_samples.h5'
AUTO_CLEANUP = True  # Auto-delete temporary files on exit

# Statistical computation
MODE_HISTOGRAM_BINS = 1000  # Bins for histogram-based mode calculation
MODE_SMOOTH_WINDOW = 51  # Window size for histogram smoothing
MODE_POLY_ORDER = 3  # Polynomial order for Savitzky-Golay smoothing

# Validation parameters
MIN_SAMPLE_SIZE = 100  # Minimum number of samples (sanity check)
MAX_PRIOR_VALUE = 1e6  # Maximum prior value (prevent numerical issues)

# Display/output configuration
CSV_DELIMITER = ','
CSV_FLOAT_FORMAT = '%.6f'
RANDOM_SEED = None  # None = non-deterministic, int = reproducible
