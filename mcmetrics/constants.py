"""Configuration constants for MCMetrics.

Thresholds and default values used throughout the library. They are read at
the moment they are needed, so changing them at runtime takes effect:

    >>> from mcmetrics import constants
    >>> constants.SAMPLE_THRESHOLD = 5_000_000

Attributes:
    SAMPLE_THRESHOLD: In ``storage_mode='auto'``, runs of up to this many
        samples keep every sample in RAM; larger runs use streaming mode.
        Metric results include the raw metric samples for runs up to this size.
    MEMORY_WARNING_BYTES: A warning is issued before a run whose samples and
        metric results could take more RAM than this (2 GB, which for a
        2x2 confusion matrix is about 5 million samples).
    DEFAULT_CI: Default credible interval level (0.95 = 95% CI).
    DEFAULT_THREADS: Default thread count. -1 = CPU count - 1, 0 = all CPUs.
    MIN_SAMPLES_PER_THREAD: Fewer samples than this per thread are not worth
        an extra thread.
    CHUNK_BYTES: Target size of one chunk of generated samples. Samples are
        drawn and processed chunk by chunk, which bounds the memory used by
        streaming mode and by threads.
    MIN_CHUNK_SIZE: Smallest number of samples in a chunk.
    STREAMING_BINS: Histogram bins kept per metric and class in streaming
        mode. Credible intervals are read from these histograms.
    MODE_HISTOGRAM_BINS: Maximum histogram bins used to estimate the mode.
    MODE_SMOOTH_WINDOW: Savitzky-Golay window used to smooth that histogram.
    MODE_POLY_ORDER: Savitzky-Golay polynomial order.
    MIN_SAMPLE_SIZE: Smallest number of samples per ``sample()`` call.
    MAX_SAMPLE_SIZE: Largest number of samples per ``sample()`` call.
    MAX_PRIOR_VALUE: Largest prior value accepted.
"""

__all__ = [
    'SAMPLE_THRESHOLD',
    'MEMORY_WARNING_BYTES',
    'DEFAULT_CI',
    'DEFAULT_THREADS',
    'MIN_SAMPLES_PER_THREAD',
    'CHUNK_BYTES',
    'MIN_CHUNK_SIZE',
    'STREAMING_BINS',
    'MODE_HISTOGRAM_BINS',
    'MODE_SMOOTH_WINDOW',
    'MODE_POLY_ORDER',
    'MIN_SAMPLE_SIZE',
    'MAX_SAMPLE_SIZE',
    'MAX_PRIOR_VALUE',
]

# Storage selection and memory
SAMPLE_THRESHOLD = 10_000_000  # 10 million samples
MEMORY_WARNING_BYTES = 2_000_000_000  # 2 GB

# Default statistical parameters
DEFAULT_CI = 0.95  # 95% credible interval

# Multithreading configuration
DEFAULT_THREADS = -1  # -1 = CPU count - 1, 0 = all CPUs
MIN_SAMPLES_PER_THREAD = 10_000  # Minimum samples to justify threading overhead

# Sampling configuration
CHUNK_BYTES = 2 * 1024 * 1024  # 2 MiB of samples per chunk
MIN_CHUNK_SIZE = 1  # Minimum samples per chunk (large matrices get small chunks)

# Streaming configuration
STREAMING_BINS = 4096  # Histogram bins per metric and class

# Mode estimation
MODE_HISTOGRAM_BINS = 1000  # Bins for histogram-based mode calculation
MODE_SMOOTH_WINDOW = 51  # Window size for histogram smoothing
MODE_POLY_ORDER = 3  # Polynomial order for Savitzky-Golay smoothing

# Validation parameters
MIN_SAMPLE_SIZE = 100  # Minimum number of samples (sanity check)
MAX_SAMPLE_SIZE = 1_000_000_000  # Maximum number of samples (1 billion)
MAX_PRIOR_VALUE = 1e6  # Maximum prior value (prevent numerical issues)
