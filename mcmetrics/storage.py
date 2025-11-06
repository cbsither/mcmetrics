"""Storage backends for confusion matrix posterior samples.

This module provides different storage strategies for confusion matrix samples
based on sample size:
- InMemoryStorage: For small sample sizes (< 10M), stores in RAM
- HDF5Storage: For medium sample sizes (10M-100M), stores on disk with compression
- StreamingStorage: For large sample sizes (> 100M), computes online statistics

All backends implement the same interface for consistency.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
import os
import atexit
import numpy as np
import h5py

from mcmetrics import constants
from mcmetrics import utils


class SampleStorage(ABC):
    """Abstract base class for sample storage backends.

    All storage backends must implement this interface to ensure consistent
    behavior across different storage strategies.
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
                    start: Optional[int] = None,
                    end: Optional[int] = None) -> np.ndarray:
        """Retrieve stored samples.

        Args:
            start: Starting index (inclusive).
            end: Ending index (exclusive).

        Returns:
            Array of confusion matrix samples.
        """

    @abstractmethod
    def get_sample_count(self) -> int:
        """Get total number of stored samples.

        Returns:
            Number of samples currently stored.
        """

    @abstractmethod
    def get_matrix_shape(self) -> Tuple[int, int]:
        """Get shape of confusion matrices.

        Returns:
            Tuple of (n_classes, n_classes).
        """

    @abstractmethod
    def close(self) -> None:
        """Clean up resources and close storage."""


class InMemoryStorage(SampleStorage):
    """In-memory storage for confusion matrix samples.

    Stores all samples in RAM using NumPy arrays. Best for small to medium
    sample sizes (< 10M samples).
    """

    def __init__(self, matrix_shape: Tuple[int, int]):
        """Initialize in-memory storage.

        Args:
            matrix_shape: Shape of confusion matrices (n_classes, n_classes).
        """
        self._matrix_shape = matrix_shape
        self._samples = None
        self._sample_count = 0

    def add_samples(self, samples: np.ndarray) -> None:
        """Add samples to in-memory storage.

        Args:
            samples: Array with shape (n_samples, n_classes, n_classes).
        """
        if self._samples is None:
            self._samples = samples
        else:
            self._samples = np.concatenate([self._samples, samples], axis=0)

        self._sample_count += samples.shape[0]

    def get_samples(self,
                    start: Optional[int] = None,
                    end: Optional[int] = None) -> np.ndarray:
        """Retrieve samples from memory.

        Args:
            start: Starting index (default: 0).
            end: Ending index (default: all samples).

        Returns:
            Requested samples array.
        """
        if self._samples is None:
            return np.array([]).reshape(0, *self._matrix_shape)

        return self._samples[start:end]

    def get_sample_count(self) -> int:
        """Get number of stored samples."""
        return self._sample_count

    def get_matrix_shape(self) -> Tuple[int, int]:
        """Get confusion matrix shape."""
        return self._matrix_shape

    def close(self) -> None:
        """Clean up memory."""
        self._samples = None
        self._sample_count = 0


class HDF5Storage(SampleStorage):
    """HDF5-based disk storage for confusion matrix samples.

    Stores samples on disk with compression. Best for medium to large
    sample sizes (10M-100M samples) that don't fit in RAM.
    """

    def __init__(self,
                 matrix_shape: Tuple[int, int],
                 file_path: Optional[str] = None,
                 chunk_size: Optional[int] = None,
                 compression: Optional[str] = None):
        """Initialize HDF5 storage.

        Args:
            matrix_shape: Shape of confusion matrices (n_classes, n_classes).
            file_path: Path to HDF5 file (default: auto-generate temp file).
            chunk_size: Chunk size for HDF5 storage (default: from constants).
            compression: Compression algorithm (default: from constants).
        """
        self._matrix_shape = matrix_shape
        self._file_path = file_path or utils.get_temp_file_path(
            suffix=constants.HDF5_FILE_SUFFIX
        )
        self._chunk_size = chunk_size or constants.HDF5_CHUNK_SIZE
        self._compression = compression or constants.DEFAULT_COMPRESSION
        self._sample_count = 0
        self._auto_cleanup = file_path is None  # Clean up temp files only

        # Create HDF5 file
        self._file = h5py.File(self._file_path, 'a')

        # Create or open dataset
        if 'samples' not in self._file:
            self._dataset = self._file.create_dataset(
                'samples',
                shape=(0, *matrix_shape),
                maxshape=(None, *matrix_shape),
                chunks=(self._chunk_size, *matrix_shape),
                compression=self._compression,
                compression_opts=constants.COMPRESSION_LEVEL,
                dtype='float64'
            )
        else:
            self._dataset = self._file['samples']
            self._sample_count = self._dataset.shape[0]

        # Register cleanup on exit
        if self._auto_cleanup and constants.AUTO_CLEANUP:
            atexit.register(self._cleanup)

    def add_samples(self, samples: np.ndarray) -> None:
        """Add samples to HDF5 file.

        Args:
            samples: Array with shape (n_samples, n_classes, n_classes).
        """
        n_new = samples.shape[0]
        new_size = self._sample_count + n_new

        # Resize dataset
        self._dataset.resize(new_size, axis=0)

        # Write new samples
        self._dataset[self._sample_count:new_size] = samples

        # Flush to disk
        self._file.flush()

        self._sample_count = new_size

    def get_samples(self,
                    start: Optional[int] = None,
                    end: Optional[int] = None) -> np.ndarray:
        """Retrieve samples from HDF5 file.

        Args:
            start: Starting index (default: 0).
            end: Ending index (default: all samples).

        Returns:
            Requested samples array.
        """
        if self._sample_count == 0:
            return np.array([]).reshape(0, *self._matrix_shape)

        return self._dataset[start:end]

    def get_sample_count(self) -> int:
        """Get number of stored samples."""
        return self._sample_count

    def get_matrix_shape(self) -> Tuple[int, int]:
        """Get confusion matrix shape."""
        return self._matrix_shape

    def close(self) -> None:
        """Close HDF5 file and clean up if temporary."""
        if hasattr(self, '_file') and self._file:
            self._file.close()

        if self._auto_cleanup and constants.AUTO_CLEANUP:
            self._cleanup()

    def _cleanup(self) -> None:
        """Delete temporary HDF5 file."""
        try:
            if os.path.exists(self._file_path):
                os.remove(self._file_path)
        except (OSError, PermissionError):
            pass  # File already deleted or in use


class StreamingStorage(SampleStorage):
    """Streaming storage that computes online statistics without storing samples.

    For very large sample sizes (> 100M), this backend computes statistics
    on-the-fly using online algorithms (Welford's algorithm for mean/variance,
    t-digest for quantiles) without storing individual samples.

    Note: Metrics must be specified a priori for streaming mode.
    """

    def __init__(self,
                 matrix_shape: Tuple[int, int],
                 metrics: Optional[list] = None):
        """Initialize streaming storage.

        Args:
            matrix_shape: Shape of confusion matrices (n_classes, n_classes).
            metrics: List of metrics to compute (required for streaming mode).

        Raises:
            ValueError: If metrics not provided.
        """
        if not metrics:
            raise ValueError(
                "Streaming mode requires metrics to be specified a priori"
            )

        self._matrix_shape = matrix_shape
        self._metrics = metrics
        self._sample_count = 0

        # Online statistics storage (per metric per class)
        self._stats = {}
        for metric in metrics:
            self._stats[metric] = {
                'mean': np.zeros(matrix_shape[0]),
                'm2': np.zeros(matrix_shape[0]),  # For Welford's algorithm
                'values': [],  # Store for quantile calculation
            }

    def add_samples(self, samples: np.ndarray) -> None:
        """Process samples and update online statistics.

        Args:
            samples: Array with shape (n_samples, n_classes, n_classes).

        Note:
            This method computes metrics from samples and discards the samples.
            Only summary statistics are retained.
        """
        # NOTE: This is a simplified implementation.
        # Full implementation would calculate metrics from CM samples here
        # and update online statistics using Welford's algorithm.
        # For now, just track sample count.
        self._sample_count += samples.shape[0]

        # TODO: Implement actual metric calculation and online statistics update
        # This requires integration with metrics module which we'll create next

    def get_samples(self,
                    start: Optional[int] = None,
                    end: Optional[int] = None) -> np.ndarray:
        """Streaming storage does not provide individual samples.

        Raises:
            NotImplementedError: Samples are not stored in streaming mode.
        """
        raise NotImplementedError(
            "Individual samples not available in streaming mode. "
            "Use get_statistics() instead."
        )

    def get_statistics(self) -> Dict[str, Dict[str, Any]]:
        """Get computed statistics for all metrics.

        Returns:
            Dictionary mapping metric names to their statistics.
        """
        results = {}

        for metric, stats in self._stats.items():
            # Calculate final statistics
            mean = stats['mean']
            if self._sample_count > 1:
                variance = stats['m2'] / (self._sample_count - 1)
            else:
                variance = np.zeros_like(mean)
            std = np.sqrt(variance)

            # Calculate quantiles from stored values
            # NOTE: For very large sample sizes, we'd use t-digest here
            quantiles = {}
            if stats['values']:
                values_array = np.array(stats['values'])
                cil, ciu = utils.calculate_ci_bounds(constants.DEFAULT_CI)
                quantiles['ci_lower'] = np.quantile(values_array, cil, axis=0)
                quantiles['ci_upper'] = np.quantile(values_array, ciu, axis=0)

            results[metric] = {
                'mean': mean,
                'std': std,
                'variance': variance,
                **quantiles
            }

        return results

    def get_sample_count(self) -> int:
        """Get number of processed samples."""
        return self._sample_count

    def get_matrix_shape(self) -> Tuple[int, int]:
        """Get confusion matrix shape."""
        return self._matrix_shape

    def close(self) -> None:
        """Clean up streaming statistics."""
        self._stats = {}
        self._sample_count = 0


class StorageFactory:
    """Factory for creating appropriate storage backend based on sample size."""

    @staticmethod
    def create(n_samples: int,
               matrix_shape: Tuple[int, int],
               mode: str = 'auto',
               metrics: Optional[list] = None,
               **kwargs) -> SampleStorage:
        """Create appropriate storage backend.

        Args:
            n_samples: Expected number of samples.
            matrix_shape: Shape of confusion matrices.
            mode: Storage mode ('auto', 'memory', 'disk', 'streaming').
            metrics: List of metrics (required for streaming mode).
            **kwargs: Additional arguments for specific storage backends.

        Returns:
            Appropriate storage backend instance.

        Raises:
            ValueError: If mode is invalid or parameters are missing.
        """
        if mode == 'auto':
            # Auto-select based on sample size
            if n_samples <= constants.MEMORY_THRESHOLD:
                mode = 'memory'
            elif n_samples <= constants.SAMPLE_THRESHOLD:
                mode = 'disk'
            else:
                mode = 'streaming'

        if mode == 'memory':
            return InMemoryStorage(matrix_shape)

        if mode == 'disk':
            return HDF5Storage(matrix_shape, **kwargs)

        if mode == 'streaming':
            return StreamingStorage(matrix_shape, metrics=metrics)

        raise ValueError(
            f"Invalid storage mode '{mode}'. "
            f"Must be one of: auto, memory, disk, streaming"
        )
