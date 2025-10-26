"""Sampler for generating posterior confusion matrix samples.

This module provides the Sampler class for generating confusion matrix samples
from a Dirichlet posterior distribution with optional multithreading support.
"""

from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

from mcmetrics import constants
from mcmetrics import utils
from mcmetrics.storage import SampleStorage


class Sampler:
    """Generate posterior confusion matrix samples using Dirichlet distribution.

    The Sampler generates samples from the posterior distribution of a confusion
    matrix using a Dirichlet prior. Supports multithreading for faster generation
    of large sample sizes.

    Attributes:
        confusion_matrix: Observed confusion matrix.
        prior: Prior distribution parameters (same shape as confusion matrix).
        matrix_shape: Shape of confusion matrix (n_classes, n_classes).
        n_threads: Number of threads for parallel sampling.
    """

    def __init__(self,
                 confusion_matrix: np.ndarray,
                 prior: np.ndarray,
                 n_threads: int = -1):
        """Initialize sampler.

        Args:
            confusion_matrix: Observed confusion matrix array.
            prior: Prior parameters (same shape as confusion matrix).
            n_threads: Number of threads (-1 = auto-detect).

        Raises:
            ValueError: If inputs are invalid.
        """
        # Validate inputs
        utils.validate_confusion_matrix(confusion_matrix)
        self.confusion_matrix = confusion_matrix.astype('float64')
        self.prior = prior.astype('float64')
        self.matrix_shape = confusion_matrix.shape
        self.matrix_size = confusion_matrix.shape[0]

        # Calculate alpha parameters for Dirichlet distribution
        self.alpha = self.confusion_matrix + self.prior

        # Thread configuration
        self._n_threads_requested = n_threads
        self.n_threads = 1  # Will be set dynamically based on sample size

    def generate(self,
                 n: int,
                 storage: SampleStorage,
                 chunk_size: Optional[int] = None) -> None:
        """Generate posterior samples and store them.

        Args:
            n: Number of samples to generate.
            storage: Storage backend for samples.
            chunk_size: Samples per chunk (default: auto-calculate).

        Raises:
            ValueError: If n is invalid.
        """
        utils.validate_sample_size(n)

        # Determine optimal thread count for this sample size
        self.n_threads = utils.get_optimal_thread_count(
            n, self._n_threads_requested
        )

        # Determine chunk size
        if chunk_size is None:
            if self.n_threads > 1:
                # Divide work evenly among threads
                chunk_size = max(1000, n // (self.n_threads * 4))
            else:
                # Single chunk for single-threaded
                chunk_size = n

        # Generate samples in chunks
        if self.n_threads > 1:
            self._generate_multithreaded(n, storage, chunk_size)
        else:
            self._generate_single_threaded(n, storage, chunk_size)

    def _generate_single_threaded(self,
                                   n: int,
                                   storage: SampleStorage,
                                   chunk_size: int) -> None:
        """Generate samples using single thread.

        Args:
            n: Total number of samples.
            storage: Storage backend.
            chunk_size: Samples per chunk.
        """
        remaining = n

        while remaining > 0:
            current_chunk = min(chunk_size, remaining)
            samples = self._generate_chunk(current_chunk)
            storage.add_samples(samples)
            remaining -= current_chunk

    def _generate_multithreaded(self,
                                 n: int,
                                 storage: SampleStorage,
                                 chunk_size: int) -> None:
        """Generate samples using multiple threads.

        Args:
            n: Total number of samples.
            storage: Storage backend.
            chunk_size: Samples per chunk.
        """
        # Calculate number of chunks
        n_chunks = (n + chunk_size - 1) // chunk_size  # Ceiling division

        # Generate chunks in parallel
        with ThreadPoolExecutor(max_workers=self.n_threads) as executor:
            # Submit all chunk generation tasks
            futures = []
            remaining = n

            for _ in range(n_chunks):
                current_chunk = min(chunk_size, remaining)
                if current_chunk > 0:
                    future = executor.submit(self._generate_chunk, current_chunk)
                    futures.append(future)
                    remaining -= current_chunk

            # Collect results as they complete
            for future in as_completed(futures):
                samples = future.result()
                storage.add_samples(samples)

    def _generate_chunk(self, n: int) -> np.ndarray:
        """Generate a chunk of confusion matrix samples.

        Args:
            n: Number of samples in this chunk.

        Returns:
            Array of confusion matrix samples with shape
            (n, matrix_size, matrix_size).
        """
        # Flatten alpha parameters for Dirichlet sampling
        alpha_flat = self.alpha.flatten()

        # Generate Dirichlet samples
        # Each row is a sample from Dirichlet(alpha_flat)
        flat_samples = self._dirichlet_samples(alpha_flat, n)

        # Multiply by total counts to get back to count scale
        total_count = np.sum(self.confusion_matrix)
        flat_samples = flat_samples * total_count

        # Reshape to confusion matrix format
        cm_samples = flat_samples.reshape(n, self.matrix_size, self.matrix_size)

        return cm_samples

    def _dirichlet_samples(self,
                          alpha: np.ndarray,
                          size: int) -> np.ndarray:
        """Generate samples from Dirichlet distribution.

        Uses the fact that if X_i ~ Gamma(alpha_i, 1) are independent,
        then (X_1/S, ..., X_k/S) ~ Dirichlet(alpha) where S = sum(X_i).

        Args:
            alpha: Dirichlet parameters (length k).
            size: Number of samples to generate.

        Returns:
            Array of samples with shape (size, k) where each row sums to 1.
        """
        # Generate gamma samples for each alpha parameter
        k = len(alpha)
        gamma_samples = np.zeros((size, k))

        for i in range(k):
            gamma_samples[:, i] = np.random.gamma(alpha[i], 1, size)

        # Normalize rows to get Dirichlet samples
        row_sums = gamma_samples.sum(axis=1, keepdims=True)
        dirichlet_samples = gamma_samples / row_sums

        return dirichlet_samples

    def set_seed(self, seed: int) -> None:
        """Set random seed for reproducibility.

        Args:
            seed: Random seed value.
        """
        np.random.seed(seed)
