"""Samplers for generating posterior confusion matrix samples.

This module provides the Sampler class for generating confusion matrix samples
from a Dirichlet posterior distribution with optional multithreading support,
and the WeightedSampler class for test cases that belong together in groups.
"""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from scipy import sparse, special

from mcmetrics import constants, utils
from mcmetrics.hierarchy import Grouping, Hierarchy
from mcmetrics.storage import SampleStorage

__all__ = ["Sampler", "WeightedSampler"]

SeedLike = int | np.random.Generator | np.random.SeedSequence | None


def _child_seed(parent: np.random.SeedSequence, index: int) -> np.random.SeedSequence:
    """The index-th child of a seed sequence, without changing the parent.

    Gives the same child as the index-th ``parent.spawn()`` call.
    """
    return np.random.SeedSequence(
        entropy=parent.entropy,
        spawn_key=(*parent.spawn_key, index),
        pool_size=parent.pool_size,
    )


def _seed_sequence(seed: SeedLike) -> np.random.SeedSequence:
    """SeedSequence for a seed (an int, None, a SeedSequence or a Generator)."""
    if isinstance(seed, np.random.SeedSequence):
        return seed
    if isinstance(seed, np.random.Generator):
        # Draw entropy from the generator: deterministic for a given state.
        return np.random.SeedSequence(seed.integers(0, 2**63, size=4).tolist())
    return np.random.SeedSequence(seed)


class Sampler:
    """Generate posterior confusion matrix samples using Dirichlet distribution.

    Samples are drawn in fixed-size chunks, each from its own random number
    generator, the i-th child of the sampler's seed sequence (counting
    continues across ``generate()`` calls). The chunk size depends only on
    the matrix size, so a given seed gives the same samples whatever the
    number of threads, and memory use per chunk is bounded.

    Attributes:
        confusion_matrix: Observed confusion matrix.
        prior: Prior distribution parameters (same shape as confusion matrix).
        matrix_shape: Shape of confusion matrix (n_classes, n_classes).
        n_threads: Number of threads used by the last ``generate()`` call.
    """

    def __init__(
        self,
        confusion_matrix: np.ndarray,
        prior: float | np.ndarray,
        n_threads: int = -1,
        seed: SeedLike = None,
    ):
        """Initialize sampler.

        Args:
            confusion_matrix: Observed confusion matrix array.
            prior: Prior parameters (scalar, or same shape as confusion matrix).
            n_threads: Default number of threads (-1 = CPU count - 1,
                0 = all CPUs).
            seed: Seed, SeedSequence or Generator for reproducibility
                (None = non-deterministic). A Generator is used to draw a seed.

        Raises:
            ValueError: If inputs are invalid.
        """
        cm = np.asarray(confusion_matrix, dtype=float)
        utils.validate_confusion_matrix(cm)
        self.confusion_matrix = cm
        self.prior = utils.validate_prior(prior, cm.shape)
        self.matrix_shape = cm.shape
        self.matrix_size = int(cm.shape[0])

        # Dirichlet parameters
        self.alpha = self.confusion_matrix + self.prior
        self._alpha_flat = self.alpha.ravel()
        self._total = float(np.sum(self.confusion_matrix))

        utils.get_optimal_thread_count(1, n_threads)  # validates n_threads
        self._n_threads_requested = n_threads
        self.n_threads = 1

        self.set_seed(seed)

    def default_chunk_size(self) -> int:
        """Samples per chunk: about ``constants.CHUNK_BYTES`` of samples."""
        bytes_per_sample = 8 * self.matrix_size * self.matrix_size
        return max(constants.MIN_CHUNK_SIZE, constants.CHUNK_BYTES // bytes_per_sample)

    def generate(
        self,
        n: int,
        storage: SampleStorage,
        chunk_size: int | None = None,
        n_threads: int | None = None,
    ) -> None:
        """Generate posterior samples and store them.

        Args:
            n: Number of samples to generate.
            storage: Storage backend for samples.
            chunk_size: Samples per chunk (default: ``default_chunk_size()``).
                Results for a given seed depend on the chunk size.
            n_threads: Threads for this call (default: the value given to
                the constructor).

        Raises:
            ValueError: If n, chunk_size or n_threads is invalid.
        """
        n = utils.validate_sample_size(n)

        if chunk_size is None:
            chunk_size = self.default_chunk_size()
        elif (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, (int, np.integer))
            or chunk_size < 1
        ):
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
        chunk_size = int(chunk_size)

        requested = self._n_threads_requested if n_threads is None else n_threads
        n_chunks = -(-n // chunk_size)  # ceiling division
        self.n_threads = min(utils.get_optimal_thread_count(n, requested), n_chunks)

        bounds = [(start, min(start + chunk_size, n)) for start in range(0, n, chunk_size)]

        if storage.supports_sample_retrieval:
            block = np.empty((n, self.matrix_size, self.matrix_size))
            self._fill(block, bounds)
            storage.add_samples(block)
        else:
            self._stream(storage, bounds)

    def _next_rng(self) -> np.random.Generator:
        """Generator for the next chunk: the next child of the seed sequence.

        Equivalent to ``SeedSequence.spawn``, but the count is kept here, so
        it survives pickling on every numpy version.
        """
        child = _child_seed(self._seed_seq, self._n_spawned)
        self._n_spawned += 1
        return np.random.default_rng(child)

    def _fill(self, block: np.ndarray, bounds: list[tuple[int, int]]) -> None:
        """Write every chunk into its slice of a preallocated block."""

        def fill_chunk(start: int, stop: int, rng: np.random.Generator) -> None:
            block[start:stop] = self._generate_chunk(stop - start, rng)

        if self.n_threads == 1:
            for start, stop in bounds:
                fill_chunk(start, stop, self._next_rng())
            return

        executor = ThreadPoolExecutor(max_workers=self.n_threads)
        try:
            futures = [
                executor.submit(fill_chunk, start, stop, self._next_rng()) for start, stop in bounds
            ]
            for future in futures:
                future.result()
        except BaseException:
            # On Ctrl-C or an error, drop the queued chunks instead of waiting for them.
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        executor.shutdown(wait=True)

    def _stream(self, storage: SampleStorage, bounds: list[tuple[int, int]]) -> None:
        """Pass chunks to the storage in order, with few chunks in memory."""
        if self.n_threads == 1:
            for start, stop in bounds:
                storage.add_samples(self._generate_chunk(stop - start, self._next_rng()))
            return

        window = self.n_threads + 2  # chunks generated but not yet consumed
        remaining = iter(bounds)
        executor = ThreadPoolExecutor(max_workers=self.n_threads)
        try:
            pending: deque[Future] = deque()

            def submit_next() -> None:
                item = next(remaining, None)
                if item is not None:
                    start, stop = item
                    pending.append(
                        executor.submit(self._generate_chunk, stop - start, self._next_rng())
                    )

            for _ in range(window):
                submit_next()
            while pending:
                chunk = pending.popleft().result()
                storage.add_samples(chunk)
                del chunk
                submit_next()
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        executor.shutdown(wait=True)

    def _generate_chunk(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Generate a chunk of confusion matrix samples.

        Args:
            n: Number of samples in this chunk.
            rng: Random number generator instance.

        Returns:
            Array of confusion matrix samples with shape
            (n, matrix_size, matrix_size), on the scale of the observed counts.
        """
        flat_samples = rng.dirichlet(self._alpha_flat, n)
        flat_samples *= self._total
        return flat_samples.reshape(n, self.matrix_size, self.matrix_size)

    def set_seed(self, seed: SeedLike) -> None:
        """Set random seed for reproducibility (restarts the chunk sequence).

        Args:
            seed: Random seed value, SeedSequence or Generator.
        """
        self._seed_seq = _seed_sequence(seed)
        self._n_spawned = 0


class WeightedSampler(Sampler):
    """Generate posterior samples for test cases that belong together in groups.

    In every draw each group gets a random weight, and the sample is the
    confusion matrix of all test cases with these weights. The samples
    therefore vary as much as the groups differ, whatever makes them differ.
    A group's weight is shared out among the groups inside it, again at
    random. If two groupings cross, a test case gets the product of its two
    weights (Owen and Eckles, 2012).

    The prior counts imaginary test cases that are independent of each other.
    Each of them weighs as much as the number of real test cases that say as
    much as one independent test case.
    """

    def __init__(
        self,
        cells: np.ndarray,
        hierarchy: Hierarchy,
        confusion_matrix: np.ndarray,
        prior: float | np.ndarray,
        n_threads: int = -1,
        seed: SeedLike = None,
    ):
        """Initialize sampler.

        Args:
            cells: Matrix cell of every test case, counted row by row.
            hierarchy: Groups of the test cases.
            confusion_matrix: Observed confusion matrix of all test cases.
            prior: Prior parameters (scalar, or same shape as confusion matrix).
            n_threads: See ``Sampler``.
            seed: See ``Sampler``.
        """
        super().__init__(confusion_matrix, prior, n_threads, seed)
        groupings = hierarchy.groupings
        counts_as = np.ones(len(cells))  # of every test case
        if groupings[0].equal_groups:
            widest = groupings[0].codes[0]
            size = np.bincount(widest)
            counts_as = (size.mean() / size)[widest]

        self._levels = [_levels_of(grouping, counts_as) for grouping in groupings]
        correct = cells // self.matrix_size == cells % self.matrix_size
        self._effect = max(_design_effect(g.codes[-1], correct, counts_as) for g in groupings)

        # Test cases in the same groups always get the same weight, so they are counted together.
        together = groupings[0].codes[-1]
        if len(groupings) == 2:
            second = groupings[1].codes[-1]
            pairs, together = np.unique(together * (second.max() + 1) + second, return_inverse=True)
            self._pairs = np.divmod(pairs, second.max() + 1)
        self._counts = sparse.csr_array(
            (counts_as, (cells, together)), shape=(self.matrix_size**2, together.max() + 1)
        )

    def default_chunk_size(self) -> int:
        """Samples per chunk: about four times ``constants.CHUNK_BYTES`` of samples or weights.

        Small chunks are slow with tens of thousands of groups.
        """
        numbers_per_sample: int = max(self._counts.shape)
        return max(constants.MIN_CHUNK_SIZE, 4 * constants.CHUNK_BYTES // (8 * numbers_per_sample))

    def _generate_chunk(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Generate a chunk of confusion matrix samples (see ``Sampler``)."""
        weights = _draw_weights(self._levels[0], n, rng)
        if len(self._levels) == 2:
            first, second = self._pairs
            weights = weights[first] * _draw_weights(self._levels[1], n, rng)[second]
        samples = self._counts @ weights  # cells x draws
        samples *= self._total / samples.sum(axis=0)
        prior = self.prior.reshape(-1, 1)
        samples += self._effect * rng.standard_gamma(prior, size=samples.shape)
        samples *= self._total / samples.sum(axis=0)
        chunk: np.ndarray = samples.T.reshape(n, self.matrix_size, self.matrix_size)
        return chunk


class _Level(NamedTuple):
    """The groups of one level, and the groups of the lowest level that they consist of."""

    shape: float  # of the gamma distribution of their weights
    size: np.ndarray  # test cases per group, as a column
    first: np.ndarray  # number of each group's first group of the lowest level
    n_lowest: np.ndarray  # groups of the lowest level in each group


def _levels_of(grouping: Grouping, counts_as: np.ndarray) -> list[_Level]:
    """The levels of a grouping, the widest first."""
    one_of_each = np.unique(grouping.codes[-1], return_index=True)[1]
    levels = []
    for i, code in enumerate(grouping.codes):
        n_lowest = np.bincount(code[one_of_each])
        levels.append(
            _Level(
                shape=_widest_shape(len(n_lowest)) if i == 0 else 1.0,
                size=np.bincount(code, counts_as)[:, np.newaxis],
                first=np.cumsum(n_lowest) - n_lowest,
                n_lowest=n_lowest,
            )
        )
    return levels


def _widest_shape(n_groups: int) -> float:
    """Shape of the gamma weights of the widest level.

    Gives the mean of equally large groups the variance (t / z)**2 * s**2 / n_groups, so that its
    95% interval is as wide as a t interval. For 3 and 4 groups that shape would be below 0.05,
    which is the smallest one used.
    """
    ratio = (special.stdtrit(n_groups - 1, 0.975) / special.ndtri(0.975)) ** 2
    return float(max(((n_groups - 1) / ratio - 1) / n_groups, 0.05))


def _design_effect(group: np.ndarray, correct: np.ndarray, counts_as: np.ndarray) -> float:
    """How many test cases say as much as one independent test case, judged by the accuracy."""
    size = np.bincount(group, counts_as)
    n_correct = np.bincount(group, counts_as * correct)
    accuracy = (n_correct.sum() + 0.5) / (size.sum() + 1)
    spread = np.sum((n_correct - accuracy * size) ** 2)
    return float(np.clip(spread / (size.sum() * accuracy * (1 - accuracy)), 1.0, size.mean()))


def _draw_weights(levels: list[_Level], n: int, rng: np.random.Generator) -> np.ndarray:
    """Random weight of one test case in every group of the lowest level: groups x n."""
    *wider, lowest = levels
    weights = rng.standard_gamma(lowest.shape, size=(len(lowest.size), n)) * lowest.size
    for level in reversed(wider):
        # The groups inside share the weight of their wider group.
        shared = rng.standard_gamma(level.shape, size=(len(level.size), n)) * level.size
        shared /= np.maximum(np.add.reduceat(weights, level.first, axis=0), np.finfo(float).tiny)
        weights *= np.repeat(shared, level.n_lowest, axis=0)
    result: np.ndarray = weights / lowest.size
    return result
