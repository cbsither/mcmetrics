"""Tests for the Sampler class."""

import numpy as np
import pytest

from mcmetrics.sampler import Sampler
from mcmetrics.storage import InMemoryStorage

MATRIX_SHAPE = (2, 2)
CM = np.array([[50, 10], [5, 35]], dtype=float)
PRIOR = np.ones(MATRIX_SHAPE)


class TestSamplerInit:
    """Tests for Sampler initialization."""

    def test_init_basic(self):
        s = Sampler(CM, PRIOR)
        assert s.matrix_shape == MATRIX_SHAPE
        np.testing.assert_array_equal(s.alpha, CM + PRIOR)

    def test_init_invalid_cm(self):
        with pytest.raises(ValueError):
            Sampler(np.array([[1, 2, 3]]), PRIOR)


class TestSamplerGenerate:
    """Tests for Sampler.generate()."""

    def test_generate_single_threaded(self):
        s = Sampler(CM, PRIOR, n_threads=1)
        storage = InMemoryStorage(MATRIX_SHAPE)
        s.generate(500, storage)
        assert storage.get_sample_count() == 500

    def test_generate_multithreaded(self):
        s = Sampler(CM, PRIOR, n_threads=2)
        storage = InMemoryStorage(MATRIX_SHAPE)
        s.generate(50_000, storage)
        assert storage.get_sample_count() == 50_000

    def test_generate_output_shape(self):
        s = Sampler(CM, PRIOR, n_threads=1)
        storage = InMemoryStorage(MATRIX_SHAPE)
        s.generate(200, storage)
        samples = storage.get_samples()
        assert samples.shape == (200, 2, 2)

    def test_generate_positive_values(self):
        s = Sampler(CM, PRIOR, n_threads=1)
        storage = InMemoryStorage(MATRIX_SHAPE)
        s.generate(100, storage)
        assert np.all(storage.get_samples() >= 0)


class TestSamplerChunk:
    """Tests for _generate_chunk."""

    def test_generate_chunk_shape(self):
        s = Sampler(CM, PRIOR)
        chunk = s._generate_chunk(50, s._rng)
        assert chunk.shape == (50, 2, 2)

    def test_generate_chunk_positive(self):
        s = Sampler(CM, PRIOR)
        chunk = s._generate_chunk(100, s._rng)
        assert np.all(chunk >= 0)

    def test_dirichlet_rows_sum_to_one(self):
        s = Sampler(CM, PRIOR)
        alpha = s.alpha.flatten()
        samples = s._rng.dirichlet(alpha, 200)
        row_sums = samples.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)


class TestSamplerSeed:
    """Tests for set_seed reproducibility."""

    def test_set_seed_reproducible(self):
        s = Sampler(CM, PRIOR, n_threads=1)

        s.set_seed(123)
        store1 = InMemoryStorage(MATRIX_SHAPE)
        s.generate(100, store1)

        s.set_seed(123)
        store2 = InMemoryStorage(MATRIX_SHAPE)
        s.generate(100, store2)

        np.testing.assert_array_equal(
            store1.get_samples(), store2.get_samples()
        )


class TestSamplerChunking:
    """Chunked generation: reproducible, bounded, validated."""

    @pytest.mark.parametrize("threads", [2, 4])
    def test_same_samples_any_thread_count(self, threads):
        def run(n_threads):
            storage = InMemoryStorage(MATRIX_SHAPE)
            Sampler(CM, PRIOR, seed=9).generate(300_000, storage, n_threads=n_threads)
            return storage.get_samples()
        np.testing.assert_array_equal(run(1), run(threads))

    def test_streaming_same_any_thread_count(self):
        from mcmetrics.storage import StreamingStorage

        def run(n_threads):
            storage = StreamingStorage(MATRIX_SHAPE, metrics=['sensitivity'])
            Sampler(CM, PRIOR, seed=9).generate(300_000, storage, n_threads=n_threads)
            return storage.get_statistics()['sensitivity']
        one, four = run(1), run(4)
        for key in ('mean', 'std', 'ci_lower', 'ci_upper'):
            np.testing.assert_array_equal(one[key], four[key])

    def test_chunk_size_depends_on_matrix_size(self):
        small = Sampler(CM, PRIOR).default_chunk_size()
        big = Sampler(np.ones((10, 10)), np.ones((10, 10))).default_chunk_size()
        assert small > big

    @pytest.mark.parametrize("bad", [0, -5, 2.5])
    def test_invalid_chunk_size(self, bad):
        with pytest.raises(ValueError, match="chunk_size"):
            Sampler(CM, PRIOR).generate(1_000, InMemoryStorage(MATRIX_SHAPE), chunk_size=bad)

    def test_invalid_n_threads(self):
        with pytest.raises(ValueError, match="n_threads"):
            Sampler(CM, PRIOR, n_threads=-3)

    def test_scalar_prior(self):
        s = Sampler(CM, 0.5)
        np.testing.assert_array_equal(s.alpha, CM + 0.5)

    def test_samples_scaled_to_counts(self):
        storage = InMemoryStorage(MATRIX_SHAPE)
        Sampler(CM, PRIOR, seed=0).generate(1_000, storage)
        np.testing.assert_allclose(storage.get_samples().sum(axis=(1, 2)), CM.sum())
