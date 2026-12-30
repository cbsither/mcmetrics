"""Tests for MCMetrics core functionality."""

import numpy as np
import pytest

from mcmetrics import MCMetrics

# Test data fixtures
FAUX_MODEL_NAME = "faux_model"

FAUX_DATA = np.array([[100, 10], [10, 100]])

FAUX_CLASS_NAMES = ["positive", "negative"]

FAUX_PRIOR = 1

N_SAMPLES = 1000


def test_mcmetrics_import():
    """Test if MCMetrics can be imported."""
    assert MCMetrics is not None, "MCMetrics cannot be imported"


def test_mcmetrics_class_instance():
    """Test if an instance of MCMetrics can be created."""
    obj = MCMetrics(cm=FAUX_DATA, model_name=FAUX_MODEL_NAME, seed=0)
    assert isinstance(obj, MCMetrics), "Should create an instance of MCMetrics"


def test_mcmetrics_initialization():
    """Test if MCMetrics initializes with correct attributes."""
    obj = MCMetrics(
        model_name=FAUX_MODEL_NAME,
        cm=FAUX_DATA,
        class_names=FAUX_CLASS_NAMES,
        prior=FAUX_PRIOR,
        seed=0,
    )
    assert obj.model_name == FAUX_MODEL_NAME, "Model name should match"
    assert np.array_equal(obj.confusion_matrix, FAUX_DATA), "Data should match"
    assert obj.class_names == FAUX_CLASS_NAMES, "Class names should match"


def test_mcmetrics_initialization_with_y_true_y_pred():
    """Test if MCMetrics initializes with y_true and y_pred."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])

    obj = MCMetrics(y_true=y_true, y_pred=y_pred, seed=0)
    assert obj.confusion_matrix is not None, "Confusion matrix should be created"
    assert obj.confusion_matrix.shape == (2, 2), "Should be 2x2 matrix"


def test_mcmetrics_sample():
    """Test if the sample method works correctly."""
    obj = MCMetrics(
        model_name=FAUX_MODEL_NAME,
        cm=FAUX_DATA,
        class_names=FAUX_CLASS_NAMES,
        prior=FAUX_PRIOR,
        seed=0,
    )
    obj.sample(n=N_SAMPLES)

    assert obj.storage is not None, "Storage should be initialized"
    assert obj.n_samples == N_SAMPLES, f"Should have {N_SAMPLES} samples"
    assert obj.sampler is not None, "Sampler should be initialized"


def test_mcmetrics_calculate_metric():
    """Test metric calculation."""
    obj = MCMetrics(
        model_name=FAUX_MODEL_NAME,
        cm=FAUX_DATA,
        class_names=FAUX_CLASS_NAMES,
        prior=FAUX_PRIOR,
        seed=0,
    )
    obj.sample(n=100_000)
    obj.calculate_metric(metric="sensitivity")

    # Get results
    results = obj.get_results("sensitivity")
    assert "sensitivity" in results, "Results should contain sensitivity"

    # Check both classes
    for class_name in FAUX_CLASS_NAMES:
        assert class_name in results["sensitivity"], f"Should have results for {class_name}"
        stats = results["sensitivity"][class_name]
        assert "mean" in stats, "Should have mean"
        assert "std" in stats, "Should have std"
        assert "ci_lower" in stats, "Should have ci_lower"
        assert "ci_upper" in stats, "Should have ci_upper"


def test_mcmetrics_mean_close_to_analytical():
    """Test that calculated means are close to analytical values."""
    obj = MCMetrics(
        model_name=FAUX_MODEL_NAME,
        cm=FAUX_DATA,
        class_names=FAUX_CLASS_NAMES,
        prior=FAUX_PRIOR,
        seed=0,
    )
    obj.sample(n=100_000)
    obj.calculate_metric(metric="sensitivity")

    # Get results
    results = obj.get_results("sensitivity")

    # Calculate expected values
    expected_0 = FAUX_DATA[0, 0] / (FAUX_DATA[0, 0] + FAUX_DATA[0, 1])
    expected_1 = FAUX_DATA[1, 1] / (FAUX_DATA[1, 1] + FAUX_DATA[1, 0])

    # Check means are close to analytical values
    mean_0 = results["sensitivity"]["positive"]["mean"]
    mean_1 = results["sensitivity"]["negative"]["mean"]

    assert np.isclose(mean_0, expected_0, atol=0.01), (
        f"Class 0 mean {mean_0} != expected {expected_0}"
    )
    assert np.isclose(mean_1, expected_1, atol=0.01), (
        f"Class 1 mean {mean_1} != expected {expected_1}"
    )


def test_mcmetrics_multiple_metrics():
    """Test calculating multiple metrics at once."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)
    obj.sample(n=10_000)
    obj.calculate_metric(["sensitivity", "specificity", "precision"])

    results = obj.get_results()

    assert "sensitivity" in results, "Should have sensitivity"
    assert "specificity" in results, "Should have specificity"
    assert "precision" in results, "Should have precision"


def test_mcmetrics_method_chaining():
    """Test method chaining support."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)

    # Chain methods
    result = obj.sample(n=5_000).calculate_metric("sensitivity").calculate_metric("specificity")

    assert result is obj, "Should return self for chaining"
    assert "sensitivity" in obj.get_results(), "Should have calculated sensitivity"
    assert "specificity" in obj.get_results(), "Should have calculated specificity"


def test_mcmetrics_get_summary():
    """Test get_summary method."""
    obj = MCMetrics(cm=FAUX_DATA, class_names=FAUX_CLASS_NAMES, seed=0)
    obj.sample(n=10_000)
    obj.calculate_metric("sensitivity")

    summary = obj.get_summary("sensitivity", "positive")

    assert "mean" in summary, "Summary should have mean"
    assert "std" in summary, "Summary should have std"
    assert isinstance(summary["mean"], (float, np.floating)), "Mean should be numeric"


def test_mcmetrics_context_manager():
    """Leaving the block releases the samples, including the metrics' samples."""
    with MCMetrics(cm=FAUX_DATA, seed=0) as obj:
        obj.sample(n=1_000)
        obj.calculate_metric("sensitivity")
        assert "samples" in obj.get_summary("sensitivity", "Class 0")

    assert obj.n_samples == 0 and obj.storage is None
    summary = obj.get_summary("sensitivity", "Class 0")
    assert "samples" not in summary and np.isfinite(summary["mean"])


def test_mcmetrics_repr():
    """Test string representation."""
    obj = MCMetrics(cm=FAUX_DATA, model_name="test", seed=0)
    repr_str = repr(obj)

    assert "MCMetrics" in repr_str, "Repr should contain class name"
    assert "test" in repr_str, "Repr should contain model name"

    obj.sample(n=1_000)
    repr_str_after = repr(obj)

    assert "1,000 samples" in repr_str_after, "Repr should show sample count"
    assert "mode=memory" in repr_str_after


def test_mcmetrics_properties():
    """Test convenience properties."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)

    assert obj.n_samples == 0, "Should start with 0 samples"
    assert obj.n_classes == 2, "Should have 2 classes"
    assert not obj.is_streaming, "Should not be streaming initially"

    obj.sample(n=1_000)

    assert obj.n_samples == 1_000, "Should have 1000 samples"
    assert not obj.is_streaming, "Should still be in storage mode"


def test_mcmetrics_invalid_metric():
    """Test that invalid metric raises error."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)
    obj.sample(n=1_000)

    with pytest.raises(ValueError, match="Unknown metric"):
        obj.calculate_metric("invalid_metric_name")


def test_mcmetrics_calculate_before_sample():
    """Test that calculating before sampling raises error."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)

    with pytest.raises(RuntimeError, match="Samples must be generated first"):
        obj.calculate_metric("sensitivity")


def test_mcmetrics_get_results_before_calculate():
    """Test that getting results before calculating raises error."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)
    obj.sample(n=1_000)

    with pytest.raises(ValueError, match="has not been calculated"):
        obj.get_results("sensitivity")


def test_mcmetrics_invalid_cm():
    """Test that invalid confusion matrix raises error."""
    with pytest.raises(ValueError):
        MCMetrics(cm=np.array([[1, 2, 3], [4, 5, 6]]), seed=0)  # Not square


def test_mcmetrics_save_load(tmp_path):
    """Test save and load functionality."""
    obj = MCMetrics(cm=FAUX_DATA, model_name="test", seed=0)
    obj.sample(n=5_000)
    obj.calculate_metric("sensitivity")

    # Save
    save_path = tmp_path / "test_model.pkl"
    obj.save(str(save_path))

    # Load
    loaded_obj = MCMetrics.load(str(save_path))

    assert loaded_obj.model_name == "test", "Model name should match"
    assert loaded_obj.n_samples == 5_000, "Sample count should match"
    assert "sensitivity" in loaded_obj.get_results(), "Should have sensitivity"


def test_mcmetrics_ci_custom_bounds():
    """Test custom credible interval bounds."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)
    obj.sample(n=10_000)
    obj.calculate_metric("sensitivity", ci=0.90)

    results = obj.get_results("sensitivity")
    stats = results["sensitivity"]["Class 0"]

    # Check CI bounds are within [0, 1]
    assert 0 <= stats["ci_lower"] <= stats["ci_upper"] <= 1, "CI bounds should be valid"


def test_mcmetrics_streaming_mode():
    """Test streaming mode for large sample sizes with value checks."""
    obj = MCMetrics(cm=FAUX_DATA, class_names=FAUX_CLASS_NAMES, seed=0)

    # Use moderate N for faster test while still triggering streaming
    obj.sample(n=20_000_000, metrics=["sensitivity", "specificity"])

    assert obj.is_streaming, "Should be in streaming mode"

    # Should be able to get pre-specified metrics
    obj.calculate_metric("sensitivity")
    obj.calculate_metric("specificity")

    sens_results = obj.get_results("sensitivity")
    spec_results = obj.get_results("specificity")

    assert "sensitivity" in sens_results, "Should have sensitivity"
    assert "specificity" in spec_results, "Should have specificity"

    # Expected analytical values
    expected_sens_0 = FAUX_DATA[0, 0] / (FAUX_DATA[0, 0] + FAUX_DATA[0, 1])
    expected_sens_1 = FAUX_DATA[1, 1] / (FAUX_DATA[1, 1] + FAUX_DATA[1, 0])

    # Streaming mean should be close to analytical
    mean_0 = sens_results["sensitivity"]["positive"]["mean"]
    mean_1 = sens_results["sensitivity"]["negative"]["mean"]

    assert np.isclose(mean_0, expected_sens_0, atol=0.01), (
        f"Streaming sens class 0: {mean_0} != {expected_sens_0}"
    )
    assert np.isclose(mean_1, expected_sens_1, atol=0.01), (
        f"Streaming sens class 1: {mean_1} != {expected_sens_1}"
    )

    # Std should be non-NaN and positive
    std_0 = sens_results["sensitivity"]["positive"]["std"]
    assert not np.isnan(std_0), "Std should not be NaN"
    assert std_0 > 0, "Std should be positive"


def test_mcmetrics_streaming_mode_without_metrics():
    """Test that streaming mode without metrics raises error."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)

    with pytest.raises(ValueError, match="metrics must be specified a priori"):
        obj.sample(n=20_000_000)  # No metrics specified


# =========================================================================
# New error-path tests (Phase 4b)
# =========================================================================


def test_get_results_before_sample():
    """Test get_results() without calling sample() first."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)
    with pytest.raises(RuntimeError, match="No metrics calculated"):
        obj.get_results()


def test_get_summary_all_classes():
    """Test get_summary() without class_name returns all classes dict."""
    obj = MCMetrics(cm=FAUX_DATA, class_names=FAUX_CLASS_NAMES, seed=0)
    obj.sample(n=1_000)
    obj.calculate_metric("sensitivity")

    result = obj.get_summary("sensitivity")
    assert "positive" in result
    assert "negative" in result


def test_get_summary_invalid_class():
    """Test get_summary() with invalid class name."""
    obj = MCMetrics(cm=FAUX_DATA, class_names=FAUX_CLASS_NAMES, seed=0)
    obj.sample(n=1_000)
    obj.calculate_metric("sensitivity")

    with pytest.raises(ValueError, match="not found"):
        obj.get_summary("sensitivity", "Nonexistent")


def test_resample():
    """Test calling sample() twice with resample=True."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)
    obj.sample(n=1_000)
    obj.calculate_metric("sensitivity")
    results_1 = obj.get_results("sensitivity")["sensitivity"]["Class 0"]["mean"]

    obj.sample(n=1_000, resample=True)
    obj.calculate_metric("sensitivity")
    results_2 = obj.get_results("sensitivity")["sensitivity"]["Class 0"]["mean"]

    # Both should be valid numbers (may differ slightly due to randomness)
    assert isinstance(results_1, (float, np.floating))
    assert isinstance(results_2, (float, np.floating))


def test_init_missing_y_pred():
    """Test MCMetrics(y_true=...) without y_pred."""
    with pytest.raises(ValueError, match="must be provided"):
        MCMetrics(y_true=np.array([0, 1]), seed=0)


def test_streaming_metric_restriction():
    """Test streaming with restricted metrics."""
    obj = MCMetrics(cm=FAUX_DATA, seed=0)
    obj.sample(n=20_000_000, metrics=["sensitivity"], storage_mode="streaming")

    with pytest.raises(ValueError, match="not available"):
        obj.calculate_metric("specificity")


def test_streaming_alias_resolution():
    """Test that alias 'recall' resolves to 'sensitivity' in streaming."""
    obj = MCMetrics(cm=FAUX_DATA, class_names=FAUX_CLASS_NAMES, seed=0)
    obj.sample(n=20_000_000, metrics=["sensitivity"], storage_mode="streaming")

    # 'recall' is an alias for 'sensitivity' — should work
    obj.calculate_metric("recall")
    results = obj.get_results("sensitivity")
    assert "sensitivity" in results


# =========================================================================
# Multiclass test (Phase 4c)
# =========================================================================


def test_mcmetrics_multiclass():
    """Test MCMetrics with a 3×3 confusion matrix."""
    cm_3x3 = np.array([[40, 5, 5], [3, 35, 2], [2, 3, 45]])

    obj = MCMetrics(cm=cm_3x3, class_names=["A", "B", "C"], seed=0)
    obj.sample(n=5_000)
    obj.calculate_metric(["sensitivity", "specificity", "precision"])

    results = obj.get_results()

    # Should have all three metrics
    assert "sensitivity" in results
    assert "specificity" in results
    assert "precision" in results

    # Each metric should have all three classes
    for metric_name in ["sensitivity", "specificity", "precision"]:
        for class_name in ["A", "B", "C"]:
            assert class_name in results[metric_name], f"Missing {class_name} in {metric_name}"
            stats = results[metric_name][class_name]
            assert "mean" in stats
            assert "std" in stats
            assert stats["mean"] > 0


# =========================================================================
# Labels and class names
# =========================================================================


class TestLabels:
    """Classes missing from y_true/y_pred, and the labels argument."""

    def test_missing_label_named_correctly(self):
        """Labels {0, 2}: the second class is 'Class 2', not 'Class 1'."""
        m = MCMetrics(y_true=[0, 0, 2, 2, 2], y_pred=[0, 2, 2, 2, 2], seed=0)
        assert m.class_names == ["Class 0", "Class 2"]
        assert m.labels == [0, 2]

    def test_labels_add_missing_class(self):
        m = MCMetrics(y_true=[0, 0, 2, 2, 2], y_pred=[0, 2, 2, 2, 2], labels=[0, 1, 2], seed=0)
        assert m.confusion_matrix.shape == (3, 3)
        np.testing.assert_array_equal(m.confusion_matrix[1], 0)
        np.testing.assert_array_equal(m.confusion_matrix[:, 1], 0)
        assert m.class_names == ["Class 0", "Class 1", "Class 2"]

    def test_labels_must_cover_data(self):
        with pytest.raises(ValueError, match="labels must list every class"):
            MCMetrics(y_true=[0, 1, 2], y_pred=[0, 1, 1], labels=[0, 1], seed=0)

    def test_labels_count_must_match_cm(self):
        with pytest.raises(ValueError, match="labels has 3 entries"):
            MCMetrics(cm=FAUX_DATA, labels=[0, 1, 2], seed=0)

    def test_class_names_count_mismatch_hint(self):
        with pytest.raises(ValueError, match="pass labels"):
            MCMetrics(y_true=[0, 0, 2], y_pred=[0, 2, 2], class_names=["a", "b", "c"], seed=0)

    def test_class_names_with_labels(self):
        m = MCMetrics(
            y_true=[0, 2], y_pred=[0, 2], labels=[0, 1, 2], class_names=["a", "b", "c"], seed=0
        )
        assert m.class_names == ["a", "b", "c"]

    def test_single_class_needs_labels(self):
        with pytest.raises(ValueError, match="labels"):
            MCMetrics(y_true=[1, 1, 1], y_pred=[1, 1, 1], seed=0)
        m = MCMetrics(y_true=[1, 1, 1], y_pred=[1, 1, 1], labels=[0, 1], seed=0)
        assert m.confusion_matrix.shape == (2, 2)

    def test_string_labels(self):
        m = MCMetrics(y_true=["spam", "ham", "spam"], y_pred=["spam", "spam", "spam"], seed=0)
        assert m.class_names == ["ham", "spam"]

    def test_cm_and_predictions_conflict(self):
        with pytest.raises(ValueError, match="not both"):
            MCMetrics(cm=FAUX_DATA, y_true=[0, 1], y_pred=[0, 1], seed=0)

    def test_duplicate_class_names(self):
        with pytest.raises(ValueError, match="unique"):
            MCMetrics(cm=FAUX_DATA, class_names=["a", "a"], seed=0)


# =========================================================================
# Reproducibility
# =========================================================================


class TestSeed:
    def _samples(self, **kwargs):
        seed = kwargs.pop("seed", 3)
        m = MCMetrics(cm=FAUX_DATA, seed=seed)
        m.sample(**kwargs)
        return m.storage.get_samples()

    def test_same_seed_same_samples(self):
        np.testing.assert_array_equal(self._samples(n=50_000), self._samples(n=50_000))

    def test_independent_of_thread_count(self):
        np.testing.assert_array_equal(
            self._samples(n=200_000, n_threads=1), self._samples(n=200_000, n_threads=4)
        )

    def test_different_seeds_differ(self):
        assert not np.array_equal(self._samples(n=1000, seed=1), self._samples(n=1000, seed=2))

    def test_streaming_reproducible_and_matches_memory(self):
        streams = []
        for threads in (1, 4):
            m = MCMetrics(cm=FAUX_DATA, seed=5)
            m.sample(
                n=300_000, metrics=["sensitivity"], storage_mode="streaming", n_threads=threads
            )
            m.calculate_metric("sensitivity")
            streams.append(m.get_results()["sensitivity"]["Class 0"])
        assert streams[0] == streams[1]

        memory = MCMetrics(cm=FAUX_DATA, seed=5).sample(n=300_000)
        memory.calculate_metric("sensitivity")
        exact = memory.get_results()["sensitivity"]["Class 0"]
        assert streams[0]["mean"] == pytest.approx(exact["mean"], rel=1e-12)
        assert streams[0]["std"] == pytest.approx(exact["std"], rel=1e-9)
        # Bin interpolation error is a small fraction of the Monte Carlo error
        # (a 10k-sample reservoir would be off by ~3e-2 standard deviations)
        assert streams[0]["ci_lower"] == pytest.approx(exact["ci_lower"], abs=1e-3 * exact["std"])
        assert streams[0]["ci_upper"] == pytest.approx(exact["ci_upper"], abs=1e-3 * exact["std"])


# =========================================================================
# Calling sample() again
# =========================================================================


class TestRepeatedSampling:
    def test_append_adds_samples_and_recalculates(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000).calculate_metric("sensitivity")
        m.sample(n=1_000)
        assert m.n_samples == 2_000
        assert len(m.get_results()["sensitivity"]["Class 0"]["samples"]) == 2_000

    def test_append_keeps_ci_settings(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=5_000)
        m.calculate_metric("sensitivity", cil=0.1, ciu=0.9)
        m.sample(n=5_000)
        stats = m.get_results()["sensitivity"]["Class 0"]
        assert stats["ci_lower"] == pytest.approx(np.quantile(stats["samples"], 0.1))

    def test_append_conflicting_mode_raises(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000)
        with pytest.raises(ValueError, match="resample=True"):
            m.sample(n=1_000, metrics=["sensitivity"], storage_mode="streaming")
        assert m.n_samples == 1_000

    def test_streaming_append_untracked_metric_raises(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0)
        m.sample(n=1_000, metrics=["sensitivity"], storage_mode="streaming")
        with pytest.raises(ValueError, match="resample=True"):
            m.sample(n=1_000, metrics=["precision"])
        m.sample(n=1_000, metrics=["recall"])  # alias of a tracked metric is fine
        assert m.n_samples == 2_000

    def test_resample_switches_mode(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000).calculate_metric("sensitivity")
        m.sample(n=1_000, metrics=["sensitivity"], storage_mode="streaming", resample=True)
        assert m.is_streaming
        assert m.n_samples == 1_000
        assert list(m.get_results()) == []

    def test_n_threads_used_per_call(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0)
        m.sample(n=100_000, n_threads=1)
        assert m.sampler.n_threads == 1
        m.sample(n=100_000, n_threads=2)
        assert m.sampler.n_threads == 2

    def test_auto_mode_streams_above_threshold(self, monkeypatch):
        from mcmetrics import constants

        monkeypatch.setattr(constants, "SAMPLE_THRESHOLD", 10_000)
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=20_000, metrics=["sensitivity"])
        assert m.is_streaming

    def test_float_n_accepted(self):
        assert MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1e4).n_samples == 10_000

    def test_disk_mode_removed(self):
        with pytest.raises(ValueError, match="removed"):
            MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000, storage_mode="disk")

    def test_streaming_error_message_for_explicit_mode(self):
        with pytest.raises(ValueError, match="metrics must be specified") as err:
            MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000, storage_mode="streaming")
        assert "10,000,000" not in str(err.value)


# =========================================================================
# Saving
# =========================================================================


class TestSaveLoad:
    def test_streaming_save_load(self, tmp_path):
        m = MCMetrics(cm=FAUX_DATA, seed=1)
        m.sample(n=100_000, metrics=["sensitivity"], storage_mode="streaming")
        m.calculate_metric("sensitivity")
        m.save(tmp_path / "stream.pkl")
        loaded = MCMetrics.load(tmp_path / "stream.pkl")
        assert loaded.is_streaming
        assert loaded.get_results() == m.get_results()

    def test_large_run_save_load_and_continue(self, tmp_path):
        """Runs above the old 1M disk threshold can be saved (they used to raise)."""
        m = MCMetrics(cm=FAUX_DATA, seed=2).sample(n=1_500_000)
        m.calculate_metric("sensitivity")
        m.save(str(tmp_path / "big.pkl"))
        loaded = MCMetrics.load(str(tmp_path / "big.pkl"))
        np.testing.assert_array_equal(loaded.storage.get_samples(), m.storage.get_samples())
        loaded.sample(n=1_000).calculate_metric("specificity")
        assert loaded.n_samples == 1_501_000
        assert "sensitivity" in loaded.get_results()

    def test_saved_generator_continues_stream(self, tmp_path):
        a = MCMetrics(cm=FAUX_DATA, seed=4).sample(n=1_000)
        a.save(tmp_path / "a.pkl")
        b = MCMetrics.load(tmp_path / "a.pkl")
        a.sample(n=1_000)
        b.sample(n=1_000)
        np.testing.assert_array_equal(a.storage.get_samples(), b.storage.get_samples())

    def test_load_rejects_other_objects(self, tmp_path):
        import pickle

        path = tmp_path / "other.pkl"
        path.write_bytes(pickle.dumps({"not": "a model"}))
        with pytest.raises(TypeError, match="MCMetrics"):
            MCMetrics.load(path)


# =========================================================================
# Metric aliases are interchangeable
# =========================================================================


class TestAliasResults:
    @pytest.mark.parametrize("mode", ["memory", "streaming"])
    def test_recall_and_sensitivity(self, mode):
        m = MCMetrics(cm=FAUX_DATA, seed=0)
        m.sample(n=5_000, metrics=["recall", "tnr"], storage_mode=mode)
        m.calculate_metric(["recall", "true_negative_rate"])
        results = m.get_results()
        assert list(results) == ["sensitivity", "specificity"]
        for name in ("recall", "sensitivity", "tpr", "true_positive_rate"):
            assert name in results
            assert results[name] is results["sensitivity"]
        for name in ("specificity", "tnr", "true_negative_rate"):
            assert results[name] is results["specificity"]
        assert m.get_results("sensitivity")["recall"] is results["sensitivity"]
        assert m.get_summary("tpr", "Class 0") is results["sensitivity"]["Class 0"]

    def test_calculate_both_names_once(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000)
        m.calculate_metric(["recall", "sensitivity"])
        assert list(m.get_results()) == ["sensitivity"]


# =========================================================================
# Memory
# =========================================================================


class TestMemoryWarning:
    def test_warns_for_large_runs(self, monkeypatch):
        from mcmetrics import constants

        monkeypatch.setattr(constants, "MEMORY_WARNING_BYTES", 1_000_000)
        with pytest.warns(UserWarning, match="streaming"):
            MCMetrics(cm=FAUX_DATA, seed=0).sample(n=10_000)

    def test_counts_appended_samples(self, monkeypatch):
        import warnings

        from mcmetrics import constants

        monkeypatch.setattr(constants, "MEMORY_WARNING_BYTES", 3_000_000)
        m = MCMetrics(cm=FAUX_DATA, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m.sample(n=5_000)
        with pytest.warns(UserWarning, match="10,000 posterior samples"):
            m.sample(n=5_000)

    def test_no_warning_for_small_or_streaming_runs(self, monkeypatch):
        import warnings

        from mcmetrics import constants

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MCMetrics(cm=FAUX_DATA, seed=0).sample(n=10_000)
            monkeypatch.setattr(constants, "MEMORY_WARNING_BYTES", 1)
            MCMetrics(cm=FAUX_DATA, seed=0).sample(
                n=10_000, metrics=["sensitivity"], storage_mode="streaming"
            )

    def test_close_releases_samples(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000).calculate_metric("sensitivity")
        m.close()
        assert m.n_samples == 0
        assert m.storage is None
        assert "sensitivity" in m.get_results()
        with pytest.raises(RuntimeError, match="sample"):
            m.calculate_metric("specificity")


# =========================================================================
# Intervals and numerical edge cases
# =========================================================================


class TestIntervalsAndEdgeCases:
    def test_inverted_interval_rejected(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000)
        with pytest.raises(ValueError, match="cil < 0.5"):
            m.calculate_metric("sensitivity", cil=0.9)

    def test_one_sided_interval(self):
        m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=5_000)
        m.calculate_metric("sensitivity", cil=0.05, ciu=1.0)
        stats = m.get_results()["sensitivity"]["Class 0"]
        assert stats["ci_upper"] == stats["samples"].max()
        assert stats["ci_lower"] == pytest.approx(np.quantile(stats["samples"], 0.05))

    def test_numpy_scalar_prior(self):
        MCMetrics(cm=FAUX_DATA, prior=np.int64(2), seed=0)
        MCMetrics(cm=FAUX_DATA, prior=np.float32(0.5), seed=0)

    def test_nan_prior_and_matrix_rejected(self):
        with pytest.raises(ValueError):
            MCMetrics(cm=FAUX_DATA, prior=float("nan"), seed=0)
        with pytest.raises(ValueError):
            MCMetrics(cm=np.array([[np.nan, 1], [1, 5]]), seed=0)
        with pytest.raises(ValueError):
            MCMetrics(cm=np.array([[10]]), seed=0)

    @pytest.mark.parametrize("mode", ["memory", "streaming"])
    def test_small_prior_likelihood_ratio(self, mode):
        """Tiny cells give a few infinite ratios: mean/std inf, never NaN."""
        cm = np.array([[200, 0], [0, 200]])
        m = MCMetrics(cm=cm, prior=0.01, seed=3)
        m.sample(n=200_000, metrics=["plr", "fpr"], storage_mode=mode)
        m.calculate_metric(["plr", "fpr"])
        plr = m.get_results()["plr"]["Class 0"]
        assert plr["mean"] == np.inf
        assert plr["std"] == np.inf
        assert np.isfinite(plr["ci_lower"]) and np.isfinite(plr["ci_upper"])
        # FPR ~ Beta(0.01, 200.01): its median is about 2e-33, not 0
        fpr = m.get_results()["fpr"]["Class 0"]
        assert fpr["ci_upper"] > 0
        assert fpr["ci_lower"] > 0


# =========================================================================
# Heavy-tailed ratios and failed sampling
# =========================================================================


class TestHeavyTailsAndFailures:
    @pytest.mark.parametrize("mode", ["memory", "streaming"])
    @pytest.mark.parametrize(("prior", "low", "high"), [(1, 9, 12.5), (None, 12, 16.5)])
    def test_likelihood_ratio_mode_is_stable(self, prior, low, high, mode):
        """Perfect classifier: the PLR mode must not grow with n.

        It is about 10.5 with one pseudo-count per cell, and 13.7 with the default of 0.5.
        """
        modes = []
        for n in (20_000, 400_000):
            m = MCMetrics(cm=np.array([[20, 0], [0, 20]]), prior=prior, seed=0)
            m.sample(n=n, metrics=["plr"], storage_mode=mode).calculate_metric("plr")
            stats = m.get_results()["plr"]["Class 0"]
            assert stats["ci_lower"] < stats["mode"] < stats["ci_upper"]
            modes.append(stats["mode"])
        assert all(low < mode_ < high for mode_ in modes)

    def test_interrupted_streaming_append_leaves_model_unchanged(self):
        from unittest import mock

        from mcmetrics.sampler import Sampler

        m = MCMetrics(cm=FAUX_DATA, seed=0)
        m.sample(n=100_000, metrics=["sensitivity"], storage_mode="streaming")
        m.calculate_metric("sensitivity")
        before = m.get_results()["sensitivity"]["Class 0"]
        original = Sampler._generate_chunk
        calls = []

        def flaky(self, n, rng):
            calls.append(n)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return original(self, n, rng)

        with mock.patch.object(Sampler, "_generate_chunk", flaky), pytest.raises(KeyboardInterrupt):
            m.sample(n=500_000, n_threads=1)
        assert m.n_samples == 100_000
        assert m.storage.get_sample_count() == 100_000
        assert m.get_results()["sensitivity"]["Class 0"] == before

    def test_empty_predictions(self):
        with pytest.raises(ValueError, match="empty"):
            MCMetrics(y_true=[], y_pred=[], seed=0)


# ---------------------------------------------------------------------------
# Undefined draws and input validation
# ---------------------------------------------------------------------------


def test_tiny_prior_on_empty_row_is_not_biased():
    """Underflowing draws are undefined (NaN) and left out, with a warning,
    instead of being counted as 0 or 1."""
    model = MCMetrics(cm=[[0, 0], [5, 5]], prior=1e-3, seed=0).sample(n=200_000)
    with pytest.warns(RuntimeWarning, match="undefined"):
        model.calculate_metric(["sensitivity", "false_negative_rate"])
    sensitivity = model.get_summary("sensitivity", "Class 0")["mean"]
    fnr = model.get_summary("false_negative_rate", "Class 0")["mean"]
    assert sensitivity == pytest.approx(0.5, abs=0.02)  # exactly Beta(a, a) in theory
    assert sensitivity + fnr == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(
    "bad_cm",
    [
        [["5", "1"], ["2", "8"]],
        [[True, False], [False, True]],
        np.array([[5, 1], [2, 8]]) + 0j,
    ],
)
def test_non_numeric_confusion_matrix_is_rejected(bad_cm):
    with pytest.raises(TypeError, match="must contain numbers"):
        MCMetrics(cm=bad_cm, seed=0)


def test_fractional_counts_are_accepted():
    model = MCMetrics(cm=[[4.5, 0.5], [1.25, 3.75]], seed=0)
    assert model.confusion_matrix[0, 0] == 4.5


def test_matrix_passed_as_model_name_gets_a_clear_error():
    with pytest.raises(TypeError, match="Pass the confusion matrix by keyword"):
        MCMetrics(np.array([[5, 1], [2, 8]]), seed=0)


@pytest.mark.parametrize("n_classes", [2, 3, 10])
def test_default_prior_is_one_over_the_number_of_classes(n_classes):
    cm = 5 * np.eye(n_classes)
    default, given = (MCMetrics(cm=cm, prior=p, seed=0) for p in (None, 1 / n_classes))
    np.testing.assert_array_equal(default.prior, np.full(cm.shape, 1 / n_classes))
    for model in (default, given):
        model.sample(n=1_000)
    np.testing.assert_array_equal(default.storage.get_samples(), given.storage.get_samples())


def test_default_prior_counts_classes_that_do_not_occur():
    model = MCMetrics(y_true=[0, 0, 2, 2], y_pred=[0, 2, 2, 2], labels=[0, 1, 2, 3])
    np.testing.assert_array_equal(model.prior, np.full((4, 4), 0.25))


def test_prior_of_one_gives_the_numbers_of_version_1_0_1():
    """It was the default then. These are the numbers in that version's README."""
    model = MCMetrics(cm=[[90, 10], [5, 45]], prior=1, seed=42).sample(n=100_000)
    model.calculate_metric(["sensitivity", "precision"])
    for metric, expected in [
        ("sensitivity", (0.884, 0.786, 0.955)),
        ("precision", (0.807, 0.696, 0.898)),
    ]:
        stats = model.get_summary(metric, "Class 1")
        got = tuple(round(stats[key], 3) for key in ("mean", "ci_lower", "ci_upper"))
        assert got == expected


def test_prior_validation():
    cm = [[5, 1], [2, 8]]
    assert MCMetrics(cm=cm, prior=np.array(0.5), seed=0).prior[0, 0] == 0.5  # 0-d array
    with pytest.raises(TypeError, match="must contain numbers"):
        MCMetrics(cm=cm, prior=np.array([[True, True], [True, True]]), seed=0)
    with pytest.raises(ValueError, match="array of shape"):
        MCMetrics(cm=cm, prior=[[1, 1], [1]], seed=0)


def test_labels_keep_their_types():
    model = MCMetrics(cm=[[5, 1], [2, 8]], labels=[1, "a"], seed=0)
    assert model.class_names == ["Class 1", "a"]


def test_labels_from_pandas():
    pd = pytest.importorskip("pandas")
    model = MCMetrics(y_true=[0, 1, 1, 2], y_pred=[0, 1, 2, 2], labels=pd.Index([0, 1, 2]), seed=0)
    assert model.class_names == ["Class 0", "Class 1", "Class 2"]


def test_non_numeric_ci_gets_a_type_error():
    model = MCMetrics(cm=[[5, 1], [2, 8]], seed=0).sample(n=1_000)
    with pytest.raises(TypeError, match="ci must be a number"):
        model.calculate_metric("sensitivity", ci="0.9")


# ---------------------------------------------------------------------------
# Interrupted calls, memory and interval changes
# ---------------------------------------------------------------------------


def _interrupt(*args, **kwargs):
    raise KeyboardInterrupt


@pytest.mark.parametrize("mode", ["memory", "streaming"])
def test_interrupted_append_is_undone(monkeypatch, mode):
    from mcmetrics.metrics import MetricsCalculator

    def run(interrupt):
        m = MCMetrics(cm=FAUX_DATA, seed=0)
        m.sample(n=2_000, storage_mode=mode, metrics=["sensitivity"])
        m.calculate_metric("sensitivity")
        if interrupt:
            with monkeypatch.context() as patch:
                patch.setattr(MetricsCalculator, "recalculate", _interrupt)
                with pytest.raises(KeyboardInterrupt):
                    m.sample(n=2_000)
            assert m.n_samples == 2_000
            assert m.storage.get_sample_count() == 2_000
            if mode == "memory":
                assert len(m.get_summary("sensitivity", "Class 0")["samples"]) == 2_000
        m.sample(n=2_000)  # a seeded retry gives the same samples as an uninterrupted run
        return m.get_summary("sensitivity", "Class 0")["mean"]

    assert run(interrupt=True) == run(interrupt=False)


def test_interrupted_resample_leaves_an_empty_model(monkeypatch):
    from mcmetrics.sampler import Sampler

    m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=1_000)
    m.calculate_metric("sensitivity")
    monkeypatch.setattr(Sampler, "generate", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        m.sample(n=1_000, resample=True)
    assert m.n_samples == 0
    with pytest.raises(RuntimeError):
        m.get_results()  # no stale results from the discarded run


def test_changing_the_interval_reuses_kept_samples(monkeypatch):
    from mcmetrics.metrics import MetricsCalculator

    m = MCMetrics(cm=FAUX_DATA, seed=0).sample(n=5_000)
    m.calculate_metric("sensitivity")
    kept = m.get_summary("sensitivity", "Class 0")["samples"]
    monkeypatch.setattr(MetricsCalculator, "compute_metric_values", _interrupt)
    m.calculate_metric("sensitivity", ci=0.5)  # would raise if recomputed
    summary = m.get_summary("sensitivity", "Class 0")
    assert summary["samples"] is kept
    assert summary["ci_lower"] == pytest.approx(np.quantile(kept, 0.25), abs=1e-12)


def test_warning_covers_the_peak_while_adding_samples(monkeypatch):
    import warnings

    from mcmetrics import constants

    m = MCMetrics(cm=FAUX_DATA, seed=0)
    m.sample(n=20_000, metrics=["sensitivity"])
    m.calculate_metric(["sensitivity", "specificity", "precision"])
    # Steady state for 40,000 samples with one metric: 40,000 * (32 + 16) bytes;
    # adding them also holds the old and new values of the 3 calculated metrics.
    monkeypatch.setattr(constants, "MEMORY_WARNING_BYTES", 3_000_000)
    with pytest.warns(UserWarning, match="Adding these samples briefly needs"):
        m.sample(n=20_000, metrics=["sensitivity"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MCMetrics(cm=FAUX_DATA, seed=0).sample(n=40_000, metrics=["sensitivity"])


def test_error_in_a_chunk_cancels_the_queued_chunks(monkeypatch):
    from mcmetrics.sampler import Sampler
    from mcmetrics.storage import InMemoryStorage

    calls = []

    def failing_chunk(self, n, rng):
        calls.append(n)
        raise RuntimeError("chunk failed")

    monkeypatch.setattr(Sampler, "_generate_chunk", failing_chunk)
    sampler = Sampler(FAUX_DATA, prior=np.ones(FAUX_DATA.shape), n_threads=2, seed=0)
    with pytest.raises(RuntimeError, match="chunk failed"):
        sampler.generate(200_000, InMemoryStorage(FAUX_DATA.shape), chunk_size=1_000)
    assert len(calls) < 200  # the 200 chunks were not all run
