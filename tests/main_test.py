"""Tests for MCMetrics core functionality."""

import pytest
import numpy as np

from mcmetrics import MCMetrics


# Test data fixtures
FAUX_MODEL_NAME = 'faux_model'

FAUX_DATA = np.array([[100, 10],
                      [10, 100]])

FAUX_CLASS_NAMES = ['positive', 'negative']

FAUX_PRIOR = 1

N_SAMPLES = 1000


def test_mcmetrics_import():
    """Test if MCMetrics can be imported."""
    assert MCMetrics is not None, "MCMetrics cannot be imported"


def test_mcmetrics_class_instance():
    """Test if an instance of MCMetrics can be created."""
    obj = MCMetrics(cm=FAUX_DATA, model_name=FAUX_MODEL_NAME)
    assert isinstance(obj, MCMetrics), "Should create an instance of MCMetrics"


def test_mcmetrics_initialization():
    """Test if MCMetrics initializes with correct attributes."""
    obj = MCMetrics(
        model_name=FAUX_MODEL_NAME,
        cm=FAUX_DATA,
        class_names=FAUX_CLASS_NAMES,
        prior=FAUX_PRIOR
    )
    assert obj.model_name == FAUX_MODEL_NAME, "Model name should match"
    assert np.array_equal(obj.confusion_matrix, FAUX_DATA), "Data should match"
    assert obj.class_names == FAUX_CLASS_NAMES, "Class names should match"


def test_mcmetrics_initialization_with_y_true_y_pred():
    """Test if MCMetrics initializes with y_true and y_pred."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])

    obj = MCMetrics(y_true=y_true, y_pred=y_pred)
    assert obj.confusion_matrix is not None, "Confusion matrix should be created"
    assert obj.confusion_matrix.shape == (2, 2), "Should be 2x2 matrix"


def test_mcmetrics_sample():
    """Test if the sample method works correctly."""
    obj = MCMetrics(
        model_name=FAUX_MODEL_NAME,
        cm=FAUX_DATA,
        class_names=FAUX_CLASS_NAMES,
        prior=FAUX_PRIOR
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
        prior=FAUX_PRIOR
    )
    obj.sample(n=100_000)
    obj.calculate_metric(metric='sensitivity')

    # Get results
    results = obj.get_results('sensitivity')
    assert 'sensitivity' in results, "Results should contain sensitivity"

    # Check both classes
    for class_name in FAUX_CLASS_NAMES:
        assert class_name in results['sensitivity'], f"Should have results for {class_name}"
        stats = results['sensitivity'][class_name]
        assert 'mean' in stats, "Should have mean"
        assert 'std' in stats, "Should have std"
        assert 'ci_lower' in stats, "Should have ci_lower"
        assert 'ci_upper' in stats, "Should have ci_upper"


def test_mcmetrics_mean_close_to_analytical():
    """Test that calculated means are close to analytical values."""
    obj = MCMetrics(
        model_name=FAUX_MODEL_NAME,
        cm=FAUX_DATA,
        class_names=FAUX_CLASS_NAMES,
        prior=FAUX_PRIOR
    )
    obj.sample(n=100_000)
    obj.calculate_metric(metric='sensitivity')

    # Get results
    results = obj.get_results('sensitivity')

    # Calculate expected values
    expected_0 = FAUX_DATA[0, 0] / (FAUX_DATA[0, 0] + FAUX_DATA[0, 1])
    expected_1 = FAUX_DATA[1, 1] / (FAUX_DATA[1, 1] + FAUX_DATA[1, 0])

    # Check means are close to analytical values
    mean_0 = results['sensitivity']['positive']['mean']
    mean_1 = results['sensitivity']['negative']['mean']

    assert np.isclose(mean_0, expected_0, atol=0.01), \
        f"Class 0 mean {mean_0} != expected {expected_0}"
    assert np.isclose(mean_1, expected_1, atol=0.01), \
        f"Class 1 mean {mean_1} != expected {expected_1}"


def test_mcmetrics_multiple_metrics():
    """Test calculating multiple metrics at once."""
    obj = MCMetrics(cm=FAUX_DATA)
    obj.sample(n=10_000)
    obj.calculate_metric(['sensitivity', 'specificity', 'precision'])

    results = obj.get_results()

    assert 'sensitivity' in results, "Should have sensitivity"
    assert 'specificity' in results, "Should have specificity"
    assert 'precision' in results, "Should have precision"


def test_mcmetrics_method_chaining():
    """Test method chaining support."""
    obj = MCMetrics(cm=FAUX_DATA)

    # Chain methods
    result = (obj
              .sample(n=5_000)
              .calculate_metric('sensitivity')
              .calculate_metric('specificity'))

    assert result is obj, "Should return self for chaining"
    assert 'sensitivity' in obj.get_results(), "Should have calculated sensitivity"
    assert 'specificity' in obj.get_results(), "Should have calculated specificity"


def test_mcmetrics_get_summary():
    """Test get_summary method."""
    obj = MCMetrics(cm=FAUX_DATA, class_names=FAUX_CLASS_NAMES)
    obj.sample(n=10_000)
    obj.calculate_metric('sensitivity')

    summary = obj.get_summary('sensitivity', 'positive')

    assert 'mean' in summary, "Summary should have mean"
    assert 'std' in summary, "Summary should have std"
    assert isinstance(summary['mean'], (float, np.floating)), "Mean should be numeric"


def test_mcmetrics_context_manager():
    """Test context manager support."""
    with MCMetrics(cm=FAUX_DATA) as obj:
        obj.sample(n=1_000)
        obj.calculate_metric('sensitivity')
        results = obj.get_results('sensitivity')

    assert results is not None, "Should get results in context"


def test_mcmetrics_repr():
    """Test string representation."""
    obj = MCMetrics(cm=FAUX_DATA, model_name="test")
    repr_str = repr(obj)

    assert "MCMetrics" in repr_str, "Repr should contain class name"
    assert "test" in repr_str, "Repr should contain model name"

    obj.sample(n=1_000)
    repr_str_after = repr(obj)

    assert "1,000 samples" in repr_str_after, "Repr should show sample count"


def test_mcmetrics_properties():
    """Test convenience properties."""
    obj = MCMetrics(cm=FAUX_DATA)

    assert obj.n_samples == 0, "Should start with 0 samples"
    assert obj.n_classes == 2, "Should have 2 classes"
    assert not obj.is_streaming, "Should not be streaming initially"

    obj.sample(n=1_000)

    assert obj.n_samples == 1_000, "Should have 1000 samples"
    assert not obj.is_streaming, "Should still be in storage mode"


def test_mcmetrics_invalid_metric():
    """Test that invalid metric raises error."""
    obj = MCMetrics(cm=FAUX_DATA)
    obj.sample(n=1_000)

    with pytest.raises(ValueError, match="Unknown metric"):
        obj.calculate_metric('invalid_metric_name')


def test_mcmetrics_calculate_before_sample():
    """Test that calculating before sampling raises error."""
    obj = MCMetrics(cm=FAUX_DATA)

    with pytest.raises(RuntimeError, match="Samples must be generated first"):
        obj.calculate_metric('sensitivity')


def test_mcmetrics_get_results_before_calculate():
    """Test that getting results before calculating raises error."""
    obj = MCMetrics(cm=FAUX_DATA)
    obj.sample(n=1_000)

    with pytest.raises(ValueError, match="has not been calculated"):
        obj.get_results('sensitivity')


def test_mcmetrics_invalid_cm():
    """Test that invalid confusion matrix raises error."""
    with pytest.raises(ValueError):
        MCMetrics(cm=np.array([[1, 2, 3], [4, 5, 6]]))  # Not square


def test_mcmetrics_save_load(tmp_path):
    """Test save and load functionality."""
    obj = MCMetrics(cm=FAUX_DATA, model_name="test")
    obj.sample(n=5_000)
    obj.calculate_metric('sensitivity')

    # Save
    save_path = tmp_path / "test_model.pkl"
    obj.save(str(save_path))

    # Load
    loaded_obj = MCMetrics.load(str(save_path))

    assert loaded_obj.model_name == "test", "Model name should match"
    assert loaded_obj.n_samples == 5_000, "Sample count should match"
    assert 'sensitivity' in loaded_obj.get_results(), "Should have sensitivity"


def test_mcmetrics_ci_custom_bounds():
    """Test custom credible interval bounds."""
    obj = MCMetrics(cm=FAUX_DATA)
    obj.sample(n=10_000)
    obj.calculate_metric('sensitivity', ci=0.90)

    results = obj.get_results('sensitivity')
    stats = results['sensitivity']['Class 0']

    # Check CI bounds are within [0, 1]
    assert 0 <= stats['ci_lower'] <= stats['ci_upper'] <= 1, \
        "CI bounds should be valid"


def test_mcmetrics_streaming_mode():
    """Test streaming mode for large sample sizes."""
    obj = MCMetrics(cm=FAUX_DATA)

    # This should trigger streaming mode
    obj.sample(n=20_000_000, metrics=['sensitivity', 'specificity'])

    assert obj.is_streaming, "Should be in streaming mode"

    # Should be able to get pre-specified metrics
    obj.calculate_metric('sensitivity')
    results = obj.get_results('sensitivity')

    assert 'sensitivity' in results, "Should have sensitivity"


def test_mcmetrics_streaming_mode_without_metrics():
    """Test that streaming mode without metrics raises error."""
    obj = MCMetrics(cm=FAUX_DATA)

    with pytest.raises(ValueError, match="metrics must be specified a priori"):
        obj.sample(n=20_000_000)  # No metrics specified
