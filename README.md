# **Monte Carlo Metrics**

<p align="center">
  <a href="https://github.com/cbsither/mcmetrics">
    <img src="data/figures/screening_curve.png">
  </a>
</p>

**Bayesian uncertainty quantification for machine learning classification metrics**

[![PyPI version](https://img.shields.io/badge/version-1.0.1-blue.svg)](https://github.com/cbsither/mcmetrics)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## **Table of Contents**

* [Overview](#overview)
* [What's New in 1.0](#whats-new-in-10)
* [Installation](#installation)
* [Quick Start](#quick-start)
* [Advanced Usage](#advanced-usage)
* [Cross-Validation](#cross-validation)
* [Large-Scale Sampling](#large-scale-sampling)
* [List of Metrics](#list-of-metrics)
* [API Reference](#api-reference)

---

## **Overview**

**Monte Carlo Metrics (MCMetrics)** is a Python library that uses **Bayesian inference** to calculate performance metric uncertainty for classification models. Unlike traditional metrics that provide only point estimates, MCMetrics generates **credible intervals** that quantify uncertainty with respect to sample size.

### Key Features

- 🎯 **30+ Classification Metrics** with uncertainty quantification
- 📊 **Bayesian Credible Intervals** from posterior distributions
- 🚀 **Scalable**: Handles 10k to 100M+ samples via adaptive storage
- ⚡ **Multithreading** for fast posterior sampling
- 🔄 **Cross-Validation Integration** with scikit-learn
- 💾 **Smart Storage**: Auto-selects RAM, disk (HDF5), or streaming based on sample size
- 🧪 **Medical & ML Applications**: Ideal for diagnostics, model evaluation, and uncertainty-aware ML

### How It Works

MCMetrics samples from a **Dirichlet posterior distribution** conditioned on your confusion matrix, using a conjugate prior (default: uniform). Each sample represents a plausible confusion matrix given the data, and metrics calculated from these samples provide uncertainty estimates.

```
Observed CM + Prior → Dirichlet Posterior → Samples → Metrics + Credible Intervals
```

---

## **What's New in 1.0**

Version 1.0 is a **major architectural refactor** with breaking changes from 0.1.x:

### New Architecture
- **Modular Design**: Separate `Sampler`, `MetricsCalculator`, `Storage` classes
- **Type Hints**: Full type annotations throughout
- **Google Style Guide**: Clean, documented codebase

### Performance Improvements
- **Multithreading**: Parallel sample generation
- **HDF5 Storage**: Disk-backed storage for medium datasets
- **Streaming Mode**: Online statistics for 100M+ samples

### New Features
- **CVMetrics**: Integrated cross-validation with uncertainty
- **Method Chaining**: Fluent API for streamlined workflows
- **Context Managers**: Automatic resource cleanup
- **Flexible Storage**: Auto-selects optimal storage backend

### Breaking Changes
- API changes (see [Migration Guide](#migration-from-01x))
- No backward compatibility with 0.1.x
- Simpler, more intuitive interface

---

## **Installation**

### From PyPI (Recommended)

```bash
pip install mcmetrics
```

### From Source

```bash
git clone https://github.com/cbsither/mcmetrics.git
cd mcmetrics
pip install -e .
```

### Dependencies

**Required:**
- `numpy >= 1.24.0`
- `scikit-learn >= 1.3.0`
- `h5py >= 3.8.0`

**Optional:**
- `scipy >= 1.8.0` (for advanced histogram smoothing)

---

## **Quick Start**

### Basic Usage

```python
import numpy as np
from mcmetrics import MCMetrics

# Create confusion matrix
cm = np.array([[100, 10],
               [10, 100]])

# Initialize MCMetrics
model = MCMetrics(cm=cm, model_name="my_model")

# Generate posterior samples
model.sample(n=100_000)

# Calculate metrics
model.calculate_metric('sensitivity')
model.calculate_metric('specificity')

# Get results with credible intervals
results = model.get_results('sensitivity')

for class_name, stats in results['sensitivity'].items():
    print(f"{class_name}:")
    print(f"  Mean: {stats['mean']:.3f}")
    print(f"  Std:  {stats['std']:.3f}")
    print(f"  95% CI: [{stats['ci_lower']:.3f}, {stats['ci_upper']:.3f}]")
```

**Output:**
```
Class 0:
  Mean: 0.901
  Std:  0.029
  95% CI: [0.838, 0.950]
Class 1:
  Mean: 0.902
  Std:  0.029
  95% CI: [0.839, 0.951]
```

### Method Chaining

```python
model = (MCMetrics(cm=cm)
         .sample(n=50_000)
         .calculate_metric(['sensitivity', 'specificity', 'precision'])
         .calculate_metric('f1_score'))

all_results = model.get_results()
```

### Using y_true and y_pred

```python
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Generate data
X, y = make_classification(n_samples=1000, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Train model
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Analyze with MCMetrics
model = MCMetrics(y_true=y_test, y_pred=y_pred, model_name="RandomForest")
model.sample(n=100_000)
model.calculate_metric(['sensitivity', 'specificity', 'ppv', 'npv'])

summary = model.get_summary('sensitivity', 'Class 0')
print(f"Sensitivity: {summary['mean']:.3f} ± {summary['std']:.3f}")
```

---

## **Advanced Usage**

### Custom Priors

```python
# Uniform prior (default)
model = MCMetrics(cm=cm, prior=1)

# Informative prior
prior_matrix = np.array([[50, 5],
                         [5, 50]])
model = MCMetrics(cm=cm, prior=prior_matrix)
```

### Custom Credible Intervals

```python
# 90% CI
model.calculate_metric('sensitivity', ci=0.90)

# Asymmetric CI
model.calculate_metric('sensitivity', cil=0.01, ciu=0.95)
```

### Multiple Metrics at Once

```python
metrics = [
    'sensitivity', 'specificity', 'precision', 'recall',
    'f1_score', 'accuracy', 'balanced_accuracy',
    'positive_likelihood_ratio', 'negative_likelihood_ratio'
]

model.sample(n=100_000)
model.calculate_metric(metrics)

all_results = model.get_results()
```

### Save and Load Models

```python
# Save
model.save('my_analysis.pkl')

# Load
loaded_model = MCMetrics.load('my_analysis.pkl')
results = loaded_model.get_results()
```

---

## **Cross-Validation**

MCMetrics integrates seamlessly with scikit-learn's cross-validation:

```python
from mcmetrics import CVMetrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

# Initialize CV with MCMetrics
cv_model = CVMetrics(
    estimator=LogisticRegression(),
    cv=StratifiedKFold(n_splits=5),
    n_samples=50_000,  # Posterior samples per fold
    metrics=['sensitivity', 'specificity', 'precision']
)

# Fit with cross-validation
cv_model.fit(X, y)

# Get aggregated results across folds
agg_results = cv_model.get_results(aggregate=True)

for metric_name, metric_data in agg_results.items():
    print(f"\n{metric_name}:")
    for class_name, stats in metric_data.items():
        print(f"  {class_name}:")
        print(f"    Mean: {stats['mean']:.3f}")
        print(f"    Std (within-fold): {stats['std']:.3f}")
        print(f"    Std (across-folds): {stats['std_across_folds']:.3f}")
        print(f"    95% CI: [{stats['ci_lower']:.3f}, {stats['ci_upper']:.3f}]")

# Get individual fold results
fold_0_results = cv_model.get_fold_results(0)
```

### Supported CV Strategies

All scikit-learn cross-validators are supported:
- `KFold`, `StratifiedKFold`
- `LeaveOneOut`, `LeavePOut`
- `ShuffleSplit` (Monte Carlo CV)
- `TimeSeriesSplit`
- `GroupKFold`
- Any custom `BaseCrossValidator`

---

## **Large-Scale Sampling**

MCMetrics automatically handles large sample sizes using adaptive storage:

### Small Samples (≤ 10M) - Storage Mode

```python
model = MCMetrics(cm=cm)
model.sample(n=1_000_000)  # Stored in RAM

# Full flexibility - calculate any metric
model.calculate_metric('sensitivity')
model.calculate_metric('specificity')  # From same samples
```

### Large Samples (> 10M) - Streaming Mode

```python
model = MCMetrics(cm=cm)

# MUST specify metrics a priori for streaming
model.sample(n=50_000_000, metrics=['sensitivity', 'specificity', 'precision'])

# Can only calculate pre-specified metrics
model.calculate_metric('sensitivity')

# This will fail (metric not pre-specified):
# model.calculate_metric('recall')  # Error!
```

### Why This Design?

**Streaming mode ensures all metrics are calculated from the SAME samples**, maintaining comparability even at 100M+ sample sizes. This prevents sampling variance from affecting metric comparisons.

### Storage Thresholds (Configurable)

```python
from mcmetrics import constants

# Default thresholds
constants.SAMPLE_THRESHOLD = 10_000_000   # Storage vs streaming
constants.MEMORY_THRESHOLD = 10_000_000   # RAM vs HDF5

# Customize
constants.SAMPLE_THRESHOLD = 5_000_000   # Lower threshold
```

---

## **List of Metrics**

MCMetrics supports **30+ classification metrics**:

### Primary Metrics
- `accuracy` - Overall accuracy
- `sensitivity` / `recall` / `tpr` - True positive rate
- `specificity` / `tnr` - True negative rate
- `precision` / `ppv` - Positive predictive value
- `negative_predictive_value` / `npv` - Negative predictive value

### Derived Metrics
- `f1_score` / `f1` - Harmonic mean of precision and recall
- `balanced_accuracy` - Average of sensitivity and specificity
- `fowlkes_mallows_index` / `fm` - Geometric mean of precision and recall
- `informedness` - Sensitivity + Specificity - 1
- `markedness` - Precision + NPV - 1
- `matthews_correlation_coefficient` / `mcc` - Phi coefficient

### Rate Metrics
- `false_positive_rate` / `fpr` - Fall-out
- `false_negative_rate` / `fnr` - Miss rate
- `false_discovery_rate` / `fdr` - 1 - Precision
- `false_omission_rate` / `for` - 1 - NPV

### Likelihood Ratios
- `positive_likelihood_ratio` / `plr` - TPR / FPR
- `negative_likelihood_ratio` / `nlr` - FNR / TNR
- `diagnostic_odds_ratio` / `dor` - PLR / NLR

### Prevalence Metrics
- `prevalence` - P / (P + N)
- `prevalence_threshold` / `pt` - Critical prevalence value
- `screening_coefficient` - Sensitivity + Specificity

### Index Metrics
- `threat_score` / `ts` / `jaccard_index` / `csi` - TP / (TP + FN + FP)
- `cohens_kappa` / `kappa` - Agreement beyond chance

All metrics support **aliases** for convenience (e.g., `sensitivity` = `recall` = `tpr`).

---

## **API Reference**

### MCMetrics Class

```python
MCMetrics(
    model_name: str = "model",
    cm: Optional[np.ndarray] = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    prior: Union[float, int, np.ndarray] = 1,
    class_names: Optional[List[str]] = None
)
```

**Methods:**
- `sample(n, metrics=None, storage_mode='auto', n_threads=-1)` - Generate posterior samples
- `calculate_metric(metric, ci=0.95, cil=None, ciu=None)` - Calculate metrics
- `get_results(metric=None)` - Get calculated results
- `get_summary(metric, class_name=None)` - Get summary for specific metric/class
- `save(filepath)` - Save analysis to file
- `load(filepath)` - Load analysis from file (static method)
- `close()` - Clean up resources

**Properties:**
- `n_samples` - Number of generated samples
- `n_classes` - Number of classes
- `is_streaming` - Whether in streaming mode

### CVMetrics Class

```python
CVMetrics(
    estimator: BaseEstimator,
    cv: Optional[BaseCrossValidator] = None,
    n_samples: int = 100_000,
    metrics: Optional[Union[str, List[str]]] = None,
    class_names: Optional[List[str]] = None,
    n_threads: int = -1
)
```

**Methods:**
- `fit(X, y, ci=0.95)` - Fit with cross-validation
- `get_results(aggregate=True)` - Get aggregated or individual results
- `get_fold_results(fold)` - Get specific fold results
- `get_fold_models()` - Get MCMetrics instances for all folds
- `summary()` - Get concise summary

---

## **Migration from 0.1.x**

Version 1.0 introduces breaking API changes for better usability:

### Old API (0.1.x)
```python
mc = MCMetrics(model_name="model", data=cm)
mc.sampler(n=100_000)
mc.calculate_metric(metric='sensitivity', averaging=None)
mean_dict = mc.calc_mean(metric='sensitivity')
ci = mc.calculate_ci(metric='sensitivity', ci=0.95)
```

### New API (1.0)
```python
model = MCMetrics(cm=cm, model_name="model")
model.sample(n=100_000)
model.calculate_metric('sensitivity')
results = model.get_results('sensitivity')
# Access: results['sensitivity']['Class 0']['mean']
#         results['sensitivity']['Class 0']['ci_lower']
```

### Key Changes
- `data` → `cm`
- `sampler()` → `sample()`
- `calc_mean/calc_std()` → `get_results()` (unified interface)
- No `averaging` parameter (handled automatically)
- Results in nested dict format (more structured)

---

## **Contributing**

Contributions are welcome! Please feel free to submit a Pull Request.

---

## **License**

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## **Citation**

If you use MCMetrics in your research, please cite:

```bibtex
@software{mcmetrics2025,
  author = {Sither, Charlie},
  title = {Monte Carlo Metrics: Bayesian Uncertainty Quantification for ML Classification Metrics},
  year = {2025},
  url = {https://github.com/cbsither/mcmetrics},
  version = {1.0.1}
}
```

---

## **Contact**

**Author:** Charlie Sither
**Email:** toxorhynchitini@gmail.com
**GitHub:** https://github.com/cbsither/mcmetrics

---

**⭐ If you find MCMetrics useful, please star the repository!**
