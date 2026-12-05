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
* [Plotting](#plotting)
* [List of Metrics](#list-of-metrics)
* [API Reference](#api-reference)

---

## **Overview**

**Monte Carlo Metrics (MCMetrics)** is a Python library that uses **Bayesian inference** to calculate performance metric uncertainty for classification models. Unlike traditional metrics that provide only point estimates, MCMetrics generates **credible intervals** that quantify uncertainty with respect to sample size.

### Key Features

- 🎯 **23 Classification Metrics** (46 names with aliases) with uncertainty quantification
- 📊 **Bayesian Credible Intervals** from posterior distributions
- 🚀 **Scalable**: From thousands to a billion posterior samples, all in RAM
- 💾 **Two modes**: keep every sample (any metric can be calculated later), or stream summaries of chosen metrics with memory use that does not grow with the number of samples
- ⚡ **Multithreading** for fast posterior sampling, reproducible with a `seed`
- 🔄 **Cross-Validation Integration** with scikit-learn
- 🧪 **Medical & ML Applications**: Ideal for diagnostics, model evaluation, and uncertainty-aware ML

### How It Works

MCMetrics samples from a **Dirichlet posterior distribution** conditioned on your confusion matrix, using a conjugate Dirichlet prior. Each sample represents a plausible confusion matrix given the data, and metrics calculated from these samples provide uncertainty estimates.

```
Observed CM + Prior → Dirichlet Posterior → Samples → Metrics + Credible Intervals
```

The default `prior=1` adds one pseudo-count to every cell, which is a flat prior over the
K×K cell probabilities. It is not flat for one-vs-rest metrics when there are more than two
classes: a priori it implies sensitivity ~ Beta(1, K−1) and specificity ~ Beta((K−1)², K−1).
With few test examples per class this pulls estimates noticeably (for a perfect 10-class
classifier with 5 examples per class, the posterior mean sensitivity is 0.40). Choose
`prior` with this in mind, e.g. a smaller value or a matrix.

---

## **What's New in 1.0**

Version 1.0 is a **major architectural refactor** with breaking changes from 0.1.x:

### New Architecture
- **Modular Design**: Separate `Sampler`, `MetricsCalculator`, `Storage` classes
- **Type Hints**: Type annotations throughout (checked with mypy)
- **Google Style Guide**: Clean, documented codebase

### Performance Improvements
- **Multithreading**: Parallel sample generation; with a `seed`, results do not depend on the thread count
- **Vectorized metrics**: All metrics computed with NumPy over all samples at once
- **Streaming Mode**: Exact running moments and fine histograms for 100M+ samples, in fixed memory

### New Features
- **CVMetrics**: Integrated cross-validation with uncertainty
- **Method Chaining**: Fluent API for streamlined workflows
- **Context Managers**: `with MCMetrics(...) as model:` releases the samples on exit
- **Plotting**: Posterior, screening-curve, ROC, CV-fold and CI-width plots

### Breaking Changes
- API changes (see [Migration Guide](#migration-from-01x))
- No backward compatibility with 0.1.x

---

## **Installation**

### From PyPI (Recommended)

```bash
pip install mcmetrics
pip install "mcmetrics[plotting]"   # with matplotlib for the plotting functions
```

### From Source

```bash
git clone https://github.com/cbsither/mcmetrics.git
cd mcmetrics
pip install -e .
```

### Dependencies

**Required:**
- `numpy >= 1.25.0`
- `scikit-learn >= 1.3.0`

**Optional:**
- `matplotlib >= 3.5.0` (for plotting; `pip install "mcmetrics[plotting]"`)

---

## **Quick Start**

### Basic Usage

```python
import numpy as np
from mcmetrics import MCMetrics

# Create confusion matrix (rows = actual, columns = predicted)
cm = np.array([[100, 10],
               [10, 100]])

# Initialize MCMetrics (seed makes the run reproducible)
model = MCMetrics(cm=cm, model_name="my_model", seed=42)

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
  Mean: 0.902
  Std:  0.028
  95% CI: [0.841, 0.949]
Class 1:
  Mean: 0.902
  Std:  0.028
  95% CI: [0.841, 0.949]
```

Each class entry also has `mode` and, in memory mode, `samples` (the metric's posterior samples).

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

Class names come from the labels: `'Class 0'`, `'Class 1'`, … for numeric labels, and the
labels themselves for string labels (or pass `class_names=[...]`, one per class).

### Classes Missing from the Data

The classes are the values that occur in `y_true` or `y_pred`. If a class may be missing
(a rare class, a small test set), list every class with `labels`; missing classes get a zero
row and column instead of shifting the others:

```python
model = MCMetrics(y_true=[0, 0, 2, 2], y_pred=[0, 2, 2, 2], labels=[0, 1, 2])
model.confusion_matrix.shape   # (3, 3)
model.class_names              # ['Class 0', 'Class 1', 'Class 2']
```

`labels` must include every value in `y_true` and `y_pred`, and `class_names` must have one
name per class; otherwise a `ValueError` is raised.

---

## **Advanced Usage**

### Custom Priors

```python
# One pseudo-count per cell (default)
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

# Asymmetric CI (lower and upper quantiles)
model.calculate_metric('sensitivity', cil=0.01, ciu=0.95)

# One-sided: 95% lower bound (the upper end is the largest sample)
model.calculate_metric('sensitivity', cil=0.05, ciu=1.0)
```

Given alone, `cil` sets `ciu = 1 - cil` (so it must be below 0.5), and `ciu` sets
`cil = 1 - ciu`.

### Multiple Metrics at Once

```python
metrics = [
    'sensitivity', 'specificity', 'precision',
    'f1_score', 'accuracy', 'balanced_accuracy',
    'positive_likelihood_ratio', 'negative_likelihood_ratio'
]

model.sample(n=100_000)
model.calculate_metric(metrics)

all_results = model.get_results()
```

### Metric Aliases

Aliases are interchangeable everywhere. Results are stored under the canonical name, and any
alias works as a key:

```python
model.calculate_metric('recall')
results = model.get_results()
results['recall'] is results['sensitivity']   # True
list(results)                                 # ['sensitivity']
```

### Reproducibility

```python
model = MCMetrics(cm=cm, seed=0)   # same samples on every run, for any n_threads
```

### Adding More Samples

Calling `sample()` again adds samples to the existing ones (and recalculates the metrics
already calculated). Pass `resample=True` to discard them and start over, for example to
switch storage mode:

```python
model.sample(n=100_000)
model.sample(n=100_000)                 # now 200,000 samples
model.sample(n=50_000_000, metrics=['sensitivity'], resample=True)  # new streaming run
```

### Save and Load Models

```python
# Save (samples or streaming summaries, results and random state)
model.save('my_analysis.pkl')

# Load (pickle: only load files you trust)
loaded_model = MCMetrics.load('my_analysis.pkl')
results = loaded_model.get_results()
loaded_model.sample(n=100_000)   # continue where the saved run stopped
```

---

## **Cross-Validation**

MCMetrics integrates with scikit-learn's cross-validation:

```python
from mcmetrics import CVMetrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

# Initialize CV with MCMetrics
cv_model = CVMetrics(
    estimator=LogisticRegression(),
    cv=StratifiedKFold(n_splits=5),
    n_samples=50_000,  # Posterior samples per fold
    metrics=['sensitivity', 'specificity', 'precision'],
    seed=0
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
        print(f"    Std (pooled): {stats['std']:.3f}")
        print(f"    Std (across folds): {stats['std_across_folds']:.3f}")
        print(f"    95% CI: [{stats['ci_lower']:.3f}, {stats['ci_upper']:.3f}]")

# Get individual fold results
fold_0_results = cv_model.get_fold_results(0)
```

The aggregated results pool the folds' posterior samples with equal weight: `mean`, `std` and
the credible interval describe that pooled distribution, so they include both within-fold
uncertainty and fold-to-fold variation. `std_across_folds` is the standard deviation of the
fold means (NaN with a single split), and `fold_means`/`fold_stds` hold the per-fold values.

Every fold uses the same classes (all classes in `y`, or `labels=[...]`), so folds where a
class is missing still line up.

### Supported CV Strategies

Any scikit-learn cross-validator works:
- `KFold`, `StratifiedKFold`
- `LeaveOneOut`, `LeavePOut` (each fold has very few test samples, so per-fold posteriors are wide)
- `ShuffleSplit` (Monte Carlo CV)
- `TimeSeriesSplit`
- `GroupKFold` and other group splitters: `cv_model.fit(X, y, groups=groups)`
- Any custom `BaseCrossValidator`

---

## **Large-Scale Sampling**

All samples live in RAM, in one of two modes. With `storage_mode='auto'` (the default) the
mode is chosen from the sample size:

### Up to 10M Samples - Storage Mode

```python
model = MCMetrics(cm=cm)
model.sample(n=1_000_000)  # Every sample kept in RAM

# Full flexibility - calculate any metric
model.calculate_metric('sensitivity')
model.calculate_metric('specificity')  # From same samples
```

Memory grows with the number of samples: for a 2×2 matrix about 32 bytes per sample, plus 16
bytes per sample for each metric calculated. A warning is issued before a run that could need
more than about 2 GB (about 5 million samples for a 2×2 matrix if all metrics are calculated).

### More than 10M Samples - Streaming Mode

```python
model = MCMetrics(cm=cm)

# MUST specify metrics a priori for streaming
model.sample(n=50_000_000, metrics=['sensitivity', 'specificity', 'precision'])

# Can only calculate pre-specified metrics (or their aliases)
model.calculate_metric(['sensitivity', 'recall'])

# This will fail (metric not pre-specified):
# model.calculate_metric('f1_score')  # Error!
```

Streaming mode keeps exact running moments (mean, standard deviation) and a fine histogram of
each chosen metric and class. Credible intervals read from the histograms get more precise as
samples are added, and memory use does not grow with the number of samples. Either mode can
be forced with `storage_mode='memory'` or `storage_mode='streaming'`.

### Why This Design?

**Streaming mode ensures all metrics are calculated from the SAME samples**, maintaining comparability even at 100M+ sample sizes. This prevents sampling variance from affecting metric comparisons.

### Thresholds (Configurable)

```python
from mcmetrics import constants

# Defaults
constants.SAMPLE_THRESHOLD = 10_000_000          # storage vs streaming in auto mode
constants.MEMORY_WARNING_BYTES = 2_000_000_000   # warn above this estimated RAM use

# Customize
constants.SAMPLE_THRESHOLD = 5_000_000   # Lower threshold
```

---

## **Plotting**

Requires matplotlib (`pip install "mcmetrics[plotting]"`). Plots that need posterior samples
work in storage mode. Histograms of heavy-tailed ratios (for example the likelihood ratios of a
near-perfect classifier) are drawn on a log x-axis.

```python
from mcmetrics import (plot_posterior, plot_metric_comparison, plot_screening_curve,
                       plot_roc_curve, plot_ci_width, plot_cv_folds)

model.calculate_metric(['sensitivity', 'specificity'])
plot_posterior(model, 'sensitivity')            # histogram with mean and CI
plot_screening_curve(model)                     # PPV vs prevalence, prevalence threshold
plot_roc_curve(model)                           # posterior (FPR, TPR) cloud and ellipse
plot_ci_width(model, 'sensitivity')             # CI width vs confidence level
plot_metric_comparison([model_a, model_b], 'f1_score')
plot_cv_folds(cv_model)                         # per-fold means and intervals
```

---

## **List of Metrics**

MCMetrics supports **23 classification metrics** (46 names including aliases), each computed
one-vs-rest for every class:

### Primary Metrics
- `accuracy` - Per-class (one-vs-rest) accuracy
- `sensitivity` / `recall` / `tpr` / `true_positive_rate` - True positive rate
- `specificity` / `tnr` / `true_negative_rate` - True negative rate
- `precision` / `ppv` / `positive_predictive_value` - Positive predictive value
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

`from mcmetrics import list_metrics; list_metrics()` lists every name.

---

## **API Reference**

### MCMetrics Class

```python
MCMetrics(
    model_name: str = "model",
    cm: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
    prior: float | np.ndarray = 1,
    class_names: list[str] | None = None,
    labels: list | None = None,
    seed: int | np.random.Generator | None = None
)
```

**Methods:**
- `sample(n, metrics=None, storage_mode='auto', n_threads=None, resample=False)` - Generate (or add) posterior samples
- `calculate_metric(metric, ci=0.95, cil=None, ciu=None)` - Calculate metrics
- `get_results(metric=None)` - Get calculated results
- `get_summary(metric, class_name=None)` - Get summary for specific metric/class
- `save(filepath)` - Save analysis to file (pickle)
- `load(filepath)` - Load analysis from file (static method)
- `close()` - Release the samples (results stay available)

**Properties:**
- `n_samples` - Number of generated samples
- `n_classes` - Number of classes
- `is_streaming` - Whether in streaming mode

### CVMetrics Class

```python
CVMetrics(
    estimator: BaseEstimator,
    cv: BaseCrossValidator | None = None,
    n_samples: int = 100_000,
    metrics: str | list[str] | None = None,
    class_names: list[str] | None = None,
    n_threads: int | None = None,
    prior: float | np.ndarray = 1,
    labels: list | None = None,
    seed: int | np.random.Generator | None = None
)
```

**Methods:**
- `fit(X, y, ci=0.95, groups=None)` - Fit with cross-validation
- `get_results(aggregate=True)` - Get aggregated results, or the list of fold results
- `get_fold_results(fold)` - Get specific fold results
- `get_fold_models()` - Get MCMetrics instances for all folds
- `summary()` - Get concise summary

---

## **Migration from 0.1.x**

Version 1.0 changes the API:

### Old API (0.1.x)
```python
mc = MCMetrics("model", 1, cm=cm)          # model_name, prior, cm, ...
mc.sample(n=100_000, include_prior=True)
mc.calculate_metric('sensitivity', averaging=None)
means = mc.calc_mean('sensitivity', ci=0.95)
ci = mc.calculate_ci('sensitivity', ci=0.95)
```

### New API (1.0)
```python
model = MCMetrics(cm=cm, model_name="model")
model.sample(n=100_000)
model.calculate_metric('sensitivity', ci=0.95)
results = model.get_results('sensitivity')
# Access: results['sensitivity']['Class 0']['mean']
#         results['sensitivity']['Class 0']['ci_lower']
```

### Key Changes
- Constructor order changed: `MCMetrics(model_name, prior, cm, ...)` became
  `MCMetrics(model_name, cm, y_true, y_pred, prior, class_names, labels, seed)`;
  pass arguments by keyword
- `calc_mean`, `calc_std`, `calc_var`, `calc_median`, `calc_mode` and `calculate_ci` →
  `calculate_metric(...)` then `get_results()` (mean, std, mode, ci_lower, ci_upper)
- `include_prior` was removed (the prior is always used; pass a small `prior` to weaken it)
- `averaging` was removed (it had no effect); metrics are reported per class
- `fit_beta`, `generate_table` and `bayes_ppv` were removed; `plot_screening_curve` replaces
  the PPV-vs-prevalence analysis
- Results come in a nested dict: metric → class → statistics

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
