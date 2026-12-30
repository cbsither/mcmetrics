# Monte Carlo Metrics

<p align="center">
  <img src="https://raw.githubusercontent.com/cbsither/mcmetrics/main/data/figures/screening_curve.png" alt="Screening curve: positive predictive value against prevalence, with its 95% credible band, the tangent at the prevalence threshold, and the threshold marked at 0.109.">
</p>

Bayesian uncertainty quantification for machine learning classification metrics.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A classifier that detects 18 of 20 positive cases has an observed sensitivity of 0.90, but with
only 20 cases the 95% credible interval runs from about 0.72 to 0.98. MCMetrics reports this
uncertainty for 23 classification metrics. It draws plausible confusion matrices from the
posterior distribution given your test results, computes each metric for every draw, and
summarizes the resulting distribution with its mean, standard deviation, mode and credible
interval. The figure above is the screening curve of that classifier, given one false positive
among 93 negative cases.

## Installation

MCMetrics requires Python 3.11 or later, NumPy 1.25 or later and scikit-learn 1.3 or later.
Install it from PyPI:

```bash
pip install mcmetrics
```

The plotting functions also need matplotlib, which the `plotting` extra installs:

```bash
pip install "mcmetrics[plotting]"
```

To install the development version from GitHub instead:

```bash
pip install "git+https://github.com/cbsither/mcmetrics.git"
```

## Quick start

```python
import numpy as np
from mcmetrics import MCMetrics

# Rows are actual classes, columns are predicted classes
cm = np.array([[90, 10],
               [ 5, 45]])

model = MCMetrics(cm=cm, class_names=["negative", "positive"], seed=42)
model.sample(n=100_000)
model.calculate_metric(["sensitivity", "precision"])

results = model.get_results()
for metric in ["sensitivity", "precision"]:
    stats = results[metric]["positive"]
    print(f"{metric}: {stats['mean']:.3f} "
          f"(95% CI {stats['ci_lower']:.3f} to {stats['ci_upper']:.3f})")
```

```text
sensitivity: 0.892 (95% CI 0.794 to 0.960)
precision: 0.812 (95% CI 0.702 to 0.903)
```

### Conventions

Rows are actual classes and columns are predicted classes, the same layout as scikit-learn's
`confusion_matrix(y_true, y_pred)`:

```text
                     predicted
                  negative  positive
actual  negative     TN        FP
        positive     FN        TP
```

If your table has predictions in rows, as in R's caret package and most diagnostic-test tables,
pass its transpose (`cm.T`). Otherwise sensitivity and precision trade places, as do specificity
and negative predictive value.

Every metric is computed for each class against all the others, so a binary problem has an
entry for each class: read the one for the class you treat as positive. `get_results()` returns
a dictionary keyed by metric, then class, then statistic: `mean`, `std`, `mode`, `ci_lower` and
`ci_upper`, plus `samples` (the metric's posterior draws) in memory mode for runs of up to 10
million samples (`constants.SAMPLE_THRESHOLD`).

## Tutorials

The [tutorials](https://github.com/cbsither/mcmetrics/tree/main/tutorials) are Jupyter notebooks
covering the basics and credible intervals, evaluating scikit-learn models, cross-validation,
screening curves and ROC plots, and test cases that belong together.

## Usage

### From predictions

Pass `y_true` and `y_pred` instead of a confusion matrix:

```python
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1000, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
y_pred = LogisticRegression().fit(X_train, y_train).predict(X_test)

lr = MCMetrics(y_true=y_test, y_pred=y_pred, model_name="logistic regression", seed=0)
lr.sample(n=100_000).calculate_metric(["sensitivity", "specificity"])

summary = lr.get_summary("sensitivity", "Class 1")
print(f"sensitivity: {summary['mean']:.3f} ± {summary['std']:.3f}")
```

Numeric labels become the class names `'Class 0'`, `'Class 1'`, and so on; string labels are used
as they are. Pass `class_names`, one per class, to choose your own.

The classes are the values that occur in `y_true` or `y_pred`. If a class may be missing, for
example a rare class in a small test set, list every class with `labels`. Missing classes get a
zero row and column instead of shifting the others:

```python
rare = MCMetrics(y_true=[0, 0, 2, 2], y_pred=[0, 2, 2, 2], labels=[0, 1, 2])
rare.confusion_matrix.shape   # (3, 3)
rare.class_names              # ['Class 0', 'Class 1', 'Class 2']
```

`labels` must include every value in `y_true` and `y_pred`, and `class_names` must have one name
per class; otherwise `MCMetrics` raises a `ValueError`.

### Priors

The prior adds pseudo-counts to the confusion matrix. By default every cell gets
`1 / number of classes`, which adds one imaginary test case for each class: 0.5 per cell with two
classes, 0.1 with ten. Pass another number to strengthen or weaken it, or a matrix of the same
shape as the confusion matrix for an informative prior:

```python
flat = MCMetrics(cm=cm, prior=1)
informed = MCMetrics(cm=cm, prior=np.array([[50, 5],
                                            [5, 50]]))
```

With two classes the default is the Jeffreys prior. `prior=1`, the default up to version 1.0.1, is
flat over the cell probabilities, but with many classes it pulls estimates down, because it gives
every class as many imaginary test cases as there are classes. A perfect 10-class classifier
tested on 5 cases per class gets a posterior mean sensitivity of 0.40 with `prior=1` and 0.85 with
the default.

If a ratio divides by a count of zero, as the positive likelihood ratio does when there are no
false positives, the data give it no upper limit. Its mean and the upper end of its interval then
come from the prior.

A very small prior on an empty row or column can make cell probabilities underflow to zero, so
that a metric is undefined (0/0) in some draws. Those draws are left out of the summaries, with a
warning.

### Test cases that belong together

Test cases from one place, family, patient or month are usually more alike than others, so they
say less than the same number of independent test cases. If they are treated as independent, the
intervals are too narrow. Pass the groups as `hierarchy` to take them into account:

```python
rng = np.random.default_rng(1)
region = np.repeat(np.arange(8), 30)   # 8 regions
place = np.repeat(np.arange(24), 10)   # 3 places in each region, 10 specimens from each place
accuracy = 0.8 + rng.normal(0, 0.1, 8)[region] + rng.normal(0, 0.1, 24)[place]
y_true = rng.integers(2, size=240)
y_pred = np.where(rng.random(240) < accuracy, y_true, 1 - y_true)

independent = MCMetrics(y_true=y_true, y_pred=y_pred, seed=0)
grouped = MCMetrics(y_true=y_true, y_pred=y_pred, hierarchy=[region, place], seed=0)
for name, tested in [("independent", independent), ("grouped", grouped)]:
    tested.sample(n=100_000).calculate_metric("accuracy")
    stats = tested.get_summary("accuracy", "Class 1")
    low, high = stats["ci_lower"], stats["ci_upper"]
    print(f"{name}: {stats['mean']:.3f} (95% CI {low:.3f} to {high:.3f})")
```

```text
independent: 0.847 (95% CI 0.799 to 0.890)
grouped: 0.847 (95% CI 0.755 to 0.920)
```

`hierarchy` takes one sequence of labels, or several levels with the widest first: a list of
sequences, a dict, a 2-D array or a DataFrame such as `specimens[["region", "place"]]`. A label
counts within its wider group, so "site 1" in two regions is two places. For forecasts over time,
pass the longest period that they cover, such as the month. A hierarchy needs `y_true` and
`y_pred`, because a confusion matrix does not show which test case is in which group.

`Hierarchy` offers two more options:

```python
from mcmetrics import Hierarchy

# Every region counts the same, however many test cases it has
Hierarchy([region, place], equal_groups=True)

# Groupings that cross, such as places and photo sessions, or companies and months
session = np.tile(np.arange(10), 24)
Hierarchy.crossed([region, place], session)
```

The results describe the population that the groups come from, so the number of groups on the
widest level matters more than the number of test cases. `MCMetrics` refuses fewer than 3 and
warns when the intervals can be too narrow: with fewer than 5 groups, or fewer than about 30 if
there is only one level, when one group holds more than half of the test cases, and when a class
occurs in fewer than 5 groups. `CVMetrics` does not take a hierarchy yet.

The [hierarchy tutorial](https://github.com/cbsither/mcmetrics/blob/main/tutorials/05_hierarchies.ipynb)
goes through an example step by step and checks how often its intervals are right.

### Credible intervals

Intervals are equal-tailed and 95% by default:

```python
model.calculate_metric("sensitivity", ci=0.90)              # 90% interval
model.calculate_metric("sensitivity", cil=0.01, ciu=0.95)   # quantiles 0.01 and 0.95
model.calculate_metric("sensitivity", cil=0.05, ciu=1.0)    # one-sided: 95% lower bound
```

Given alone, `cil` sets `ciu = 1 - cil`, so it must be below 0.5; likewise `ciu` sets
`cil = 1 - ciu`.

### Metrics and aliases

`calculate_metric()` accepts one name or a list. `list_metrics()` returns every name, including
aliases:

```python
from mcmetrics import list_metrics

print(len(list_metrics()))   # 46 names for 23 metrics
model.calculate_metric(["accuracy", "f1_score", "matthews_correlation_coefficient"])
```

Aliases are interchangeable. Results are stored under the canonical name, and any alias works as
a key:

```python
model.calculate_metric("recall")
results = model.get_results()
results["recall"] is results["sensitivity"]   # True
```

### More samples, reproducibility and saving

Calling `sample()` again adds to the existing samples and recalculates the metrics already
calculated. Pass `resample=True` to discard the samples and results and start over:

```python
model.sample(n=100_000)                 # adds 100,000: 200,000 in total
model.sample(n=50_000, resample=True)   # discards them and draws 50,000 new ones
```

With a `seed`, every run gives the same samples, whatever the number of threads (`n_threads`).
`save()` stores the samples (or streaming summaries), results and random state, so a loaded model
can keep sampling:

```python
model.save("analysis.pkl")
restored = MCMetrics.load("analysis.pkl")   # uses pickle: only load files you trust
restored.sample(n=100_000)
```

A file saved with NumPy 2 cannot be loaded with NumPy 1.x.

`sample()` and `calculate_metric()` return the model, so calls can be chained, as in
`model.sample(n=100_000).calculate_metric("f1_score")`. Used as a context manager,
`with MCMetrics(...) as model:` releases the samples when the block ends.

### Cross-validation

`CVMetrics` runs a scikit-learn cross-validation and samples a posterior for each fold:

```python
from sklearn.model_selection import StratifiedKFold
from mcmetrics import CVMetrics

cv_model = CVMetrics(
    estimator=LogisticRegression(),
    cv=StratifiedKFold(n_splits=5),
    n_samples=50_000,                        # posterior samples per fold
    metrics=["sensitivity", "specificity"],
    seed=0,
)
cv_model.fit(X, y)

stats = cv_model.get_results()["sensitivity"]["Class 1"]
print(f"sensitivity: {stats['mean']:.3f} "
      f"(95% CI {stats['ci_lower']:.3f} to {stats['ci_upper']:.3f}), "
      f"SD across folds {stats['std_across_folds']:.3f}")
```

The aggregated results pool the folds' posterior samples with equal weight, so `mean`, `std` and
the interval include both the uncertainty within each fold and the variation between folds.
`std_across_folds` is the standard deviation of the fold means (NaN with a single split), and
`fold_means` and `fold_stds` hold the per-fold values. `get_fold_results(i)` returns the results
of fold `i`.

Because the pooled distribution mixes the folds' posteriors, its interval is about as wide as a
single fold's, and the prior counts once in every fold, pulling each fold's estimate as it would
on a test set of that size. To treat the out-of-fold predictions as one test set instead, pass the
predictions from scikit-learn's `cross_val_predict` to `MCMetrics`:

```python
from sklearn.model_selection import cross_val_predict

out_of_fold = cross_val_predict(LogisticRegression(), X, y, cv=StratifiedKFold(n_splits=5))
combined = MCMetrics(y_true=y, y_pred=out_of_fold, seed=0).sample(n=100_000)
```

Its interval is narrower, but it ignores the variation between the models trained on different
folds.

Any scikit-learn splitter works, including `KFold`, `ShuffleSplit`, `TimeSeriesSplit`,
`LeaveOneOut` and group splitters such as `GroupKFold`, which take
`cv_model.fit(X, y, groups=groups)`. Every fold uses the same classes (all classes in `y`, or
`labels`), so folds in which a class is missing still line up. With `LeaveOneOut` each fold has a
single test case, so the per-fold posteriors are wide.

### Large runs: memory and streaming modes

All samples stay in RAM, in one of two modes. With the default `storage_mode="auto"`, runs of up to
10 million samples use memory mode and larger runs use streaming mode. Pass
`storage_mode="memory"` or `storage_mode="streaming"` to choose.

Memory mode keeps every sample, so any metric can be calculated later. For a 2×2 matrix it needs
about 32 bytes per sample, plus 16 bytes per sample for each metric calculated. `sample()` warns
before a run that could need more than about 2 GB, which is about 5 million samples for a 2×2
matrix with every metric calculated.

Streaming mode does not store the samples. It keeps exact running moments and a fine histogram
for each metric and class, so its memory use does not grow with the number of samples and its
intervals get more precise as samples are added. Because the samples are not kept, the metrics
must be named when sampling:

```python
big = MCMetrics(cm=cm, seed=0)
big.sample(n=20_000_000, metrics=["sensitivity", "specificity"])
big.is_streaming                 # True
big.calculate_metric("recall")   # an alias of a tracked metric works
# big.calculate_metric("f1_score") raises ValueError: f1_score was not tracked
```

The thresholds are module constants:

```python
from mcmetrics import constants

constants.SAMPLE_THRESHOLD = 10_000_000          # memory or streaming in auto mode
constants.MEMORY_WARNING_BYTES = 2_000_000_000   # warn above this estimated RAM use
```

### Plotting

The plotting functions need matplotlib and return its Axes or Figure for further changes. Most
of them plot posterior samples, so the metrics they show must be calculated on a model that keeps
its samples (memory mode, up to 10 million samples):

```python
from mcmetrics import (plot_ci_width, plot_cv_folds, plot_metric_comparison,
                       plot_posterior, plot_roc_curve, plot_screening_curve)

model.calculate_metric(["sensitivity", "specificity", "f1_score"])
lr.calculate_metric("f1_score")

plot_posterior(model, "sensitivity", class_name="positive")      # histogram with interval
plot_ci_width(model, "sensitivity", class_name="positive")       # width by credible level
plot_roc_curve(model, class_name="positive")                     # posterior in ROC space
plot_screening_curve(model, class_name="positive")               # PPV against prevalence
plot_metric_comparison([model, lr], "f1_score", class_index=1)   # several models
plot_cv_folds(cv_model)                                          # per-fold intervals
```

The screening curve at the top of this page shows how positive predictive value depends on
prevalence, with its credible band, and marks the prevalence threshold (Balayla, 2020), below
which positive predictive value falls quickly.

## Metrics

Every metric is computed one-vs-rest for each class from the true positives (TP), false
positives (FP), false negatives (FN) and true negatives (TN), with P = TP + FN actual positives
and N = FP + TN actual negatives.

| Metric | Aliases | Definition |
|---|---|---|
| `accuracy` | | (TP + TN) / (P + N) |
| `sensitivity` | `recall`, `tpr`, `true_positive_rate` | TPR = TP / P |
| `specificity` | `tnr`, `true_negative_rate` | TNR = TN / N |
| `precision` | `ppv`, `positive_predictive_value` | PPV = TP / (TP + FP) |
| `negative_predictive_value` | `npv` | NPV = TN / (TN + FN) |
| `false_positive_rate` | `fpr` | FPR = FP / N |
| `false_negative_rate` | `fnr` | FNR = FN / P |
| `false_discovery_rate` | `fdr` | FDR = FP / (TP + FP) |
| `false_omission_rate` | `for` | FOR = FN / (TN + FN) |
| `f1_score` | `f1` | 2·TP / (2·TP + FP + FN) |
| `balanced_accuracy` | | (TPR + TNR) / 2 |
| `fowlkes_mallows_index` | `fm` | √(PPV · TPR) |
| `informedness` | | TPR + TNR − 1 |
| `markedness` | | PPV + NPV − 1 |
| `matthews_correlation_coefficient` | `mcc` | √(TPR · TNR · PPV · NPV) − √(FNR · FPR · FOR · FDR) |
| `cohens_kappa` | `kappa` | 2(TP·TN − FN·FP) / ((TP + FP)(FP + TN) + (TP + FN)(FN + TN)) |
| `threat_score` | `ts`, `csi`, `jaccard_index` | TP / (TP + FN + FP) |
| `positive_likelihood_ratio` | `plr` | TPR / FPR |
| `negative_likelihood_ratio` | `nlr` | FNR / TNR |
| `diagnostic_odds_ratio` | `dor` | PLR / NLR |
| `prevalence` | | P / (P + N) |
| `prevalence_threshold` | `pt` | (√(TPR · FPR) − FPR) / (TPR − FPR) |
| `screening_coefficient` | | TPR + TNR |

## How it works

The confusion matrix is treated as a multinomial sample from the population's cell
probabilities. With a Dirichlet prior (the `prior` pseudo-counts), the posterior of those
probabilities is Dirichlet(counts + prior). Each posterior draw gives a plausible confusion
matrix, each metric is computed for every draw, and the mean, standard deviation, mode and
quantiles of the results summarize the metric's posterior.

With a `hierarchy`, whole groups get random weights instead, as in a Bayesian bootstrap (Rubin,
1981). Each draw gives every group of the widest level a random weight and shares it out at random
among the groups inside it. The draw is the confusion matrix of all test cases with these weights,
plus the prior, whose pseudo-counts count as independent test cases. With 5 or more groups on the
widest level, their weights vary enough to make the interval of a mean as wide as a t interval. If
groupings cross, a test case gets the product of its weights (Owen and Eckles, 2012).

The results describe the population the test set was drawn from, so they assume:

- The test cases are a random sample from that population and independent of each other. With a
  `hierarchy`, the groups of the widest level are.
- The class proportions in the test set match the population's. Sensitivity and specificity do
  not depend on prevalence, but precision, negative predictive value and accuracy do; the
  screening curve shows how precision changes with prevalence.
- The prior is chosen deliberately. With few cases per class it shapes the results (see
  [Priors](#priors)).

### References

- Balayla, J. (2020). Prevalence threshold (φe) and the geometry of screening curves. *PLoS ONE*,
  15(10), e0240215. https://doi.org/10.1371/journal.pone.0240215
- Owen, A. B., & Eckles, D. (2012). Bootstrapping data arrays of arbitrary order. *The Annals of
  Applied Statistics*, 6(3), 895–927. https://doi.org/10.1214/12-AOAS547
- Rubin, D. B. (1981). The Bayesian bootstrap. *The Annals of Statistics*, 9(1), 130–134.
  https://doi.org/10.1214/aos/1176345338

## API summary

`MCMetrics(model_name="model", cm=None, y_true=None, y_pred=None, prior=None, class_names=None, labels=None, seed=None, hierarchy=None, method="weights")`

| Method or attribute | Description |
|---|---|
| `sample(n, metrics=None, storage_mode="auto", n_threads=None, resample=False)` | Draw posterior samples, or add to them; returns the model |
| `calculate_metric(metric, ci=None, cil=None, ciu=None)` | Summarize one or more metrics, with 95% intervals by default; returns the model |
| `get_results(metric=None)` | Results keyed by metric, class and statistic |
| `get_summary(metric, class_name=None)` | Statistics for one metric and class |
| `save(path)`, `MCMetrics.load(path)` | Save or load a model with pickle |
| `close()` | Release the samples, including the metrics' samples; results keep their summary statistics |
| `confusion_matrix`, `class_names`, `n_classes`, `n_samples`, `is_streaming` | Model state |

`Hierarchy(groups, equal_groups=False)` holds the groups of the test cases, and
`Hierarchy.crossed(first, second)` holds two groupings that cross. Pass either as `hierarchy`.

`CVMetrics(estimator, cv=None, n_samples=100_000, metrics=None, class_names=None, n_threads=None, prior=None, labels=None, seed=None)`

| Method | Description |
|---|---|
| `fit(X, y, ci=None, groups=None)` | Cross-validate and sample each fold's posterior; returns the object |
| `get_results(aggregate=True)` | Pooled results, or a list of per-fold results |
| `get_fold_results(fold)` | Results of one fold |
| `get_fold_models()` | The `MCMetrics` model of each fold |
| `summary()` | Mean, standard deviations and interval for each metric and class |

`cv=None` uses 5-fold stratified cross-validation, and `n_threads=None` uses all CPU cores but
one. The docstrings, for example `help(MCMetrics.sample)`, describe every argument.

## Upgrading from 0.1.x

Version 1.0 changed the API. The
[changelog](https://github.com/cbsither/mcmetrics/blob/main/CHANGELOG.md#upgrading-from-01x)
maps the 0.1.x methods to their replacements.

## Development

```bash
git clone https://github.com/cbsither/mcmetrics.git
cd mcmetrics
uv sync --extra dev --extra plotting   # or: pip install -e ".[dev,plotting]"
make check                             # lint, type-check and test
```

Report bugs and ask questions in [GitHub Issues](https://github.com/cbsither/mcmetrics/issues).
Pull requests are welcome; please run `make check` before opening one. The README figure is
generated by `data/figures/make_figures.py`.

## Citation

If you use MCMetrics in your research, please cite it. The citation details are in
[CITATION.cff](https://github.com/cbsither/mcmetrics/blob/main/CITATION.cff), and on GitHub the
"Cite this repository" button gives them in APA and BibTeX formats.

## License

MCMetrics is written by Charlie Sither and released under the
[MIT License](https://github.com/cbsither/mcmetrics/blob/main/LICENSE).
