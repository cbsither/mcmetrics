# Changelog

## 1.0.1 (2026-12-06)

Version 1.0 rewrites MCMetrics as a modular package. It is not backward compatible with 0.1.x;
see [Upgrading from 0.1.x](#upgrading-from-01x).

### Added

- `CVMetrics` for cross-validation with any scikit-learn splitter, including group splitters
  (`fit(X, y, groups=...)`). Aggregated results pool the folds' posterior samples.
- Streaming mode for runs too large to keep in memory: exact running moments and fine histograms
  for each metric and class, with memory use that does not grow with the number of samples.
- Multithreaded sampling. With `seed`, results are the same for any number of threads.
- `labels`, to fix the set of classes when some may be missing from the data.
- Plotting functions: `plot_posterior`, `plot_metric_comparison`, `plot_screening_curve`,
  `plot_roc_curve`, `plot_ci_width` and `plot_cv_folds` (matplotlib, optional).
- A warning before runs estimated to need more than 2 GB of memory.
- Method chaining and a context manager that releases the samples.

### Changed

- Requires Python 3.11 or later, NumPy 1.25 or later and scikit-learn 1.3 or later.
- Results are keyed by metric, class and statistic, under the canonical metric name; any alias
  works as a key.
- Calling `sample()` again adds samples; `resample=True` starts over.

### Upgrading from 0.1.x

0.1.x:

```python
mc = MCMetrics("model", 1, cm=cm)          # model_name, prior, cm, ...
mc.sample(n=100_000, include_prior=True)
mc.calculate_metric('sensitivity', averaging=None)
means = mc.calc_mean('sensitivity', ci=0.95)
ci = mc.calculate_ci('sensitivity', ci=0.95)
mc.save_class('model.pkl')
```

1.0:

```python
model = MCMetrics(cm=cm, model_name="model")
model.sample(n=100_000)
model.calculate_metric("sensitivity", ci=0.95)
stats = model.get_results("sensitivity")["sensitivity"]["Class 0"]
stats["mean"], stats["ci_lower"], stats["ci_upper"]
model.save("model.pkl")
```

- 0.1.x took a class's positives and negatives from the predicted totals (P = TP + FP,
  N = FN + TN) instead of the actual totals, so its `sensitivity` was really precision and its
  `specificity` was really negative predictive value. Metrics built on them were affected too:
  the false positive and false negative rates, the positive and negative likelihood ratios,
  balanced accuracy, informedness, the Matthews correlation coefficient, the Fowlkes-Mallows
  index, prevalence, the prevalence threshold and the screening coefficient. 1.0 uses
  P = TP + FN and N = FP + TN, so these results change. Accuracy, precision, negative predictive
  value, the false discovery and false omission rates, F1, markedness, the diagnostic odds ratio,
  Cohen's kappa and the threat score are unaffected.
- The constructor's argument order changed from `MCMetrics(model_name, prior, cm, ...)` to
  `MCMetrics(model_name, cm, y_true, y_pred, prior, class_names, labels, seed)`. Pass arguments
  by keyword.
- `calc_mean`, `calc_std`, `calc_var`, `calc_median`, `calc_mode` and `calculate_ci` are
  replaced by `calculate_metric()` followed by `get_results()`, which reports the mean, standard
  deviation, mode and credible interval.
- `include_prior` was removed: the prior is always used. Pass a small `prior` to weaken it.
- `averaging` was removed (it had no effect); metrics are reported for each class.
- `save_class()` and `load_class()` are now `save()` and `MCMetrics.load()`. Files saved by 0.1.x
  cannot be loaded.
- `fit_beta`, `generate_table` and `bayes_ppv` were removed. `plot_screening_curve` replaces the
  analysis of positive predictive value against prevalence.
