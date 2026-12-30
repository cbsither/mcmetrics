# Tutorials

Jupyter notebooks that walk through MCMetrics. Run them in order, or start with the one you need.

| Notebook | Covers |
|---|---|
| [01 Basics](01_basics.ipynb) | The confusion-matrix layout, sampling and reading results, credible intervals, what makes an interval narrower, priors, and every metric |
| [02 Evaluating scikit-learn models](02_scikit_learn.ipynb) | Credible intervals from `y_true` and `y_pred`, comparing models on one test set, and models with more than two classes |
| [03 Cross-validation](03_cross_validation.ipynb) | `CVMetrics`: pooled and per-fold results, comparing models on the same folds, and other splitters |
| [04 Screening curves and ROC plots](04_screening_and_roc.ipynb) | Predictive values and prevalence, the screening curve and prevalence threshold, and the uncertainty of an operating point |
| [05 Hierarchies](05_hierarchies.ipynb) | Test cases that belong together, such as specimens from one place: passing their groups, checking the intervals, how many groups are needed, and groupings that cross |

The notebooks use simulated data and datasets that ship with scikit-learn, so nothing is downloaded. They need the plotting extra and Jupyter:

```bash
pip install "mcmetrics[plotting]" jupyter
jupyter lab
```
