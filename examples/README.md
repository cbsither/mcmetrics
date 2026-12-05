# MCMetrics Examples

This directory contains comprehensive Jupyter notebooks demonstrating all features of MCMetrics, from basic usage to advanced cross-validation and large-scale analysis.

## Quick Start

The notebooks are organized in a logical progression from basic to advanced:

### Foundational (Start Here)

1. **[01_basic_confusion_matrix.ipynb](01_basic_confusion_matrix.ipynb)** ⭐
   - **Duration**: 5-10 minutes
   - **Topics**:
     - Working directly with confusion matrices
     - Posterior sampling and credible intervals
     - Visualizing uncertainty distributions
   - **Best for**: Understanding the core concept of Bayesian metric uncertainty

2. **[02_from_predictions.ipynb](02_from_predictions.ipynb)** ⭐
   - **Duration**: 10-15 minutes
   - **Topics**:
     - Creating confusion matrices from predictions
     - Using scikit-learn classifiers with MCMetrics
     - Comparing multiple models
     - Method chaining
   - **Best for**: Integrating MCMetrics into your ML workflow

### Customization & Configuration

3. **[03_custom_priors.ipynb](03_custom_priors.ipynb)**
   - **Duration**: 15-20 minutes
   - **Topics**:
     - Scalar priors (α = 0.5, 1.0, 5.0, etc.)
     - Array priors for domain knowledge
     - Clinical decision-making with priors
     - Skeptical vs. optimistic priors
   - **Best for**: Incorporating expert knowledge and domain beliefs

4. **[04_all_metrics.ipynb](04_all_metrics.ipynb)**
   - **Duration**: 20-25 minutes
   - **Topics**:
     - Complete reference of all 23 metrics (and their aliases)
     - Basic metrics (sensitivity, specificity, accuracy)
     - Derived metrics (F1, balanced accuracy)
     - Likelihood ratios and specialized metrics
     - Choosing metrics for your use case
   - **Best for**: Selecting appropriate metrics for your problem

5. **[05_credible_intervals.ipynb](05_credible_intervals.ipynb)**
   - **Duration**: 15-20 minutes
   - **Topics**:
     - Symmetric vs. asymmetric credible intervals
     - Custom confidence levels (80%, 90%, 95%, 99%)
     - One-sided intervals
     - Risk-adjusted CI selection
   - **Best for**: Fine-tuning uncertainty quantification

### Cross-Validation

6. **[06_cross_validation_basics.ipynb](06_cross_validation_basics.ipynb)**
   - **Duration**: 15-20 minutes
   - **Topics**:
     - CVMetrics for cross-validation
     - KFold and StratifiedKFold
     - Fold-level results and aggregation
     - Using custom priors in CV
   - **Best for**: Cross-validation workflows with uncertainty

7. **[07_advanced_cv_analysis.ipynb](07_advanced_cv_analysis.ipynb)**
   - **Duration**: 20-30 minutes
   - **Topics**:
     - Comparing multiple models
     - Fold variability and stability analysis
     - Metric trade-off visualization
     - Statistical testing (t-tests on fold means)
     - Custom CV splitters (ShuffleSplit, etc.)
   - **Best for**: Advanced model comparison and analysis

### Large-Scale Analysis

8. **[08_large_scale_sampling.ipynb](08_large_scale_sampling.ipynb)**
   - **Duration**: 15-20 minutes
   - **Topics**:
     - Two-mode operation (Storage vs. Streaming)
     - Storage mode (≤10M samples): flexible metric selection
     - Streaming mode (>10M samples): pre-specified metrics
     - Automatic mode selection and the memory use of each mode
     - Performance characteristics and benchmarks
     - Best practices for large-scale analysis
   - **Best for**: Scaling to millions or billions of samples

## Learning Paths

### Path 1: Quick Introduction (30 minutes)
Perfect for getting started immediately:
1. `01_basic_confusion_matrix.ipynb` - Understand the basics
2. `02_from_predictions.ipynb` - Use with real data

### Path 2: Practical ML Workflow (60 minutes)
For integrating MCMetrics into your projects:
1. `01_basic_confusion_matrix.ipynb` - Foundation
2. `02_from_predictions.ipynb` - Your data
3. `04_all_metrics.ipynb` - Choose metrics
4. `06_cross_validation_basics.ipynb` - CV workflow

### Path 3: Comprehensive Understanding (2-3 hours)
For mastery and advanced usage:
1. `01_basic_confusion_matrix.ipynb`
2. `02_from_predictions.ipynb`
3. `03_custom_priors.ipynb`
4. `04_all_metrics.ipynb`
5. `05_credible_intervals.ipynb`
6. `06_cross_validation_basics.ipynb`
7. `07_advanced_cv_analysis.ipynb`
8. `08_large_scale_sampling.ipynb`

### Path 4: Production Deployment (90 minutes)
For production ML systems:
1. `02_from_predictions.ipynb` - Integration
2. `06_cross_validation_basics.ipynb` - Model validation
3. `07_advanced_cv_analysis.ipynb` - Model comparison
4. `08_large_scale_sampling.ipynb` - Scaling & efficiency

## Key Concepts

### Bayesian Metric Uncertainty Quantification
MCMetrics uses Dirichlet posterior sampling from confusion matrices to generate posterior distributions of classification metrics. This provides:
- **Credible intervals** (Bayesian confidence intervals)
- **Uncertainty quantification** for all metrics
- **Comparable metrics** (all from the same posterior samples)

### Two-Mode Operation
- **Storage Mode (≤10M samples)**: Keep every sample in RAM, calculate any metrics
- **Streaming Mode (>10M samples)**: Online computation in fixed memory, specify metrics upfront

### Priors
- **Default (α=1)**: One pseudo-count per cell (flat over the cell probabilities)
- **Larger scalars (α>1)**: Pull estimates toward equal cell probabilities, so the observed data weigh less; smaller values (α<1) let the data weigh more
- **Array priors**: Domain-specific beliefs about confusion matrix entries

## Example Workflows

### Quick Metric Estimation
```python
from mcmetrics import MCMetrics
import numpy as np

# From confusion matrix
cm = np.array([[150, 30], [25, 195]])
model = MCMetrics(cm=cm)
model.sample(n=100_000)
model.calculate_metric(['sensitivity', 'specificity'])
print(model.summary())
```

### Model Comparison with CV
```python
from mcmetrics import CVMetrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

cv_model = CVMetrics(
    estimator=LogisticRegression(),
    cv=StratifiedKFold(n_splits=5),
    n_samples=100_000,
    metrics=['accuracy', 'f1_score', 'sensitivity']
)
cv_model.fit(X, y)
summary = cv_model.summary()
```

### Large-Scale Analysis
```python
# For samples > 10M, specify metrics upfront
model = MCMetrics(cm=cm)
model.sample(
    n=100_000_000,  # 100M samples
    metrics=['accuracy', 'sensitivity', 'specificity']
)
model.calculate_metric(['accuracy', 'sensitivity', 'specificity'])
```

## Running the Notebooks

### Prerequisites
```bash
pip install jupyter numpy scikit-learn matplotlib pandas scipy
```

### Start Jupyter
```bash
cd /path/to/mcmetrics/examples
jupyter notebook
```

Then open any notebook and run cells sequentially.

### Troubleshooting

**"ModuleNotFoundError: No module named 'mcmetrics'"**
- Install MCMetrics in development mode from the repo root:
  ```bash
  pip install -e ..
  ```

**"ModuleNotFoundError: No module named 'pandas'" (or 'scipy')**
- Only notebooks 04 and 07 need pandas, and 07 needs scipy:
  ```bash
  pip install pandas scipy
  ```

**Memory issues with large samples**
- Use streaming mode (`storage_mode='streaming'` with `metrics=[...]`); its memory use does not grow with the number of samples
- Reduce sample size for exploration
- Use fewer metrics

## Additional Resources

- **MCMetrics Documentation**: See `../README.md` for API reference
- **API Reference**: See docstrings in `../mcmetrics/`
- **Unit Tests**: See `../tests/` for usage examples

## Notebook Features

All notebooks include:
- ✅ Clear explanations and comments
- ✅ Executable code examples
- ✅ Visualizations (plots, tables)
- ✅ Key takeaways and summary
- ✅ Links to related notebooks
- ✅ Best practices and recommendations

## Contributing

Found an issue or want to add a notebook?
- File an issue on GitHub
- Submit a pull request with improvements
- Suggest new topics for additional notebooks

## License

These examples are part of MCMetrics and follow the same license.
