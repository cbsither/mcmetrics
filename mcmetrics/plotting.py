"""Plotting functions for MCMetrics.

This module provides visualization tools for Bayesian metric analysis,
including posterior distributions, screening curves, ROC curves, and
cross-validation fold comparisons.

Requires matplotlib (optional dependency). Install with:
    pip install mcmetrics[plotting]
"""

import warnings
from typing import Any

import numpy as np

from mcmetrics import utils
from mcmetrics.metrics import MetricsCalculator

__all__ = [
    'plot_screening_curve',
    'plot_posterior',
    'plot_metric_comparison',
    'plot_cv_folds',
    'plot_roc_curve',
    'plot_ci_width',
]


# =========================================================================
# Private helpers
# =========================================================================

def _import_plt():
    """Lazy-import matplotlib.pyplot with a clear error message."""
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install with: pip install mcmetrics[plotting]"
        ) from None


def _bayes_ppv(sensitivity: Any,
               specificity: Any,
               prevalence: Any) -> np.ndarray:
    """Calculate PPV as a function of prevalence using Bayes' theorem.

    PPV(phi) = (sens * phi) / (sens * phi + (1 - spec) * (1 - phi))

    Inputs broadcast against each other, so arrays of posterior samples
    (shape (n, 1)) and a prevalence grid (shape (m,)) give an (n, m) array.

    Args:
        sensitivity: Sensitivity (true positive rate).
        specificity: Specificity (true negative rate).
        prevalence: Prevalence value(s) in [0, 1].

    Returns:
        Array of PPV values.
    """
    sensitivity = np.asarray(sensitivity, dtype=float)
    specificity = np.asarray(specificity, dtype=float)
    prevalence = np.asarray(prevalence, dtype=float)
    numerator = sensitivity * prevalence
    denominator = numerator + (1 - specificity) * (1 - prevalence)
    with np.errstate(divide='ignore', invalid='ignore'):
        ppv = np.where(denominator > 0, numerator / denominator, 0.0)
    return ppv


def _bayes_ppv_slope(sensitivity: Any,
                     specificity: Any,
                     prevalence: Any) -> np.ndarray:
    """Derivative of PPV with respect to prevalence.

    d PPV / d phi = sens * (1 - spec) / (sens * phi + (1 - spec) * (1 - phi))^2
    """
    sensitivity = np.asarray(sensitivity, dtype=float)
    fpr = 1 - np.asarray(specificity, dtype=float)
    prevalence = np.asarray(prevalence, dtype=float)
    denominator = (sensitivity * prevalence + fpr * (1 - prevalence)) ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(denominator > 0, sensitivity * fpr / denominator, 0.0)


def _prevalence_threshold(sensitivity: Any,
                          specificity: Any) -> Any:
    """Calculate prevalence threshold from sensitivity and specificity.

    From Balayla (2020): phi_e = (sqrt(sens*(1-spec)) + spec - 1) / (sens + spec - 1)

    Args:
        sensitivity: Sensitivity (true positive rate), scalar or array.
        specificity: Specificity (true negative rate), scalar or array.

    Returns:
        Prevalence threshold (float for scalar input, else array); NaN where
        degenerate (sens + spec = 1).
    """
    sens = np.asarray(sensitivity, dtype=float)
    spec = np.asarray(specificity, dtype=float)
    denominator = sens + spec - 1
    with np.errstate(divide='ignore', invalid='ignore'):
        numerator = np.sqrt(sens * (1 - spec)) + spec - 1
        threshold = np.where(denominator != 0, numerator / denominator, np.nan)
    return float(threshold) if threshold.ndim == 0 else threshold


def _ci_label(ci: float) -> str:
    """Format a credible level as a percentage, e.g. 0.95 -> '95%', 0.975 -> '97.5%'."""
    return f"{ci * 100:.10g}%"


def _quantiles(samples: np.ndarray, levels: Any) -> list[float]:
    """Quantiles of samples that may contain inf or NaN (NaN left out)."""
    samples = np.asarray(samples, dtype=float)
    samples = samples[~np.isnan(samples)]
    finite = samples[np.isfinite(samples)]
    return utils.quantiles_with_inf(
        finite,
        int(np.count_nonzero(samples == np.inf)),
        int(np.count_nonzero(samples == -np.inf)),
        list(levels),
    )


def _histogram_range(samples: np.ndarray) -> tuple[float, float]:
    """Range for a histogram of finite samples.

    The full range, unless it is astronomically wide compared with the bulk
    of the samples (extreme tails of a ratio): then the central 99.8%.
    """
    lo, hi = float(np.min(samples)), float(np.max(samples))
    q_lo, q_hi = (float(v) for v in np.quantile(samples, [0.001, 0.999]))
    with np.errstate(over='ignore'):
        span = hi - lo
    if not np.isfinite(span) or span > 1e6 * max(q_hi - q_lo, np.finfo(float).tiny):
        return q_lo, q_hi
    return lo, hi


def _draw_histogram(ax: Any, samples: np.ndarray, bins: int, **style: Any) -> tuple[float, float]:
    """Histogram of finite samples; returns the x-range it covers.

    Positive samples spanning more than four orders of magnitude (heavy-tailed
    ratios) are drawn on a log x-axis over their central 99.8%.
    """
    lo, hi = float(np.min(samples)), float(np.max(samples))
    with np.errstate(over='ignore', divide='ignore'):
        wide = lo > 0 and hi / lo > 1e4
    if wide:
        q_lo, q_hi = (float(v) for v in np.quantile(samples, [0.001, 0.999]))
        if q_hi > q_lo:
            ax.hist(samples, bins=np.geomspace(q_lo, q_hi, bins + 1), **style)
            ax.set_xscale('log')
            return q_lo, q_hi
    hist_range = _histogram_range(samples)
    ax.hist(samples, bins=bins, range=hist_range, **style)
    return hist_range


def _require_metric(model: Any, metric_name: str) -> None:
    """Validate that a metric has been calculated on the model.

    Any alias counts (e.g., 'recall' satisfies a requirement for
    'sensitivity').

    Args:
        model: MCMetrics instance.
        metric_name: Metric name to check.

    Raises:
        ValueError: If the metric has not been calculated.
    """
    calculator = getattr(model, 'calculator', None)
    if calculator is None or metric_name not in calculator.results:
        raise ValueError(
            f"'{metric_name}' must be calculated before plotting. "
            f"Call model.calculate_metric('{metric_name}') first."
        )


def _get_metric_data(model: Any, metric_name: str) -> dict[str, Any]:
    """Retrieve per-class data for a metric, resolving aliases.

    Args:
        model: MCMetrics instance.
        metric_name: Canonical or alias metric name.

    Returns:
        The per-class statistics dictionary {class_name: {stat: value}}.
    """
    results = model.calculator.results
    if metric_name not in results:
        raise ValueError(f"Metric '{metric_name}' not found in results.")
    data: dict[str, Any] = results[metric_name]
    return data


def _resolve_class_name(model: Any,
                        class_name: str | None,
                        class_index: int) -> str:
    """Resolve class_name from class_index if needed, and check it exists."""
    names = [str(name) for name in model.class_names]
    if class_name is None:
        if not -len(names) <= class_index < len(names):
            raise IndexError(
                f"class_index {class_index} out of range for {len(names)} classes"
            )
        return names[class_index]
    if class_name not in names:
        raise ValueError(f"Class '{class_name}' not found. Classes: {names}")
    return class_name


# =========================================================================
# plot_screening_curve
# =========================================================================

def plot_screening_curve(
        model: Any,
        class_name: str | None = None,
        class_index: int = 0,
        ci: float = 0.95,
        n_points: int = 1000,
        n_posterior_samples: int = 2000,
        show_tangent: bool = True,
        show_diagonal: bool = False,
        show_ci: bool = True,
        show_phi_ci: bool = True,
        figsize: tuple[float, float] | None = None,
        ax: Any | None = None,
        title: str | None = None) -> Any:
    """Plot a screening curve (PPV vs. prevalence) with credible intervals.

    The screening curve shows how positive predictive value (PPV) changes
    as a function of disease/condition prevalence, based on the posterior
    distributions of sensitivity and specificity from an MCMetrics model.

    CI bands are derived from the **joint posterior**: for each posterior
    sample of (sensitivity, specificity) the full PPV-vs-prevalence curve
    is computed, and pointwise quantiles across all curves form the band.
    This preserves the correlation structure between sensitivity and
    specificity.

    Requires sensitivity and specificity to be calculated on the model
    first (non-streaming mode — posterior samples must be available).

    Reference:
        Balayla, J. (2020). Prevalence threshold (phi_e) and the geometry
        of screening curves. PLoS ONE, 15(10), e0240215.

    Args:
        model: A fitted MCMetrics instance with sensitivity and specificity
            calculated.
        class_name: Class to plot (e.g., 'Positive'). If None, uses
            class_index.
        class_index: Class index when class_name is None (default: 0).
        ci: Credible interval level for CI bands (default: 0.95).
        n_points: Number of prevalence points on x-axis (default: 1000).
        n_posterior_samples: Number of posterior draws used for the CI
            band computation (default: 2000).  A subsample is taken when
            the full posterior is larger, for performance.
        show_tangent: Show tangent line at prevalence threshold
            (default: True).
        show_diagonal: Show dotted diagonal line (default: False).
        show_ci: Show credible interval bands (default: True).
        show_phi_ci: Show shaded vertical band for the prevalence
            threshold credible interval (default: True).  Only shown
            when ``show_tangent`` is also True.
        figsize: Figure size as (width, height). Default: (10, 8).
        ax: Existing matplotlib Axes to plot on. If None, creates a new
            figure.
        title: Custom plot title. If None, auto-generates one.

    Returns:
        matplotlib Axes object for further customization.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If sensitivity or specificity have not been calculated,
            or if posterior samples are unavailable (streaming mode).

    Example:
        >>> from mcmetrics import MCMetrics, plot_screening_curve
        >>> model = MCMetrics(cm=confusion_matrix)
        >>> model.sample(n=100_000)
        >>> model.calculate_metric(['sensitivity', 'specificity'])
        >>> ax = plot_screening_curve(model)
    """
    plt = _import_plt()

    # --- Validate model and extract joint posterior samples ---
    _require_metric(model, 'sensitivity')
    _require_metric(model, 'specificity')

    class_name = _resolve_class_name(model, class_name, class_index)

    sens_data = _get_metric_data(model, 'sensitivity')
    spec_data = _get_metric_data(model, 'specificity')

    sens_stats = sens_data[class_name]
    spec_stats = spec_data[class_name]

    if 'samples' not in sens_stats or 'samples' not in spec_stats:
        raise ValueError(
            "Posterior samples not available (streaming mode). "
            "plot_screening_curve requires non-streaming storage so that "
            "joint posterior CI bands can be computed."
        )

    sens_samples = sens_stats['samples']
    spec_samples = spec_stats['samples']

    # Subsample for performance
    n_sub = min(n_posterior_samples, len(sens_samples))
    if n_sub < len(sens_samples):
        idx = np.random.default_rng(0).choice(
            len(sens_samples), n_sub, replace=False
        )
        sens_sub = sens_samples[idx]
        spec_sub = spec_samples[idx]
    else:
        sens_sub = sens_samples
        spec_sub = spec_samples

    # --- Compute joint posterior PPV curves ---
    phi = np.linspace(0, 1, n_points)  # shape (n_points,)

    # (n_sub, 1) against (n_points,) -> (n_sub, n_points)
    ppv_all = _bayes_ppv(sens_sub[:, np.newaxis], spec_sub[:, np.newaxis], phi)

    # Posterior mean and CI from joint samples
    ppv_mean = np.mean(ppv_all, axis=0)
    alpha_tail = (1 - ci) / 2
    ppv_ci_lower = np.quantile(ppv_all, alpha_tail, axis=0)
    ppv_ci_upper = np.quantile(ppv_all, 1 - alpha_tail, axis=0)

    # --- Prevalence threshold from posterior ---
    phi_e_all = _prevalence_threshold(sens_sub, spec_sub)
    phi_e_finite = phi_e_all[np.isfinite(phi_e_all)]
    if len(phi_e_finite) > 0:
        phi_e = float(np.median(phi_e_finite))
        phi_e_ci_lower = float(np.quantile(phi_e_finite, alpha_tail))
        phi_e_ci_upper = float(np.quantile(phi_e_finite, 1 - alpha_tail))
    else:
        phi_e = np.nan
        phi_e_ci_lower = np.nan
        phi_e_ci_upper = np.nan

    if np.isnan(phi_e):
        warnings.warn(
            "Prevalence threshold is undefined (sensitivity + specificity = 1). "
            "Tangent line and threshold marker will not be shown.",
            stacklevel=2
        )

    # Point on the plotted (posterior mean) curve at the median phi_e
    rho_e = (float(np.mean(_bayes_ppv(sens_sub, spec_sub, phi_e)))
             if not np.isnan(phi_e) else np.nan)

    # Tangent to the plotted (posterior mean) curve at that point
    tangent_phi = None
    tangent_rho = None
    if show_tangent and not np.isnan(phi_e):
        slope_val = float(np.mean(_bayes_ppv_slope(sens_sub, spec_sub, phi_e)))
        tangent_phi = phi
        tangent_rho = rho_e + slope_val * (phi - phi_e)
        tangent_rho = np.where(
            (tangent_rho < 0) | (tangent_rho > 1), np.nan, tangent_rho
        )

    # --- Plot ---
    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (10, 8))

    if show_ci:
        ax.fill_between(
            phi, ppv_ci_lower, ppv_ci_upper,
            color='grey', alpha=0.3,
            label=f'{_ci_label(ci)} CI (joint posterior)'
        )
        ax.plot(phi, ppv_ci_lower, color='black', linewidth=1)
        ax.plot(phi, ppv_ci_upper, color='black', linewidth=1)

    ax.plot(phi, ppv_mean, color='red', linewidth=2, label='PPV | Prevalence')

    if tangent_phi is not None:
        ax.plot(
            tangent_phi, tangent_rho,
            color='blue', alpha=0.5, linestyle='-.',
            linewidth=1.5, label=r'Tangent at $\phi_e$'
        )

    if not np.isnan(phi_e):
        ax.axvline(
            phi_e, color='red', linewidth=1.5, linestyle=':',
            label=r'$\phi_e$ (Prev. Threshold)'
        )
        ax.plot(phi_e, rho_e, 'ro', markersize=8)

        # Shaded vertical CI band for prevalence threshold
        if show_phi_ci and not np.isnan(phi_e_ci_lower):
            ax.axvspan(
                phi_e_ci_lower, phi_e_ci_upper,
                color='red', alpha=0.08,
                label=rf'{_ci_label(ci)} CI $\phi_e$'
            )

        text_x = phi_e + 0.03 if np.mean(ppv_mean) > 0.5 else phi_e - 0.03
        text_y = rho_e - 0.05 if np.mean(ppv_mean) > 0.5 else rho_e + 0.04
        ha = 'left' if np.mean(ppv_mean) > 0.5 else 'right'
        va = 'top' if np.mean(ppv_mean) > 0.5 else 'bottom'
        ax.text(
            text_x, text_y, rf'$\phi_e = {phi_e:.3f}$',
            fontsize=12, color='black',
            bbox=dict(facecolor='white', alpha=0.9), ha=ha, va=va
        )

    if show_diagonal:
        ax.plot([0, 1], [0, 1], 'k--', label='0.5 Slope')

    ax.set_xlabel(r'Prevalence $\phi$', fontsize=12)
    ax.set_ylabel(r'$\rho(\phi)$ (PPV)', fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    if np.mean(ppv_mean) > 0.5:
        ax.legend(loc='lower right', fontsize=10)
    else:
        ax.legend(loc='upper left', fontsize=10)

    if title is not None:
        ax.set_title(title, fontsize=14)
    else:
        ax.set_title(
            f'Screening Curve \u2014 {model.model_name} ({class_name})',
            fontsize=14
        )

    return ax


# =========================================================================
# plot_posterior
# =========================================================================

def plot_posterior(
        model: Any,
        metric: str,
        class_name: str | None = None,
        class_index: int = 0,
        bins: int = 50,
        show_ci: bool = True,
        show_mean: bool = True,
        color: str = 'steelblue',
        figsize: tuple[float, float] | None = None,
        ax: Any | None = None,
        title: str | None = None) -> Any:
    """Plot the posterior distribution of a metric as a histogram.

    Displays the distribution of posterior samples for a single metric
    and class, with optional mean line and credible interval shading.
    Positive samples spanning more than four orders of magnitude (heavy-tailed
    ratios) are shown on a log x-axis.

    Requires the metric to have been calculated with samples available
    (non-streaming mode).

    Args:
        model: A fitted MCMetrics instance with the metric calculated.
        metric: Metric name to plot (e.g., 'sensitivity').
        class_name: Class to plot. If None, uses class_index.
        class_index: Class index when class_name is None (default: 0).
        bins: Number of histogram bins (default: 50).
        show_ci: Shade the credible interval region (default: True).
        show_mean: Show vertical mean line (default: True).
        color: Histogram color (default: 'steelblue').
        figsize: Figure size as (width, height). Default: (8, 5).
        ax: Existing matplotlib Axes to plot on. If None, creates a new
            figure.
        title: Custom plot title. If None, auto-generates one.

    Returns:
        matplotlib Axes object.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If the metric has not been calculated or samples are
            not available (streaming mode).

    Example:
        >>> model = MCMetrics(cm=cm)
        >>> model.sample(n=100_000)
        >>> model.calculate_metric('sensitivity')
        >>> ax = plot_posterior(model, 'sensitivity')
    """
    plt = _import_plt()

    _require_metric(model, metric)
    class_name = _resolve_class_name(model, class_name, class_index)
    data = _get_metric_data(model, metric)
    stats = data[class_name]

    if 'samples' not in stats:
        raise ValueError(
            "Posterior samples not available (streaming mode). "
            "plot_posterior requires non-streaming storage."
        )

    samples = np.asarray(stats['samples'], dtype=float)
    samples = samples[np.isfinite(samples)]

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (8, 5))

    hist_range = _draw_histogram(ax, samples, bins, alpha=0.7, color=color, edgecolor='black')

    # Infinite values (possible for likelihood ratios) cannot be drawn.
    if show_mean and np.isfinite(stats['mean']):
        ax.axvline(
            stats['mean'], color='red', linestyle='--', linewidth=2,
            label=f"Mean: {stats['mean']:.4f}"
        )

    if show_ci:
        for bound in (stats['ci_lower'], stats['ci_upper']):
            if np.isfinite(bound):
                ax.axvline(bound, color='green', linestyle=':', linewidth=2)
        ax.axvspan(
            stats['ci_lower'] if np.isfinite(stats['ci_lower']) else hist_range[0],
            stats['ci_upper'] if np.isfinite(stats['ci_upper']) else hist_range[1],
            alpha=0.15, color='green',
            label=f"CI: [{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}]"
        )

    ax.set_xlabel('Metric Value', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    if show_mean or show_ci:
        ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    display_metric = metric.replace('_', ' ').title()
    if title is not None:
        ax.set_title(title, fontsize=13)
    else:
        ax.set_title(
            f'{display_metric} \u2014 {class_name}', fontsize=13
        )

    return ax


# =========================================================================
# plot_metric_comparison
# =========================================================================

def plot_metric_comparison(
        models: Any | list[Any],
        metrics: str | list[str],
        class_name: str | None = None,
        class_index: int = 0,
        bins: int = 50,
        figsize: tuple[float, float] | None = None,
        title: str | None = None) -> Any:
    """Plot side-by-side posterior histograms for multiple metrics or models.

    Positive samples spanning more than four orders of magnitude (heavy-tailed
    ratios) are shown on a log x-axis.

    Supports two usage patterns:
    - Single model, multiple metrics: one subplot per metric.
    - Multiple models, single metric: one subplot per model.
    - Multiple models, multiple metrics: grid of subplots.

    Args:
        models: Single MCMetrics instance or list of instances.
        metrics: Single metric name or list of metric names.
        class_name: Class to plot. If None, uses class_index.
        class_index: Class index when class_name is None (default: 0).
        bins: Number of histogram bins (default: 50).
        figsize: Figure size. Default: auto-calculated.
        title: Overall figure title (optional).

    Returns:
        matplotlib Figure object.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If metrics not calculated or samples unavailable.

    Example:
        >>> # Compare metrics for one model
        >>> fig = plot_metric_comparison(model, ['sensitivity', 'specificity'])
        >>>
        >>> # Compare models for one metric
        >>> fig = plot_metric_comparison([model_a, model_b], 'f1_score')
    """
    plt = _import_plt()

    # Normalize inputs to lists
    models = list(models) if isinstance(models, (list, tuple)) else [models]
    if isinstance(metrics, str):
        metrics = [metrics]

    n_models = len(models)
    n_metrics = len(metrics)

    # Determine grid layout
    n_cols = n_metrics
    n_rows = n_models
    fig_w = 5 * n_cols
    fig_h = 4 * n_rows
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize or (fig_w, fig_h),
        squeeze=False
    )

    colors = plt.cm.Set2(np.linspace(0, 1, max(n_models, n_metrics)))

    for row, model in enumerate(models):
        cls = _resolve_class_name(model, class_name, class_index)

        for col, metric in enumerate(metrics):
            ax = axes[row, col]

            _require_metric(model, metric)
            data = _get_metric_data(model, metric)
            stats = data[cls]

            if 'samples' not in stats:
                raise ValueError(
                    f"Posterior samples not available for "
                    f"'{model.model_name}' / '{metric}' (streaming mode)."
                )

            samples = np.asarray(stats['samples'], dtype=float)
            samples = samples[np.isfinite(samples)]
            color = colors[col] if n_models == 1 else colors[row]

            _draw_histogram(ax, samples, bins, alpha=0.7, color=color, edgecolor='black')
            if np.isfinite(stats['mean']):
                ax.axvline(
                    stats['mean'], color='red',
                    linestyle='--', linewidth=2,
                    label=f"Mean: {stats['mean']:.4f}"
                )
            for bound in (stats['ci_lower'], stats['ci_upper']):
                if np.isfinite(bound):
                    ax.axvline(bound, color='green', linestyle=':', linewidth=2)

            display_metric = metric.replace('_', ' ').title()
            if n_models > 1:
                ax.set_title(
                    f'{model.model_name} \u2014 {display_metric}', fontsize=11
                )
            else:
                ax.set_title(f'{display_metric} \u2014 {cls}', fontsize=11)

            ax.set_xlabel('Metric Value', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    if title is not None:
        fig.suptitle(title, fontsize=14, y=1.02)

    fig.tight_layout()
    return fig


# =========================================================================
# plot_cv_folds
# =========================================================================

def plot_cv_folds(
        cv_model: Any,
        metrics: list[str] | None = None,
        figsize: tuple[float, float] | None = None,
        title: str | None = None) -> Any:
    """Plot cross-validation fold results with credible intervals.

    For each metric, shows per-fold, per-class mean values as points with
    error bars representing the credible interval from each fold's
    posterior distribution.

    Args:
        cv_model: A fitted CVMetrics instance.
        metrics: Metrics to plot. If None, plots first 3 calculated metrics.
        figsize: Figure size. Default: (5 * n_metrics, 6).
        title: Overall figure title (optional).

    Returns:
        matplotlib Figure object.

    Raises:
        ImportError: If matplotlib is not installed.
        RuntimeError: If CVMetrics has not been fitted.

    Example:
        >>> cv = CVMetrics(estimator=clf, cv=StratifiedKFold(5),
        ...                n_samples=50_000, metrics=['sensitivity', 'specificity'])
        >>> cv.fit(X, y)
        >>> fig = plot_cv_folds(cv)
    """
    plt = _import_plt()

    if not cv_model._is_fitted:
        raise RuntimeError("CVMetrics must be fitted first. Call cv.fit(X, y).")

    fold_results = cv_model.get_results(aggregate=False)
    n_folds = len(fold_results)

    # Determine which metrics to plot (any alias of a calculated metric works)
    available_metrics = list(fold_results[0]['metrics'].keys())
    if metrics is None:
        metrics = available_metrics[:3]
    else:
        metrics = utils.validate_metrics_list(metrics)
        unknown = [m for m in metrics if m not in MetricsCalculator.METRIC_ALIASES]
        if unknown:
            raise ValueError(
                f"Unknown metric(s): {unknown}. "
                f"Available metrics: {MetricsCalculator.available_metrics()}"
            )
        missing = [m for m in metrics if m not in fold_results[0]['metrics']]
        if missing:
            raise ValueError(
                f"Metric(s) {missing} were not calculated by this CVMetrics. "
                f"Calculated metrics: {available_metrics}"
            )

    n_metrics = len(metrics)
    class_names = list(fold_results[0]['metrics'][metrics[0]].keys())
    n_classes = len(class_names)

    fig, axes = plt.subplots(
        1, n_metrics,
        figsize=figsize or (5 * n_metrics, 6),
        squeeze=False
    )

    colors = plt.cm.Set2(np.linspace(0, 1, n_classes))

    for col, metric in enumerate(metrics):
        ax = axes[0, col]
        x_pos = 0.0

        for fold_idx in range(n_folds):
            fold_data = fold_results[fold_idx]['metrics'][metric]

            for class_idx, cls in enumerate(class_names):
                stats = fold_data[cls]
                # An infinite posterior mean cannot be drawn, and the mean of
                # a heavy-tailed posterior can lie outside its interval.
                mean = float(stats['mean']) if np.isfinite(stats['mean']) else np.nan
                err_low = max(mean - stats['ci_lower'], 0.0)
                err_high = max(stats['ci_upper'] - mean, 0.0)

                ax.errorbar(
                    x_pos, mean,
                    yerr=[[err_low], [err_high]],
                    fmt='o', markersize=8,
                    color=colors[class_idx],
                    capsize=5, capthick=2, linewidth=2,
                    label=cls if fold_idx == 0 else "",
                    alpha=0.8
                )
                x_pos += 1
            x_pos += 0.5  # gap between folds

        # X-axis tick labels
        tick_positions = []
        tick_labels = []
        pos = 0.0
        for fold_idx in range(n_folds):
            mid = pos + (n_classes - 1) / 2
            tick_positions.append(mid)
            tick_labels.append(f'Fold {fold_idx}')
            pos += n_classes + 0.5

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels)
        ax.set_ylabel('Score', fontsize=11)
        ax.set_title(metric.replace('_', ' ').title(), fontsize=12)
        ax.margins(y=0.05)
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(loc='lower right', fontsize=9)

    if title is not None:
        fig.suptitle(title, fontsize=14, y=1.02)

    fig.tight_layout()
    return fig


# =========================================================================
# plot_roc_curve
# =========================================================================

def plot_roc_curve(
        model: Any,
        class_name: str | None = None,
        class_index: int = 0,
        ci: float = 0.95,
        show_ci: bool = True,
        show_diagonal: bool = True,
        n_samples: int | None = None,
        figsize: tuple[float, float] | None = None,
        ax: Any | None = None,
        title: str | None = None) -> Any:
    """Plot a Bayesian ROC curve with credible region from posterior samples.

    Generates an ROC scatter/density plot using the posterior samples of
    sensitivity and specificity.  Each posterior sample yields one
    (FPR, TPR) point, forming a cloud that shows the uncertainty region.

    The credible region is a **confidence ellipse** derived from the
    joint covariance of the (FPR, TPR) posterior samples, preserving
    the correlation structure between sensitivity and specificity.

    Requires sensitivity and specificity to be calculated with samples
    available (non-streaming mode).

    Args:
        model: A fitted MCMetrics instance with sensitivity and specificity
            calculated.
        class_name: Class to plot. If None, uses class_index.
        class_index: Class index when class_name is None (default: 0).
        ci: Credible interval level for the confidence ellipse
            (default: 0.95).
        show_ci: Show the credible region as a confidence ellipse from
            the joint (FPR, TPR) posterior (default: True).
        show_diagonal: Show the random-classifier diagonal (default: True).
        n_samples: Number of posterior samples to plot. If None, uses all
            (capped at 5000 for readability).
        figsize: Figure size as (width, height). Default: (7, 7).
        ax: Existing matplotlib Axes to plot on. If None, creates a new
            figure.
        title: Custom plot title. If None, auto-generates one.

    Returns:
        matplotlib Axes object.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If required metrics are not calculated or samples
            unavailable.

    Example:
        >>> model = MCMetrics(cm=cm)
        >>> model.sample(n=100_000)
        >>> model.calculate_metric(['sensitivity', 'specificity'])
        >>> ax = plot_roc_curve(model)
    """
    plt = _import_plt()
    from matplotlib.patches import Ellipse

    _require_metric(model, 'sensitivity')
    _require_metric(model, 'specificity')

    class_name = _resolve_class_name(model, class_name, class_index)

    sens_data = _get_metric_data(model, 'sensitivity')
    spec_data = _get_metric_data(model, 'specificity')
    sens_stats = sens_data[class_name]
    spec_stats = spec_data[class_name]

    if 'samples' not in sens_stats or 'samples' not in spec_stats:
        raise ValueError(
            "Posterior samples not available (streaming mode). "
            "plot_roc_curve requires non-streaming storage."
        )

    tpr_samples = sens_stats['samples']
    fpr_samples = 1.0 - spec_stats['samples']

    # Cap samples for readability
    max_plot = n_samples or min(5000, len(tpr_samples))
    if len(tpr_samples) > max_plot:
        idx = np.random.default_rng(0).choice(
            len(tpr_samples), max_plot, replace=False
        )
        tpr_plot = tpr_samples[idx]
        fpr_plot = fpr_samples[idx]
    else:
        tpr_plot = tpr_samples
        fpr_plot = fpr_samples

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (7, 7))

    # Scatter posterior samples
    ax.scatter(
        fpr_plot, tpr_plot,
        alpha=0.15, s=8, color='steelblue',
        label='Posterior samples', rasterized=True
    )

    # Mean operating point
    fpr_mean = float(np.mean(fpr_samples))
    tpr_mean = float(np.mean(tpr_samples))
    ax.plot(
        fpr_mean, tpr_mean, 'ro', markersize=10, zorder=5,
        label=f'Mean ({fpr_mean:.3f}, {tpr_mean:.3f})'
    )

    # Joint posterior confidence ellipse
    if show_ci:
        cov = np.cov(fpr_samples, tpr_samples)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # Skip if covariance is degenerate (perfect or near-perfect
        # classifier where variance collapses to zero)
        if np.all(eigenvalues > 1e-20):
            # Chi-squared quantile for 2 DOF: -2 * ln(1 - ci)
            chi2_scale = -2.0 * np.log(1.0 - ci)

            # Ellipse axes = 2 * sqrt(chi2_scale * eigenvalue)
            width = 2.0 * np.sqrt(chi2_scale * eigenvalues[0])
            height = 2.0 * np.sqrt(chi2_scale * eigenvalues[1])

            # Rotation angle from first eigenvector
            angle = np.degrees(
                np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
            )

            ellipse = Ellipse(
                xy=(fpr_mean, tpr_mean),
                width=width, height=height,
                angle=angle,
                linewidth=2, edgecolor='red', facecolor='red',
                alpha=0.1, linestyle='--',
                label=f'{_ci_label(ci)} CI (joint posterior)',
            )
            ax.add_patch(ellipse)
        else:
            warnings.warn(
                "Covariance of (FPR, TPR) is near-degenerate; "
                "confidence ellipse not drawn.",
                stacklevel=2
            )

    if show_diagonal:
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random classifier')

    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=9)

    if title is not None:
        ax.set_title(title, fontsize=14)
    else:
        ax.set_title(
            f'Bayesian ROC \u2014 {model.model_name} ({class_name})',
            fontsize=14
        )

    return ax


# =========================================================================
# plot_ci_width
# =========================================================================

def plot_ci_width(
        model: Any,
        metric: str,
        class_name: str | None = None,
        class_index: int = 0,
        ci_range: np.ndarray | None = None,
        figsize: tuple[float, float] | None = None,
        ax: Any | None = None,
        title: str | None = None) -> Any:
    """Plot how credible interval width varies with confidence level.

    Computes the CI width at multiple confidence levels from the stored
    posterior samples, showing the trade-off between confidence and
    precision.

    Requires the metric to have been calculated with samples available
    (non-streaming mode).

    Args:
        model: A fitted MCMetrics instance with the metric calculated.
        metric: Metric name to analyze (e.g., 'sensitivity').
        class_name: Class to analyze. If None, uses class_index.
        class_index: Class index when class_name is None (default: 0).
        ci_range: Array of confidence levels to evaluate. Default:
            20 points from 0.50 to 0.99.
        figsize: Figure size as (width, height). Default: (8, 5).
        ax: Existing matplotlib Axes to plot on. If None, creates a new
            figure.
        title: Custom plot title. If None, auto-generates one.

    Returns:
        matplotlib Axes object.

    Raises:
        ImportError: If matplotlib is not installed.
        ValueError: If metric not calculated or samples unavailable.

    Example:
        >>> model = MCMetrics(cm=cm)
        >>> model.sample(n=100_000)
        >>> model.calculate_metric('sensitivity')
        >>> ax = plot_ci_width(model, 'sensitivity')
    """
    plt = _import_plt()

    _require_metric(model, metric)
    class_name = _resolve_class_name(model, class_name, class_index)
    data = _get_metric_data(model, metric)
    stats = data[class_name]

    if 'samples' not in stats:
        raise ValueError(
            "Posterior samples not available (streaming mode). "
            "plot_ci_width requires non-streaming storage."
        )

    samples = stats['samples']

    if ci_range is None:
        ci_range = np.linspace(0.50, 0.99, 20)
    ci_range = np.asarray(ci_range, dtype=float)
    if ci_range.ndim != 1 or ci_range.size == 0 or np.any((ci_range <= 0) | (ci_range >= 1)):
        raise ValueError("ci_range must be a 1-D sequence of levels between 0 and 1")

    def interval_width(level: float) -> float:
        tail = (1 - level) / 2
        lo, hi = _quantiles(samples, [tail, 1 - tail])
        return hi - lo

    widths = [interval_width(level) for level in ci_range]

    if ax is None:
        _, ax = plt.subplots(figsize=figsize or (8, 5))

    ax.plot(
        ci_range * 100, widths,
        'o-', linewidth=2, markersize=6, color='steelblue'
    )

    # Reference lines at common CI levels (computed exactly at those levels)
    for ref, clr in [(0.90, 'orange'), (0.95, 'green')]:
        ref_width = interval_width(ref)
        ax.axhline(
            ref_width, color=clr, linestyle='--', alpha=0.5,
            label=f'{_ci_label(ref)} CI width: {ref_width:.4f}'
        )

    ax.set_xlabel('Confidence Level (%)', fontsize=12)
    ax.set_ylabel('Interval Width', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    display_metric = metric.replace('_', ' ').title()
    if title is not None:
        ax.set_title(title, fontsize=13)
    else:
        ax.set_title(
            f'CI Width vs. Confidence \u2014 {display_metric} ({class_name})',
            fontsize=13
        )

    return ax
