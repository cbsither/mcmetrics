"""Metric calculators for confusion matrix analysis.

This module provides the MetricsCalculator class for computing performance
metrics from confusion matrix posterior samples. Supports both storage-based
and streaming computation modes. Every metric is defined once, in
``MetricsCalculator._vectorized_metric``; the single-matrix static methods
(``MetricsCalculator.sensitivity(cm, j)`` and so on) use the same code.
"""

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from mcmetrics import constants, utils

if TYPE_CHECKING:
    from mcmetrics.storage import SampleStorage

__all__ = ['MetricsCalculator', 'MetricResults']


class MetricResults(dict):
    """Metric results keyed by metric name.

    A plain dict, except that any name of a metric works as a key: after
    ``calculate_metric('recall')``, both ``results['recall']`` and
    ``results['sensitivity']`` return the same entry.
    """

    def _key(self, key: Any) -> Any:
        if not isinstance(key, str) or dict.__contains__(self, key):
            return key
        canonical = MetricsCalculator._resolve_alias(key)
        for stored in self:
            if MetricsCalculator._resolve_alias(stored) == canonical:
                return stored
        return key

    def __getitem__(self, key: Any) -> Any:
        return dict.__getitem__(self, self._key(key))

    def __contains__(self, key: object) -> bool:
        return dict.__contains__(self, self._key(key))

    def get(self, key: Any, default: Any = None) -> Any:
        """Return the entry for key (any metric name), or default."""
        return dict.get(self, self._key(key), default)


# Canonical metric names, each with its aliases.
_METRIC_NAMES: dict[str, tuple[str, ...]] = {
    'prevalence': (),
    'accuracy': (),
    'balanced_accuracy': (),
    'sensitivity': ('recall', 'true_positive_rate', 'tpr'),
    'specificity': ('true_negative_rate', 'tnr'),
    'precision': ('positive_predictive_value', 'ppv'),
    'negative_predictive_value': ('npv',),
    'false_positive_rate': ('fpr',),
    'false_negative_rate': ('fnr',),
    'false_discovery_rate': ('fdr',),
    'false_omission_rate': ('for',),
    'f1_score': ('f1',),
    'fowlkes_mallows_index': ('fm',),
    'informedness': (),
    'markedness': (),
    'matthews_correlation_coefficient': ('mcc',),
    'positive_likelihood_ratio': ('plr',),
    'negative_likelihood_ratio': ('nlr',),
    'diagnostic_odds_ratio': ('dor',),
    'prevalence_threshold': ('pt',),
    'screening_coefficient': (),
    'threat_score': ('ts', 'jaccard_index', 'csi'),
    'cohens_kappa': ('kappa',),
}


class MetricsCalculator:
    """Calculate performance metrics from confusion matrix samples.

    This class computes various classification metrics from posterior samples
    of confusion matrices. Supports both storage mode (samples stored) and
    streaming mode (online statistics).

    Results are stored under canonical metric names (``'sensitivity'``, not
    ``'recall'``) in a :class:`MetricResults` dict, where every alias also
    works as a key.

    Attributes:
        storage: Storage backend containing CM samples.
        matrix_size: Number of classes in confusion matrix.
        class_names: List of class names for labeling results.
        results: Computed metric results.
    """

    # Canonical metric names, in registry order.
    CANONICAL_METRICS: tuple[str, ...] = tuple(_METRIC_NAMES)

    # Alias -> canonical name (canonical names map to themselves).
    METRIC_ALIASES: dict[str, str] = {
        name: canonical
        for canonical, aliases in _METRIC_NAMES.items()
        for name in (canonical, *aliases)
    }

    # Unbounded positive ratios; their mode is estimated on a log scale.
    LOG_SCALE_METRICS = frozenset({
        'positive_likelihood_ratio',
        'negative_likelihood_ratio',
        'diagnostic_odds_ratio',
    })

    # Range of each metric (default [0, 1]); streaming mode bins values on
    # a logit scale within these bounds (log scale for unbounded ratios).
    METRIC_BOUNDS: dict[str, tuple[float, float]] = {
        'informedness': (-1.0, 1.0),
        'markedness': (-1.0, 1.0),
        'matthews_correlation_coefficient': (-1.0, 1.0),
        'cohens_kappa': (-1.0, 1.0),
        'screening_coefficient': (0.0, 2.0),
        'positive_likelihood_ratio': (0.0, float('inf')),
        'negative_likelihood_ratio': (0.0, float('inf')),
        'diagnostic_odds_ratio': (0.0, float('inf')),
    }

    @classmethod
    def metric_bounds(cls, metric: str) -> tuple[float, float]:
        """Lower and upper bound of a metric's values."""
        return cls.METRIC_BOUNDS.get(cls._resolve_alias(metric), (0.0, 1.0))

    # Metric name or alias -> single-matrix function; filled in after the class.
    METRIC_REGISTRY: dict[str, Any] = {}

    @classmethod
    def available_metrics(cls) -> list[str]:
        """Return sorted list of all available metric names.

        Returns:
            Sorted list of metric name strings (includes aliases).
        """
        return sorted(cls.METRIC_REGISTRY.keys())

    @classmethod
    def _resolve_alias(cls, metric_name: str) -> str:
        """Resolve a metric alias to its canonical name.

        Args:
            metric_name: Metric name (possibly an alias).

        Returns:
            Canonical metric name (unknown names are returned unchanged).
        """
        return cls.METRIC_ALIASES.get(metric_name, metric_name)

    @classmethod
    def resolve_metrics(cls, metrics: str | Sequence[str]) -> list[str]:
        """Validate metric names and return their canonical names.

        Args:
            metrics: Metric name or list of names (aliases allowed).

        Returns:
            Canonical names, without duplicates, in the order given.

        Raises:
            ValueError: If a name is unknown or no metric is given.
            TypeError: If metrics is not a string or list of strings.
        """
        names = utils.validate_metrics_list(metrics)
        unknown = [m for m in names if m not in cls.METRIC_ALIASES]
        if unknown:
            raise ValueError(
                f"Unknown metric(s): {unknown}. "
                f"Available metrics: {cls.available_metrics()}"
            )
        canonical: list[str] = []
        for name in names:
            resolved = cls.METRIC_ALIASES[name]
            if resolved not in canonical:
                canonical.append(resolved)
        return canonical

    def __init__(self,
                 storage: 'SampleStorage',
                 class_names: list[str] | None = None):
        """Initialize metrics calculator.

        Args:
            storage: Storage backend with confusion matrix samples.
            class_names: Optional list of class names.
        """
        self.storage = storage
        self.matrix_size = storage.get_matrix_shape()[0]

        if class_names is None:
            self.class_names = [f"Class {i}" for i in range(self.matrix_size)]
        else:
            utils.validate_class_names(class_names, self.matrix_size)
            self.class_names = list(class_names)

        # Format: {canonical_metric_name: {class_name: {stat: value}}}
        self.results = MetricResults()
        # Credible interval quantiles last used for each metric
        self._ci_bounds: dict[str, tuple[float, float]] = {}

    def calculate(self,
                  metrics: str | Sequence[str],
                  ci: float | None = None,
                  cil: float | None = None,
                  ciu: float | None = None) -> MetricResults:
        """Calculate metrics with summary statistics.

        Args:
            metrics: Metric name(s) to calculate (aliases allowed).
            ci: Credible interval level (default: ``constants.DEFAULT_CI``).
            cil: Lower CI bound (optional).
            ciu: Upper CI bound (optional).

        Returns:
            Dictionary mapping metric → class → statistics.

        Raises:
            ValueError: If a metric name or the CI parameters are invalid.
        """
        canonical = self.resolve_metrics(metrics)
        ci = constants.DEFAULT_CI if ci is None else ci
        cil_val, ciu_val = utils.calculate_ci_bounds(ci, cil, ciu)

        if self.storage.supports_sample_retrieval:
            self._calculate_storage(canonical, cil_val, ciu_val)
        else:
            self._calculate_streaming(canonical, cil_val, ciu_val)

        for metric in canonical:
            self._ci_bounds[metric] = (cil_val, ciu_val)
        return MetricResults((metric, self.results[metric]) for metric in canonical)

    def recalculate(self) -> None:
        """Recalculate every calculated metric with its last CI settings.

        Used after new samples are added, so results cover all samples.
        """
        groups: dict[tuple[float, float], list[str]] = {}
        for metric, bounds in self._ci_bounds.items():
            groups.setdefault(bounds, []).append(metric)
        for (cil, ciu), metrics in groups.items():
            self.calculate(metrics, cil=cil, ciu=ciu)

    @staticmethod
    def _vectorized_metric(metric_name: str,
                           tp: np.ndarray,
                           fp: np.ndarray,
                           fn: np.ndarray,
                           tn: np.ndarray,
                           total: np.ndarray) -> np.ndarray:
        """Compute a metric vectorized from pre-extracted TP/FP/FN/TN arrays.

        This is the only implementation of each metric formula.

        Args:
            metric_name: Canonical metric name.
            tp: True positives array.
            fp: False positives array.
            fn: False negatives array.
            tn: True negatives array.
            total: Total counts array (broadcastable to the others).

        Returns:
            Metric values array.
        """
        p = tp + fn
        n = fp + tn
        eps = 1e-300  # total and p + n are positive; eps only guards degenerate input

        # Ratios use plain division: a zero denominator with a positive
        # numerator gives inf (likelihood ratios), and 0/0 gives NaN. With a
        # prior, 0/0 happens only when tiny cell probabilities underflow to
        # zero; NaN draws are left out of the summaries, with a warning.
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            if metric_name == 'prevalence':
                return np.asarray(p / (p + n + eps))
            elif metric_name == 'accuracy':
                return np.asarray((tp + tn) / (total + eps))
            elif metric_name == 'sensitivity':
                return np.asarray(tp / p)
            elif metric_name == 'specificity':
                return np.asarray(tn / n)
            elif metric_name == 'precision':
                return np.asarray(tp / (tp + fp))
            elif metric_name == 'negative_predictive_value':
                return np.asarray(tn / (tn + fn))
            elif metric_name == 'false_positive_rate':
                return np.asarray(fp / n)
            elif metric_name == 'false_negative_rate':
                return np.asarray(fn / p)
            elif metric_name == 'false_discovery_rate':
                return np.asarray(fp / (tp + fp))   # 1 - precision, without cancellation
            elif metric_name == 'false_omission_rate':
                return np.asarray(fn / (tn + fn))   # 1 - NPV, without cancellation
            elif metric_name == 'f1_score':
                return np.asarray(2 * tp / (2 * tp + fp + fn))
            elif metric_name == 'balanced_accuracy':
                return np.asarray((tp / p + tn / n) / 2.0)
            elif metric_name == 'fowlkes_mallows_index':
                return np.asarray(np.sqrt(tp / (tp + fp) * (tp / p)))
            elif metric_name == 'informedness':
                return np.asarray(tp / p + tn / n - 1.0)
            elif metric_name == 'markedness':
                return np.asarray(tp / (tp + fp) + tn / (tn + fn) - 1.0)
            elif metric_name == 'matthews_correlation_coefficient':
                tpr, tnr, fnr, fpr = tp / p, tn / n, fn / p, fp / n
                ppv, npv = tp / (tp + fp), tn / (tn + fn)
                fdr, for_val = fp / (tp + fp), fn / (tn + fn)   # 1 - PPV, 1 - NPV
                return np.asarray(np.sqrt(tpr * tnr * ppv * npv) - np.sqrt(fnr * fpr * for_val * fdr))
            elif metric_name == 'positive_likelihood_ratio':
                return np.asarray((tp / p) / (fp / n))
            elif metric_name == 'negative_likelihood_ratio':
                return np.asarray((fn / p) / (tn / n))
            elif metric_name == 'diagnostic_odds_ratio':
                return np.asarray(((tp / p) / (fp / n)) / ((fn / p) / (tn / n)))
            elif metric_name == 'prevalence_threshold':
                # (sqrt(sens * (1 - spec)) + spec - 1) / (sens + spec - 1), with
                # 1 - spec written as FP / N to avoid cancellation
                sens, fpr = tp / p, fp / n
                num = np.sqrt(sens * fpr) - fpr
                den = sens - fpr
                return np.where(den != 0, num / den, np.nan)
            elif metric_name == 'screening_coefficient':
                return np.asarray(tp / p + tn / n)
            elif metric_name == 'threat_score':
                return np.asarray(tp / (tp + fn + fp))
            elif metric_name == 'cohens_kappa':
                num = 2.0 * (tp * tn - fn * fp)
                den = (tp + fp) * (fp + tn) + (tp + fn) * (fn + tn)
                return np.asarray(num / den)
            else:
                raise ValueError(f"No vectorized implementation for '{metric_name}'")

    @staticmethod
    def _component_weights(k: int) -> np.ndarray:
        """0/1 weights turning the K*K cells into TP, FP, FN, TN and the total.

        Column blocks: TP (K), FP (K), FN (K), TN (K), total (1). Every count
        is a sum of cells, never a difference, so tiny cells (e.g. with a very
        small prior) are not lost to floating point cancellation.
        """
        w = np.zeros((k, k, 4 * k + 1))   # (actual, predicted, component)
        for j in range(k):
            w[j, j, j] = 1.0                       # TP
            w[:, j, k + j] = 1.0                   # FP: column j ...
            w[j, j, k + j] = 0.0                   # ... without TP
            w[j, :, 2 * k + j] = 1.0               # FN: row j ...
            w[j, j, 2 * k + j] = 0.0               # ... without TP
            w[:, :, 3 * k + j] = 1.0               # TN: everything ...
            w[j, :, 3 * k + j] = 0.0               # ... except row j
            w[:, j, 3 * k + j] = 0.0               # ... and column j
        w[:, :, 4 * k] = 1.0                       # total
        return w.reshape(k * k, 4 * k + 1)

    # Up to this many classes, one matrix product gives all the counts; the
    # weight matrix grows as K**3, so larger matrices use direct sums.
    _MATMUL_MAX_CLASSES = 12

    @staticmethod
    def _components_by_sums(sub: np.ndarray) -> tuple[np.ndarray, ...]:
        """TP, FP, FN, TN (each (K, n)) and total ((1, n)) from direct sums."""
        k = sub.shape[1]
        tp = np.diagonal(sub, axis1=1, axis2=2).T.copy()
        off_diagonal = sub.copy()
        np.einsum('nii->ni', off_diagonal)[...] = 0.0
        fp = off_diagonal.sum(axis=1).T.copy()   # column sums without TP
        fn = off_diagonal.sum(axis=2).T.copy()   # row sums without TP
        total = sub.sum(axis=(1, 2))[np.newaxis, :]
        tn = total - tp - fp - fn
        # Where TN is tiny next to the total, the subtraction loses
        # precision; sum those cells directly instead.
        tiny = tn < 1e-6 * total
        for j in np.flatnonzero(tiny.any(axis=1)):
            rows = np.flatnonzero(tiny[j])
            rest = [i for i in range(k) if i != j]
            tn[j, rows] = sub[rows][:, rest][:, :, rest].sum(axis=(1, 2))
        return tp, fp, fn, tn, total

    @classmethod
    def _class_major_values(cls,
                            cm_samples: np.ndarray,
                            metrics: Sequence[str]) -> dict[str, np.ndarray]:
        """Like compute_metric_values, but each array has shape (K, n)."""
        n, k = cm_samples.shape[0], cm_samples.shape[1]
        out = {metric: np.empty((k, n)) for metric in metrics}
        chunk = max(constants.MIN_CHUNK_SIZE, constants.CHUNK_BYTES // (8 * k * k))
        weights_t = cls._component_weights(k).T if k <= cls._MATMUL_MAX_CLASSES else None
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            for start in range(0, n, chunk):
                sub = cm_samples[start:start + chunk]
                if weights_t is not None:
                    parts = weights_t @ sub.reshape(-1, k * k).T   # (4K + 1, chunk)
                    tp, fp, fn, tn = (parts[:k], parts[k:2 * k], parts[2 * k:3 * k],
                                      parts[3 * k:4 * k])
                    total = parts[4 * k:]
                else:
                    tp, fp, fn, tn, total = cls._components_by_sums(sub)
                for metric in metrics:
                    out[metric][:, start:start + len(sub)] = cls._vectorized_metric(
                        metric, tp, fp, fn, tn, total
                    )
        return out

    @classmethod
    def compute_metric_values(cls,
                              cm_samples: np.ndarray,
                              metrics: Sequence[str]) -> dict[str, np.ndarray]:
        """Compute metrics for every sample and class.

        Works through the samples in chunks, so temporary arrays stay small.

        Args:
            cm_samples: Confusion matrix samples, shape (n, K, K).
            metrics: Metric names (aliases allowed).

        Returns:
            Dict mapping each metric, by the name given, to an array of shape
            (n, K). Each class's column is contiguous in memory.
        """
        names = utils.validate_metrics_list(list(metrics))
        values = cls._class_major_values(cm_samples, cls.resolve_metrics(names))
        return {name: values[cls._resolve_alias(name)].T for name in names}

    @classmethod
    def _scalar_metric(cls, metric_name: str, cm: np.ndarray, j: int) -> float:
        """Value of a metric for class j of a single confusion matrix."""
        cm = np.asarray(cm, dtype=float)
        values = cls.compute_metric_values(cm[np.newaxis], [metric_name])
        return float(values[metric_name][0, j])

    def _warn_nan(self, metric: str, class_name: str, n_nan: int, n_total: int,
                  stacklevel: int = 4) -> None:
        warnings.warn(
            f"{n_nan:,} of {n_total:,} posterior samples of '{metric}' for "
            f"{class_name} are undefined (NaN) and were left out of its summary "
            "statistics. This happens when a denominator is zero in some draws, for "
            "example with a very small prior on an empty row or column.",
            RuntimeWarning,
            stacklevel=stacklevel,
        )

    def _calculate_storage(self,
                           metrics: list[str],
                           cil: float,
                           ciu: float) -> None:
        """Calculate metrics from stored samples (vectorized).

        Args:
            metrics: Canonical metric names.
            cil: Lower quantile of the credible interval.
            ciu: Upper quantile of the credible interval.
        """
        cm_samples = self.storage.get_samples()
        n_samples = cm_samples.shape[0]
        if n_samples == 0:
            raise RuntimeError("No samples available. Call model.sample(n) first.")

        # Raw metric samples are kept only when the sample count is manageable;
        # otherwise compute one metric at a time to limit memory. A metric whose
        # kept samples already cover every sample (for example when only its
        # interval changes) is summarized again without being recomputed.
        keep_samples = n_samples <= constants.SAMPLE_THRESHOLD
        to_compute = []
        for metric in metrics:
            kept = self._kept_samples(metric, n_samples) if keep_samples else None
            if kept is None:
                to_compute.append(metric)
            else:
                self.results[metric] = self._summarize(metric, kept, cil, ciu, n_samples, True)
        batches = [to_compute] if keep_samples else [[metric] for metric in to_compute]
        for batch in batches:
            if not batch:
                continue
            values = self.compute_metric_values(cm_samples, batch)
            for metric in batch:
                metric_values = values.pop(metric)
                per_class = {name: metric_values[:, idx]
                             for idx, name in enumerate(self.class_names)}
                self.results[metric] = self._summarize(
                    metric, per_class, cil, ciu, n_samples, keep_samples
                )

    def _kept_samples(self, metric: str, n_samples: int) -> dict[str, np.ndarray] | None:
        """A metric's kept samples for each class, if they cover all n_samples."""
        entry = self.results.get(metric)
        if not entry:
            return None
        kept = {}
        for class_name in self.class_names:
            samples = entry.get(class_name, {}).get('samples')
            if samples is None or len(samples) != n_samples:
                return None
            kept[class_name] = samples
        return kept

    def _summarize(self, metric: str, per_class: dict[str, np.ndarray], cil: float,
                   ciu: float, n_samples: int, keep_samples: bool) -> dict[str, Any]:
        """Summary statistics of one metric for every class (with its samples if kept)."""
        metric_results = {}
        for class_name, class_values in per_class.items():
            stats, n_nan = utils.summarize_samples(
                class_values, cil, ciu, log_scale=metric in self.LOG_SCALE_METRICS
            )
            if n_nan:
                self._warn_nan(metric, class_name, n_nan, n_samples, stacklevel=5)
            result: dict[str, Any] = dict(stats)
            if keep_samples:
                result['samples'] = class_values
            metric_results[class_name] = result
        return metric_results

    def _calculate_streaming(self,
                             metrics: list[str],
                             cil: float,
                             ciu: float) -> None:
        """Get pre-computed statistics from streaming mode.

        Args:
            metrics: Canonical metric names.
            cil: Lower quantile of the credible interval.
            ciu: Upper quantile of the credible interval.

        Raises:
            ValueError: If a metric was not tracked during streaming.
        """
        tracked = getattr(self.storage, 'metrics', [])
        missing = [metric for metric in metrics if metric not in tracked]
        if missing:
            raise ValueError(
                f"Metric(s) {missing} not available in streaming mode. "
                f"Streaming mode requires metrics to be specified a priori; "
                f"this run tracks {tracked}."
            )

        streaming_stats = self.storage.get_statistics(  # type: ignore[attr-defined]
            cil=cil, ciu=ciu, metrics=metrics
        )
        n_samples = self.storage.get_sample_count()

        for metric in metrics:
            stats = streaming_stats[metric]
            metric_results = {}
            for class_idx, class_name in enumerate(self.class_names):
                n_nan = int(stats['n_nan'][class_idx])
                if n_nan:
                    self._warn_nan(metric, class_name, n_nan, n_samples)
                metric_results[class_name] = {
                    'mean': float(stats['mean'][class_idx]),
                    'std': float(stats['std'][class_idx]),
                    'mode': float(stats['mode'][class_idx]),
                    'ci_lower': float(stats['ci_lower'][class_idx]),
                    'ci_upper': float(stats['ci_upper'][class_idx]),
                }
            self.results[metric] = metric_results

    # =========================================================================
    # Confusion Matrix Component Functions
    # =========================================================================

    @staticmethod
    def true_positive(cm: np.ndarray, j: int) -> float:
        """True Positives for class j.

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            True positive count.
        """
        return float(np.asarray(cm, dtype=float)[j, j])

    @staticmethod
    def false_positive(cm: np.ndarray, j: int) -> float:
        """False Positives for class j.

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            False positive count.
        """
        return float(np.asarray(cm, dtype=float)[:, j].sum() - MetricsCalculator.true_positive(cm, j))

    @staticmethod
    def false_negative(cm: np.ndarray, j: int) -> float:
        """False Negatives for class j.

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            False negative count.
        """
        return float(np.asarray(cm, dtype=float)[j, :].sum() - MetricsCalculator.true_positive(cm, j))

    @staticmethod
    def true_negative(cm: np.ndarray, j: int) -> float:
        """True Negatives for class j.

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            True negative count.
        """
        tp = MetricsCalculator.true_positive(cm, j)
        fp = MetricsCalculator.false_positive(cm, j)
        fn = MetricsCalculator.false_negative(cm, j)
        return float(np.asarray(cm, dtype=float).sum() - (tp + fp + fn))

    @staticmethod
    def condition_positive(cm: np.ndarray, j: int) -> float:
        """Total condition positive (TP + FN).

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Condition positive count.
        """
        return float(np.asarray(cm, dtype=float)[j, :].sum())

    @staticmethod
    def condition_negative(cm: np.ndarray, j: int) -> float:
        """Total condition negative (FP + TN).

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Condition negative count.
        """
        return float(np.asarray(cm, dtype=float).sum() - MetricsCalculator.condition_positive(cm, j))


    # =========================================================================
    # Metrics for a single confusion matrix (same formulas as _vectorized_metric)
    # =========================================================================

    @staticmethod
    def prevalence(cm: np.ndarray, j: int) -> float:
        """Prevalence (proportion of condition positive).

        Definition: P / (P + N)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Prevalence value.
        """
        return MetricsCalculator._scalar_metric('prevalence', cm, j)

    @staticmethod
    def accuracy(cm: np.ndarray, j: int) -> float:
        """Per-class (one-vs-rest) accuracy.

        Computes accuracy treating class j as the positive class and all
        other classes as negative. This is NOT global accuracy; it is the
        proportion of all samples correctly classified with respect to
        class j.

        Definition: (TP + TN) / (P + N)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Per-class accuracy value.
        """
        return MetricsCalculator._scalar_metric('accuracy', cm, j)

    @staticmethod
    def sensitivity(cm: np.ndarray, j: int) -> float:
        """Sensitivity (Recall, True Positive Rate, Hit Rate).

        Definition: TP / P = TP / (TP + FN)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Sensitivity value.
        """
        return MetricsCalculator._scalar_metric('sensitivity', cm, j)

    @staticmethod
    def specificity(cm: np.ndarray, j: int) -> float:
        """Specificity (True Negative Rate, Selectivity).

        Definition: TN / N = TN / (FP + TN)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Specificity value.
        """
        return MetricsCalculator._scalar_metric('specificity', cm, j)

    @staticmethod
    def precision(cm: np.ndarray, j: int) -> float:
        """Precision (Positive Predictive Value, PPV).

        Definition: TP / (TP + FP)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Precision value.
        """
        return MetricsCalculator._scalar_metric('precision', cm, j)

    @staticmethod
    def negative_predictive_value(cm: np.ndarray, j: int) -> float:
        """Negative Predictive Value (NPV).

        Definition: TN / (TN + FN)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            NPV value.
        """
        return MetricsCalculator._scalar_metric('negative_predictive_value', cm, j)

    @staticmethod
    def false_positive_rate(cm: np.ndarray, j: int) -> float:
        """False Positive Rate (Fall-out).

        Definition: FP / N = FP / (FP + TN) = 1 - Specificity

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            FPR value.
        """
        return MetricsCalculator._scalar_metric('false_positive_rate', cm, j)

    @staticmethod
    def false_negative_rate(cm: np.ndarray, j: int) -> float:
        """False Negative Rate (Miss Rate).

        Definition: FN / P = FN / (TP + FN) = 1 - Sensitivity

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            FNR value.
        """
        return MetricsCalculator._scalar_metric('false_negative_rate', cm, j)

    @staticmethod
    def false_discovery_rate(cm: np.ndarray, j: int) -> float:
        """False Discovery Rate.

        Definition: FP / (TP + FP) = 1 - Precision

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            FDR value.
        """
        return MetricsCalculator._scalar_metric('false_discovery_rate', cm, j)

    @staticmethod
    def false_omission_rate(cm: np.ndarray, j: int) -> float:
        """False Omission Rate.

        Definition: FN / (TN + FN) = 1 - NPV

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            FOR value.
        """
        return MetricsCalculator._scalar_metric('false_omission_rate', cm, j)

    @staticmethod
    def f1_score(cm: np.ndarray, j: int) -> float:
        """F1 Score (harmonic mean of precision and recall).

        Definition: 2TP / (2TP + FP + FN)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            F1 score value.
        """
        return MetricsCalculator._scalar_metric('f1_score', cm, j)

    @staticmethod
    def balanced_accuracy(cm: np.ndarray, j: int) -> float:
        """Balanced Accuracy.

        Definition: (TPR + TNR) / 2

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Balanced accuracy value.
        """
        return MetricsCalculator._scalar_metric('balanced_accuracy', cm, j)

    @staticmethod
    def fowlkes_mallows_index(cm: np.ndarray, j: int) -> float:
        """Fowlkes-Mallows Index.

        Definition: sqrt(PPV * TPR)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Fowlkes-Mallows index value.
        """
        return MetricsCalculator._scalar_metric('fowlkes_mallows_index', cm, j)

    @staticmethod
    def informedness(cm: np.ndarray, j: int) -> float:
        """Informedness (Bookmaker Informedness, Youden's J statistic).

        Definition: TPR + TNR - 1

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Informedness value.
        """
        return MetricsCalculator._scalar_metric('informedness', cm, j)

    @staticmethod
    def markedness(cm: np.ndarray, j: int) -> float:
        """Markedness.

        Definition: PPV + NPV - 1

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Markedness value.
        """
        return MetricsCalculator._scalar_metric('markedness', cm, j)

    @staticmethod
    def matthews_correlation_coefficient(cm: np.ndarray, j: int) -> float:
        """Matthews Correlation Coefficient.

        Definition: sqrt(TPR * TNR * PPV * NPV) - sqrt(FNR * FPR * FOR * FDR)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            MCC value.
        """
        return MetricsCalculator._scalar_metric('matthews_correlation_coefficient', cm, j)

    @staticmethod
    def positive_likelihood_ratio(cm: np.ndarray, j: int) -> float:
        """Positive Likelihood Ratio.

        Definition: TPR / FPR = Sensitivity / (1 - Specificity)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Positive LR value.
        """
        return MetricsCalculator._scalar_metric('positive_likelihood_ratio', cm, j)

    @staticmethod
    def negative_likelihood_ratio(cm: np.ndarray, j: int) -> float:
        """Negative Likelihood Ratio.

        Definition: FNR / TNR = (1 - Sensitivity) / Specificity

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Negative LR value.
        """
        return MetricsCalculator._scalar_metric('negative_likelihood_ratio', cm, j)

    @staticmethod
    def diagnostic_odds_ratio(cm: np.ndarray, j: int) -> float:
        """Diagnostic Odds Ratio.

        Definition: PLR / NLR

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            DOR value.
        """
        return MetricsCalculator._scalar_metric('diagnostic_odds_ratio', cm, j)

    @staticmethod
    def prevalence_threshold(cm: np.ndarray, j: int) -> float:
        """Prevalence Threshold.

        From Balayla (2020): "Prevalence threshold (phi_e) and the geometry
        of screening curves".

        Definition: (sqrt(sens * (1 - spec)) + spec - 1) / (sens + spec - 1)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Prevalence threshold value.
        """
        return MetricsCalculator._scalar_metric('prevalence_threshold', cm, j)

    @staticmethod
    def screening_coefficient(cm: np.ndarray, j: int) -> float:
        """Screening Coefficient.

        From Balayla (2020): "Prevalence threshold (phi_e) and the geometry
        of screening curves".

        Definition: Sensitivity + Specificity (ranges from 0 to 2)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Screening coefficient value.
        """
        return MetricsCalculator._scalar_metric('screening_coefficient', cm, j)

    @staticmethod
    def threat_score(cm: np.ndarray, j: int) -> float:
        """Threat Score (Critical Success Index, Jaccard Index).

        Definition: TP / (TP + FN + FP)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Threat score value.
        """
        return MetricsCalculator._scalar_metric('threat_score', cm, j)

    @staticmethod
    def cohens_kappa(cm: np.ndarray, j: int) -> float:
        """Cohen's Kappa.

        From: https://en.wikipedia.org/wiki/Cohen%27s_kappa

        Definition: 2(TP*TN - FN*FP) / ((TP+FP)(FP+TN) + (TP+FN)(FN+TN))

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Cohen's kappa value.
        """
        return MetricsCalculator._scalar_metric('cohens_kappa', cm, j)


# Populate the metric registry after the class body so that all static methods
# are already defined. Every alias maps to its canonical metric's function.
MetricsCalculator.METRIC_REGISTRY = {
    name: getattr(MetricsCalculator, canonical)
    for name, canonical in MetricsCalculator.METRIC_ALIASES.items()
}
