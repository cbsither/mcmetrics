"""Metric calculators for confusion matrix analysis.

This module provides the MetricsCalculator class for computing performance
metrics from confusion matrix posterior samples. Supports both storage-based
and streaming computation modes.
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np

from mcmetrics import constants
from mcmetrics import utils
from mcmetrics.storage import SampleStorage, StreamingStorage


class MetricsCalculator:
    """Calculate performance metrics from confusion matrix samples.

    This class computes various classification metrics from posterior samples
    of confusion matrices. Supports both storage mode (samples stored) and
    streaming mode (online statistics).

    Attributes:
        storage: Storage backend containing CM samples.
        matrix_size: Number of classes in confusion matrix.
        class_names: List of class names for labeling results.
        results: Computed metric results.
    """

    # Metric metadata mapping metric names to their calculation functions
    METRIC_REGISTRY = {}  # Will be populated after class definition

    def __init__(self,
                 storage: SampleStorage,
                 class_names: Optional[List[str]] = None):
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
            self.class_names = class_names

        # Storage for computed metric results
        # Format: {metric_name: {class_name: {stat: value}}}
        self.results = {}

    def calculate(self,
                  metrics: List[str],
                  ci: float = constants.DEFAULT_CI,
                  cil: Optional[float] = None,
                  ciu: Optional[float] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Calculate metrics with summary statistics.

        Args:
            metrics: List of metric names to calculate.
            ci: Credible interval level (default: 0.95).
            cil: Lower CI bound (optional).
            ciu: Upper CI bound (optional).

        Returns:
            Dictionary mapping metric → class → statistics.

        Raises:
            ValueError: If metric name is invalid.
        """
        # Validate metrics
        for metric in metrics:
            if metric not in self.METRIC_REGISTRY:
                raise ValueError(
                    f"Unknown metric '{metric}'. "
                    f"Available metrics: {list(self.METRIC_REGISTRY.keys())}"
                )

        # Check if streaming mode
        if isinstance(self.storage, StreamingStorage):
            return self._calculate_streaming(metrics, ci, cil, ciu)

        return self._calculate_storage(metrics, ci, cil, ciu)

    def _calculate_storage(self,
                           metrics: List[str],
                           ci: float,
                           cil: Optional[float],
                           ciu: Optional[float]) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Calculate metrics from stored samples.

        Args:
            metrics: List of metric names.
            ci: Credible interval level.
            cil: Lower CI bound.
            ciu: Upper CI bound.

        Returns:
            Dictionary with metric results and statistics.
        """
        results = {}

        # Get all CM samples
        cm_samples = self.storage.get_samples()

        # Calculate CI bounds
        cil_val, ciu_val = utils.calculate_ci_bounds(ci, cil, ciu)

        # Calculate each metric
        for metric_name in metrics:
            metric_func = self.METRIC_REGISTRY[metric_name]
            metric_results = {}

            # Calculate metric values for each sample and each class
            # Shape: (n_samples, n_classes)
            metric_values = np.zeros((cm_samples.shape[0], self.matrix_size))

            for sample_idx in range(cm_samples.shape[0]):
                cm = cm_samples[sample_idx]
                for class_idx in range(self.matrix_size):
                    metric_values[sample_idx, class_idx] = metric_func(cm, class_idx)

            # Calculate summary statistics for each class
            for class_idx in range(self.matrix_size):
                class_name = self.class_names[class_idx]
                values = metric_values[:, class_idx]

                metric_results[class_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values, ddof=1),
                    'ci_lower': np.quantile(values, cil_val),
                    'ci_upper': np.quantile(values, ciu_val),
                    'samples': values  # Store for potential reuse
                }

            results[metric_name] = metric_results
            self.results[metric_name] = metric_results

        return results

    def _calculate_streaming(self,
                             metrics: List[str],
                             ci: float,
                             cil: Optional[float],
                             ciu: Optional[float]) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Get pre-computed statistics from streaming mode.

        Args:
            metrics: List of metric names.
            ci: Credible interval level (for reference).
            cil: Lower CI bound (for reference).
            ciu: Upper CI bound (for reference).

        Returns:
            Dictionary with metric statistics.

        Raises:
            ValueError: If metric was not computed during streaming.
        """
        # In streaming mode, metrics were already computed
        streaming_stats = self.storage.get_statistics()

        results = {}
        for metric_name in metrics:
            if metric_name not in streaming_stats:
                raise ValueError(
                    f"Metric '{metric_name}' not available. "
                    f"Streaming mode requires metrics to be specified a priori."
                )

            # Convert to per-class format
            stats = streaming_stats[metric_name]
            metric_results = {}

            for class_idx in range(self.matrix_size):
                class_name = self.class_names[class_idx]
                metric_results[class_name] = {
                    'mean': stats['mean'][class_idx],
                    'std': stats['std'][class_idx],
                    'ci_lower': stats.get('ci_lower', [np.nan] * self.matrix_size)[class_idx],
                    'ci_upper': stats.get('ci_upper', [np.nan] * self.matrix_size)[class_idx],
                }

            results[metric_name] = metric_results
            self.results[metric_name] = metric_results

        return results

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
        return cm[j, j]

    @staticmethod
    def false_positive(cm: np.ndarray, j: int) -> float:
        """False Positives for class j.

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            False positive count.
        """
        return cm[:, j].sum() - MetricsCalculator.true_positive(cm, j)

    @staticmethod
    def false_negative(cm: np.ndarray, j: int) -> float:
        """False Negatives for class j.

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            False negative count.
        """
        return cm[j, :].sum() - MetricsCalculator.true_positive(cm, j)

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
        return cm.sum() - (tp + fp + fn)

    @staticmethod
    def condition_positive(cm: np.ndarray, j: int) -> float:
        """Total condition positive (TP + FN).

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Condition positive count.
        """
        return cm[j, :].sum()

    @staticmethod
    def condition_negative(cm: np.ndarray, j: int) -> float:
        """Total condition negative (FP + TN).

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Condition negative count.
        """
        return cm.sum() - MetricsCalculator.condition_positive(cm, j)

    # =========================================================================
    # Primary Metrics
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
        p = MetricsCalculator.condition_positive(cm, j)
        n = MetricsCalculator.condition_negative(cm, j)
        return p / (p + n)

    @staticmethod
    def accuracy(cm: np.ndarray, j: int) -> float:
        """Accuracy.

        Definition: (TP + TN) / (P + N)

        Args:
            cm: Confusion matrix.
            j: Class index.

        Returns:
            Accuracy value.
        """
        tp = MetricsCalculator.true_positive(cm, j)
        tn = MetricsCalculator.true_negative(cm, j)
        total = cm.sum()
        return (tp + tn) / total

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
        tp = MetricsCalculator.true_positive(cm, j)
        p = MetricsCalculator.condition_positive(cm, j)
        return tp / p if p > 0 else 0.0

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
        tn = MetricsCalculator.true_negative(cm, j)
        n = MetricsCalculator.condition_negative(cm, j)
        return tn / n if n > 0 else 0.0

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
        tp = MetricsCalculator.true_positive(cm, j)
        fp = MetricsCalculator.false_positive(cm, j)
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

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
        tn = MetricsCalculator.true_negative(cm, j)
        fn = MetricsCalculator.false_negative(cm, j)
        return tn / (tn + fn) if (tn + fn) > 0 else 0.0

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
        fp = MetricsCalculator.false_positive(cm, j)
        n = MetricsCalculator.condition_negative(cm, j)
        return fp / n if n > 0 else 0.0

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
        fn = MetricsCalculator.false_negative(cm, j)
        p = MetricsCalculator.condition_positive(cm, j)
        return fn / p if p > 0 else 0.0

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
        return 1.0 - MetricsCalculator.precision(cm, j)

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
        return 1.0 - MetricsCalculator.negative_predictive_value(cm, j)

    # =========================================================================
    # Composite Metrics
    # =========================================================================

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
        tp = MetricsCalculator.true_positive(cm, j)
        fp = MetricsCalculator.false_positive(cm, j)
        fn = MetricsCalculator.false_negative(cm, j)
        return (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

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
        tpr = MetricsCalculator.sensitivity(cm, j)
        tnr = MetricsCalculator.specificity(cm, j)
        return (tpr + tnr) / 2.0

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
        ppv = MetricsCalculator.precision(cm, j)
        tpr = MetricsCalculator.sensitivity(cm, j)
        return np.sqrt(ppv * tpr)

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
        tpr = MetricsCalculator.sensitivity(cm, j)
        tnr = MetricsCalculator.specificity(cm, j)
        return tpr + tnr - 1.0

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
        ppv = MetricsCalculator.precision(cm, j)
        npv = MetricsCalculator.negative_predictive_value(cm, j)
        return ppv + npv - 1.0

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
        tpr = MetricsCalculator.sensitivity(cm, j)
        tnr = MetricsCalculator.specificity(cm, j)
        ppv = MetricsCalculator.precision(cm, j)
        npv = MetricsCalculator.negative_predictive_value(cm, j)
        fnr = MetricsCalculator.false_negative_rate(cm, j)
        fpr = MetricsCalculator.false_positive_rate(cm, j)
        for_val = MetricsCalculator.false_omission_rate(cm, j)
        fdr = MetricsCalculator.false_discovery_rate(cm, j)

        numerator = np.sqrt(tpr * tnr * ppv * npv)
        denominator = np.sqrt(fnr * fpr * for_val * fdr)
        return numerator - denominator

    # =========================================================================
    # Likelihood Ratios
    # =========================================================================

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
        tpr = MetricsCalculator.sensitivity(cm, j)
        fpr = MetricsCalculator.false_positive_rate(cm, j)
        return tpr / fpr if fpr > 0 else np.inf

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
        fnr = MetricsCalculator.false_negative_rate(cm, j)
        tnr = MetricsCalculator.specificity(cm, j)
        return fnr / tnr if tnr > 0 else np.inf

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
        plr = MetricsCalculator.positive_likelihood_ratio(cm, j)
        nlr = MetricsCalculator.negative_likelihood_ratio(cm, j)
        return plr / nlr if nlr > 0 and not np.isinf(plr) else np.inf

    # =========================================================================
    # Special Metrics
    # =========================================================================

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
        sens = MetricsCalculator.sensitivity(cm, j)
        spec = MetricsCalculator.specificity(cm, j)

        numerator = np.sqrt(sens * (1 - spec)) + spec - 1
        denominator = sens + spec - 1

        if denominator == 0:
            return np.nan
        return numerator / denominator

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
        sens = MetricsCalculator.sensitivity(cm, j)
        spec = MetricsCalculator.specificity(cm, j)
        return sens + spec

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
        tp = MetricsCalculator.true_positive(cm, j)
        fn = MetricsCalculator.false_negative(cm, j)
        fp = MetricsCalculator.false_positive(cm, j)
        return tp / (tp + fn + fp) if (tp + fn + fp) > 0 else 0.0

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
        tp = MetricsCalculator.true_positive(cm, j)
        tn = MetricsCalculator.true_negative(cm, j)
        fp = MetricsCalculator.false_positive(cm, j)
        fn = MetricsCalculator.false_negative(cm, j)

        numerator = 2 * (tp * tn - fn * fp)
        denominator = (tp + fp) * (fp + tn) + (tp + fn) * (fn + tn)

        return numerator / denominator if denominator > 0 else 0.0


# Populate metric registry with all metric functions
MetricsCalculator.METRIC_REGISTRY = {
    'prevalence': MetricsCalculator.prevalence,
    'accuracy': MetricsCalculator.accuracy,
    'balanced_accuracy': MetricsCalculator.balanced_accuracy,
    'sensitivity': MetricsCalculator.sensitivity,
    'recall': MetricsCalculator.sensitivity,  # Alias
    'true_positive_rate': MetricsCalculator.sensitivity,  # Alias
    'tpr': MetricsCalculator.sensitivity,  # Alias
    'specificity': MetricsCalculator.specificity,
    'true_negative_rate': MetricsCalculator.specificity,  # Alias
    'tnr': MetricsCalculator.specificity,  # Alias
    'precision': MetricsCalculator.precision,
    'positive_predictive_value': MetricsCalculator.precision,  # Alias
    'ppv': MetricsCalculator.precision,  # Alias
    'negative_predictive_value': MetricsCalculator.negative_predictive_value,
    'npv': MetricsCalculator.negative_predictive_value,  # Alias
    'false_positive_rate': MetricsCalculator.false_positive_rate,
    'fpr': MetricsCalculator.false_positive_rate,  # Alias
    'false_negative_rate': MetricsCalculator.false_negative_rate,
    'fnr': MetricsCalculator.false_negative_rate,  # Alias
    'false_discovery_rate': MetricsCalculator.false_discovery_rate,
    'fdr': MetricsCalculator.false_discovery_rate,  # Alias
    'false_omission_rate': MetricsCalculator.false_omission_rate,
    'for': MetricsCalculator.false_omission_rate,  # Alias
    'f1_score': MetricsCalculator.f1_score,
    'f1': MetricsCalculator.f1_score,  # Alias
    'fowlkes_mallows_index': MetricsCalculator.fowlkes_mallows_index,
    'fm': MetricsCalculator.fowlkes_mallows_index,  # Alias
    'informedness': MetricsCalculator.informedness,
    'markedness': MetricsCalculator.markedness,
    'matthews_correlation_coefficient': MetricsCalculator.matthews_correlation_coefficient,
    'mcc': MetricsCalculator.matthews_correlation_coefficient,  # Alias
    'positive_likelihood_ratio': MetricsCalculator.positive_likelihood_ratio,
    'plr': MetricsCalculator.positive_likelihood_ratio,  # Alias
    'negative_likelihood_ratio': MetricsCalculator.negative_likelihood_ratio,
    'nlr': MetricsCalculator.negative_likelihood_ratio,  # Alias
    'diagnostic_odds_ratio': MetricsCalculator.diagnostic_odds_ratio,
    'dor': MetricsCalculator.diagnostic_odds_ratio,  # Alias
    'prevalence_threshold': MetricsCalculator.prevalence_threshold,
    'pt': MetricsCalculator.prevalence_threshold,  # Alias
    'screening_coefficient': MetricsCalculator.screening_coefficient,
    'threat_score': MetricsCalculator.threat_score,
    'ts': MetricsCalculator.threat_score,  # Alias
    'jaccard_index': MetricsCalculator.threat_score,  # Alias
    'csi': MetricsCalculator.threat_score,  # Alias (Critical Success Index)
    'cohens_kappa': MetricsCalculator.cohens_kappa,
    'kappa': MetricsCalculator.cohens_kappa,  # Alias
}
