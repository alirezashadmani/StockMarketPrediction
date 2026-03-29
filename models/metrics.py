"""
Shared evaluation metrics for all models.

Computes Accuracy, Specificity, Sensitivity, MCC, F1, and generates
a classification report from confusion matrix values.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


@dataclass
class MetricsResult:
    """Container for evaluation metrics."""
    tn: int = 0
    fn: int = 0
    tp: int = 0
    fp: int = 0
    tpr: float = 0.0
    fpr: float = 0.0
    accuracy: float = 0.0
    specificity: float = 0.0
    sensitivity: float = 0.0
    mcc: float = 0.0
    report: str = ""

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = [
            "=" * 40,
            f"TN: {self.tn}",
            f"FN: {self.fn}",
            f"TP: {self.tp}",
            f"FP: {self.fp}",
            f"TPR: {self.tpr:.4f}",
            f"FPR: {self.fpr:.4f}",
            f"Accuracy: {self.accuracy:.4f}",
            f"Specificity: {self.specificity:.4f}",
            f"Sensitivity: {self.sensitivity:.4f}",
            f"MCC: {self.mcc:.4f}",
            "",
            self.report,
            "=" * 40,
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Return metrics as a dictionary."""
        return {
            'tn': self.tn, 'fn': self.fn, 'tp': self.tp, 'fp': self.fp,
            'tpr': self.tpr, 'fpr': self.fpr,
            'accuracy': self.accuracy,
            'specificity': self.specificity,
            'sensitivity': self.sensitivity,
            'mcc': self.mcc,
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> MetricsResult:
    """
    Compute evaluation metrics from true and predicted labels.

    Args:
        y_true: Ground truth labels (1D array of class indices).
        y_pred: Predicted labels (1D array of class indices).

    Returns:
        MetricsResult with all computed metrics.
    """
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, zero_division=0)

    # Extract confusion matrix values (binary classification)
    tn = int(cm[0][0])
    fn = int(cm[1][0])
    tp = int(cm[1][1])
    fp = int(cm[0][1])

    # Avoid division by zero
    tp = max(tp, 1)
    tn = max(tn, 1)
    fp = max(fp, 1)
    fn = max(fn, 1)

    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    accuracy = round((tp + tn) / (tp + fp + fn + tn), 4)
    specificity = round(tn / (tn + fp), 4)
    sensitivity = round(tp / (tp + fn), 4)

    denom = math.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    mcc = round((tp * tn - fp * fn) / denom, 4) if denom > 0 else 0.0

    return MetricsResult(
        tn=tn, fn=fn, tp=tp, fp=fp,
        tpr=tpr, fpr=fpr,
        accuracy=accuracy,
        specificity=specificity,
        sensitivity=sensitivity,
        mcc=mcc,
        report=report,
    )


def save_metrics(metrics: MetricsResult, filepath: str, model_name: str = ""):
    """Append metrics to a result file."""
    with open(filepath, 'a') as f:
        f.write(f"=======\n")
        if model_name:
            f.write(f"{model_name}\n")
        f.write(metrics.summary())
        f.write(f"\n=======\n")
    print(f"Results saved to {filepath}")
