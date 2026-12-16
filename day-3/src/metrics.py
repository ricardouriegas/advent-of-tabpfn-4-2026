"""Clinical, ordinal, and latency metrics for Emergency Department triage."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)

ESI_LABELS = [1, 2, 3, 4, 5]


def compute_triage_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    fit_time_s: float = 0.0,
    predict_time_s: float = 0.0,
) -> dict[str, float]:
    """Compute ordinal, clinical safety, and runtime metrics for ESI 1-5."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    crit_mask = np.isin(y_true, [1, 2])
    critical_under_triage = (
        float(np.mean(y_pred[crit_mask] >= 3)) if np.any(crit_mask) else 0.0
    )

    low_mask = np.isin(y_true, [4, 5])
    over_triage = float(np.mean(y_pred[low_mask] <= 2)) if np.any(low_mask) else 0.0

    recalls = recall_score(
        y_true, y_pred, labels=ESI_LABELS, average=None, zero_division=0
    )
    esi1_recall = float(recalls[0])

    nll = float("nan")
    if y_proba is not None:
        nll = float(log_loss(y_true, y_proba, labels=ESI_LABELS))

    return {
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ESI_LABELS, average="macro", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "esi1_recall": esi1_recall,
        "critical_under_triage": critical_under_triage,
        "over_triage": over_triage,
        "log_loss": nll,
        "fit_time_s": float(fit_time_s),
        "predict_time_s": float(predict_time_s),
        "total_time_s": float(fit_time_s + predict_time_s),
    }


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return 5x5 confusion matrix ordered by ESI 1..5."""
    return confusion_matrix(y_true, y_pred, labels=ESI_LABELS)
