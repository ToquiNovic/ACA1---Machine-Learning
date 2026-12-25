"""Evaluation metrics and threshold calibration utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    min_threshold: float = 0.15,
    max_threshold: float = 0.85,
    step: float = 0.01,
) -> float:
    """Find the probability threshold that maximizes F1-score on validation predictions."""
    y_prob_flat = np.asarray(y_prob).ravel()
    best_threshold = 0.50
    best_f1 = -1.0

    thresholds = np.arange(min_threshold, max_threshold + step / 2.0, step)
    for thr in thresholds:
        preds = (y_prob_flat >= thr).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(round(float(thr), 4))

    return best_threshold


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.50,
) -> dict[str, object]:
    """Compute classification and probabilistic error metrics for binary predictions."""
    y_prob_flat = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob_flat >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_flat)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob_flat)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_prob_flat)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_prob_flat)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
