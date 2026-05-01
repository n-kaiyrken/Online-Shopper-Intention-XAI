"""Per-fold evaluation metrics (thesis Section 6.2).

Primary metric for imbalanced classification: auPR. Secondary: MCC, balanced
accuracy, G-mean. Calibration metrics (Brier, ECE) live in a separate
``calibration.py`` to keep this file lean.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def g_mean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    sens = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    spec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    return float(np.sqrt(sens * spec))


def fold_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    return {
        "acc":      float(accuracy_score(y_true, y_pred)),
        "bal_acc":  float(balanced_accuracy_score(y_true, y_pred)),
        "prec":     float(precision_score(y_true, y_pred, zero_division=0)),
        "rec":      float(recall_score(y_true, y_pred)),
        "f1":       float(f1_score(y_true, y_pred)),
        "mcc":      float(matthews_corrcoef(y_true, y_pred)),
        "kappa":    float(cohen_kappa_score(y_true, y_pred)),
        "g_mean":   g_mean(np.asarray(y_true), np.asarray(y_pred)),
        "auroc":    float(roc_auc_score(y_true, y_prob)),
        "aupr":     float(average_precision_score(y_true, y_prob)),
    }
