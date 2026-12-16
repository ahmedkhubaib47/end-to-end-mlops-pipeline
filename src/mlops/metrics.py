"""Probability metrics used for gating, reporting, and monitoring."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def expected_calibration_error(y_true, prob, n_bins: int = 10) -> float:
    """ECE over equal-width probability bins (weighted by bin size)."""
    y_true = np.asarray(y_true, dtype=float)
    prob = np.asarray(prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if mask.sum():
            ece += mask.mean() * abs(y_true[mask].mean() - prob[mask].mean())
    return float(ece)


def ks_statistic(y_true, prob) -> float:
    """Kolmogorov-Smirnov separation between score distributions."""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=float)
    pos = np.sort(prob[y_true == 1])
    neg = np.sort(prob[y_true == 0])
    grid = np.sort(np.unique(prob))
    cdf_pos = np.searchsorted(pos, grid, side="right") / len(pos)
    cdf_neg = np.searchsorted(neg, grid, side="right") / len(neg)
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def evaluate_probabilities(y_true, prob, *, threshold: float = 0.5) -> dict:
    """Full metric bundle for one scored split."""
    y_true = np.asarray(y_true)
    prob = np.clip(np.asarray(prob, dtype=float), 1e-9, 1 - 1e-9)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "prevalence": round(float(y_true.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "average_precision": round(
            float(average_precision_score(y_true, prob)), 4),
        "brier": round(float(brier_score_loss(y_true, prob)), 4),
        "log_loss": round(float(log_loss(y_true, prob)), 4),
        "ece": round(expected_calibration_error(y_true, prob), 4),
        "ks": round(ks_statistic(y_true, prob), 4),
        "mean_prediction": round(float(prob.mean()), 4),
        "threshold": threshold,
        "confusion_at_threshold": {
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": round(float(tp / max(tp + fp, 1)), 4),
            "recall": round(float(tp / max(tp + fn, 1)), 4),
        },
    }


def calibration_table(y_true, prob, n_bins: int = 10) -> list[dict]:
    """Per-bin predicted vs observed rates (for figures/reports)."""
    y_true = np.asarray(y_true, dtype=float)
    prob = np.asarray(prob, dtype=float)
    edges = np.quantile(prob, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    rows = []
    for i in range(n_bins):
        mask = (prob > edges[i]) & (prob <= edges[i + 1]) if i else \
            (prob >= edges[i]) & (prob <= edges[i + 1])
        if mask.sum():
            rows.append({
                "bin": i, "n": int(mask.sum()),
                "mean_predicted": round(float(prob[mask].mean()), 4),
                "observed_rate": round(float(y_true[mask].mean()), 4),
            })
    return rows
