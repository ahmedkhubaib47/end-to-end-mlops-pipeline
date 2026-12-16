"""Drift monitoring: per-feature PSI and two-sample KS.

Two comparisons are reported, and they are not conflated:

1. **Real split comparison** - training split (reference) vs the
   untouched test split (current). Both are real rows from the public
   UCI dataset; because the split is random, drift should be small.
   This is the honest "no drift expected" control.
2. **Simulated shift** - test split vs a deterministically perturbed
   copy (:func:`mlops.data.simulate_shift`: limits shrink, bills
   grow, repayment status slips). This is a simulation to verify the
   monitors actually fire; it is not production evidence and labels
   are unchanged, so it measures input drift only.

PSI thresholds follow the common convention: < 0.10 negligible,
0.10-0.25 moderate, > 0.25 large. KS is reported with its p-value
from ``scipy`` if available, else the statistic only (scipy is a
scikit-learn dependency, so it is normally present).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FEATURES, TARGET
from .metrics import evaluate_probabilities

PSI_MODERATE = 0.10
PSI_LARGE = 0.25


def population_stability_index(reference: np.ndarray, current: np.ndarray,
                               bins: int = 10) -> float:
    """PSI of ``current`` vs ``reference`` on reference quantile bins."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    if len(np.unique(reference)) <= bins:  # categorical / low cardinality
        values = np.union1d(np.unique(reference), np.unique(current))
        ref_pct = np.array([np.mean(reference == v) for v in values])
        cur_pct = np.array([np.mean(current == v) for v in values])
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        ref_counts, _ = np.histogram(reference, bins=edges)
        cur_counts, _ = np.histogram(current, bins=edges)
        ref_pct = ref_counts / len(reference)
        cur_pct = cur_counts / len(current)
    ref_pct = np.clip(ref_pct, 1e-4, None)
    cur_pct = np.clip(cur_pct, 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_two_sample(reference: np.ndarray, current: np.ndarray) -> dict:
    """Two-sample Kolmogorov-Smirnov statistic (and p-value if scipy)."""
    try:
        from scipy import stats

        result = stats.ks_2samp(reference, current)
        return {"ks_statistic": round(float(result.statistic), 4),
                "ks_pvalue": float(result.pvalue)}
    except ImportError:  # pragma: no cover - scipy ships with sklearn
        ref = np.sort(reference)
        cur = np.sort(current)
        grid = np.sort(np.union1d(ref, cur))
        cdf_ref = np.searchsorted(ref, grid, side="right") / len(ref)
        cdf_cur = np.searchsorted(cur, grid, side="right") / len(cur)
        return {"ks_statistic": round(float(np.max(np.abs(cdf_ref - cdf_cur))), 4),
                "ks_pvalue": None}


def drift_level(psi: float) -> str:
    if psi >= PSI_LARGE:
        return "large"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "negligible"


def drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                 columns: list[str] = FEATURES) -> list[dict]:
    """Per-feature PSI/KS rows sorted by PSI descending."""
    rows = []
    for col in columns:
        ref = reference[col].to_numpy(dtype=float)
        cur = current[col].to_numpy(dtype=float)
        psi = population_stability_index(ref, cur)
        rows.append({
            "feature": col,
            "psi": round(psi, 4),
            "drift_level": drift_level(psi),
            **ks_two_sample(ref, cur),
            "reference_mean": round(float(np.nanmean(ref)), 4),
            "current_mean": round(float(np.nanmean(cur)), 4),
        })
    return sorted(rows, key=lambda r: r["psi"], reverse=True)


def prediction_summary(probabilities: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=float)
    return {
        "mean": round(float(np.mean(probabilities)), 4),
        "p50": round(float(np.quantile(probabilities, 0.50)), 4),
        "p90": round(float(np.quantile(probabilities, 0.90)), 4),
        "share_above_0.5": round(float(np.mean(probabilities > 0.5)), 4),
    }


def monitor_batch(model, reference: pd.DataFrame, current: pd.DataFrame,
                  *, label: str, provenance: str) -> dict:
    """Drift + (if labels present) performance for one current batch."""
    prob = model.predict_proba(current[FEATURES])[:, 1]
    drift = drift_report(reference, current)
    payload = {
        "label": label,
        "provenance": provenance,
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "prediction_summary": prediction_summary(prob),
        "max_psi": drift[0]["psi"] if drift else None,
        "n_features_moderate_or_large":
            int(sum(r["psi"] >= PSI_MODERATE for r in drift)),
        "drift": drift,
    }
    if TARGET in current.columns:
        payload["performance"] = evaluate_probabilities(current[TARGET], prob)
    return payload
