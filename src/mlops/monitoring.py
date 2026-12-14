"""Model monitoring: prediction distribution, drift, decay simulation.

Simulates successive production batches with gradually increasing
covariate shift (income and utilization) and reports per-batch PSI,
prediction distribution, and realized AUC. This is a simulation on
synthetic data, not production monitoring evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import FEATURES, TARGET, drift_report, generate_synthetic


def prediction_summary(probabilities: np.ndarray) -> dict:
    return {
        "mean": round(float(np.mean(probabilities)), 4),
        "p50": round(float(np.quantile(probabilities, 0.50)), 4),
        "p90": round(float(np.quantile(probabilities, 0.90)), 4),
        "share_above_0.5": round(float(np.mean(probabilities > 0.5)), 4),
    }


def simulate_decay(
    model,
    reference: pd.DataFrame,
    n_batches: int = 6,
    batch_size: int = 2000,
    seed: int = 123,
) -> list[dict]:
    """Batches with linearly increasing covariate shift."""
    rows = []
    for batch in range(n_batches):
        shift = batch / max(n_batches - 1, 1)
        current = generate_synthetic(
            n=batch_size,
            seed=seed + batch,
            income_shift=-0.35 * shift,       # incomes drift down
            utilization_shift=0.18 * shift,   # utilization drifts up
            concept_shift=0.55 * shift,       # feature-label link weakens
        )
        prob = model.predict_proba(current[FEATURES])[:, 1]
        psi = drift_report(reference, current)
        rows.append({
            "batch": batch,
            "shift_level": round(shift, 3),
            "auc": round(float(roc_auc_score(current[TARGET], prob)), 4),
            "target_rate": round(float(current[TARGET].mean()), 4),
            "prediction": prediction_summary(prob),
            "psi": psi,
            "max_psi": max(psi.values()) if psi else 0.0,
        })
    return rows
