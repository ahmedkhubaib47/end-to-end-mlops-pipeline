"""Synthetic data generation, ingestion, and validation.

The dataset is synthetic consumer-credit data generated from a
documented logistic data-generating process. It contains no real
customer records. Validation enforces an explicit schema and produces
a data-quality report; drift is measured with the population stability
index (PSI) against a reference sample.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FEATURES = [
    "age",
    "annual_income",
    "tenure_months",
    "monthly_spend",
    "support_tickets",
    "late_payments_12m",
    "credit_utilization",
]
TARGET = "defaulted"

# column -> (min, max) plausible ranges used by validation
SCHEMA_RANGES: dict[str, tuple[float, float]] = {
    "age": (18, 100),
    "annual_income": (0, 1_000_000),
    "tenure_months": (0, 600),
    "monthly_spend": (0, 100_000),
    "support_tickets": (0, 50),
    "late_payments_12m": (0, 12),
    "credit_utilization": (0.0, 1.5),
    TARGET: (0, 1),
}


def generate_synthetic(
    n: int = 6000,
    seed: int = 42,
    income_shift: float = 0.0,
    utilization_shift: float = 0.0,
    concept_shift: float = 0.0,
) -> pd.DataFrame:
    """Generate synthetic credit data from a logistic DGP.

    ``income_shift`` / ``utilization_shift`` shift feature distributions
    (covariate shift). ``concept_shift`` in [0, 1] weakens the
    feature-to-label relationship toward the base rate (concept drift),
    which is what degrades discrimination in monitoring simulations.
    """
    rng = np.random.default_rng(seed)
    age = rng.normal(42, 12, n).clip(18, 90)
    income = rng.lognormal(mean=10.9 + income_shift, sigma=0.55, size=n)
    tenure = rng.gamma(shape=2.2, scale=18, size=n).clip(0, 360)
    spend = (income / 12 * rng.uniform(0.05, 0.45, n)).clip(0, None)
    tickets = rng.poisson(1.4, n).clip(0, 20)
    late = rng.poisson(0.7, n).clip(0, 12)
    utilization = rng.beta(2.2, 3.5, n) + utilization_shift
    utilization = utilization.clip(0, 1.4)

    logit = (
        -2.6
        + 1.9 * utilization
        + 0.55 * late
        + 0.18 * tickets
        - 0.000012 * income
        - 0.012 * tenure
        + 0.004 * age
        + 0.00004 * spend
    )
    prob = 1 / (1 + np.exp(-logit))
    if concept_shift > 0:
        base_rate = float(prob.mean())
        prob = (1 - concept_shift) * prob + concept_shift * base_rate
    target = (rng.uniform(size=n) < prob).astype(int)

    df = pd.DataFrame({
        "age": age.round(1),
        "annual_income": income.round(2),
        "tenure_months": tenure.round(1),
        "monthly_spend": spend.round(2),
        "support_tickets": tickets.astype(int),
        "late_payments_12m": late.astype(int),
        "credit_utilization": utilization.round(4),
        TARGET: target,
    })
    # Inject a small, documented amount of missingness in two columns.
    for col, rate in (("annual_income", 0.02), ("monthly_spend", 0.01)):
        mask = rng.uniform(size=n) < rate
        df.loc[mask, col] = np.nan
    return df


def data_hash(df: pd.DataFrame) -> str:
    """Stable content hash for experiment tracking."""
    payload = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class ValidationReport:
    passed: bool
    n_rows: int
    issues: list[str] = field(default_factory=list)
    missing_rates: dict[str, float] = field(default_factory=dict)
    target_rate: float | None = None

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "n_rows": self.n_rows,
            "issues": self.issues,
            "missing_rates": self.missing_rates,
            "target_rate": self.target_rate,
        }


def validate(df: pd.DataFrame, max_missing_rate: float = 0.10) -> ValidationReport:
    """Schema, range, missingness, and sanity validation."""
    issues: list[str] = []

    expected = set(FEATURES + [TARGET])
    missing_cols = expected - set(df.columns)
    extra_cols = set(df.columns) - expected
    if missing_cols:
        issues.append(f"missing columns: {sorted(missing_cols)}")
    if extra_cols:
        issues.append(f"unexpected columns: {sorted(extra_cols)}")

    missing_rates: dict[str, float] = {}
    for col in df.columns:
        rate = float(df[col].isna().mean()) if len(df) else 0.0
        missing_rates[col] = round(rate, 4)
        if rate > max_missing_rate:
            issues.append(f"column {col} missing rate {rate:.3f} exceeds {max_missing_rate}")

    for col, (lo, hi) in SCHEMA_RANGES.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().sum() > df[col].isna().sum():
            issues.append(f"column {col} contains non-numeric values")
        out = values.dropna()
        n_out = int(((out < lo) | (out > hi)).sum())
        if n_out:
            issues.append(f"column {col} has {n_out} values outside [{lo}, {hi}]")

    if len(df) == 0:
        issues.append("dataset is empty")
    dup = int(df.duplicated().sum())
    if dup:
        issues.append(f"{dup} exact duplicate rows")

    target_rate = float(df[TARGET].mean()) if TARGET in df.columns and len(df) else None
    return ValidationReport(
        passed=not issues,
        n_rows=len(df),
        issues=issues,
        missing_rates=missing_rates,
        target_rate=round(target_rate, 4) if target_rate is not None else None,
    )


def population_stability_index(reference: np.ndarray, current: np.ndarray,
                               bins: int = 10) -> float:
    """PSI of current vs reference; >0.1 moderate shift, >0.25 large."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_counts / len(reference), 1e-4, None)
    cur_pct = np.clip(cur_counts / len(current), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, float]:
    return {
        col: round(population_stability_index(
            reference[col].to_numpy(dtype=float),
            current[col].to_numpy(dtype=float)), 4)
        for col in FEATURES
        if col in reference.columns and col in current.columns
    }


def save_report(report: dict, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
