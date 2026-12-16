"""Feature engineering, fitted on the training split only.

``CreditFeatureEngineer`` is a scikit-learn transformer so it sits
inside the model pipeline: imputation medians and winsorization
bounds are learned in ``fit`` (training data only) and merely applied
in ``transform``, which prevents leakage from validation/test/serving
rows and guarantees the API applies exactly the training-time
transformations.

Engineered features (all documented, all from the 23 raw fields):

- ``utilization``      BILL_AMT1 / LIMIT_BAL, clipped to [-0.5, 2]
- ``bill_trend``       (BILL_AMT1 - BILL_AMT6) / LIMIT_BAL
- ``pay_ratio_1``      PAY_AMT1 / max(|BILL_AMT2|, 1), clipped [0, 2]
- ``pay_ratio_mean``   mean PAY_AMT / mean |BILL_AMT|, clipped [0, 2]
- ``max_pay_status`` / ``mean_pay_status`` over the six PAY_* codes
- ``n_late_months``    count of PAY_* >= 1 (delayed at least 1 month)
- ``n_severe_late``    count of PAY_* >= 2
- ``recent_worsening`` PAY_0 - PAY_6
- ``log_limit_bal``    log1p(LIMIT_BAL)
- ``bill_amt1_log``    sign-preserving log of BILL_AMT1
- ``education_group``  EDUCATION collapsed to {1,2,3,4=other/undocumented}
- ``marriage_group``   MARRIAGE collapsed to {1,2,3=other/undocumented}
- one-hot indicators for SEX, education_group, marriage_group

Raw BILL_AMT/PAY_AMT columns are dropped after engineering (their
information is carried by the ratios/logs); LIMIT_BAL, AGE and the
six PAY_* codes are kept alongside the engineered features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import BILL_AMTS, FEATURES, PAY_AMTS, PAY_STATUS

ENGINEERED = [
    "utilization", "bill_trend", "pay_ratio_1", "pay_ratio_mean",
    "max_pay_status", "mean_pay_status", "n_late_months",
    "n_severe_late", "recent_worsening", "log_limit_bal",
    "bill_amt1_log",
]
KEPT_RAW = ["LIMIT_BAL", "AGE"] + PAY_STATUS
ONE_HOT = {
    "SEX": [1, 2],
    "education_group": [1, 2, 3, 4],
    "marriage_group": [1, 2, 3],
}
OUTPUT_FEATURES = (
    KEPT_RAW + ENGINEERED
    + [f"{col}_{val}" for col, vals in ONE_HOT.items() for val in vals]
)


def _engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise transformations; no fitted statistics involved.

    Implemented on NumPy arrays (one DataFrame construction at the
    end) because the same code path serves single-row API requests,
    where repeated pandas column operations dominate latency.
    """
    col = {name: df[name].to_numpy(dtype=float) for name in FEATURES}
    limit = np.where(col["LIMIT_BAL"] == 0, np.nan, col["LIMIT_BAL"])
    pay = np.column_stack([col[name] for name in PAY_STATUS])
    bills = np.column_stack([col[name] for name in BILL_AMTS])
    payments = np.column_stack([col[name] for name in PAY_AMTS])
    out = {
        "utilization": np.clip(col["BILL_AMT1"] / limit, -0.5, 2.0),
        "bill_trend": np.clip(
            (col["BILL_AMT1"] - col["BILL_AMT6"]) / limit, -2, 2),
        "pay_ratio_1": np.clip(
            col["PAY_AMT1"] / np.clip(np.abs(col["BILL_AMT2"]), 1, None),
            0, 2),
        "pay_ratio_mean": np.clip(
            payments.mean(axis=1)
            / np.clip(np.abs(bills).mean(axis=1), 1, None), 0, 2),
        "max_pay_status": pay.max(axis=1),
        "mean_pay_status": pay.mean(axis=1),
        "n_late_months": (pay >= 1).sum(axis=1).astype(float),
        "n_severe_late": (pay >= 2).sum(axis=1).astype(float),
        "recent_worsening": col["PAY_0"] - col["PAY_6"],
        "log_limit_bal": np.log1p(np.clip(col["LIMIT_BAL"], 0, None)),
        "bill_amt1_log": np.sign(col["BILL_AMT1"])
        * np.log1p(np.abs(col["BILL_AMT1"])),
        "SEX": col["SEX"],
        # Undocumented codes (EDUCATION 0/5/6, MARRIAGE 0) are grouped
        # into the "other" bucket rather than dropped; see data.validate.
        "education_group": np.where(
            np.isin(col["EDUCATION"], [1, 2, 3]), col["EDUCATION"], 4.0),
        "marriage_group": np.where(
            np.isin(col["MARRIAGE"], [1, 2]), col["MARRIAGE"], 3.0),
    }
    for name in KEPT_RAW:
        out[name] = col[name]
    return pd.DataFrame(out, index=df.index)


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fitted imputation + winsorization around :func:`_engineer`.

    Parameters
    ----------
    winsor_quantiles : (low, high) quantiles of the *training* split
        used to clip each numeric output column at transform time.
    """

    def __init__(self, winsor_quantiles: tuple[float, float] = (0.001, 0.999)):
        self.winsor_quantiles = winsor_quantiles

    def fit(self, X: pd.DataFrame, y=None):
        engineered = _engineer(self._check_input(X))
        numeric = KEPT_RAW + ENGINEERED
        self.medians_ = engineered[numeric].median()
        lo, hi = self.winsor_quantiles
        self.clip_lower_ = engineered[numeric].quantile(lo)
        self.clip_upper_ = engineered[numeric].quantile(hi)
        self.feature_names_in_ = np.array(FEATURES)
        self.output_features_ = list(OUTPUT_FEATURES)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        engineered = _engineer(self._check_input(X))
        numeric = KEPT_RAW + ENGINEERED
        values = engineered[numeric].to_numpy(dtype=float)
        medians = np.asarray(self.medians_, dtype=float)
        values = np.where(np.isnan(values), medians, values)
        values = np.clip(values, np.asarray(self.clip_lower_, dtype=float),
                         np.asarray(self.clip_upper_, dtype=float))
        out = {name: values[:, i] for i, name in enumerate(numeric)}
        for col, categories in ONE_HOT.items():
            series = engineered[col].to_numpy()
            for val in categories:
                out[f"{col}_{val}"] = (series == val).astype(float)
        return pd.DataFrame(out, index=engineered.index)[self.output_features_]

    @staticmethod
    def _check_input(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CreditFeatureEngineer expects a pandas DataFrame "
                            f"with columns {FEATURES}")
        missing = [c for c in FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.output_features_)
