"""Data access and schema validation for the credit-default pipeline.

Primary dataset (public): UCI Machine Learning Repository,
"Default of Credit Card Clients" (dataset 350), Yeh & Lien (2009).
Downloaded as CSV from https://archive.ics.uci.edu/static/public/350/data.csv
by ``scripts/download_data.py`` into the git-ignored ``data/raw/``
directory. The raw file uses the archive's ``X1``..``X23`` / ``Y``
column names; :func:`load_dataset` renames them to the documented
feature names below.

No employer, client, or partner data is used anywhere in this
repository. The only non-public data is the *simulated* covariate
shift produced by :func:`simulate_shift`, a deterministic perturbation
of public rows, labeled as simulated wherever it is reported.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = ROOT / "data" / "raw" / "default_credit_card_clients.csv"
DATASET_URL = "https://archive.ics.uci.edu/static/public/350/data.csv"
DATASET_PAGE = (
    "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
)
DATASET_CITATION = (
    "Yeh, I-C. & Lien, C-H. (2009). The comparisons of data mining "
    "techniques for the predictive accuracy of probability of default "
    "of credit card clients. Expert Systems with Applications, 36(2), "
    "2473-2480. UCI Machine Learning Repository, dataset 350."
)

# Archive column -> documented feature name (UCI variable documentation).
COLUMN_MAP = {
    "X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION", "X4": "MARRIAGE",
    "X5": "AGE", "X6": "PAY_0", "X7": "PAY_2", "X8": "PAY_3",
    "X9": "PAY_4", "X10": "PAY_5", "X11": "PAY_6",
    "X12": "BILL_AMT1", "X13": "BILL_AMT2", "X14": "BILL_AMT3",
    "X15": "BILL_AMT4", "X16": "BILL_AMT5", "X17": "BILL_AMT6",
    "X18": "PAY_AMT1", "X19": "PAY_AMT2", "X20": "PAY_AMT3",
    "X21": "PAY_AMT4", "X22": "PAY_AMT5", "X23": "PAY_AMT6",
    "Y": "default_next_month",
}
TARGET = "default_next_month"
ID_COLUMN = "ID"
FEATURES = [v for k, v in COLUMN_MAP.items() if k != "Y"]
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMTS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMTS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Schema contract. Accepted domains are widened only where the
# published file itself contains undocumented codes (EDUCATION 0/5/6
# and MARRIAGE 0 occur in the public file; they are reported as
# warnings, not silently dropped). BILL_AMT can be negative (credit
# balance) in the source data, so its floor is a sanity bound, not 0.
SCHEMA: dict[str, dict] = {
    "LIMIT_BAL": {"kind": "numeric", "min": 0, "max": 2_000_000},
    "SEX": {"kind": "categorical", "domain": [1, 2]},
    "EDUCATION": {"kind": "categorical", "domain": [0, 1, 2, 3, 4, 5, 6],
                  "documented_domain": [1, 2, 3, 4]},
    "MARRIAGE": {"kind": "categorical", "domain": [0, 1, 2, 3],
                 "documented_domain": [1, 2, 3]},
    "AGE": {"kind": "numeric", "min": 18, "max": 100},
    **{c: {"kind": "categorical", "domain": list(range(-2, 10))}
       for c in PAY_STATUS},
    **{c: {"kind": "numeric", "min": -1_000_000, "max": 5_000_000}
       for c in BILL_AMTS},
    **{c: {"kind": "numeric", "min": 0, "max": 5_000_000}
       for c in PAY_AMTS},
    TARGET: {"kind": "categorical", "domain": [0, 1]},
}


def load_dataset(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw UCI CSV and rename columns to documented names."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/download_data.py"
        )
    df = pd.read_csv(path)
    missing = [c for c in list(COLUMN_MAP) + [ID_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Raw file is missing expected columns: {missing}")
    return df.rename(columns=COLUMN_MAP)


def data_hash(df: pd.DataFrame) -> str:
    """Stable content hash of a dataframe (row-order sensitive)."""
    payload = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


def file_sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class CheckResult:
    name: str
    passed: bool
    severity: str  # "error" blocks training; "warning" is reported only
    detail: str
    n_violations: int = 0


@dataclass
class ValidationReport:
    n_rows: int
    n_columns: int
    target_rate: float | None
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "error")

    @property
    def failures(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "target_rate": self.target_rate,
            "passed": self.passed,
            "checks": [asdict(c) for c in self.checks],
        }

    def write_json(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path


def validate(df: pd.DataFrame, *, require_target: bool = True) -> ValidationReport:
    """Validate a renamed dataframe against :data:`SCHEMA`.

    Every check is recorded (pass or fail) so the report is a complete
    audit artifact, not just a list of failures. Error-severity
    failures (missing columns, non-numeric values, any missingness,
    out-of-range values, categorical values outside the accepted
    domain, duplicate IDs) block training. Undocumented-but-present
    categorical codes are warnings.
    """
    checks: list[CheckResult] = []
    required = FEATURES + ([TARGET] if require_target else [])
    present = [c for c in required if c in df.columns]
    missing_cols = [c for c in required if c not in df.columns]
    checks.append(CheckResult(
        "required_columns_present", not missing_cols, "error",
        f"missing columns: {missing_cols}" if missing_cols
        else f"all {len(required)} required columns present",
        len(missing_cols)))

    if ID_COLUMN in df.columns:
        dup = int(df[ID_COLUMN].duplicated().sum())
        checks.append(CheckResult(
            "unique_ids", dup == 0, "error",
            f"{dup} duplicate {ID_COLUMN} values", dup))

    for col in present:
        spec = SCHEMA[col]
        series = df[col]
        numeric = pd.to_numeric(series, errors="coerce")
        n_non_numeric = int((numeric.isna() & series.notna()).sum())
        checks.append(CheckResult(
            f"{col}:numeric_type", n_non_numeric == 0, "error",
            f"{n_non_numeric} non-numeric values", n_non_numeric))

        n_missing = int(series.isna().sum())
        checks.append(CheckResult(
            f"{col}:missingness", n_missing == 0, "error",
            f"{n_missing} missing values "
            f"({n_missing / max(len(df), 1):.2%})", n_missing))

        values = numeric.dropna()
        if spec["kind"] == "numeric":
            n_out = int(((values < spec["min"]) | (values > spec["max"])).sum())
            checks.append(CheckResult(
                f"{col}:range", n_out == 0, "error",
                f"{n_out} values outside [{spec['min']}, {spec['max']}]"
                + (f"; observed [{values.min()}, {values.max()}]"
                   if len(values) else ""),
                n_out))
        else:
            domain = set(spec["domain"])
            n_out = int((~values.isin(domain)).sum())
            checks.append(CheckResult(
                f"{col}:categorical_domain", n_out == 0, "error",
                f"{n_out} values outside accepted domain {sorted(domain)}",
                n_out))
            documented = spec.get("documented_domain")
            if documented is not None:
                n_undoc = int((~values.isin(set(documented))).sum())
                checks.append(CheckResult(
                    f"{col}:documented_domain", n_undoc == 0, "warning",
                    f"{n_undoc} rows carry codes outside the documented "
                    f"domain {documented} (present in the public file; "
                    "kept and grouped downstream, not dropped)",
                    n_undoc))

    target_rate = (round(float(df[TARGET].mean()), 4)
                   if TARGET in df.columns and len(df) else None)
    return ValidationReport(
        n_rows=len(df), n_columns=df.shape[1],
        target_rate=target_rate, checks=checks)


def split_dataset(df: pd.DataFrame, *, seed: int = 42,
                  val_frac: float = 0.15, test_frac: float = 0.15):
    """Stratified train/validation/test split (70/15/15 by default).

    The validation split drives promotion gates; the test split is
    touched once, for the promoted champion's reported metrics. The
    public file has no timestamps, so a time split is not possible;
    this limitation is stated in the README.
    """
    from sklearn.model_selection import train_test_split

    train, rest = train_test_split(
        df, test_size=val_frac + test_frac, random_state=seed,
        stratify=df[TARGET])
    val, test = train_test_split(
        rest, test_size=test_frac / (val_frac + test_frac),
        random_state=seed, stratify=rest[TARGET])
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def simulate_shift(df: pd.DataFrame, *, seed: int = 7,
                   severity: float = 1.0) -> pd.DataFrame:
    """Simulated covariate shift applied to public rows (labeled).

    Deterministic perturbation, used only to exercise drift
    monitoring: credit limits shrink, recent bills grow, and a share
    of accounts slip one repayment-status notch. Labels are left
    unchanged, so this measures input drift, not concept drift.
    ``severity`` scales the perturbation (0 = identity).
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["LIMIT_BAL"] = (out["LIMIT_BAL"] * (1 - 0.25 * severity)).round()
    out["BILL_AMT1"] = (out["BILL_AMT1"] * (1 + 0.35 * severity)).round()
    slip = rng.random(len(out)) < 0.40 * severity
    out.loc[slip, "PAY_0"] = np.minimum(out.loc[slip, "PAY_0"] + 1, 9)
    return out
