"""Training, local experiment tracking, and model versioning.

Tracking uses a local JSON registry (no external service required).
Each training run registers parameters, metrics, the data hash, and
the model version; artifacts are stored under
``artifacts/models/v{n}/`` with a metadata file. ``artifacts/`` is
git-ignored: the registry summary in ``results/`` is the committed
record of the demonstration run.
"""

from __future__ import annotations

import json
import pickle
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET, data_hash, validate

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
REGISTRY = ARTIFACTS / "registry.json"


def build_model(model_type: str = "logistic_regression", seed: int = 42) -> Pipeline:
    if model_type == "logistic_regression":
        estimator = LogisticRegression(max_iter=1000, random_state=seed)
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    elif model_type == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
        steps = [("imputer", SimpleImputer(strategy="median")), ("model", estimator)]
    else:
        raise ValueError(f"unknown model_type: {model_type}")
    return Pipeline(steps)


def next_version(models_dir: Path = MODELS_DIR) -> int:
    if not models_dir.exists():
        return 1
    versions = [
        int(p.name[1:]) for p in models_dir.iterdir()
        if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()
    ]
    return max(versions, default=0) + 1


def latest_version(models_dir: Path = MODELS_DIR) -> int | None:
    if not models_dir.exists():
        return None
    versions = [
        int(p.name[1:]) for p in models_dir.iterdir()
        if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit()
    ]
    return max(versions, default=None)


def best_version(registry_path: Path = REGISTRY) -> int | None:
    """Version with the best holdout ROC AUC in the registry."""
    if not registry_path.exists():
        return None
    entries = json.loads(registry_path.read_text())
    if not entries:
        return None
    return max(entries, key=lambda e: e["metrics"]["holdout_roc_auc"])["model_version"]


def load_model(version: int | None = None, models_dir: Path = MODELS_DIR):
    """Load a versioned model artifact and its metadata."""
    if version is None:
        version = latest_version(models_dir)
    if version is None:
        raise FileNotFoundError(f"no model artifacts under {models_dir}")
    version_dir = models_dir / f"v{version}"
    with open(version_dir / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    metadata = json.loads((version_dir / "metadata.json").read_text())
    return model, metadata


def _append_registry(entry: dict, registry_path: Path = REGISTRY) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(registry_path.read_text()) if registry_path.exists() else []
    entries.append(entry)
    registry_path.write_text(json.dumps(entries, indent=2))


def train(
    df: pd.DataFrame,
    model_type: str = "logistic_regression",
    seed: int = 42,
    test_size: float = 0.25,
    models_dir: Path = MODELS_DIR,
    registry_path: Path = REGISTRY,
) -> dict:
    """Validate, train, evaluate on holdout, version, and register."""
    report = validate(df)
    if not report.passed:
        raise ValueError(f"data validation failed: {report.issues}")

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df[TARGET])
    model = build_model(model_type, seed=seed)
    model.fit(train_df[FEATURES], train_df[TARGET])

    prob = model.predict_proba(test_df[FEATURES])[:, 1]
    metrics = {
        "holdout_roc_auc": round(float(roc_auc_score(test_df[TARGET], prob)), 4),
        "holdout_average_precision": round(
            float(average_precision_score(test_df[TARGET], prob)), 4),
        "holdout_brier": round(float(brier_score_loss(test_df[TARGET], prob)), 4),
    }

    version = next_version(models_dir)
    version_dir = models_dir / f"v{version}"
    version_dir.mkdir(parents=True, exist_ok=True)
    with open(version_dir / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)

    metadata = {
        "model_version": version,
        "model_type": model_type,
        "features": FEATURES,
        "target": TARGET,
        "seed": seed,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "target_rate": report.target_rate,
        "data_hash": data_hash(df),
        "data_provenance": "synthetic (documented logistic DGP in src/mlops/data.py)",
        "metrics": metrics,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.system(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    _append_registry(
        {"run_id": f"run-{version:04d}", **metadata}, registry_path=registry_path)
    return metadata
