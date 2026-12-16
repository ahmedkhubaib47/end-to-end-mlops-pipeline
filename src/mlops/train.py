"""Candidate training pipelines.

Three candidates are trained on the training split and compared on
the validation split (promotion gates live in :mod:`mlops.registry`):

- ``logistic_regression``    interpretable linear baseline (scaled)
- ``hist_gradient_boosting`` regularized gradient boosting
- ``random_forest``          bagged trees, probability-averaged

Each pipeline starts with :class:`mlops.features.CreditFeatureEngineer`
so preprocessing is fitted on training rows only and travels with the
artifact into serving.
"""

from __future__ import annotations

import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import DATASET_CITATION, DATASET_URL, FEATURES, TARGET, data_hash
from .features import CreditFeatureEngineer
from .metrics import evaluate_probabilities
from .registry import register_run, save_model

CANDIDATES = ("logistic_regression", "hist_gradient_boosting", "random_forest")


def build_pipeline(model_type: str, seed: int = 42) -> Pipeline:
    if model_type == "logistic_regression":
        steps = [("features", CreditFeatureEngineer()),
                 ("scaler", StandardScaler()),
                 ("model", LogisticRegression(
                     C=0.1, max_iter=1000, random_state=seed))]
    elif model_type == "hist_gradient_boosting":
        steps = [("features", CreditFeatureEngineer()),
                 ("model", HistGradientBoostingClassifier(
                     learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
                     min_samples_leaf=40, l2_regularization=1.0,
                     random_state=seed))]
    elif model_type == "random_forest":
        steps = [("features", CreditFeatureEngineer()),
                 ("model", RandomForestClassifier(
                     n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                     random_state=seed))]
    else:
        raise ValueError(f"unknown model_type: {model_type}; "
                         f"expected one of {CANDIDATES}")
    return Pipeline(steps)


def environment_info() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def train_candidate(model_type: str, train_df: pd.DataFrame,
                    val_df: pd.DataFrame, *, seed: int = 42,
                    dataset_sha256: str | None = None,
                    models_dir=None, registry_path=None) -> dict:
    """Train one candidate, version it, register the run, return record."""
    pipeline = build_pipeline(model_type, seed=seed)
    start = time.perf_counter()
    pipeline.fit(train_df[FEATURES], train_df[TARGET])
    fit_seconds = round(time.perf_counter() - start, 2)

    val_prob = pipeline.predict_proba(val_df[FEATURES])[:, 1]
    val_metrics = evaluate_probabilities(val_df[TARGET], val_prob)
    params = {k: v for k, v in pipeline.named_steps["model"].get_params().items()
              if isinstance(v, (int, float, str, bool)) or v is None}

    metadata = {
        "model_type": model_type,
        "features": FEATURES,
        "target": TARGET,
        "seed": seed,
        "params": params,
        "n_train": int(len(train_df)),
        "n_validation": int(len(val_df)),
        "train_target_rate": round(float(train_df[TARGET].mean()), 4),
        "validation_metrics": val_metrics,
        "fit_seconds": fit_seconds,
        "data_hash": data_hash(train_df),
        "dataset": {
            "name": "UCI Default of Credit Card Clients (dataset 350)",
            "url": DATASET_URL,
            "citation": DATASET_CITATION,
            "file_sha256": dataset_sha256,
            "provenance": "public dataset; no employer/client data",
        },
        "environment": environment_info(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_kwargs = {} if models_dir is None else {"models_dir": models_dir}
    version = save_model(pipeline, metadata, **save_kwargs)
    metadata["model_version"] = version
    reg_kwargs = {} if registry_path is None else {"registry_path": registry_path}
    run = register_run(metadata, **reg_kwargs)
    return {**metadata, "run_id": run["run_id"]}
