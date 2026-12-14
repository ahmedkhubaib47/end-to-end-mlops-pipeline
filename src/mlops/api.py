"""FastAPI prediction service for the versioned model artifact.

The model directory is configurable via the MODEL_ARTIFACT_DIR
environment variable (used by tests and the Docker image). The
service loads the latest version at startup and reports it on every
response so predictions are traceable to an artifact version.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import FEATURES
from .train import MODELS_DIR, load_model

app = FastAPI(title="Credit Default Prediction API", version="0.1.0")

_state: dict = {"model": None, "metadata": None, "error": None}


def _load() -> None:
    models_dir = Path(os.environ.get("MODEL_ARTIFACT_DIR", MODELS_DIR))
    try:
        model, metadata = load_model(models_dir=models_dir)
        _state.update(model=model, metadata=metadata, error=None)
    except Exception as exc:  # surfaced via /health, not hidden
        _state.update(model=None, metadata=None, error=str(exc))


@app.on_event("startup")
def startup() -> None:
    _load()


class PredictionRequest(BaseModel):
    age: float = Field(..., ge=18, le=100)
    annual_income: float = Field(..., ge=0)
    tenure_months: float = Field(..., ge=0)
    monthly_spend: float = Field(..., ge=0)
    support_tickets: int = Field(..., ge=0)
    late_payments_12m: int = Field(..., ge=0, le=12)
    credit_utilization: float = Field(..., ge=0, le=1.5)


@app.get("/health")
def health() -> dict:
    if _state["model"] is None:
        _load()
    return {
        "status": "ok" if _state["model"] is not None else "model_unavailable",
        "model_version": (_state["metadata"] or {}).get("model_version"),
        "error": _state["error"],
    }


@app.get("/model-info")
def model_info() -> dict:
    if _state["model"] is None:
        _load()
    if _state["metadata"] is None:
        raise HTTPException(status_code=503, detail=_state["error"] or "model unavailable")
    return _state["metadata"]


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    if _state["model"] is None:
        _load()
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail=_state["error"] or "model unavailable")
    row = pd.DataFrame([{f: getattr(request, f) for f in FEATURES}])
    probability = float(_state["model"].predict_proba(row)[0, 1])
    return {
        "default_probability": round(probability, 4),
        "model_version": _state["metadata"]["model_version"],
        "model_type": _state["metadata"]["model_type"],
    }
