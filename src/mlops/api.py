"""FastAPI prediction service for the promoted champion model.

Endpoints:
- ``GET  /health``       liveness + loaded model version
- ``GET  /model-info``   champion metadata (metrics, data provenance)
- ``POST /predict``      one account -> default probability
- ``POST /predict/batch`` up to 100 accounts

Request validation mirrors the training schema (``mlops.data.SCHEMA``)
via pydantic field constraints, so out-of-domain inputs are rejected
with HTTP 422 before reaching the model. Every request emits one
structured JSON log line (request id, method, path, status,
latency_ms, model version) to stdout via the ``mlops.api`` logger.

The artifact directory is configurable with ``MODEL_ARTIFACT_DIR``
(and ``MODEL_CHAMPION_PATH``); by default the promoted champion under
``artifacts/`` is served. This is a local demonstration service: no
authentication, rate limiting, or production deployment is claimed.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .data import FEATURES
from .registry import CHAMPION_PATH, MODELS_DIR, load_model

logger = logging.getLogger("mlops.api")

_state: dict = {"model": None, "metadata": None, "error": None}


def _load() -> None:
    models_dir = Path(os.environ.get("MODEL_ARTIFACT_DIR", MODELS_DIR))
    champion_path = Path(os.environ.get("MODEL_CHAMPION_PATH", CHAMPION_PATH))
    try:
        model, metadata = load_model(models_dir=models_dir,
                                     champion_path=champion_path)
        _state.update(model=model, metadata=metadata, error=None)
    except Exception as exc:  # surfaced via /health, not hidden
        _state.update(model=None, metadata=None, error=str(exc))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load()
    yield


app = FastAPI(title="Credit Default Prediction API", version="1.0.0",
              lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(json.dumps({
        "event": "http_request",
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "latency_ms": round(latency_ms, 2),
        "model_version": (_state["metadata"] or {}).get("model_version"),
    }))
    response.headers["X-Request-ID"] = request_id
    return response


class PredictionRequest(BaseModel):
    """One account, raw fields exactly as in the UCI dataset."""

    LIMIT_BAL: float = Field(..., ge=0, le=2_000_000)
    SEX: int = Field(..., ge=1, le=2)
    EDUCATION: int = Field(..., ge=0, le=6)
    MARRIAGE: int = Field(..., ge=0, le=3)
    AGE: int = Field(..., ge=18, le=100)
    PAY_0: int = Field(..., ge=-2, le=9)
    PAY_2: int = Field(..., ge=-2, le=9)
    PAY_3: int = Field(..., ge=-2, le=9)
    PAY_4: int = Field(..., ge=-2, le=9)
    PAY_5: int = Field(..., ge=-2, le=9)
    PAY_6: int = Field(..., ge=-2, le=9)
    BILL_AMT1: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT2: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT3: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT4: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT5: float = Field(..., ge=-1_000_000, le=5_000_000)
    BILL_AMT6: float = Field(..., ge=-1_000_000, le=5_000_000)
    PAY_AMT1: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT2: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT3: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT4: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT5: float = Field(..., ge=0, le=5_000_000)
    PAY_AMT6: float = Field(..., ge=0, le=5_000_000)


class BatchPredictionRequest(BaseModel):
    accounts: list[PredictionRequest] = Field(..., min_length=1, max_length=100)


def _require_model() -> None:
    if _state["model"] is None:
        _load()
    if _state["model"] is None:
        raise HTTPException(status_code=503,
                            detail=_state["error"] or "model unavailable")


def _predict_frame(rows: list[dict]) -> list[float]:
    frame = pd.DataFrame(rows, columns=FEATURES)
    return [float(p) for p in _state["model"].predict_proba(frame)[:, 1]]


@app.get("/health")
def health() -> dict:
    if _state["model"] is None:
        _load()
    return {
        "status": "ok" if _state["model"] is not None else "model_unavailable",
        "model_version": (_state["metadata"] or {}).get("model_version"),
        "model_type": (_state["metadata"] or {}).get("model_type"),
        "error": _state["error"],
    }


@app.get("/model-info")
def model_info() -> dict:
    _require_model()
    return _state["metadata"]


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    _require_model()
    probability = _predict_frame([request.model_dump()])[0]
    return {
        "default_probability": round(probability, 4),
        "model_version": _state["metadata"]["model_version"],
        "model_type": _state["metadata"]["model_type"],
    }


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest) -> dict:
    _require_model()
    probabilities = _predict_frame([a.model_dump() for a in request.accounts])
    return {
        "default_probabilities": [round(p, 4) for p in probabilities],
        "model_version": _state["metadata"]["model_version"],
        "model_type": _state["metadata"]["model_type"],
    }
