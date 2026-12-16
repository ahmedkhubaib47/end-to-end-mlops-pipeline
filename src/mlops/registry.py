"""Local JSON experiment registry, model versioning, promotion gates.

No external tracking service is required: runs are appended to
``artifacts/registry.json``, each model version lives in
``artifacts/models/v{n}/`` (pickle + ``metadata.json``), the current
champion pointer is ``artifacts/champion.json``, and every promotion
decision (promote or reject, with the gate-by-gate reasons) is
appended to ``artifacts/promotion_log.json``. ``artifacts/`` is
git-ignored; the committed record of a run is the summary under
``results/`` produced by the scripts.

Promotion gates (evaluated on the validation split, fixed in code
before seeing results):

- ROC AUC >= 0.75            (discrimination floor)
- average precision >= 0.40  (ranking quality at 22% prevalence)
- Brier score <= 0.17        (probability accuracy; prevalence-only
                              baseline Brier is ~0.173)
- ECE <= 0.05                (calibration, 10 equal-width bins)
- to replace an existing champion, validation AUC must improve by
  at least 0.003 (avoids churn on noise)
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
REGISTRY_PATH = ARTIFACTS / "registry.json"
CHAMPION_PATH = ARTIFACTS / "champion.json"
PROMOTION_LOG_PATH = ARTIFACTS / "promotion_log.json"

GATES = {
    "min_roc_auc": 0.75,
    "min_average_precision": 0.40,
    "max_brier": 0.17,
    "max_ece": 0.05,
    "champion_auc_margin": 0.003,
}


def _read_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def list_versions(models_dir: Path = MODELS_DIR) -> list[int]:
    if not models_dir.exists():
        return []
    return sorted(
        int(p.name[1:]) for p in models_dir.iterdir()
        if p.is_dir() and p.name.startswith("v") and p.name[1:].isdigit())


def next_version(models_dir: Path = MODELS_DIR) -> int:
    versions = list_versions(models_dir)
    return max(versions, default=0) + 1


def save_model(model, metadata: dict, *,
               models_dir: Path = MODELS_DIR) -> int:
    """Persist a model as the next version; returns the version."""
    version = next_version(models_dir)
    version_dir = models_dir / f"v{version}"
    version_dir.mkdir(parents=True, exist_ok=True)
    with open(version_dir / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    metadata = {**metadata, "model_version": version}
    _write_json(version_dir / "metadata.json", metadata)
    return version


def load_model(version: int | None = None, *,
               models_dir: Path = MODELS_DIR,
               champion_path: Path = CHAMPION_PATH):
    """Load a model artifact; defaults to the promoted champion."""
    if version is None:
        champion = _read_json(champion_path, None)
        if champion is not None:
            version = champion["model_version"]
        else:
            versions = list_versions(models_dir)
            version = versions[-1] if versions else None
    if version is None:
        raise FileNotFoundError(
            f"no model artifacts under {models_dir}; run scripts/train.py")
    version_dir = models_dir / f"v{version}"
    with open(version_dir / "model.pkl", "rb") as fh:
        model = pickle.load(fh)  # local artifact produced by this repo
    metadata = _read_json(version_dir / "metadata.json", {})
    return model, metadata


def register_run(entry: dict, *,
                 registry_path: Path = REGISTRY_PATH) -> dict:
    """Append a run record (params, metrics, data hash, timestamp)."""
    entries = _read_json(registry_path, [])
    entry = {"run_id": f"run-{len(entries) + 1:04d}",
             "registered_at_utc": datetime.now(timezone.utc).isoformat(),
             **entry}
    entries.append(entry)
    _write_json(registry_path, entries)
    return entry


def list_runs(registry_path: Path = REGISTRY_PATH) -> list[dict]:
    return _read_json(registry_path, [])


def get_champion(champion_path: Path = CHAMPION_PATH) -> dict | None:
    return _read_json(champion_path, None)


def evaluate_gates(metrics: dict, champion_metrics: dict | None = None,
                   gates: dict = GATES) -> dict:
    """Check candidate validation metrics against the promotion gates."""
    checks = [
        {"gate": "roc_auc_floor", "passed": metrics["roc_auc"] >= gates["min_roc_auc"],
         "detail": f"AUC {metrics['roc_auc']:.4f} >= {gates['min_roc_auc']}"},
        {"gate": "average_precision_floor",
         "passed": metrics["average_precision"] >= gates["min_average_precision"],
         "detail": f"AP {metrics['average_precision']:.4f} "
                   f">= {gates['min_average_precision']}"},
        {"gate": "brier_ceiling", "passed": metrics["brier"] <= gates["max_brier"],
         "detail": f"Brier {metrics['brier']:.4f} <= {gates['max_brier']}"},
        {"gate": "ece_ceiling", "passed": metrics["ece"] <= gates["max_ece"],
         "detail": f"ECE {metrics['ece']:.4f} <= {gates['max_ece']}"},
    ]
    if champion_metrics is not None:
        needed = champion_metrics["roc_auc"] + gates["champion_auc_margin"]
        checks.append({
            "gate": "beats_champion",
            "passed": metrics["roc_auc"] >= needed,
            "detail": f"AUC {metrics['roc_auc']:.4f} >= champion "
                      f"{champion_metrics['roc_auc']:.4f} + margin "
                      f"{gates['champion_auc_margin']}"})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def consider_promotion(candidate_version: int, candidate_metrics: dict, *,
                       models_dir: Path = MODELS_DIR,
                       champion_path: Path = CHAMPION_PATH,
                       promotion_log_path: Path = PROMOTION_LOG_PATH) -> dict:
    """Apply gates to a candidate; promote and log the decision.

    The decision record (including rejections and their reasons) is
    appended to the promotion log either way, so the audit trail shows
    candidates that were *not* promoted as well as the champion.
    """
    champion = get_champion(champion_path)
    champion_metrics = champion["validation_metrics"] if champion else None
    result = evaluate_gates(candidate_metrics, champion_metrics)
    decision = {
        "candidate_version": candidate_version,
        "previous_champion_version":
            champion["model_version"] if champion else None,
        "promoted": result["passed"],
        "gate_checks": result["checks"],
        "candidate_validation_metrics": candidate_metrics,
        "decided_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if result["passed"]:
        _write_json(champion_path, {
            "model_version": candidate_version,
            "validation_metrics": candidate_metrics,
            "promoted_at_utc": decision["decided_at_utc"],
        })
    log = _read_json(promotion_log_path, [])
    log.append(decision)
    _write_json(promotion_log_path, log)
    return decision
