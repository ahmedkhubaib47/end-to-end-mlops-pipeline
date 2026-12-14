"""Run the drift / performance-decay monitoring simulation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlops.data import generate_synthetic  # noqa: E402
from mlops.monitoring import simulate_decay  # noqa: E402
from mlops.train import best_version, load_model  # noqa: E402


def main() -> None:
    # Monitor the best registered model, not merely the latest run.
    model, metadata = load_model(version=best_version())
    reference = generate_synthetic(n=6000, seed=42)
    batches = simulate_decay(model, reference)

    print(f"Monitoring model v{metadata['model_version']} ({metadata['model_type']})")
    print(f"{'batch':>5} {'shift':>6} {'AUC':>7} {'target':>7} {'maxPSI':>7} {'meanPred':>9}")
    for b in batches:
        print(f"{b['batch']:>5} {b['shift_level']:>6.2f} {b['auc']:>7.4f} "
              f"{b['target_rate']:>7.4f} {b['max_psi']:>7.4f} "
              f"{b['prediction']['mean']:>9.4f}")

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    payload = {
        "model_version": metadata["model_version"],
        "model_type": metadata["model_type"],
        "note": "Simulation on synthetic data with increasing covariate shift; "
                "not production monitoring evidence.",
        "batches": batches,
    }
    (results_dir / "monitoring_summary.json").write_text(json.dumps(payload, indent=2))
    print(f"Wrote {results_dir / 'monitoring_summary.json'}")


if __name__ == "__main__":
    main()
