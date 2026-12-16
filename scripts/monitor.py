"""Drift monitoring report for the promoted champion.

Comparisons (kept distinct in the output):
1. training split vs test split - real public rows, no drift expected
   (random split control);
2. training split vs a simulated-shift copy of the test split -
   deterministic perturbation, labeled simulated, verifying the
   PSI/KS monitors fire. Not production monitoring evidence.

Writes results/monitoring_summary.json and results/figures/drift_psi.svg.
Usage: python scripts/monitor.py [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlops.data import load_dataset, simulate_shift, split_dataset  # noqa: E402
from mlops.figures import drift_figure  # noqa: E402
from mlops.monitoring import monitor_batch  # noqa: E402
from mlops.registry import load_model  # noqa: E402

RESULTS = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42,
                        help="split seed (must match training)")
    args = parser.parse_args()

    df = load_dataset()
    train_df, _val_df, test_df = split_dataset(df, seed=args.seed)
    model, metadata = load_model()
    print(f"Monitoring champion v{metadata['model_version']} "
          f"({metadata['model_type']})")

    batches = [
        monitor_batch(
            model, train_df, test_df,
            label="test_split_real",
            provenance="real public UCI rows; random-split control, "
                       "no drift expected"),
        monitor_batch(
            model, train_df, simulate_shift(test_df, severity=0.5),
            label="simulated_shift_moderate",
            provenance="SIMULATED: deterministic perturbation of test "
                       "rows (severity 0.5); labels unchanged"),
        monitor_batch(
            model, train_df, simulate_shift(test_df, severity=1.0),
            label="simulated_shift_strong",
            provenance="SIMULATED: deterministic perturbation of test "
                       "rows (severity 1.0); labels unchanged"),
    ]
    for batch in batches:
        top = batch["drift"][0]
        perf = batch["performance"]
        print(f"{batch['label']:<26} maxPSI={batch['max_psi']:.4f} "
              f"({top['feature']})  features>=0.10: "
              f"{batch['n_features_moderate_or_large']}  "
              f"AUC={perf['roc_auc']:.4f}  meanPred="
              f"{batch['prediction_summary']['mean']:.4f}  "
              f"targetRate={perf['prevalence']:.4f}")

    drift_figure(batches[0]["drift"], batches[2]["drift"],
                 RESULTS / "figures" / "drift_psi.svg")
    payload = {
        "model_version": metadata["model_version"],
        "model_type": metadata["model_type"],
        "reference": "training split of public UCI dataset 350",
        "note": "Simulated-shift batches are deterministic perturbations "
                "of public test rows with unchanged labels; they verify "
                "the monitors fire and are not production evidence.",
        "batches": batches,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "monitoring_summary.json").write_text(
        json.dumps(payload, indent=2))
    print(f"Wrote {RESULTS / 'monitoring_summary.json'}")


if __name__ == "__main__":
    main()
