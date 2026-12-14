"""Train both candidate models, register runs, write results summary.

Usage: python scripts/train.py [--model logistic_regression]
Trains the requested model plus the alternative for comparison; the
registry records both runs with versions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlops.data import generate_synthetic, validate  # noqa: E402
from mlops.train import train  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="logistic_regression",
                        choices=["logistic_regression", "hist_gradient_boosting"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=6000)
    args = parser.parse_args()

    df = generate_synthetic(n=args.n, seed=args.seed)
    report = validate(df)
    print(f"Validation passed: {report.passed}  rows={report.n_rows}  "
          f"target_rate={report.target_rate}")
    if report.issues:
        print("Issues:", report.issues)

    other = ("hist_gradient_boosting" if args.model == "logistic_regression"
             else "logistic_regression")
    runs = [train(df, model_type=args.model, seed=args.seed),
            train(df, model_type=other, seed=args.seed)]
    for run in runs:
        print(f"v{run['model_version']} {run['model_type']}: {run['metrics']}")

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    summary = {
        "data_provenance": "synthetic (documented logistic DGP in src/mlops/data.py)",
        "validation": report.to_dict(),
        "runs": [
            {k: run[k] for k in ("model_version", "model_type", "metrics",
                                 "n_train", "n_test", "data_hash")}
            for run in runs
        ],
    }
    (results_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {results_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
