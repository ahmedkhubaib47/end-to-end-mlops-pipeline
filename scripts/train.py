"""Full training flow: validate -> train candidates -> gate -> promote.

1. Load the public UCI dataset (run scripts/download_data.py first).
2. Validate against the schema; write results/validation_report.json.
   Error-severity failures abort training.
3. Stratified 70/15/15 train/validation/test split (seed 42).
4. Train each candidate on the training split; register every run in
   the local JSON registry with params, metrics, data hash, timestamp.
5. Apply promotion gates (validation split) to each candidate in
   order; every decision, including rejections, is logged.
6. Evaluate the final champion once on the untouched test split and
   write results/training_summary.json + figures.

Usage: python scripts/train.py [--seed 42] [--candidates a,b,c]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlops.data import (  # noqa: E402
    DATASET_CITATION, DATASET_URL, FEATURES, RAW_DATA_PATH, TARGET,
    file_sha256, load_dataset, split_dataset, validate,
)
from mlops.figures import calibration_figure, roc_pr_figure  # noqa: E402
from mlops.metrics import calibration_table, evaluate_probabilities  # noqa: E402
from mlops.registry import GATES, consider_promotion, get_champion, load_model  # noqa: E402
from mlops.train import CANDIDATES, train_candidate  # noqa: E402

RESULTS = ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", default=",".join(CANDIDATES),
                        help="comma-separated candidate model types")
    args = parser.parse_args()
    candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]

    df = load_dataset()
    report = validate(df)
    RESULTS.mkdir(exist_ok=True)
    report.write_json(RESULTS / "validation_report.json")
    n_warn = sum(1 for c in report.failures if c.severity == "warning")
    print(f"Validation passed: {report.passed}  rows={report.n_rows}  "
          f"target_rate={report.target_rate}  warnings={n_warn}")
    for failure in report.failures:
        print(f"  [{failure.severity}] {failure.name}: {failure.detail}")
    if not report.passed:
        raise SystemExit("Data validation failed; see "
                         "results/validation_report.json")

    train_df, val_df, test_df = split_dataset(df, seed=args.seed)
    print(f"Split: train={len(train_df)} validation={len(val_df)} "
          f"test={len(test_df)} (stratified, seed={args.seed})")
    dataset_sha = file_sha256(RAW_DATA_PATH)

    runs, decisions = [], []
    for model_type in candidates:
        run = train_candidate(model_type, train_df, val_df, seed=args.seed,
                              dataset_sha256=dataset_sha)
        runs.append(run)
        m = run["validation_metrics"]
        print(f"v{run['model_version']} {model_type}: val AUC={m['roc_auc']:.4f} "
              f"AP={m['average_precision']:.4f} Brier={m['brier']:.4f} "
              f"ECE={m['ece']:.4f} (fit {run['fit_seconds']}s)")
        decision = consider_promotion(run["model_version"], m)
        decisions.append(decision)
        verdict = "PROMOTED" if decision["promoted"] else "rejected"
        failed = [c["gate"] for c in decision["gate_checks"] if not c["passed"]]
        print(f"  promotion: {verdict}"
              + (f" (failed gates: {failed})" if failed else ""))

    champion = get_champion()
    if champion is None:
        raise SystemExit("No candidate passed the promotion gates; "
                         "see artifacts/promotion_log.json")
    model, metadata = load_model()
    test_prob = model.predict_proba(test_df[FEATURES])[:, 1]
    test_metrics = evaluate_probabilities(test_df[TARGET], test_prob)
    print(f"Champion v{metadata['model_version']} "
          f"({metadata['model_type']}): test AUC={test_metrics['roc_auc']:.4f} "
          f"AP={test_metrics['average_precision']:.4f} "
          f"Brier={test_metrics['brier']:.4f} ECE={test_metrics['ece']:.4f}")

    figures_dir = RESULTS / "figures"
    roc_pr_figure(test_df[TARGET], test_prob,
                  figures_dir / "champion_roc_pr.svg",
                  title=f"Champion v{metadata['model_version']} "
                        f"({metadata['model_type']}) - test split")
    calibration_figure(test_df[TARGET], test_prob,
                       figures_dir / "champion_calibration.svg",
                       title=f"Champion v{metadata['model_version']} "
                             "calibration - test split")

    summary = {
        "dataset": {
            "name": "UCI Default of Credit Card Clients (dataset 350)",
            "url": DATASET_URL,
            "citation": DATASET_CITATION,
            "file_sha256": dataset_sha,
            "provenance": "public dataset; no employer/client data",
            "n_rows": int(len(df)),
            "target_rate": report.target_rate,
        },
        "validation": {
            "passed": report.passed,
            "n_checks": len(report.checks),
            "warnings": [
                {"name": c.name, "detail": c.detail,
                 "n_violations": c.n_violations}
                for c in report.failures if c.severity == "warning"],
            "report_file": "results/validation_report.json",
        },
        "split": {"seed": args.seed, "n_train": len(train_df),
                  "n_validation": len(val_df), "n_test": len(test_df),
                  "method": "stratified random (no timestamps in source)"},
        "promotion_gates": GATES,
        "candidates": [
            {"run_id": r["run_id"], "model_version": r["model_version"],
             "model_type": r["model_type"], "params": r["params"],
             "validation_metrics": r["validation_metrics"],
             "fit_seconds": r["fit_seconds"], "data_hash": r["data_hash"]}
            for r in runs],
        "promotion_decisions": decisions,
        "champion": {
            "model_version": metadata["model_version"],
            "model_type": metadata["model_type"],
            "validation_metrics": metadata["validation_metrics"],
            "test_metrics": test_metrics,
            "test_calibration_deciles":
                calibration_table(test_df[TARGET], test_prob),
        },
    }
    (RESULTS / "training_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"Wrote {RESULTS / 'training_summary.json'} and figures in "
          f"{figures_dir}")


if __name__ == "__main__":
    main()
