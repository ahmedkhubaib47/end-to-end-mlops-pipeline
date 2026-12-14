"""Tests: data validation, training/versioning/registry, API, monitoring."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from mlops.data import (
    drift_report,
    generate_synthetic,
    population_stability_index,
    validate,
)
from mlops.monitoring import simulate_decay
from mlops.train import latest_version, load_model, train


class TestDataValidation(unittest.TestCase):
    def test_synthetic_data_validates(self):
        df = generate_synthetic(n=1000, seed=1)
        report = validate(df)
        self.assertTrue(report.passed, report.issues)
        self.assertIsNotNone(report.target_rate)

    def test_missing_column_fails(self):
        df = generate_synthetic(n=200, seed=1).drop(columns=["age"])
        report = validate(df)
        self.assertFalse(report.passed)
        self.assertTrue(any("missing columns" in i for i in report.issues))

    def test_out_of_range_fails(self):
        df = generate_synthetic(n=200, seed=1)
        df.loc[0, "credit_utilization"] = 9.9
        report = validate(df)
        self.assertFalse(report.passed)

    def test_excess_missingness_fails(self):
        df = generate_synthetic(n=500, seed=1)
        df.loc[:200, "annual_income"] = np.nan
        report = validate(df)
        self.assertFalse(report.passed)

    def test_psi_zero_for_identical(self):
        x = np.random.default_rng(0).normal(size=2000)
        self.assertAlmostEqual(population_stability_index(x, x.copy()), 0.0, places=6)

    def test_psi_detects_shift(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 1, 4000)
        shifted = rng.normal(1.0, 1, 4000)
        self.assertGreater(population_stability_index(ref, shifted), 0.25)


class TestTrainingAndVersioning(unittest.TestCase):
    def test_train_register_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            registry = Path(tmp) / "registry.json"
            df = generate_synthetic(n=2000, seed=7)

            meta1 = train(df, models_dir=models_dir, registry_path=registry)
            self.assertEqual(meta1["model_version"], 1)
            self.assertGreater(meta1["metrics"]["holdout_roc_auc"], 0.6)

            meta2 = train(df, model_type="hist_gradient_boosting",
                          models_dir=models_dir, registry_path=registry)
            self.assertEqual(meta2["model_version"], 2)
            self.assertEqual(latest_version(models_dir), 2)

            model, metadata = load_model(models_dir=models_dir)
            self.assertEqual(metadata["model_version"], 2)
            prob = model.predict_proba(df.head(5)[metadata["features"]])[:, 1]
            self.assertTrue(np.all((prob >= 0) & (prob <= 1)))

            import json
            entries = json.loads(registry.read_text())
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0]["run_id"], "run-0001")

    def test_train_rejects_invalid_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = generate_synthetic(n=500, seed=3).drop(columns=["age"])
            with self.assertRaises(ValueError):
                train(df, models_dir=Path(tmp) / "models",
                      registry_path=Path(tmp) / "registry.json")


class TestMonitoring(unittest.TestCase):
    def test_decay_simulation_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = generate_synthetic(n=3000, seed=11)
            train(df, models_dir=Path(tmp) / "models",
                  registry_path=Path(tmp) / "registry.json")
            model, _ = load_model(models_dir=Path(tmp) / "models")
            batches = simulate_decay(model, df, n_batches=3, batch_size=1000)
            self.assertEqual(len(batches), 3)
            # Drift grows with shift level.
            self.assertGreater(batches[-1]["max_psi"], batches[0]["max_psi"])
            for b in batches:
                self.assertTrue(0.0 <= b["auc"] <= 1.0)


class TestApi(unittest.TestCase):
    def test_health_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            df = generate_synthetic(n=2000, seed=5)
            train(df, models_dir=models_dir, registry_path=Path(tmp) / "registry.json")

            os.environ["MODEL_ARTIFACT_DIR"] = str(models_dir)
            try:
                from fastapi.testclient import TestClient
                from mlops.api import app

                with TestClient(app) as client:
                    health = client.get("/health")
                    self.assertEqual(health.status_code, 200)
                    self.assertEqual(health.json()["status"], "ok")
                    self.assertEqual(health.json()["model_version"], 1)

                    payload = {
                        "age": 40, "annual_income": 65000, "tenure_months": 36,
                        "monthly_spend": 1800, "support_tickets": 1,
                        "late_payments_12m": 0, "credit_utilization": 0.35,
                    }
                    resp = client.post("/predict", json=payload)
                    self.assertEqual(resp.status_code, 200)
                    body = resp.json()
                    self.assertTrue(0.0 <= body["default_probability"] <= 1.0)
                    self.assertEqual(body["model_version"], 1)

                    bad = dict(payload, credit_utilization=5.0)
                    self.assertEqual(client.post("/predict", json=bad).status_code, 422)
            finally:
                del os.environ["MODEL_ARTIFACT_DIR"]


if __name__ == "__main__":
    unittest.main()
