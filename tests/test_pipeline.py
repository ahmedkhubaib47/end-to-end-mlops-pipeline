"""Test suite: validation, features, registry/gates, training, API, drift.

Fixtures are small in-test frames with values inside the schema
ranges (test data only - all reported results come from the public
UCI dataset via the scripts). Run: python -m unittest discover -s tests
"""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from mlops.data import (
    BILL_AMTS, FEATURES, PAY_AMTS, PAY_STATUS, TARGET,
    data_hash, simulate_shift, split_dataset, validate,
)
from mlops.features import OUTPUT_FEATURES, CreditFeatureEngineer
from mlops.metrics import (
    calibration_table, evaluate_probabilities,
    expected_calibration_error, ks_statistic,
)
from mlops.monitoring import (
    drift_level, drift_report, ks_two_sample, monitor_batch,
    population_stability_index,
)
from mlops.registry import (
    consider_promotion, evaluate_gates, get_champion, list_runs,
    load_model, register_run, save_model,
)
from mlops.train import build_pipeline, train_candidate


def make_frame(n=600, seed=0):
    """Schema-valid fixture frame with a learnable signal in PAY_0."""
    rng = np.random.default_rng(seed)
    pay0 = rng.choice([-1, 0, 1, 2, 3], size=n, p=[.3, .4, .15, .1, .05])
    df = pd.DataFrame({
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": rng.choice([20000, 50000, 100000, 200000], size=n),
        "SEX": rng.choice([1, 2], size=n),
        "EDUCATION": rng.choice([1, 2, 3, 4], size=n),
        "MARRIAGE": rng.choice([1, 2, 3], size=n),
        "AGE": rng.integers(21, 70, size=n),
        "PAY_0": pay0,
    })
    for col in PAY_STATUS[1:]:
        df[col] = np.clip(pay0 + rng.integers(-1, 2, size=n), -2, 8)
    for col in BILL_AMTS:
        df[col] = rng.normal(30000, 20000, size=n).round()
    for col in PAY_AMTS:
        df[col] = rng.gamma(2.0, 2000, size=n).round()
    logit = -1.6 + 0.9 * np.clip(pay0, 0, None)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


class TestValidation(unittest.TestCase):
    def test_valid_frame_passes(self):
        report = validate(make_frame())
        self.assertTrue(report.passed, report.failures)
        self.assertEqual(report.n_rows, 600)

    def test_missing_column_fails(self):
        report = validate(make_frame().drop(columns=["AGE"]))
        self.assertFalse(report.passed)
        self.assertTrue(any(c.name == "required_columns_present"
                            for c in report.failures))

    def test_missing_values_fail(self):
        df = make_frame()
        df.loc[0, "LIMIT_BAL"] = np.nan
        report = validate(df)
        self.assertFalse(report.passed)
        check = next(c for c in report.checks
                     if c.name == "LIMIT_BAL:missingness")
        self.assertEqual(check.n_violations, 1)

    def test_out_of_range_fails(self):
        df = make_frame()
        df.loc[0, "AGE"] = 150
        self.assertFalse(validate(df).passed)

    def test_categorical_domain_fails(self):
        df = make_frame()
        df.loc[0, "SEX"] = 7
        report = validate(df)
        self.assertFalse(report.passed)
        self.assertTrue(any(c.name == "SEX:categorical_domain"
                            for c in report.failures))

    def test_undocumented_code_is_warning_not_error(self):
        df = make_frame()
        df.loc[:4, "EDUCATION"] = 0  # present in the public file
        report = validate(df)
        self.assertTrue(report.passed)
        warning = next(c for c in report.failures
                       if c.name == "EDUCATION:documented_domain")
        self.assertEqual(warning.severity, "warning")
        self.assertEqual(warning.n_violations, 5)

    def test_duplicate_ids_fail(self):
        df = make_frame()
        df.loc[1, "ID"] = df.loc[0, "ID"]
        self.assertFalse(validate(df).passed)

    def test_non_numeric_fails(self):
        df = make_frame()
        df["AGE"] = df["AGE"].astype(object)
        df.loc[0, "AGE"] = "unknown"
        self.assertFalse(validate(df).passed)

    def test_report_serializes(self):
        payload = validate(make_frame()).to_dict()
        json.dumps(payload)
        self.assertGreater(len(payload["checks"]), 50)


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.df = make_frame()
        self.engineer = CreditFeatureEngineer().fit(self.df[FEATURES])

    def test_output_columns_and_no_nans(self):
        out = self.engineer.transform(self.df[FEATURES])
        self.assertEqual(list(out.columns), OUTPUT_FEATURES)
        self.assertFalse(out.isna().any().any())

    def test_utilization_definition(self):
        row = self.df.iloc[[0]].copy()
        row["LIMIT_BAL"] = 100000
        row["BILL_AMT1"] = 25000
        out = self.engineer.transform(row[FEATURES])
        self.assertAlmostEqual(out["utilization"].iloc[0], 0.25, places=6)

    def test_undocumented_education_grouped_as_other(self):
        row = self.df.iloc[[0]].copy()
        row["EDUCATION"] = 6
        out = self.engineer.transform(row[FEATURES])
        self.assertEqual(out["education_group_4"].iloc[0], 1.0)

    def test_fit_statistics_come_from_train_only(self):
        train = make_frame(seed=1)
        engineer = CreditFeatureEngineer().fit(train[FEATURES])
        extreme = make_frame(n=5, seed=2)
        extreme["LIMIT_BAL"] = 10**9  # beyond schema; transform must clip
        out = engineer.transform(extreme[FEATURES])
        self.assertTrue((out["LIMIT_BAL"] <= engineer.clip_upper_["LIMIT_BAL"]).all())

    def test_missing_input_column_raises(self):
        with self.assertRaises(ValueError):
            self.engineer.transform(self.df[FEATURES].drop(columns=["AGE"]))

    def test_deterministic(self):
        a = self.engineer.transform(self.df[FEATURES])
        b = self.engineer.transform(self.df[FEATURES])
        pd.testing.assert_frame_equal(a, b)


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        y = np.array([0, 0, 1, 1])
        metrics = evaluate_probabilities(y, np.array([0.01, 0.02, 0.98, 0.99]))
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertLess(metrics["brier"], 0.01)
        self.assertEqual(metrics["confusion_at_threshold"]["tp"], 2)

    def test_ece_zero_when_calibrated(self):
        y = np.array([0, 1] * 50)
        self.assertAlmostEqual(
            expected_calibration_error(y, np.full(100, 0.5)), 0.0)

    def test_ks_bounds(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)

    def test_calibration_table_counts(self):
        rng = np.random.default_rng(0)
        prob = rng.random(1000)
        y = (rng.random(1000) < prob).astype(int)
        table = calibration_table(y, prob)
        self.assertEqual(sum(r["n"] for r in table), 1000)


class TestRegistryAndGates(unittest.TestCase):
    GOOD = {"roc_auc": 0.80, "average_precision": 0.50,
            "brier": 0.14, "ece": 0.02}
    WEAK = {"roc_auc": 0.70, "average_precision": 0.35,
            "brier": 0.18, "ece": 0.08}

    def test_gates_pass_and_fail(self):
        self.assertTrue(evaluate_gates(self.GOOD)["passed"])
        result = evaluate_gates(self.WEAK)
        self.assertFalse(result["passed"])
        self.assertEqual(sum(not c["passed"] for c in result["checks"]), 4)

    def test_champion_margin_gate(self):
        slightly_better = {**self.GOOD, "roc_auc": 0.801}
        self.assertFalse(evaluate_gates(slightly_better, self.GOOD)["passed"])
        clearly_better = {**self.GOOD, "roc_auc": 0.81}
        self.assertTrue(evaluate_gates(clearly_better, self.GOOD)["passed"])

    def test_promotion_flow_and_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            kwargs = {"models_dir": tmp / "models",
                      "champion_path": tmp / "champion.json",
                      "promotion_log_path": tmp / "promotion_log.json"}
            rejected = consider_promotion(1, self.WEAK, **kwargs)
            self.assertFalse(rejected["promoted"])
            self.assertIsNone(get_champion(kwargs["champion_path"]))
            promoted = consider_promotion(2, self.GOOD, **kwargs)
            self.assertTrue(promoted["promoted"])
            self.assertEqual(
                get_champion(kwargs["champion_path"])["model_version"], 2)
            log = json.loads(kwargs["promotion_log_path"].read_text())
            self.assertEqual(len(log), 2)  # rejections are logged too

    def test_save_load_and_register(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            df = make_frame()
            model = build_pipeline("logistic_regression").fit(
                df[FEATURES], df[TARGET])
            version = save_model(model, {"model_type": "logistic_regression"},
                                 models_dir=tmp / "models")
            self.assertEqual(version, 1)
            loaded, metadata = load_model(
                models_dir=tmp / "models",
                champion_path=tmp / "champion.json")
            self.assertEqual(metadata["model_version"], 1)
            prob = loaded.predict_proba(df[FEATURES])[:, 1]
            self.assertEqual(len(prob), len(df))
            run = register_run({"model_version": 1},
                               registry_path=tmp / "registry.json")
            self.assertEqual(run["run_id"], "run-0001")
            self.assertEqual(len(list_runs(tmp / "registry.json")), 1)


class TestTraining(unittest.TestCase):
    def test_train_candidate_registers_and_versions(self):
        df = make_frame(n=900)
        train_df, val_df, _test = split_dataset(df, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = train_candidate(
                "logistic_regression", train_df, val_df,
                models_dir=tmp / "models",
                registry_path=tmp / "registry.json")
            self.assertEqual(run["model_version"], 1)
            self.assertIn("roc_auc", run["validation_metrics"])
            self.assertTrue((tmp / "models" / "v1" / "model.pkl").exists())
            self.assertEqual(len(list_runs(tmp / "registry.json")), 1)

    def test_split_is_stratified_and_complete(self):
        df = make_frame(n=1000)
        train_df, val_df, test_df = split_dataset(df, seed=42)
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), 1000)
        for part in (train_df, val_df, test_df):
            self.assertAlmostEqual(part[TARGET].mean(), df[TARGET].mean(),
                                   delta=0.03)

    def test_data_hash_stable_and_sensitive(self):
        df = make_frame()
        self.assertEqual(data_hash(df), data_hash(df.copy()))
        changed = df.copy()
        changed.loc[0, "AGE"] += 1
        self.assertNotEqual(data_hash(df), data_hash(changed))

    def test_unknown_candidate_raises(self):
        with self.assertRaises(ValueError):
            build_pipeline("not_a_model")


class TestMonitoring(unittest.TestCase):
    def test_psi_zero_for_identical(self):
        x = np.random.default_rng(0).normal(size=2000)
        self.assertAlmostEqual(population_stability_index(x, x), 0.0, places=6)

    def test_psi_detects_shift(self):
        rng = np.random.default_rng(0)
        psi = population_stability_index(rng.normal(0, 1, 5000),
                                         rng.normal(1.5, 1, 5000))
        self.assertGreater(psi, 0.25)
        self.assertEqual(drift_level(psi), "large")

    def test_ks_two_sample(self):
        rng = np.random.default_rng(0)
        same = ks_two_sample(rng.normal(size=1000), rng.normal(size=1000))
        shifted = ks_two_sample(rng.normal(size=1000),
                                rng.normal(2, 1, size=1000))
        self.assertLess(same["ks_statistic"], shifted["ks_statistic"])

    def test_simulate_shift_is_deterministic_and_labeled_effect(self):
        df = make_frame()
        a = simulate_shift(df, severity=1.0)
        b = simulate_shift(df, severity=1.0)
        pd.testing.assert_frame_equal(a, b)
        self.assertLess(a["LIMIT_BAL"].mean(), df["LIMIT_BAL"].mean())
        identity = simulate_shift(df, severity=0.0)
        self.assertAlmostEqual(identity["LIMIT_BAL"].mean(),
                               df["LIMIT_BAL"].mean())

    def test_drift_report_sorted(self):
        df = make_frame()
        rows = drift_report(df, simulate_shift(df, severity=1.0))
        psis = [r["psi"] for r in rows]
        self.assertEqual(psis, sorted(psis, reverse=True))
        self.assertEqual(len(rows), len(FEATURES))

    def test_monitor_batch_payload(self):
        df = make_frame()
        model = build_pipeline("logistic_regression").fit(
            df[FEATURES], df[TARGET])
        payload = monitor_batch(model, df, df, label="control",
                                provenance="test fixture")
        self.assertEqual(payload["max_psi"], 0.0)
        self.assertIn("performance", payload)


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        df = make_frame(n=900)
        train_df, val_df, _ = split_dataset(df, seed=42)
        run = train_candidate(
            "logistic_regression", train_df, val_df,
            models_dir=tmp / "models", registry_path=tmp / "registry.json")
        consider_promotion(
            run["model_version"],
            {"roc_auc": 0.99, "average_precision": 0.9,
             "brier": 0.05, "ece": 0.01},  # fixture metrics to force champion
            models_dir=tmp / "models", champion_path=tmp / "champion.json",
            promotion_log_path=tmp / "promotion_log.json")
        os.environ["MODEL_ARTIFACT_DIR"] = str(tmp / "models")
        os.environ["MODEL_CHAMPION_PATH"] = str(tmp / "champion.json")
        import mlops.api as api
        cls.api = importlib.reload(api)
        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.api.app)
        cls.payload = {col: (int(df.iloc[0][col]) if col in
                             ("SEX", "EDUCATION", "MARRIAGE", "AGE")
                             else float(df.iloc[0][col]))
                       for col in FEATURES}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        os.environ.pop("MODEL_ARTIFACT_DIR", None)
        os.environ.pop("MODEL_CHAMPION_PATH", None)

    def test_health(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")
        self.assertIn("X-Request-ID", resp.headers)

    def test_model_info(self):
        resp = self.client.get("/model-info")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["model_type"], "logistic_regression")

    def test_predict(self):
        resp = self.client.post("/predict", json=self.payload)
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(0.0 <= body["default_probability"] <= 1.0)
        self.assertEqual(body["model_version"], 1)

    def test_predict_batch(self):
        resp = self.client.post(
            "/predict/batch",
            json={"accounts": [self.payload, self.payload]})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.json()["default_probabilities"]), 2)

    def test_predict_rejects_out_of_domain(self):
        bad = {**self.payload, "SEX": 9}
        self.assertEqual(self.client.post("/predict", json=bad).status_code,
                         422)

    def test_predict_rejects_missing_field(self):
        bad = {k: v for k, v in self.payload.items() if k != "AGE"}
        self.assertEqual(self.client.post("/predict", json=bad).status_code,
                         422)

    def test_batch_size_limit(self):
        resp = self.client.post(
            "/predict/batch",
            json={"accounts": [self.payload] * 101})
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main()
