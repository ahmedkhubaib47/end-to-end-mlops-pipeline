# Machine Learning and MLOps Pipeline

An end-to-end machine learning pipeline demonstration covering the engineering path from data ingestion to a monitored, tested model API.

## Components

- Data ingestion and validation
- Model training
- Experiment tracking
- Model versioning
- API deployment
- Docker packaging
- Automated testing
- Model monitoring
- CI/CD
- Kubernetes configuration where genuinely implemented and tested

## Implementation

- `src/mlops/data.py` — synthetic data generation (documented logistic
  DGP; no real customer records), schema/range/missingness validation
  with a data-quality report, and PSI drift measurement.
- `src/mlops/train.py` — training pipelines (logistic regression and
  histogram gradient boosting), holdout evaluation, local experiment
  tracking (JSON registry recording parameters, metrics, data hash,
  environment), and model versioning (`artifacts/models/v{n}/` with
  metadata; artifacts are git-ignored).
- `src/mlops/api.py` — FastAPI prediction service (`/health`,
  `/model-info`, `/predict`) that loads a versioned artifact and
  reports the model version on every response.
- `src/mlops/monitoring.py` — prediction-distribution summaries and a
  drift/performance-decay simulation (increasing covariate and
  concept shift across batches).
- `Dockerfile` — builds the API image and trains a versioned artifact
  at build time.
- `docs/ci-workflow.yml` — GitHub Actions CI configuration (tests plus training and monitoring smoke runs); move to `.github/workflows/ci.yml` to activate
  monitoring smoke runs.
- `k8s/` — Kubernetes Deployment/Service manifests. Configuration
  only; not a claim of production deployment.

## How to run

```bash
pip install -r requirements.txt
python scripts/train.py       # trains + registers two model versions
python scripts/monitor.py     # drift/decay simulation on best model
python -m unittest discover -s tests
uvicorn mlops.api:app --app-dir src --port 8000
```

## Results

Measured by actually running the pipeline on synthetic data
(n = 6,000, target rate 0.114; see `results/training_summary.json`
and `results/monitoring_summary.json`):

| Model version | Holdout ROC AUC | Avg. precision | Brier |
|---|---|---|---|
| v1 logistic regression | 0.708 | 0.265 | 0.094 |
| v2 hist. gradient boosting | 0.625 | 0.179 | 0.104 |

Logistic regression wins because the synthetic DGP is logistic-linear;
the registry-based selection therefore promotes v1 for monitoring and
serving. All 10 tests pass (data validation, training/versioning/
registry, API, monitoring).

Monitoring simulation (6 batches, increasing covariate + concept
shift) on the promoted model:

| Batch | Shift | AUC | Max feature PSI | Mean prediction | Target rate |
|---|---|---|---|---|---|
| 0 | 0.0 | 0.698 | 0.007 | 0.118 | 0.118 |
| 2 | 0.4 | 0.665 | 0.248 | 0.144 | 0.144 |
| 5 | 1.0 | 0.604 | 1.559 | 0.182 | 0.157 |

Discrimination decays and calibration drifts (mean prediction exceeds
the realized target rate) as PSI grows — the pattern monitoring is
meant to catch before retraining. This is a simulation on synthetic
data, not production monitoring evidence.

## Status

Implemented and tested as an independent demonstration on
clearly-labeled synthetic data. No production deployment or client
adoption is claimed; the Docker and Kubernetes files are working
configuration, and the API was verified locally via tests.

## Limitations

- Demonstration scale; production MLOps additionally requires organizational controls (access management, audit, incident response) outside this repository's scope.
