# End-to-End MLOps Pipeline: Credit Default Prediction

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS

## Abstract

This repository implements and evaluates a complete machine-learning
lifecycle for credit-default prediction on the public UCI Default of
Credit Card Clients data (30,000 accounts, Taiwan, 2005): audited
schema validation (76 checks), leakage-safe feature engineering,
three candidate models compared under predeclared promotion gates,
a tested FastAPI serving layer, and population-stability/KS drift
monitoring. The promoted histogram gradient-boosting champion reached
ROC AUC 0.7799, average precision 0.5584, and Brier score 0.1348 on
the untouched test split (n = 4,500). Drift monitors were quiet on
the real test split (maximum PSI 0.0043) and fired on the perturbed
features under a clearly labeled simulated covariate shift. This is
an independent demonstration on public data, not a production credit
system; no deployment or adoption is claimed.

## Research question and contribution

**Question.** What engineering controls are needed to move a tabular
credit-risk model from raw public data to a served, monitored
artifact without leakage, silent schema drift, or unrecorded
promotion decisions?

**Contribution.** A small, fully tested reference implementation of
those controls — validation with a committed audit report, train-only
feature fitting, gated champion/challenger promotion with a decision
log, schema-validated serving with structured logging, and drift
monitoring with a real-split control — with every headline number
traceable to a committed results file.

An end-to-end machine-learning pipeline demonstration covering the
engineering path from data acquisition to a monitored, tested model
API: schema validation with an audit report, leakage-safe feature
engineering, candidate training with local experiment tracking,
gated champion/challenger promotion, FastAPI serving with structured
request logging, drift monitoring (PSI/KS), and a local latency
benchmark.

**Status and disclosure.** This is an independent demonstration built
on a public dataset. No production deployment, client adoption, or
employer/partner data is claimed or used. The Docker and Kubernetes
files are configuration only (not built/deployed/tested in a cluster
as part of this work), and the API was verified locally. The only
synthetic element is a clearly labeled simulated covariate shift used
to verify that the drift monitors fire (see Monitoring).

## Data

Primary dataset (public): **UCI Machine Learning Repository,
"Default of Credit Card Clients" (dataset 350)** — 30,000 credit-card
accounts from Taiwan (2005), 23 features (credit limit, demographics,
six months of repayment status, bill amounts, and payment amounts),
target `default_next_month` (prevalence 22.12%).

- Download URL: https://archive.ics.uci.edu/static/public/350/data.csv
- Dataset page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- License and access: Creative Commons Attribution 4.0 International
  (CC BY 4.0); freely downloadable from the UCI Machine Learning
  Repository at the URL above, with attribution to the creators.
- Dataset citation: Yeh, I. (2009). *Default of Credit Card Clients*
  [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C55S3H
- Citation: Yeh, I-C. & Lien, C-H. (2009). The comparisons of data
  mining techniques for the predictive accuracy of probability of
  default of credit card clients. *Expert Systems with Applications*,
  36(2), 2473–2480.
- Downloaded file SHA-256 (recorded in the experiment registry):
  `45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0`

Raw data is git-ignored (`data/raw/`); `scripts/download_data.py` is
the reproducible acquisition step and verifies shape and checksum
after download.

## Architecture

```
scripts/download_data.py ──> data/raw/ (git-ignored)
        │
scripts/train.py ── validate (76 schema checks -> results/validation_report.json)
        │            stratified 70/15/15 train/validation/test split (seed 42)
        │            train 3 candidates -> artifacts/models/v{n}/ + registry.json
        │            promotion gates (validation) -> champion.json + promotion_log.json
        │            champion evaluated once on test -> results/ + figures
scripts/monitor.py ── PSI/KS drift: train vs test (real) and vs simulated shift
scripts/benchmark.py ─ uvicorn + httpx latency/throughput smoke benchmark
src/mlops/api.py ───── FastAPI: /health, /model-info, /predict, /predict/batch
```

| Module | Responsibility |
|---|---|
| `src/mlops/data.py` | Dataset access, column mapping, schema contract, validation report, splitting, labeled simulated shift |
| `src/mlops/features.py` | `CreditFeatureEngineer` sklearn transformer (fitted on train only) |
| `src/mlops/train.py` | Three candidate pipelines, run registration |
| `src/mlops/registry.py` | JSON experiment registry, model versioning, promotion gates, champion pointer, decision log |
| `src/mlops/metrics.py` | AUC, AP, Brier, log loss, ECE, KS, calibration tables |
| `src/mlops/monitoring.py` | Per-feature PSI + two-sample KS drift reports |
| `src/mlops/api.py` | FastAPI service, pydantic input validation, structured JSON request logging |
| `src/mlops/figures.py` | ROC/PR, calibration, drift, and latency SVG figures |

## Methods

**Validation.** Every column is checked for presence, numeric type,
missingness, numeric range, and categorical domain (76 checks; the
full pass/fail report is committed as
[`results/validation_report.json`](results/validation_report.json)).
Error-severity failures abort training. Two warnings were found in
the public file itself and are reported, not hidden: 345 rows carry
EDUCATION codes outside the documented domain {1,2,3,4} and 54 rows
carry MARRIAGE code 0. These rows are kept and grouped into an
"other" category during feature engineering.

**Feature engineering** (inside the sklearn pipeline, so imputation
medians and winsorization bounds are fitted on the training split
only and travel with the artifact into serving): credit utilization
(`BILL_AMT1 / LIMIT_BAL`), bill trend, payment ratios
(`PAY_AMT1 / |BILL_AMT2|`, mean payment / mean bill), repayment-status
summaries (max/mean, count of late and severely late months, recent
worsening `PAY_0 - PAY_6`), log transforms, and one-hot demographic
groups — 28 model inputs from the 23 raw fields.

**Candidates and promotion gates.** Logistic regression (scaled,
C=0.1), histogram gradient boosting (lr=0.05, 400 iterations,
regularized), and random forest (300 trees) are trained on the
training split (21,000 rows) and compared on validation (4,500).
A candidate is promoted to champion only if it passes all gates,
fixed in code before seeing results: validation ROC AUC ≥ 0.75,
average precision ≥ 0.40, Brier ≤ 0.17, ECE ≤ 0.05, and — to replace
an existing champion — AUC improvement ≥ 0.003. Every decision,
including rejections with gate-by-gate reasons, is appended to the
promotion log. The test split (4,500) is touched once, for the final
champion's reported metrics. Each registry run records parameters,
metrics, seed, data hash, dataset SHA-256, environment versions, and
timestamp.

**Serving.** The API loads the promoted champion, validates each
request against the training schema via pydantic (out-of-domain
inputs get HTTP 422 before reaching the model), supports single and
batch (≤100) prediction, reports the model version on every
response, and emits one structured JSON log line per request
(request id, method, path, status, latency, model version).

**Monitoring.** Per-feature PSI (reference-quantile bins; <0.10
negligible, 0.10–0.25 moderate, >0.25 large) and two-sample KS
against the training split, for two explicitly distinct comparisons:
the real test split (random-split control, no drift expected) and a
**simulated** shift (deterministic perturbation of test rows: credit
limits −25%, recent bills +35%, 40% of accounts slip one repayment
notch; labels unchanged, so input drift only).

## Results

All numbers below are from actually running the scripts in this
repository on the public dataset; machine-readable records are in
[`results/`](results/).

### Candidate comparison (validation split, n = 4,500, prevalence 22.11%)

| Version | Model | ROC AUC | Avg. precision | Brier | ECE | KS | Promotion |
|---|---|---|---|---|---|---|---|
| v1 | Logistic regression | 0.7571 | 0.5238 | 0.1393 | 0.0237 | 0.4101 | Promoted (first champion) |
| v2 | Hist. gradient boosting | 0.7795 | 0.5585 | 0.1352 | 0.0098 | 0.4236 | **Promoted (replaced v1)** |
| v3 | Random forest | 0.7684 | 0.5525 | 0.1369 | 0.0184 | 0.4137 | Rejected — passed quality gates but did not beat champion AUC + 0.003 |

### Champion on the untouched test split (v2, n = 4,500, prevalence 22.13%)

| ROC AUC | Avg. precision | Brier | Log loss | ECE | KS | Mean prediction |
|---|---|---|---|---|---|---|
| 0.7799 | 0.5584 | 0.1348 | 0.4290 | 0.0138 | 0.4228 | 0.2206 |

At a 0.5 threshold: precision 0.667, recall 0.367 (TP 365, FP 182,
TN 3,322, FN 631) — the threshold is illustrative; a real cutoff
would be set from decision costs, which this dataset does not
provide. Calibration is close across deciles (e.g. lowest decile:
predicted 0.049 vs observed 0.042; highest: 0.708 vs 0.684; full
table in `results/training_summary.json`).

![ROC and precision-recall curves](results/figures/champion_roc_pr.svg)
![Calibration](results/figures/champion_calibration.svg)

### Drift monitoring (reference: training split)

| Current batch | Provenance | Max PSI | Features PSI ≥ 0.10 | AUC | Mean prediction |
|---|---|---|---|---|---|
| Test split | Real public rows | 0.0043 (BILL_AMT3) | 0 / 23 | 0.7799 | 0.2206 |
| Simulated shift, severity 0.5 | **Simulated** perturbation | 0.2051 (LIMIT_BAL) | 1 / 23 | 0.7733 | 0.2324 |
| Simulated shift, severity 1.0 | **Simulated** perturbation | 0.2415 (LIMIT_BAL) | 2 / 23 | 0.7660 | 0.2414 |

The real-split control shows negligible drift, as expected. Under
the simulated shift the monitors fire on exactly the perturbed
features (LIMIT_BAL PSI 0.24, PAY_0 PSI 0.20, BILL_AMT1 PSI 0.06 at
severity 1.0; KS statistics in `results/monitoring_summary.json`),
mean predicted probability rises from 0.221 to 0.241 against an
unchanged 0.221 realized rate, and AUC decays — the pattern drift
monitoring is meant to surface before retraining. This is a
simulation on public rows, not production monitoring evidence.

![Drift PSI](results/figures/drift_psi.svg)

### Serving latency (local smoke benchmark)

`scripts/benchmark.py` starts uvicorn (single worker, loopback,
single-threaded BLAS/OpenMP) and times 200 `POST /predict` requests
after warmup, sequentially and at concurrency 8:

| Mode | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| Sequential | 91.2 ms | 173.2 ms | 192.8 ms | 11.3 req/s |
| Concurrent ×8 | 365.6 ms | 587.0 ms | 886.5 ms | 8.2 req/s |

Environment caveat: these numbers were measured on a shared VM
(4 visible CPUs, heavily loaded by parallel jobs during the run), so
they are an upper-bound smoke check that serving works end to end —
not a production capacity or SLA measurement. The benchmark summary
records the environment alongside the numbers
(`results/benchmark_summary.json`).

![Latency histogram](results/figures/latency_histogram.svg)

### Tests

40 unit tests pass (`python -m unittest discover -s tests`),
covering schema validation failure modes, feature-engineering
correctness and train-only fitting, metrics, promotion gates and
decision logging, training/versioning/registry, PSI/KS drift, and
the API (health, model info, predict, batch, 422 validation) via
FastAPI's TestClient.

## Reproducibility

Environment: Python with the pinned minimum versions in
[`requirements.txt`](requirements.txt) (NumPy, pandas, scikit-learn,
SciPy, FastAPI, uvicorn, httpx, pydantic, Matplotlib). The
train/validation/test split and all model training use seed 42; the
registry records parameters, metrics, seed, data hash, dataset
SHA-256, and environment versions for each run. Raw data are not
redistributed here; the download script re-acquires them from UCI
under CC BY 4.0 and verifies shape and checksum.


```bash
pip install -r requirements.txt
python scripts/download_data.py   # public UCI data -> data/raw/ (git-ignored)
python scripts/train.py           # validate, train 3 candidates, gate, promote
python scripts/monitor.py         # drift report (real split + simulated shift)
python scripts/benchmark.py       # local latency smoke benchmark
# artifacts/ is git-ignored and regenerated by scripts/train.py
python -m unittest discover -s tests -v
uvicorn mlops.api:app --app-dir src --port 8000   # serve the champion
```

Example prediction request:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
  "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
  "BILL_AMT1": 12000, "BILL_AMT2": 11000, "BILL_AMT3": 10000,
  "BILL_AMT4": 9000, "BILL_AMT5": 8000, "BILL_AMT6": 7000,
  "PAY_AMT1": 2000, "PAY_AMT2": 2000, "PAY_AMT3": 2000,
  "PAY_AMT4": 2000, "PAY_AMT5": 2000, "PAY_AMT6": 2000}'
```

## Deployment configuration (not deployed)

- `Dockerfile` — builds the API image, downloading the public dataset
  and training the champion at build time (network required at build;
  in production the promoted artifact would come from a registry).
  Configuration only; not built as part of this demonstration.
- `k8s/` — Kubernetes Deployment/Service manifests with health
  probes. Configuration only; not tested in a cluster.
- `docs/ci-workflow.yml` — GitHub Actions CI configuration (tests +
  training and monitoring smoke runs). It is kept under `docs/` as a
  reference copy; move it to `.github/workflows/ci.yml` to activate it.

## Limitations

- The public file has no timestamps, so the split is stratified
  random rather than temporal; real default models must be validated
  out-of-time, and drift here is measured against a random-split
  control plus a simulated shift, not observed production drift.
- Data are from one Taiwanese issuer in 2005; performance does not
  transfer automatically to other portfolios, periods, or products.
- Demographic fields (SEX, EDUCATION, MARRIAGE, AGE) are used as
  provided in the public dataset. A production credit model would
  require fairness/legal review of protected attributes and
  disparate-impact testing, which are out of scope here.
- The local JSON registry is a demonstration-scale stand-in for a
  model registry: no access control, artifact signing, or audit
  trail beyond the append-only decision log. Pickle artifacts must
  only be loaded from trusted local paths.
- The API has no authentication or rate limiting; latency numbers
  are a local smoke benchmark on a shared VM (see caveat above).
- Hyperparameters are fixed, documented choices, not the result of a
  systematic search; no cost-based threshold analysis is possible
  without decision-cost data.

## References

- Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI
  Machine Learning Repository. https://doi.org/10.24432/C55S3H
  (CC BY 4.0).
- Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining
  techniques for the predictive accuracy of probability of default of
  credit card clients. *Expert Systems with Applications*, 36(2),
  2473–2480.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in
  Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Sculley, D., et al. (2015). Hidden technical debt in machine
  learning systems. *Advances in Neural Information Processing
  Systems 28*.

## Citation

If you use this work, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff):

> Khubaib, A. (2026). *End-to-End MLOps Pipeline: Credit Default Prediction* (Version 0.1.0) [Software].
> https://github.com/ahmedkhubaib47/end-to-end-mlops-pipeline

```bibtex
@software{khubaib_2026_end_to_end_mlops_pipeline,
  author  = {Khubaib, Ahmed},
  title   = {End-to-End MLOps Pipeline: Credit Default Prediction},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/ahmedkhubaib47/end-to-end-mlops-pipeline}
}
```

## Author

**Ahmed Khubaib** — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS. LinkedIn: [linkedin.com/in/ahmed-khubaib47](https://www.linkedin.com/in/ahmed-khubaib47)
