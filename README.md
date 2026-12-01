# Foresight-ML

**Corporate financial distress early-warning system.** Predicts which public companies are likely to enter financial distress in the coming quarters, using SEC EDGAR XBRL filings and FRED macroeconomic indicators.

> 🚧 Under active development. See the roadmap below for progress.

**Results (2022–23 out-of-time test set):** ROC-AUC **0.971**, PR-AUC **0.651**, Recall@top-5% **0.61**. On companies that are healthy today, ROC-AUC is **0.959** (catching new distress, not just persistence). On the later 2024+ holdout: ROC-AUC **0.970**, PR-AUC **0.555**.

## Problem

Lenders, investors and suppliers need early signals that a counterparty is deteriorating. Foresight-ML builds a quarterly panel of every SEC filer's fundamentals, joins macro conditions, and scores each company-quarter with a probability of distress over the next prediction horizon.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project scaffold, config, CI | ✅ |
| 1 | Ingestion: SEC XBRL bulk facts + FRED macro series | ✅ |
| 2 | Quarterly company panel, cleaning, data validation | ✅ |
| 3 | Distress labeling | ✅ |
| 4 | Feature engineering + bias/slice analysis | ✅ |
| 5 | Time-based splits + baselines | ✅ |
| 6 | XGBoost + Optuna tuning, MLflow tracking, SHAP | ✅ |
| 7 | FastAPI inference service | ✅ |
| 8 | Streamlit dashboard | ✅ |
| 9 | Orchestration (DVC + Airflow) in Docker Compose | ✅ |
| 10 | Drift monitoring + automated retraining | ✅ |
| 11 | Cloud deployment on GCP (Cloud Run + Terraform) | |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync --all-groups
cp .env.example .env          # then set SEC_USER_AGENT (FRED needs no key)
uv run pytest
```

## Data ingestion

```bash
uv run foresight ingest fred   # 7 macro series -> data/raw/fred/macro_quarterly.parquet
uv run foresight ingest sec    # SEC bulk companyfacts.zip -> data/interim/sec_facts_long.parquet
```

**SEC EDGAR.** Rather than calling the companyfacts API once per filer, the pipeline downloads SEC's nightly bulk archive (`companyfacts.zip`, one JSON per filer) and streams it into a long-format parquet table of ~47 curated US-GAAP tags from 10-Q/10-K filings. The universe is *every* XBRL filer in the archive, not just today's listed tickers, so companies that later went bankrupt or were delisted stay in the data. Filtering to current tickers would introduce survivorship bias, which is especially damaging for a distress model. Requests are throttled below SEC's 10 req/s fair-access limit with retry/backoff on 429/5xx.

**FRED.** Seven macro series are pulled from the keyless `fredgraph.csv` endpoint and averaged to calendar quarters:

| Feature | Series | Why |
|---|---|---|
| `fed_funds` | DFF | Cost of short-term borrowing |
| `cpi` | CPIAUCSL | Inflation pressure on margins |
| `unemployment` | UNRATE | Demand / labour-market cycle |
| `gdp` | GDP | Aggregate output |
| `credit_spread` | BAA10Y | Corporate credit stress (full history, unlike ICE BofA series) |
| `vix` | VIXCLS | Market risk appetite |
| `term_spread` | T10Y3M | Yield-curve inversion as a recession lead |

## Company-quarter panel

```bash
uv run foresight panel   # -> data/processed/panel.parquet + artifacts/reports/panel_validation.json
```

Built in DuckDB SQL from 30M raw XBRL facts (`src/foresight/panel/build.py`):

- **Point-in-time values.** A period is often reported several times (original filing, comparatives in later filings, amendments). The panel keeps the *first-filed* value, i.e. what was actually known at the time, never a later restatement.
- **True quarterly flows.** 10-Q cash-flow statements are year-to-date and Q4 is almost never filed on its own. Additive items are recovered by differencing cumulative facts that share a fiscal-year start (Q2 = 6M − 3M … Q4 = 12M − 9M), falling back to annual − (Q1+Q2+Q3). Directly reported quarters always win.
- **Calendar alignment.** Period ends map to calendar quarters (52/53-week years ending in early January land in Q4).
- **Complete grid.** Each company has one row per quarter between its first and last report (`is_reported=False` for gaps), so lags and forward labels are exact calendar offsets, not row offsets.
- **No imputation.** Missing stays missing; tree models handle NaN natively, and zero-filling would invent data.
- **Validation gate.** Duplicate keys or non-positive assets fail the build; missingness and the A = L + E identity are tracked in a JSON report.

Sanity check against published figures: Apple's quarter ending 2023-09-30 (derived as FY − 9M) gives net income $22.956B and revenue $89.498B, matching its 10-K.

| Panel (Nov 2026 build) | |
|---|---|
| Company-quarters | 416,480 (394,557 reported) |
| Companies | 13,576 |
| Quarters | 2009Q1 – 2026Q3 |
| Median companies per quarter | 5,982 |

## Distress label

```bash
uv run foresight label   # -> data/processed/labeled_panel.parquet + artifacts/reports/label_summary.json
```

Distress is defined from accounting data alone (no external bankruptcy database). Five warning signals are computed per company-quarter:

| Signal | Definition |
|---|---|
| `neg_income` | net income < 0 for 2 consecutive quarters |
| `neg_ocf` | operating cash flow < 0 for 2 consecutive quarters |
| `leverage_spike` | liabilities/equity up ≥ 20% vs. 4 quarters earlier |
| `low_coverage` | operating income / interest expense < 1.5 for 2 consecutive quarters |
| `re_decline` | retained earnings fell in each of the last 3 quarters |

A company is **in severe distress** when **≥ 4 of 5** signals are active. The training target is that state **2 quarters ahead** (`distress_label(t) = in_distress(t+2)`). Quarters whose future is not observed (end of history, or the company didn't report) get an *unknown* label and are excluded. They are never silently counted as healthy.

**Choosing the definition.** A looser "≥ 2 of 5 signals" rule sounds reasonable but, on the full SEC universe, flags **~40%** of all company-quarters (shells, SPACs and pre-revenue biotechs trip it constantly), and 82% of flagged companies are still flagged two quarters later. That makes it closer to a description of small-cap biotech than an early-warning target. Sweeping thresholds and size cut-offs on the 2022–23 test period (untuned XGBoost, run before the interest-expense fix described under *Drift monitoring*):

| Signals | Universe (assets at *t*) | Positive rate | Persistence-rule AUC | XGBoost AUC |
|---|---|---|---|---|
| ≥ 2 | ≥ $10M | 40% | 0.85 | 0.944 |
| ≥ 4 | ≥ $10M | 17% | 0.80 | 0.948 |
| all 5 | ≥ $10M | 4.2% | 0.72 | 0.961 |
| **≥ 4** | **≥ $1B** | **4.2%** | **0.78** | **0.967** |

The headline model uses **≥ 4 signals in companies with ≥ $1B total assets**: a rare (3.1% overall), economically meaningful event in established companies, where an early-warning signal is most actionable for lenders and counterparties. Both knobs are configurable (`DISTRESS_MIN_SIGNALS`, `MIN_TOTAL_ASSETS`).

| Labels (≥ 4 signals, ≥ $1B) | |
|---|---|
| Labeled company-quarters | 142,116 |
| Positive rate | 3.10% |
| P(still distressed in 2q \| distressed now) | 51% |
| P(newly distressed in 2q \| healthy now) | 1.7% |

## Features & data bias analysis

```bash
uv run foresight profiles   # SIC industry per company (SEC submissions API)
uv run foresight features   # -> data/processed/features.parquet + docs/reports/bias_report.md
```

**135 point-in-time features** (`src/foresight/features/engineer.py`), every one computed only from data available at quarter *t*, enforced by a test that scrambles all future data and asserts past features don't change:

| Group | Examples |
|---|---|
| Liquidity | current, quick and cash ratios; working capital / assets; cash runway in quarters |
| Leverage | debt/assets, debt/equity, long-term debt/assets, negative-equity flag |
| Profitability | ROA, ROE, net/operating/gross margin, accruals / assets |
| Coverage & cash flow | interest coverage, OCF / assets, OCF / liabilities, capex / assets |
| Altman Z'' | four components + score (non-manufacturer version, EBIT annualised) |
| Dynamics | q/q and y/y changes, 4- and 8-quarter rolling mean and volatility, y/y growth |
| Persistence | loss streak, negative-OCF streak, losses in last 4q, today's five warning signals |
| Macro | Fed funds, unemployment, credit and term spreads, VIX, inflation and GDP growth y/y, firm × macro interactions |

Clip limits for outliers are **fitted on the training split only** (in the modelling pipeline), not on the full dataset.

**Data-level bias report** ([docs/reports/bias_report.md](docs/reports/bias_report.md)), generated before any model is trained:

- **Sector:** severe-distress base rates range from 1.3% (Finance/Insurance/Real Estate) to 5.9% (Services), and banks have no classified balance sheet (current assets missing 92% of the time). Per-sector model performance is therefore checked after training.
- **Size:** $1–5B companies are distressed 5× as often as $20B+ companies (4.4% vs 0.9%).
- **Era:** the base rate rose from 2.2% (2010–19) to 4.3% (2020+).
- **Drift:** macro features are out of range in 2022–23 (inflation and rate shock), and are reported separately because their drift reflects the economic regime rather than data quality. Among firm-level features, the cash-flow family drifts mostly because XBRL coverage improved (operating cash flow missing 17% → 1.5%). Company age was capped at 5 years after the report showed it acting as a proxy for calendar time.

## Evaluation design

**Out-of-time splits** (`src/foresight/modeling/splits.py`), by calendar year so every evaluation period lies strictly after the data the model learned from:

| Split | Years | Purpose |
|---|---|---|
| Train | 2010–2019 | fit |
| Validation | 2020–2021 | early stopping, Optuna tuning, decision threshold |
| Test | 2022–2023 | headline metrics, slice analysis |
| Holdout | 2024+ | later out-of-time check |

An **embargo** removes the last 2 quarters before each boundary: their labels describe quarters inside the next split, so keeping them would leak evaluation-period outcomes into training. Outlier clip limits are fitted on the training split only.

**Metrics** (`src/foresight/modeling/metrics.py`):

- **ROC-AUC** measures ranking quality. **PR-AUC** is more informative at a ~3% base rate.
- **Recall / Precision @ top 5%** match how the tool is used: an analyst reviews the riskiest 5% of companies.
- **Brier score** measures calibration. **F1** is reported at a threshold tuned on validation and applied unchanged to test.
- **Onset ROC-AUC** is computed only on companies *not* in distress today. This separates genuine early warning from "companies in trouble stay in trouble".

**Baselines the model must beat** (`src/foresight/modeling/baselines.py`):

1. **Persistence:** predict distress next if distressed now.
2. **Signal count:** rank by how many of the five warning signals are active today.
3. **Logistic regression:** winsorise, median-impute with missing-indicators, scale, L2-regularised and class-balanced.

## Model & results

```bash
uv run foresight train --trials 25   # -> artifacts/model/ (+ every run in MLflow)
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

`src/foresight/modeling/train.py`:

1. Baselines fitted and scored.
2. XGBoost with class weighting (`scale_pos_weight` ≈ 46) and early stopping on validation ROC-AUC.
3. **Optuna** TPE search (25 trials) over depth, learning rate, subsampling, column sampling, min child weight, L1/L2 and gamma. Every trial is a nested MLflow run.
4. Decision threshold chosen on validation (max F1).
5. **Refit on train + validation**, with the number of trees scaled to the larger set.
6. Test and holdout evaluation, per-slice metrics, and SHAP (XGBoost TreeSHAP via `pred_contribs`).
7. Model package written: booster, train-fitted preprocessor, and `manifest.json` (version, metrics, params, data fingerprint, MLflow run id).
8. **Quality gate:** the run exits non-zero if test ROC-AUC < 0.80.

![Model vs baselines](docs/images/model_vs_baselines.png)

| 2022–23 test set (14,569 company-quarters, 5.0% positive) | ROC-AUC | PR-AUC | Recall@5% | Precision@5% | Brier | Onset ROC-AUC |
|---|---|---|---|---|---|---|
| Persistence rule | 0.781 | 0.367 | 0.584 | 0.579 | 0.041 | 0.500 |
| Signal-count rule | 0.935 | 0.497 | 0.588 | 0.583 | 0.056 | 0.873 |
| Logistic regression | 0.964 | 0.630 | 0.584 | 0.579 | 0.096 | 0.945 |
| **XGBoost (tuned)** | **0.971** | **0.651** | **0.610** | **0.605** | 0.055 | **0.959** |
| XGBoost, 2024+ holdout (3.7% positive) | 0.970 | 0.555 | 0.655 | 0.490 | 0.044 | 0.962 |

**Reading the numbers.**
- *Persistence* ("still in trouble") explains part of the problem but has no ranking ability among healthy firms (onset AUC 0.50).
- The tuned model keeps **0.959 AUC on currently-healthy companies**, so it flags deterioration *before* the warning signals fire.
- At the validation-tuned threshold, test F1 is 0.62.
- With 5.0% positives, a perfect ranking would put almost every distressed company in the top 5%. The model's top 5% catches 61% of them at 60% precision. In the 2024+ holdout (3.7% positives) the same cut catches 65% at 49% precision.
- Class weighting optimises ranking, not calibration, so the Brier score is behind the persistence rule's. The scores are risk rankings, not calibrated probabilities.

**What drives predictions.** The top drivers are current and recent profitability (net income, ROA, losses in the last 4 quarters), interest coverage, and how many warning signals are already active, followed by leverage *changes* and cash-flow trends.

![SHAP importance](docs/images/shap_importance.png)

**Per-slice performance** ([docs/reports/slice_metrics.csv](docs/reports/slice_metrics.csv)): no sector, size band or year falls more than 3.5 points of ROC-AUC below the overall score (worst: Retail 0.937, Services 0.939; best among large sectors: Finance 0.980). This is well inside the 10-point tolerance, so no slice-specific thresholds are applied. Recall@5% is lower in the $1–5B band (0.45), because that band holds most positives (7.8% base rate) and a fixed top-5% cut cannot reach them all.

**Tuning note.** The best trial (depth 6, learning rate 0.017, strong regularisation: min child weight 49, L2 19) lifts validation ROC-AUC from 0.951 (default XGBoost) to 0.957.

## Inference API

```bash
uv run foresight score   # batch-score every active company -> artifacts/scores/
uv run foresight serve   # FastAPI on http://127.0.0.1:8000  (docs at /docs)
```

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | liveness + which artifacts are loaded |
| GET | `/model/info` | model card: version, test metrics, threshold, MLflow run id |
| POST | `/predict` | probability, risk level and top-3 SHAP drivers for a CIK/ticker (latest or given quarter) |
| GET | `/alerts?threshold=&sector=&limit=` | active companies above the threshold from the latest batch |
| GET | `/companies/{cik or ticker}` | profile and recent fundamentals |
| GET | `/drift` | latest drift-monitoring report |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"ticker": "AAPL"}'
```
```json
{
  "cik": "0000320193", "company_name": "Apple Inc.", "ticker": "AAPL", "quarter": "2026Q3",
  "distress_probability": 0.000333, "risk_level": "low", "horizon_quarters": 2,
  "top_features": [{"feature": "net_income", "shap": -0.9158},
                   {"feature": "interest_coverage", "shap": -0.7332},
                   {"feature": "roa", "shap": -0.5642}],
  "model_version": "20261128213732"
}
```

**Batch scoring** only covers *active* companies: their latest filing must be within the last 4 quarters and they must still be ≥ $1B at that filing, so acquired, delisted or shrunken companies drop off the watchlist. Every score carries `model_version` and `scored_at` for traceability. On the 2026Q3 data, 120 of 2,564 active companies score above the validation-tuned threshold.

**Known limitation.** The label is accounting-based, so well-funded pre-revenue companies (clinical-stage biotechs, mining developers, early-stage aerospace) with ≥ $1B in assets but sustained losses and cash burn rank highly. That reflects their accounting profile rather than near-term default risk. A market-data or credit-event label would separate the two; see *Next steps*.

## Dashboard

```bash
uv run streamlit run src/foresight/dashboard/app.py   # http://localhost:8501
```

| Page | What it shows |
|---|---|
| **Watchlist** | active companies above an adjustable probability threshold; sector and size filters; CSV export |
| **Company explorer** | current probability and risk band, quarterly risk trend, and the SHAP drivers of the latest score |
| **Model health** | model card (test ROC-AUC, Recall@5%, PR-AUC, quality gate), baseline comparison table, global SHAP importance, per-slice performance |
| **Monitoring** | latest drift report: status, alerting features, retrain recommendation |

The dashboard reads the files the pipeline writes (`artifacts/model`, `artifacts/scores`, `artifacts/monitoring`). Its data-access layer is plain pandas and unit-tested, and the Streamlit script itself is smoke-tested headlessly with `streamlit.testing.AppTest`.

## Drift monitoring & retraining trigger

```bash
uv run foresight drift   # -> artifacts/monitoring/drift_report.json (+ retrain_flag.json when triggered)
```

`src/foresight/monitoring/drift.py` compares the training population (2010–19) with the most recent four quarters:

| Check | Trigger |
|---|---|
| Share of firm-level features with PSI ≥ 0.25 | > 20% |
| **Importance-weighted PSI** (weights = mean \|SHAP\|) | > 0.15 |
| PSI of the model's score distribution | > 0.25 |
| Model age | > 180 days |

Macro features are reported but excluded from the trigger, because scoring through a new economic regime is the model's job, not a data defect. When any trigger fires, `retrain_flag.json` is written; the orchestrator's branch task reads it and launches the retraining DAG, whose quality gate decides whether the new model ships.

**What the first run found.** On 2025Q4–2026Q3 data the importance-weighted PSI was **0.19** and a retrain was recommended. The top drifting features were `interest_expense` (PSI 1.57), `interest_to_assets` (1.51) and `interest_coverage` (0.75), the model's #2 feature. Tracing it back to the raw facts showed a **US-GAAP taxonomy change**: filers using the `InterestExpense` tag fell from ~4,300 (2020–22) to 1,347 (2025) as companies moved to `InterestExpenseNonoperating`, `InterestExpenseOperating` and `InterestExpenseDebt`. Recent companies therefore looked as if they had no interest expense at all. This was a data-pipeline break rather than an economic shift, and it was caught by the monitor rather than by a silently degrading model.

**The fix.** Interest expense is now taken from `InterestExpense` when present, otherwise from `InterestExpenseNonoperating` + `InterestExpenseOperating`, otherwise from `InterestExpenseDebt`. After rebuilding the pipeline:

| | Before | After |
|---|---|---|
| Interest expense missing, 2020+ filings | 44.5% | 24.0% |
| `interest_expense` / `interest_to_assets` / `interest_coverage` PSI | 1.57 / 1.51 / 0.75 | below alert level |
| Importance-weighted PSI | 0.19 (retrain) | 0.10 (no retrain) |
| Overall label positive rate | 2.66% | 3.10% |
| 2024+ holdout positive rate | 1.8% | 3.7% |
| Test ROC-AUC / holdout ROC-AUC | 0.972 / 0.974 | 0.971 / 0.970 |
| Holdout PR-AUC | 0.441 | 0.555 |

The break hit the **label** as well as the features: `low_coverage` is one of the five warning signals, so companies on the new tags could not trip it, and 2024+ distress was undercounted by about half. With complete labels the holdout is a harder but more honest test. ROC-AUC is essentially unchanged, PR-AUC rises, and Recall@5% falls from 0.80 to 0.65, largely because there are twice as many true positives competing for the same top 5%.

## Running the stack: Docker, DVC, Airflow

**Docker Compose.** One image (`docker/Dockerfile`, Python 3.12 slim, non-root, dependencies installed from `uv.lock`) runs every service:

```bash
docker compose up -d                                  # API :8000, dashboard :8501, MLflow :5000
docker compose --profile pipeline run --rm pipeline   # end-to-end rebuild inside a container
docker compose --profile airflow up -d                # Airflow UI :8080 (needs ~2 GB RAM)
```

`data/` and `artifacts/` are mounted volumes, so containers share the pipeline outputs. The API has a health check, and MLflow runs a single worker (2.3 → 1.1 GB RAM).

**DVC** (`dvc.yaml`) describes the 9-stage pipeline with explicit inputs and outputs. `uv run dvc repro` re-runs only what changed (a change to `src/foresight/features` re-runs features → train → score/drift but not ingestion), and `dvc metrics show` reads panel, label, model and drift metrics. All raw data comes from public SEC/FRED endpoints, so every artifact can be rebuilt from scratch.

```
ingest_sec   ingest_fred
        \     /
         panel
        /     \
    label    profiles
        \     /
       features
      /    |    \
  drift  train  score
```

**Airflow** (`orchestration/dags/foresight_pipeline.py`) has two DAGs, verified to load without import errors in the official `apache/airflow:2.10.5` image:

- `foresight_refresh` (weekly): ingest → panel → label → profiles → features → score → drift check → **branch**. If the drift monitor wrote `retrain_flag.json`, it triggers `foresight_retrain`; otherwise it does nothing. Both branches were tested with `airflow tasks test` against a real flag.
- `foresight_retrain` (triggered): train with quality gate → re-score → new drift baseline. A model that fails the gate exits non-zero, so it is never promoted.

Tasks call the `foresight` CLI in an isolated virtualenv inside the Airflow image (`docker/Dockerfile.airflow`), keeping Airflow's and the project's dependencies separate.

## Repository layout

```
src/foresight/     # Python package
tests/             # pytest suite
configs/           # model & pipeline configuration
data/              # local data (git-ignored)
```

## License

MIT
