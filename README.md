# Foresight-ML

[![CI](https://github.com/monu4959/Foresight-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/monu4959/Foresight-ML/actions/workflows/ci.yml) [![Deploy](https://github.com/monu4959/Foresight-ML/actions/workflows/deploy.yml/badge.svg)](https://github.com/monu4959/Foresight-ML/actions/workflows/deploy.yml)

**Corporate financial distress early-warning system.** Predicts which public companies are likely to enter financial distress in the coming quarters, and which are likely to file for bankruptcy within a year, using SEC EDGAR XBRL filings, SEC filing histories and FRED macroeconomic indicators.

**Live:** [dashboard](https://foresight-dashboard-6lv3ntxssq-uc.a.run.app) · [API docs](https://foresight-api-6lv3ntxssq-uc.a.run.app/docs) on Google Cloud Run (scales to zero, so the first request may take a few seconds).

**Results (2022–23 out-of-time test set):**

| Model | Base rate | ROC-AUC | PR-AUC | Recall@top-5% | ROC-AUC, currently-healthy companies | 2024+ holdout ROC-AUC |
|---|---|---|---|---|---|---|
| Accounting distress in 2 quarters (assets ≥ $1B) | 4.7% | **0.970** | **0.624** | 0.62 | 0.958 | 0.969 |
| Bankruptcy filing within 1 year (assets ≥ $250M) | 0.7% | **0.906** | **0.247** | 0.66 | 0.892 | 0.955 |

Both models output **calibrated probabilities** (expected calibration error ≤ 0.004 on test and holdout).

## Problem

Lenders, investors and suppliers need early signals that a counterparty is deteriorating. Foresight-ML builds a quarterly panel of every SEC filer's fundamentals, joins macro conditions, and gives each company two calibrated probabilities: entering **accounting distress** within 2 quarters, and **filing for bankruptcy** within a year. Every score comes with the SHAP drivers behind it.

## How it works

```
SEC companyfacts.zip    SEC submissions.zip    FRED macro series
 (XBRL fundamentals)     (8-K item codes)       (7 series)
         │                      │                      │
         └──────────────────────┼──────────────────────┘
                                ▼
           DuckDB company-quarter panel (point-in-time, first-filed values)
                                ▼
           labels: accounting distress in 2q · bankruptcy filing in 4q
                                ▼
           144 features (no look-ahead, enforced by a test)
                                ▼
           XGBoost × 2: Optuna tuning, Platt calibration, quality gate
                                ▼
           batch scores + SHAP drivers ──► FastAPI · Streamlit dashboard
                                ▼
           drift monitor (PSI) ──► retrain flag
```

| Layer | Tools |
|---|---|
| Data | SEC EDGAR bulk archives, FRED, DuckDB, pandas, parquet |
| Modelling | XGBoost, Optuna, scikit-learn (baselines, calibration), SHAP, MLflow |
| Serving | FastAPI, Streamlit |
| Pipeline | DVC (11 stages), Airflow DAGs, Docker Compose |
| Cloud | Google Cloud Run (services + job), Cloud Scheduler, Cloud Storage, Artifact Registry, Secret Manager, Terraform |
| Quality | pytest (118 tests), ruff, mypy, GitHub Actions CI/CD with Workload Identity Federation |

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
| 10b | Calibrated probabilities, bankruptcy label + model, market-value features | ✅ |
| 11 | Cloud deployment on GCP (Cloud Run + Terraform) | ✅ |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync --all-groups
cp .env.example .env          # then set SEC_USER_AGENT (FRED needs no key)
uv run pytest

uv run dvc repro              # full pipeline, incremental (~25 min from scratch, ~3 GB of SEC downloads)
uv run foresight pipeline     # or: every stage with fresh downloads, no DVC
uv run foresight serve        # API on :8000; dashboard: uv run streamlit run src/foresight/dashboard/app.py
```

Each stage is also a separate command (`ingest`, `panel`, `label`, `profiles`, `features`, `train`, `score`, `drift`), described in the sections below.

## Data ingestion

```bash
uv run foresight ingest fred   # 7 macro series -> data/raw/fred/macro_quarterly.parquet
uv run foresight ingest sec    # SEC bulk companyfacts.zip -> data/interim/sec_facts_long.parquet
uv run foresight ingest events # SEC bulk submissions.zip -> data/interim/sec_events.parquet
```

**SEC EDGAR.** Rather than calling the companyfacts API once per filer, the pipeline downloads SEC's nightly bulk archive (`companyfacts.zip`, one JSON per filer) and streams it into a long-format parquet table of ~50 curated US-GAAP tags from 10-Q/10-K filings, plus two cover-page (`dei`) tags: public float and shares outstanding. The universe is *every* XBRL filer in the archive, not just today's listed tickers, so companies that later went bankrupt or were delisted stay in the data. Filtering to current tickers would introduce survivorship bias, which is especially damaging for a distress model. Requests are throttled below SEC's 10 req/s fair-access limit with retry/backoff on 429/5xx.

**SEC filing histories.** The nightly `submissions.zip` archive (1.6 GB, one JSON per filer plus overflow pages) lists every filing with its Form 8-K item codes. `src/foresight/ingestion/events.py` extracts Item 1.03 (bankruptcy or receivership) and Item 2.04 (acceleration of a debt obligation) filings for every XBRL filer, including those that later disappeared.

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
- **Market value of equity.** `dei:EntityPublicFloat` is measured at the end of fiscal Q2 but only published with the 10-K months later, so cover-page values are keyed by the quarter they were *filed* and carried forward as-of (at most 6 quarters). Attaching them to the quarter they measure would leak the future (`src/foresight/panel/market.py`).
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

The first label is defined from accounting data alone. A second, outcome-based label (bankruptcy filings) follows in the next section. Five warning signals are computed per company-quarter:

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

## Bankruptcy label

The accounting label is built from the same ratios the model sees, so part of its accuracy is mechanical, and cash-rich pre-revenue companies look "distressed" by construction. The second label is an **outcome that companies must legally disclose**: a Form 8-K **Item 1.03** filing (bankruptcy or receivership) within the next **4 quarters**, the usual one-year horizon for default prediction (`src/foresight/labeling/credit.py`).

- **First event of an episode only.** A filing counts only when the company had no Item 1.03 filing in the previous 8 quarters, so a plan-confirmation or emergence 8-K does not count as a second bankruptcy.
- **Unknown, not negative**, while a company is already inside an episode (its outcome is ambiguous), and when the 4-quarter window runs past the data.
- **No future report required.** Bankrupt companies often stop filing 10-Qs before the event; requiring a future report (as the accounting label does) would drop exactly the positives.
- **Item 2.04 is not a label.** Spot checks showed that only ~10% of large companies' first 2.04 filings were followed by bankruptcy within two years, because the item also covers routine early redemptions and refinancings (filers included Campbell's, CDW, The New York Times and W. R. Berkley). It is kept as a weak feature. Item 3.01 (delisting notice) is excluded for the same reason: it is also filed for exchange transfers and completed mergers.

Sanity check: yearly filing counts peak in 2016 (energy), 2020 (COVID) and 2023–24 (rate rises), and well-known cases (Weatherford 2019; Hertz, Noble and Denbury 2020) appear where expected.

| Labels (bankruptcy within 4q, assets ≥ $250M) | |
|---|---|
| Labeled company-quarters | 203,483 |
| Positive rate | 0.62% (1,266 company-quarters) |
| Rate when the accounting label says *distressed now* | 3.5% |
| Rate when the accounting label says *healthy now* | 0.46% |

The universe is wider than the accounting model's (≥ $250M vs ≥ $1B) because bankruptcies of $1B+ companies are rare: the 2022–23 test set would hold only ~100 positives. The two labels are related but far from the same: 70% of bankruptcy positives come from companies the accounting label calls healthy at the time.

## Features & data bias analysis

```bash
uv run foresight profiles   # SIC industry per company (SEC submissions API)
uv run foresight features   # -> data/processed/features.parquet + docs/reports/bias_report.md
```

**144 point-in-time features** (`src/foresight/features/engineer.py`), every one computed only from data available at quarter *t*, enforced by a test that scrambles all future data and asserts past features don't change:

| Group | Examples |
|---|---|
| Liquidity | current, quick and cash ratios; working capital / assets; cash runway in quarters |
| Leverage | debt/assets, debt/equity, long-term debt/assets, negative-equity flag |
| Profitability | ROA, ROE, net/operating/gross margin, accruals / assets |
| Coverage & cash flow | interest coverage, OCF / assets, OCF / liabilities, capex / assets |
| Altman Z'' | four components + score (non-manufacturer version, EBIT annualised) |
| Dynamics | q/q and y/y changes, 4- and 8-quarter rolling mean and volatility, y/y growth |
| Persistence | loss streak, negative-OCF streak, losses in last 4q, today's five warning signals |
| Market value | public float / liabilities (market-value Altman X4), float / assets, float / book equity, float change, share dilution y/y, float age |
| Event history | prior bankruptcy filings, Item 2.04 filings in the last 4 quarters |
| Macro | Fed funds, unemployment, credit and term spreads, VIX, inflation and GDP growth y/y, firm × macro interactions |

**Why public float instead of stock prices.** Free price feeds only cover tickers that still trade. A company that delisted in 2024 has no prices for 2018 either, so "has no price data" would quietly tell the model which companies fail later. Public float comes from the same SEC archive as the fundamentals, delisted filers included, and covers 85–90% of large filers from 2012. It is annual rather than daily, so it captures falls in equity value but not volatility.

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

An **embargo** removes the last *horizon* quarters (2 for distress, 4 for bankruptcy) before the train/validation and validation/test boundaries: their labels describe quarters inside the next split, and the final model is refit on train + validation, so keeping them would leak evaluation-period outcomes into training. Test and holdout are both evaluation-only, so no embargo is needed between them. Outlier clip limits are fitted on the training split only.

**Metrics** (`src/foresight/modeling/metrics.py`):

- **ROC-AUC** measures ranking quality. **PR-AUC** is more informative at a ~3% base rate.
- **Recall / Precision @ top 5%** match how the tool is used: an analyst reviews the riskiest 5% of companies.
- **Brier score** and **expected calibration error** (ECE, equal-count deciles) measure whether probabilities can be taken literally. **F1** is reported at a threshold tuned on validation and applied unchanged to test.
- **Onset ROC-AUC** is computed only on companies *not* in distress today. This separates genuine early warning from "companies in trouble stay in trouble".

**Baselines the model must beat** (`src/foresight/modeling/baselines.py`):

1. **Persistence:** predict distress next if distressed now.
2. **Signal count:** rank by how many of the five warning signals are active today.
3. **Logistic regression:** winsorise, median-impute with missing-indicators, scale, L2-regularised and class-balanced.

## Model & results

```bash
uv run foresight train --trials 25                   # accounting distress -> artifacts/model/
uv run foresight train --target credit --trials 25   # bankruptcy -> artifacts/model_credit/
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

`src/foresight/modeling/train.py`:

1. Baselines fitted and scored.
2. XGBoost with class weighting (`scale_pos_weight` ≈ 46) and early stopping on validation ROC-AUC.
3. **Optuna** TPE search (25 trials) over depth, learning rate, subsampling, column sampling, min child weight, L1/L2 and gamma. Every trial is a nested MLflow run.
4. **Platt calibration** and the decision threshold (max F1), both fitted on validation predictions of the train-only tuned model.
5. **Refit on train + validation**, with the number of trees scaled to the larger set.
6. Test and holdout evaluation, per-slice metrics, and SHAP (XGBoost TreeSHAP via `pred_contribs`).
7. Model package written: booster, train-fitted preprocessor, and `manifest.json` (version, metrics, params, data fingerprint, MLflow run id).
8. **Quality gate:** the run exits non-zero if test ROC-AUC < 0.80.

![Model vs baselines](docs/images/model_vs_baselines.png)

### Accounting-distress model

| 2022–23 test set (19,382 company-quarters, 4.7% positive) | ROC-AUC | PR-AUC | Recall@5% | Precision@5% | Brier | Onset ROC-AUC |
|---|---|---|---|---|---|---|
| Persistence rule | 0.776 | 0.351 | 0.573 | 0.534 | 0.039 | 0.500 |
| Signal-count rule | 0.934 | 0.475 | 0.582 | 0.542 | 0.055 | 0.874 |
| Logistic regression | 0.964 | 0.597 | 0.587 | 0.547 | 0.096 | 0.946 |
| **XGBoost (tuned, calibrated)** | **0.970** | **0.624** | **0.619** | **0.577** | **0.026** | **0.958** |
| XGBoost, 2024+ holdout (3.7% positive) | 0.969 | 0.541 | 0.653 | 0.489 | 0.023 | 0.961 |

**Reading the numbers.**
- *Persistence* ("still in trouble") explains part of the problem but has no ranking ability among healthy firms (onset AUC 0.50).
- The tuned model keeps **0.958 AUC on currently-healthy companies**, so it flags deterioration *before* the warning signals fire.
- At the validation-tuned threshold, test F1 is 0.60.
- With 4.7% positives, a perfect ranking would put almost every distressed company in the top 5%. The model's top 5% catches 62% of them at 58% precision. In the 2024+ holdout (3.7% positives) the same cut catches 65% at 49% precision.
- The gain over logistic regression is real but modest (0.970 vs 0.964): most of the signal is in the financial ratios themselves.

**Calibration.** Class weighting (`scale_pos_weight` ≈ 46) makes raw XGBoost scores rank well but overstate risk: in the riskiest tenth of test companies the raw score averaged 0.84 against an observed rate of 0.40 (calibrated: 0.41). Platt scaling (`p = sigmoid(a·logit(s) + b)`, fitted on validation) is monotone, so every ranking metric is unchanged, and it brings the Brier score from 0.050 to **0.026** (better than the persistence rule) and ECE from 0.060 to **0.004**. The holdout confirms it (Brier 0.043 → 0.023, ECE 0.051 → 0.002). Each model package includes the reliability table (`calibration.csv`).

![Calibration](docs/images/calibration.png)

**What drives predictions.** The top drivers are current and recent profitability (net income, ROA, losses in the last 4 quarters), interest coverage, and how many warning signals are already active, followed by leverage *changes* and cash-flow trends.

![SHAP importance](docs/images/shap_importance.png)

**Per-slice performance** ([docs/reports/slice_metrics.csv](docs/reports/slice_metrics.csv)): no sector, size band or year falls more than 3.4 points of ROC-AUC below the overall score (worst: Mining 0.936, Services 0.937, Retail 0.939; best among large sectors: Finance 0.979). This is well inside the 10-point tolerance, so no slice-specific thresholds are applied. Recall@5% is lower in the $1–5B band (0.46), because that band holds most positives (7.2% base rate) and a fixed top-5% cut cannot reach them all.

**Tuning note.** The best trial (depth 6, learning rate 0.046, strong regularisation: L2 17, L1 5) lifts validation ROC-AUC from 0.951 (default XGBoost) to 0.957.

### Bankruptcy model

Same pipeline (Optuna, Platt calibration, refit on train + validation, quality gate), trained on the bankruptcy label with a 4-quarter horizon in companies with ≥ $250M of assets.

![Bankruptcy model vs baselines](docs/images/credit_vs_baselines.png)

| 2022–23 test set (28,530 company-quarters, 202 positives, 0.71%) | ROC-AUC | PR-AUC | Recall@5% | Precision@5% | Brier | Onset ROC-AUC |
|---|---|---|---|---|---|---|
| Persistence rule (accounting distress now) | 0.701 | 0.021 | 0.307 | 0.043 | 0.100 | 0.500 |
| Signal-count rule | 0.839 | 0.032 | 0.337 | 0.048 | 0.122 | 0.797 |
| Logistic regression | 0.851 | 0.134 | 0.604 | 0.085 | 0.084 | 0.816 |
| **XGBoost (tuned, calibrated)** | **0.906** | **0.247** | **0.663** | **0.094** | **0.006** | **0.892** |
| XGBoost, 2024+ holdout (122 positives, 0.52%) | 0.955 | 0.167 | 0.787 | 0.081 | 0.005 | 0.950 |

**Reading the numbers.**
- This is a much harder problem than the accounting label, and the honest one: the target is a legal event, not a function of the inputs. ROC-AUC is lower (0.906), but the model's lead over logistic regression is far larger (+0.055 vs +0.006), so here the trees earn their keep.
- PR-AUC 0.247 is **35× the base rate**. Two-thirds of the companies that file within a year are in the riskiest 5% (79% in the holdout).
- Precision@5% is low (9%) because there are 7× more flagged companies than bankruptcies. The top 5% is a review list, not a forecast that each company will fail.
- "Onset" here means companies the *accounting* label calls healthy today: 0.892 shows it catches bankruptcies the accounting model would miss.

**What drives it** ([credit SHAP](docs/images/credit_shap_importance.png)): return on equity, then **market value of equity relative to liabilities and to assets** (#2 and #3 of 144 features), recent ROA, cash flow, working capital, goodwill (write-down risk) and credit spread × leverage. It is close to a structural credit-risk view: thin equity cushion plus weak profits.

**Do the market features help? (ablation)** Both models were retrained without the eight public-float features, with the same splits, search and seed:

| | Bankruptcy, test | Bankruptcy, holdout | Distress, test | Distress, holdout |
|---|---|---|---|---|
| ROC-AUC without → with | 0.897 → **0.906** | 0.950 → **0.955** | 0.970 → 0.970 | 0.969 → 0.969 |
| PR-AUC without → with | 0.223 → **0.247** | 0.156 → **0.167** | 0.628 → 0.624 | 0.535 → 0.541 |
| Onset ROC-AUC without → with | 0.864 → **0.892** | 0.940 → **0.950** | 0.958 → 0.958 | 0.959 → 0.961 |

A modest, consistent gain for bankruptcy prediction and no effect on the accounting label, as expected (that label is *defined* by accounting ratios). With ~200 test positives these are single-run differences, not confidence intervals.

**Weak slices** ([docs/reports/credit_slice_metrics.csv](docs/reports/credit_slice_metrics.csv)): Finance/Insurance/Real Estate is hardest (ROC-AUC 0.77, mostly banks and REITs, whose balance sheets look different), and the $20B+ band has only ~4 test positives, so its AUC is noise.

## Inference API

```bash
uv run foresight score   # batch-score every active company -> artifacts/scores/
uv run foresight serve   # FastAPI on http://127.0.0.1:8000  (docs at /docs)
```

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | liveness + which artifacts are loaded |
| GET | `/model/info` | model card: version, test metrics, threshold, MLflow run id |
| POST | `/predict` | distress probability, risk level, top-3 SHAP drivers and 1-year bankruptcy probability for a CIK/ticker (latest or given quarter) |
| GET | `/alerts?threshold=&sector=&limit=` | active companies above the threshold from the latest batch |
| GET | `/companies/{cik or ticker}` | profile and recent fundamentals |
| GET | `/drift` | latest drift-monitoring report |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"ticker": "AAPL"}'
```
```json
{
  "cik": "0000320193", "company_name": "Apple Inc.", "ticker": "AAPL", "quarter": "2026Q3",
  "distress_probability": 0.000775, "risk_level": "low", "horizon_quarters": 2,
  "top_features": [{"feature": "net_income", "shap": -1.3052},
                   {"feature": "interest_coverage", "shap": -0.836},
                   {"feature": "losses_last_4q", "shap": -0.6557}],
  "model_version": "20261201210758",
  "bankruptcy_probability_1y": 1.7e-05, "bankruptcy_model_version": "20261201211516"
}
```

**Batch scoring** only covers *active* companies: their latest filing must be within the last 4 quarters and they must still be ≥ $1B at that filing, so acquired, delisted or shrunken companies drop off the watchlist. Every score carries `model_version` and `scored_at` for traceability. On the 2026Q3 data, 124 of 2,564 active companies score above the validation-tuned distress threshold. When `artifacts/model_credit` exists, every score also carries `bankruptcy_probability_1y` (the API and dashboard work without it).

**Two scores, two questions.** The accounting label flags well-funded pre-revenue companies (clinical-stage biotechs, mining developers, early-stage aerospace) because sustained losses and cash burn *are* its definition. The bankruptcy model separates them: biotech and pharma make up 40% of the 30 highest distress scores but 3% of the 30 highest bankruptcy scores, and the two top-30 lists share only 4 companies. The top three distress alerts today (two clinical-stage biotechs and an eVTOL developer) have bankruptcy probabilities below 0.02%. The bankruptcy list is led by companies such as Mercer International and Getty Images, whose tickers now carry the "Q" suffix that exchanges give to companies in bankruptcy proceedings.

## Dashboard

```bash
uv run streamlit run src/foresight/dashboard/app.py   # http://localhost:8501
```

| Page | What it shows |
|---|---|
| **Watchlist** | active companies above an adjustable probability threshold, with their 1-year bankruptcy probability; sector and size filters; CSV export |
| **Company explorer** | current distress and bankruptcy probabilities, risk band, quarterly risk trend, and the SHAP drivers of the latest score |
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
docker compose --profile pipeline run --rm pipeline   # `foresight pipeline`: fresh downloads + retrain
docker compose --profile airflow up -d                # Airflow UI :8080 (needs ~2 GB RAM)
```

`data/` and `artifacts/` are mounted volumes, so containers share the pipeline outputs. The API has a health check, and MLflow runs a single worker (2.3 → 1.1 GB RAM).

**DVC** (`dvc.yaml`) describes the 11-stage pipeline with explicit inputs and outputs. `uv run dvc repro` re-runs only what changed (a change to `src/foresight/features` re-runs features → train → score/drift but not ingestion), and `dvc metrics show` reads panel, label, model and drift metrics. All raw data comes from public SEC/FRED endpoints, so every artifact can be rebuilt from scratch.

```
ingest_sec ─────┬──────── ingest_fred
     │          │              │
ingest_events   └──► panel ◄───┘
     │                │    │
     └──────► label ◄─┘  profiles
                │          │
                └► features ◄┘
                   │      │
                 train  train_credit
                 │   │
              score  drift
```

**Airflow** (`orchestration/dags/foresight_pipeline.py`) has two DAGs, verified to load without import errors in the official `apache/airflow:2.10.5` image:

- `foresight_refresh` (weekly): ingest (facts, bankruptcy events, macro) → panel → label → profiles → features → score → drift check → **branch**. If the drift monitor wrote `retrain_flag.json`, it triggers `foresight_retrain`; otherwise it does nothing. Both branches were tested with `airflow tasks test` against a real flag.
- `foresight_retrain` (triggered): train with quality gate → re-score → new drift baseline, and the bankruptcy model is retrained alongside. Each model trains into a candidate folder and replaces the served package only if it passes the gate; a failure exits non-zero and leaves the previous model in place.

Tasks call the `foresight` CLI in an isolated virtualenv inside the Airflow image (`docker/Dockerfile.airflow`), keeping Airflow's and the project's dependencies separate.

## Cloud deployment (GCP)

Everything is defined in Terraform ([`infra/`](infra/README.md)) and runs for about $1 a month:

```
GitHub main ──CI──► Deploy workflow ──image──► Artifact Registry
                    (keyless: Workload            │
                     Identity Federation)         ├──► Cloud Run: API        ┐ scale to zero,
                                                  ├──► Cloud Run: dashboard  ┘ bucket mounted read-only
                                                  └──► Cloud Run job: foresight pipeline
                                                         4 vCPU / 16 GiB, monthly via Cloud Scheduler,
                                                         bucket mounted read-write
```

- **Serving.** The API and dashboard are Cloud Run services with `min_instances = 0` and CPU allocated only during requests, so an idle demo costs nothing. Both mount the data bucket read-only with Cloud Storage FUSE. The API loads a 12-quarter feature snapshot (53 MB) that batch scoring writes, instead of the 258 MB history.
- **Retraining.** A Cloud Run job runs `foresight pipeline` on the 3rd of each month: fresh SEC downloads → panel → labels → features → both models → scores → drift. Each model trains into a candidate folder and replaces the served package only if it passes the quality gate; if one fails, scoring still runs on the previous model and the job exits non-zero. This replaces managed Airflow (Cloud Composer, ~$300+/month); the DAGs remain for local orchestration.
- **Security.** Separate service accounts for serving (read-only bucket), the pipeline (read-write bucket, the one secret) and the scheduler (may only start the job). The SEC contact string lives in Secret Manager and is added outside Terraform, so it's not in state. GitHub Actions deploys through Workload Identity Federation restricted to `main` of this repository; there are no service-account keys.
- **Cost guard.** A budget alert at 50/90/100% of $10/month counts usage before credits.
- **Experiment tracking stays local.** In the job MLflow writes to a throwaway SQLite file (SQLite doesn't belong on a FUSE mount); each model manifest still records metrics, parameters, threshold, calibration and a data fingerprint.

**A full cloud run takes about 40 minutes**: downloading ~3 GB from the SEC (under two minutes), parsing 30.7M facts for 15,319 companies and building the panel, labels and features take ~23 minutes, and tuning and training both models ~16. The cloud retrain on December 2026 data reproduces the local results (distress test ROC-AUC 0.969, bankruptcy 0.903, both within run-to-run variation).

**What the first runs caught** (each fixed with a regression test):

| Failure | Cause | Fix |
|---|---|---|
| Job timed out on its first request | FRED's `fredgraph.csv` endpoint stalls requests from cloud IP ranges (it works from a laptop) | Macro series move slowly and are context only: with a cached panel the fetch retries once, then keeps the cache with a warning; without one it still fails |
| Crash after the distress model passed its gate | `shutil.copy2` sets file timestamps, which Cloud Storage FUSE refuses (`EPERM`) | Promote with `copyfile`; the manifest is copied last, so a half-copied package still reports the old version |

```bash
# live API
curl -X POST https://foresight-api-6lv3ntxssq-uc.a.run.app/predict \
     -H "Content-Type: application/json" -d '{"ticker": "AAPL"}'
```

## Repository layout

```
src/foresight/
  ingestion/       # SEC bulk archives, 8-K events, FRED, rate-limited HTTP
  panel/           # DuckDB company-quarter panel, public-float as-of join
  labeling/        # accounting-distress and bankruptcy labels
  features/        # 144 point-in-time features, bias report
  modeling/        # splits, baselines, metrics, calibration, Optuna training
  serving/         # model bundle, batch scoring, FastAPI app
  dashboard/       # Streamlit app and its tested data layer
  monitoring/      # PSI drift report and retrain flag
  cli.py, config.py
tests/             # pytest suite (17 modules)
orchestration/     # Airflow DAGs
docker/            # app and Airflow images
infra/             # Terraform for the GCP deployment (+ runbook)
scripts/           # README figures; gcp/ bootstrap, secret and seed helpers
docs/              # figures, bias report, slice metrics
dvc.yaml           # 11-stage pipeline; data/ and artifacts/ are git-ignored
```

## License

MIT
