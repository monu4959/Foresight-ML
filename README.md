# Foresight-ML

**Corporate financial distress early-warning system.** Predicts which public companies are likely to enter financial distress in the coming quarters, using SEC EDGAR XBRL filings and FRED macroeconomic indicators.

> 🚧 Under active development. See the roadmap below for progress.

## Problem

Lenders, investors and suppliers need early signals that a counterparty is deteriorating. Foresight-ML builds a quarterly panel of every SEC filer's fundamentals, joins macro conditions, and scores each company-quarter with a probability of distress over the next prediction horizon.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project scaffold, config, CI | ✅ |
| 1 | Ingestion: SEC XBRL bulk facts + FRED macro series | ✅ |
| 2 | Quarterly company panel, cleaning, data validation | ✅ |
| 3 | Distress labeling | ✅ |
| 4 | Feature engineering + bias/slice analysis | |
| 5 | Time-based splits + baselines | |
| 6 | XGBoost + Optuna tuning, MLflow tracking, SHAP | |
| 7 | FastAPI inference service | |
| 8 | Streamlit dashboard | |
| 9 | Orchestration (DVC + Airflow) in Docker Compose | |
| 10 | Drift monitoring + automated retraining | |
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

**Choosing the definition.** A looser "≥ 2 of 5 signals" rule sounds reasonable but, on the full SEC universe, flags **~40%** of all company-quarters (shells, SPACs and pre-revenue biotechs trip it constantly), and 82% of flagged companies are still flagged two quarters later. That makes it closer to a description of small-cap biotech than an early-warning target. Sweeping thresholds and size cut-offs on the 2022–23 test period (untuned XGBoost):

| Signals | Universe (assets at *t*) | Positive rate | Persistence-rule AUC | XGBoost AUC |
|---|---|---|---|---|
| ≥ 2 | ≥ $10M | 40% | 0.85 | 0.944 |
| ≥ 4 | ≥ $10M | 17% | 0.80 | 0.948 |
| all 5 | ≥ $10M | 4.2% | 0.72 | 0.961 |
| **≥ 4** | **≥ $1B** | **4.2%** | **0.78** | **0.967** |

The headline model uses **≥ 4 signals in companies with ≥ $1B total assets**: a rare (2.7% overall), economically meaningful event in established companies, where an early-warning signal is most actionable for lenders and counterparties. Both knobs are configurable (`DISTRESS_MIN_SIGNALS`, `MIN_TOTAL_ASSETS`).

| Labels (≥ 4 signals, ≥ $1B) | |
|---|---|
| Labeled company-quarters | 142,116 |
| Positive rate | 2.66% |
| P(still distressed in 2q \| distressed now) | 49% |
| P(newly distressed in 2q \| healthy now) | 1.5% |

## Repository layout

```
src/foresight/     # Python package
tests/             # pytest suite
configs/           # model & pipeline configuration
data/              # local data (git-ignored)
```

## License

MIT
