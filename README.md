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
| 2 | Quarterly company panel, cleaning, data validation | |
| 3 | Distress labeling | |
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
cp .env.example .env          # then fill in SEC_USER_AGENT and FRED_API_KEY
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

## Repository layout

```
src/foresight/     # Python package
tests/             # pytest suite
configs/           # model & pipeline configuration
data/              # local data (git-ignored)
```

## License

MIT
