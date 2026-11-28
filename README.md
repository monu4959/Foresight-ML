# Foresight-ML

**Corporate financial distress early-warning system.** Predicts which public companies are likely to enter financial distress in the coming quarters, using SEC EDGAR XBRL filings and FRED macroeconomic indicators.

> 🚧 Under active development. See the roadmap below for progress.

## Problem

Lenders, investors and suppliers need early signals that a counterparty is deteriorating. Foresight-ML builds a quarterly panel of every SEC filer's fundamentals, joins macro conditions, and scores each company-quarter with a probability of distress over the next prediction horizon.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Project scaffold, config, CI | ✅ |
| 1 | Ingestion: SEC XBRL bulk facts + FRED macro series | ⏳ |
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

## Repository layout

```
src/foresight/     # Python package
tests/             # pytest suite
configs/           # model & pipeline configuration
data/              # local data (git-ignored)
```

## License

MIT
