import json

import pandas as pd

from foresight.dashboard.data import (
    company_trend,
    load_dashboard_data,
    model_comparison,
    top_drivers,
    watchlist,
)


def latest_scores():
    return pd.DataFrame(
        {
            "cik": ["1", "2", "3"],
            "ticker": ["A", "B", "C"],
            "company_name": ["A Co", "B Co", "C Co"],
            "sector": ["Mining", "Services", "Mining"],
            "size_bucket": ["$1-5B", "$1-5B", "$20B+"],
            "quarter": ["2026Q2"] * 3,
            "distress_probability": [0.9, 0.2, 0.6],
            "risk_level": ["high", "low", "high"],
            "top_features": [json.dumps([{"feature": "roa", "shap": 1.2}])] * 3,
        }
    )


def test_watchlist_threshold_and_filters():
    df = latest_scores()
    assert watchlist(df, 0.5)["ticker"].tolist() == ["A", "C"]
    assert watchlist(df, 0.5, sectors=["Mining"], sizes=["$20B+"])["ticker"].tolist() == ["C"]
    assert watchlist(df, 0.95).empty


def test_company_trend_sorted():
    h = pd.DataFrame(
        {"cik": ["1", "1", "2"], "quarter": ["2026Q2", "2026Q1", "2026Q1"],
         "distress_probability": [0.5, 0.4, 0.1]}
    )  # fmt: skip
    assert company_trend(h, "1")["quarter"].tolist() == ["2026Q1", "2026Q2"]


def test_top_drivers():
    assert top_drivers(latest_scores(), "1").iloc[0]["feature"] == "roa"
    assert top_drivers(latest_scores(), "999").empty


def test_model_comparison():
    m = {"metrics": {"xgb_final_test": {"roc_auc": 0.97}, "persistence_test": {"roc_auc": 0.8},
                     "xgb_tuned_val": {"roc_auc": 0.95}}}  # fmt: skip
    out = model_comparison(m)
    assert set(out.index) == {"xgb_final", "persistence"}


def test_load_handles_missing_artifacts(tmp_path):
    d = load_dashboard_data(tmp_path)
    assert not d.ready and d.shap is None


def test_app_renders_empty_state(tmp_path, monkeypatch):
    """The Streamlit script runs without exceptions when no artifacts exist."""
    from streamlit.testing.v1 import AppTest

    from foresight.config import get_settings

    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    get_settings.cache_clear()
    at = AppTest.from_file("../src/foresight/dashboard/app.py", default_timeout=60)
    at.run()
    get_settings.cache_clear()
    assert not at.exception
    assert any("No model" in w.value for w in at.warning)
