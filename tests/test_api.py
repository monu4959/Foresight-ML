import json

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from foresight.modeling.preprocess import Winsorizer
from foresight.panel.build import save_panel
from foresight.serving import api
from foresight.serving.model import ModelBundle
from foresight.serving.scoring import run_batch_scoring

FEATURES = ["roa", "debt_to_assets"]


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("art")
    rng = np.random.default_rng(0)
    rows = []
    for i, (ticker, name) in enumerate([("AAA", "Alpha Corp"), ("BBB", "Beta Inc")]):
        for q in pd.period_range("2024Q1", "2025Q4", freq="Q"):
            rows.append(
                {
                    "cik": f"{i + 1:010d}",
                    "quarter": q,
                    "is_reported": True,
                    "ticker": ticker,
                    "company_name": name,
                    "sector": "Manufacturing",
                    "size_bucket": "$1-5B",
                    "total_assets": 2e9,
                    "net_income": 1e6,
                    "revenue": 1e7,
                    "roa": 0.02 if i == 0 else -0.2,
                    "debt_to_assets": 0.4 if i == 0 else 0.95,
                }
            )
    feats = pd.DataFrame(rows)
    save_panel(feats, root / "features.parquet")

    X = pd.DataFrame({"roa": rng.normal(0, 0.1, 500), "debt_to_assets": rng.uniform(0, 1, 500)})
    y = ((X["roa"] < -0.05) & (X["debt_to_assets"] > 0.7)).astype(int)
    w = Winsorizer().fit(X)
    booster = xgb.train(
        {"objective": "binary:logistic", "max_depth": 2},
        xgb.DMatrix(w.transform(X), label=y, feature_names=FEATURES),
        30,
    )
    model_dir = root / "model"
    model_dir.mkdir()
    booster.save_model(model_dir / "model.json")
    joblib.dump({"winsorizer": w, "features": FEATURES}, model_dir / "preprocessor.joblib")
    manifest = {
        "model_name": "test",
        "version": "20260101000000",
        "trained_at": "2026-01-01T00:00:00",
        "horizon_quarters": 2,
        "threshold": 0.5,
        "metrics": {"xgb_final_test": {"roc_auc": 0.9}},
        "passed_quality_gate": True,
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest))
    run_batch_scoring(ModelBundle.load(model_dir), feats, root / "scores")
    return root


@pytest.fixture
def client(artifacts):
    api.state = api.load_state(
        artifacts / "model", artifacts / "features.parquet", artifacts / "scores"
    )
    with TestClient(api.app) as c:
        yield c
    api.state = api.ServiceState()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] and body["scores_loaded"]


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["version"] == "20260101000000"
    assert body["test_metrics"]["roc_auc"] == 0.9


def test_predict_by_ticker_latest_quarter(client):
    r = client.post("/predict", json={"ticker": "bbb"})
    assert r.status_code == 200
    body = r.json()
    assert body["quarter"] == "2025Q4"
    assert body["risk_level"] == "high"
    assert body["distress_probability"] > 0.5
    assert len(body["top_features"]) == 2
    assert {c["feature"] for c in body["top_features"]} == set(FEATURES)


def test_predict_by_cik_and_quarter(client):
    r = client.post("/predict", json={"cik": "1", "quarter": "2024q3"})
    assert r.status_code == 200
    assert r.json()["quarter"] == "2024Q3" and r.json()["risk_level"] == "low"


def test_predict_errors(client):
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"ticker": "ZZZ"}).status_code == 404
    assert client.post("/predict", json={"ticker": "AAA", "quarter": "1999Q1"}).status_code == 404


def test_alerts(client):
    body = client.get("/alerts").json()
    assert [a["ticker"] for a in body] == ["BBB"]
    assert len(client.get("/alerts", params={"threshold": 0.0}).json()) == 2
    assert client.get("/alerts", params={"threshold": 2}).status_code == 422


def test_company(client):
    body = client.get("/companies/AAA").json()
    assert body["company_name"] == "Alpha Corp" and len(body["recent"]) == 8


def test_drift_missing_is_404(client):
    assert client.get("/drift").status_code == 404


def test_degraded_when_model_missing(tmp_path):
    api.state = api.load_state(tmp_path / "nope", tmp_path / "nope.parquet", tmp_path)
    with TestClient(api.app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json={"ticker": "AAA"}).status_code == 503
    api.state = api.ServiceState()


def test_batch_scores_written(artifacts):
    latest = pd.read_parquet(artifacts / "scores" / "latest_scores.parquet")
    assert len(latest) == 2 and set(latest["quarter"]) == {"2025Q4"}
    assert json.loads(latest["top_features"].iloc[0])[0]["feature"] in FEATURES
    manifest = json.loads((artifacts / "scores" / "manifest.json").read_text())
    assert manifest["n_high_risk"] == 1


def test_serving_snapshot_keeps_recent_reported_quarters(artifacts):
    from foresight.panel.build import load_panel
    from foresight.serving.scoring import SERVING_SNAPSHOT, serving_snapshot

    snap = load_panel(artifacts / "scores" / SERVING_SNAPSHOT)
    assert len(snap) == 16  # 2 companies x 8 quarters, all within the default 12
    q = pd.PeriodIndex(["2020Q1", "2025Q1", "2025Q4", "2025Q4"], freq="Q")
    df = pd.DataFrame({"cik": list("abcd"), "quarter": q, "is_reported": [1, 1, 1, 0]})
    assert serving_snapshot(df, n_quarters=4)["cik"].tolist() == ["b", "c"]


def test_lifespan_prefers_serving_snapshot(artifacts, monkeypatch):
    from foresight.config import Settings

    # no data dir: features can only come from the snapshot next to the scores
    cfg = Settings(artifacts_dir=artifacts, data_dir=artifacts / "missing")
    monkeypatch.setattr(api, "get_settings", lambda: cfg)
    api.state = api.ServiceState()
    with TestClient(api.app) as c:
        assert c.get("/health").json()["features_loaded"] is True
        assert c.post("/predict", json={"ticker": "AAA"}).status_code == 200
    api.state = api.ServiceState()


def test_latest_rows_drops_stale_and_shrunk_companies():
    from foresight.serving.scoring import latest_rows

    q = pd.PeriodIndex(["2020Q1", "2025Q4", "2025Q3", "2025Q4"], freq="Q")
    df = pd.DataFrame(
        {
            "cik": ["old", "active", "small", "small"],
            "quarter": q,
            "is_reported": True,
            "total_assets": [5e9, 5e9, 2e9, 5e8],
        }
    )
    out = latest_rows(df, min_total_assets=1e9)
    assert out["cik"].tolist() == ["active"]


def test_optional_bankruptcy_model(artifacts, tmp_path):
    # reuse the toy model as a stand-in bankruptcy model
    credit_dir = artifacts / "model"
    run_batch_scoring(
        ModelBundle.load(artifacts / "model"),
        pd.read_parquet(artifacts / "features.parquet").assign(
            quarter=lambda d: pd.PeriodIndex(d["quarter"], freq="Q")
        ),
        tmp_path / "scores",
        credit_bundle=ModelBundle.load(credit_dir),
    )
    api.state = api.load_state(
        artifacts / "model",
        artifacts / "features.parquet",
        tmp_path / "scores",
        credit_model_dir=credit_dir,
    )
    with TestClient(api.app) as c:
        assert c.get("/health").json()["credit_model_loaded"]
        body = c.post("/predict", json={"ticker": "BBB"}).json()
        assert body["bankruptcy_probability_1y"] == pytest.approx(body["distress_probability"])
        alerts = c.get("/alerts").json()
        assert alerts[0]["bankruptcy_probability_1y"] is not None
    api.state = api.ServiceState()


def test_predict_without_bankruptcy_model_returns_null(client):
    body = client.post("/predict", json={"ticker": "AAA"}).json()
    assert body["bankruptcy_probability_1y"] is None
