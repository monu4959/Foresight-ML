"""FastAPI inference service.

Run locally:  ``uv run uvicorn foresight.serving.api:app --reload``

The service loads the packaged model and the latest feature snapshot at
startup. ``/predict`` scores a company's latest (or a requested) quarter on the
fly with SHAP explanations; ``/alerts`` reads the batch-scored table.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from foresight import __version__
from foresight.config import get_settings
from foresight.panel.build import load_panel
from foresight.serving.model import ModelBundle
from foresight.serving.scoring import SERVING_SNAPSHOT

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------- schemas
class PredictRequest(BaseModel):
    """Identify a company by CIK or ticker; quarter defaults to the latest."""

    cik: str | None = Field(default=None, examples=["0000320193"])
    ticker: str | None = Field(default=None, examples=["AAPL"])
    quarter: str | None = Field(default=None, examples=["2026Q2"])


class Contributor(BaseModel):
    """One SHAP contribution to the score."""

    feature: str
    shap: float


class PredictResponse(BaseModel):
    """Score for one company-quarter."""

    cik: str
    company_name: str | None
    ticker: str | None
    quarter: str
    distress_probability: float
    risk_level: str
    horizon_quarters: int
    top_features: list[Contributor]
    model_version: str
    bankruptcy_probability_1y: float | None = None
    bankruptcy_model_version: str | None = None


class Alert(BaseModel):
    """One high-risk company from the latest batch."""

    cik: str
    company_name: str | None
    ticker: str | None
    sector: str | None
    quarter: str
    distress_probability: float
    risk_level: str
    bankruptcy_probability_1y: float | None = None


# ---------------------------------------------------------------- state
@dataclass
class ServiceState:
    """Objects loaded once at startup."""

    bundle: ModelBundle | None = None
    credit_bundle: ModelBundle | None = None  # optional bankruptcy model
    features: pd.DataFrame | None = None
    scores: pd.DataFrame | None = None
    drift: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    loaded: bool = False


state = ServiceState()


def load_state(
    model_dir: Path,
    features_path: Path,
    scores_dir: Path,
    drift_path: Path | None = None,
    credit_model_dir: Path | None = None,
) -> ServiceState:
    """Load model, features and scores; record (not raise) what is missing."""
    s = ServiceState(loaded=True)
    try:
        s.bundle = ModelBundle.load(model_dir)
    except Exception as exc:  # noqa: BLE001
        s.errors.append(f"model: {exc}")
    if credit_model_dir is not None and (credit_model_dir / "model.json").exists():
        try:
            s.credit_bundle = ModelBundle.load(credit_model_dir)
        except Exception as exc:  # noqa: BLE001
            s.errors.append(f"credit model: {exc}")
    try:
        f = load_panel(features_path)
        s.features = f[f["is_reported"].astype(bool)]
    except Exception as exc:  # noqa: BLE001
        s.errors.append(f"features: {exc}")
    latest = scores_dir / "latest_scores.parquet"
    if latest.exists():
        s.scores = pd.read_parquet(latest)
    if drift_path is not None and drift_path.exists():
        s.drift = json.loads(drift_path.read_text())
    return s


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN201
    """Load artifacts on startup unless state was already injected (tests)."""
    global state
    if not state.loaded:
        cfg = get_settings()
        scores_dir = cfg.artifacts_dir / "scores"
        # prefer the slim recent-quarters snapshot written by `foresight score`
        snapshot = scores_dir / SERVING_SNAPSHOT
        features_path = snapshot if snapshot.exists() else cfg.processed_dir / "features.parquet"
        logger.info("Loading features from %s", features_path)
        state = load_state(
            cfg.artifacts_dir / "model",
            features_path,
            scores_dir,
            cfg.artifacts_dir / "monitoring" / "drift_report.json",
            cfg.artifacts_dir / "model_credit",
        )
        for err in state.errors:
            logger.error("Startup: %s", err)
    yield


app = FastAPI(
    title="Foresight-ML",
    description="Corporate financial distress early-warning API",
    version=__version__,
    lifespan=lifespan,
)


def _require_model() -> ModelBundle:
    if state.bundle is None or state.features is None:
        raise HTTPException(503, detail="Model or features not loaded")
    return state.bundle


def _company_rows(cik: str | None, ticker: str | None) -> pd.DataFrame:
    assert state.features is not None
    f = state.features
    if cik:
        rows = f[f["cik"] == cik.zfill(10)]
    elif ticker:
        rows = f[f.get("ticker", pd.Series(dtype=str)).str.upper() == ticker.upper()]
    else:
        raise HTTPException(422, detail="Provide cik or ticker")
    if rows.empty:
        raise HTTPException(404, detail="Company not found")
    return rows.sort_values("quarter")


def _str_or_none(v: Any) -> str | None:
    return None if v is None or (isinstance(v, float) and pd.isna(v)) or pd.isna(v) else str(v)


def _float_or_none(v: Any) -> float | None:
    return None if v is None or pd.isna(v) else round(float(v), 6)


# ---------------------------------------------------------------- routes
@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness plus what is loaded."""
    return {
        "status": "ok" if not state.errors else "degraded",
        "model_loaded": state.bundle is not None,
        "credit_model_loaded": state.credit_bundle is not None,
        "features_loaded": state.features is not None,
        "scores_loaded": state.scores is not None,
        "errors": state.errors,
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    """Production model card from the training manifest."""
    b = _require_model()
    m = b.manifest
    test = m["metrics"].get("xgb_final_test", {})
    return {
        "model_name": m["model_name"],
        "version": b.version,
        "trained_at": m["trained_at"],
        "horizon_quarters": m["horizon_quarters"],
        "threshold": b.threshold,
        "n_features": len(b.features),
        "test_metrics": {
            k: test.get(k)
            for k in ("roc_auc", "pr_auc", "recall_at_5pct", "precision_at_5pct", "brier")
        },
        "mlflow_run_id": m.get("mlflow_run_id"),
        "passed_quality_gate": m.get("passed_quality_gate"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Score one company-quarter with its top SHAP drivers."""
    b = _require_model()
    rows = _company_rows(req.cik, req.ticker)
    if req.quarter:
        rows = rows[rows["quarter"].astype(str) == req.quarter.upper()]
        if rows.empty:
            raise HTTPException(404, detail=f"No reported data for {req.quarter}")
    row = rows.tail(1)
    p = float(b.predict(row)[0])
    r = row.iloc[0]
    cb = state.credit_bundle
    p_bk = round(float(cb.predict(row)[0]), 6) if cb is not None else None
    return PredictResponse(
        cik=r["cik"],
        company_name=_str_or_none(r.get("company_name")),
        ticker=_str_or_none(r.get("ticker")),
        quarter=str(r["quarter"]),
        distress_probability=round(p, 6),
        risk_level=b.risk_level(p),
        horizon_quarters=int(b.manifest["horizon_quarters"]),
        top_features=[Contributor(**c) for c in b.explain(row, 3)[0]],  # type: ignore[arg-type]
        model_version=b.version,
        bankruptcy_probability_1y=p_bk,
        bankruptcy_model_version=cb.version if cb is not None else None,
    )


@app.get("/alerts", response_model=list[Alert])
def alerts(
    threshold: float | None = Query(default=None, ge=0, le=1),
    limit: int = Query(default=50, ge=1, le=1000),
    sector: str | None = None,
) -> list[Alert]:
    """Companies in the latest batch scoring above `threshold` (default: model threshold)."""
    if state.scores is None:
        raise HTTPException(503, detail="No batch scores available; run `foresight score`")
    thr = threshold if threshold is not None else _require_model().threshold
    s = state.scores[state.scores["distress_probability"] >= thr]
    if sector:
        s = s[s["sector"].str.lower() == sector.lower()]
    s = s.sort_values("distress_probability", ascending=False).head(limit)
    return [
        Alert(
            cik=r.cik,
            company_name=_str_or_none(getattr(r, "company_name", None)),
            ticker=_str_or_none(getattr(r, "ticker", None)),
            sector=_str_or_none(getattr(r, "sector", None)),
            quarter=str(r.quarter),
            distress_probability=round(float(r.distress_probability), 6),
            risk_level=r.risk_level,
            bankruptcy_probability_1y=_float_or_none(getattr(r, "bankruptcy_probability_1y", None)),
        )
        for r in s.itertuples()
    ]


@app.get("/companies/{identifier}")
def company(identifier: str) -> dict[str, Any]:
    """Basic profile and recent fundamentals for a CIK or ticker."""
    _require_model()
    is_cik = identifier.isdigit()
    rows = _company_rows(identifier if is_cik else None, None if is_cik else identifier)
    last = rows.iloc[-1]
    recent = rows.tail(8)[["quarter", "total_assets", "net_income", "revenue"]].copy()
    recent["quarter"] = recent["quarter"].astype(str)
    return {
        "cik": last["cik"],
        "company_name": _str_or_none(last.get("company_name")),
        "ticker": _str_or_none(last.get("ticker")),
        "sector": _str_or_none(last.get("sector")),
        "latest_quarter": str(last["quarter"]),
        "recent": json.loads(recent.to_json(orient="records")),
    }


@app.get("/drift")
def drift() -> dict[str, Any]:
    """Latest data-drift monitoring summary."""
    if state.drift is None:
        raise HTTPException(404, detail="No drift report yet; run `foresight drift`")
    return state.drift
