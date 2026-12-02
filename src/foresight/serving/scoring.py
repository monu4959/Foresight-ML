"""Batch scoring: score every company's most recent reported quarter."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from foresight.serving.model import ModelBundle, score_frame

logger = logging.getLogger(__name__)


def latest_rows(
    features: pd.DataFrame, min_total_assets: float = 0.0, max_staleness: int = 4
) -> pd.DataFrame:
    """Each *active* company's most recent reported quarter.

    A company is active if its latest report is within `max_staleness` quarters
    of the newest quarter in the data, and it is in the size universe *at that
    latest report*. Companies that stopped filing (acquired, delisted, bankrupt)
    or shrank below the universe threshold drop off the watchlist.
    """
    rows = features[features["is_reported"].astype(bool)]
    latest = rows.sort_values("quarter").groupby("cik", sort=False).tail(1)
    cutoff = latest["quarter"].max() - (max_staleness - 1)
    latest = latest[latest["quarter"] >= cutoff]
    if min_total_assets > 0:
        latest = latest[latest["total_assets"].ge(min_total_assets)]
    return latest


CREDIT_COLUMN = "bankruptcy_probability_1y"
SERVING_SNAPSHOT = "serving_features.parquet"


def serving_snapshot(features: pd.DataFrame, n_quarters: int = 12) -> pd.DataFrame:
    """Reported rows from the most recent `n_quarters` quarters.

    The API only needs recent quarters to score and explain on demand; loading
    this slice instead of the full history keeps the serving container small.
    """
    rows = features[features["is_reported"].astype(bool)]
    cutoff = rows["quarter"].max() - (n_quarters - 1)
    return rows[rows["quarter"] >= cutoff]


def score_history(
    bundle: ModelBundle,
    features: pd.DataFrame,
    min_total_assets: float = 0.0,
    credit_bundle: ModelBundle | None = None,
) -> pd.DataFrame:
    """Score every reported company-quarter (for trend charts)."""
    rows = features[features["is_reported"].astype(bool)]
    if min_total_assets > 0:
        rows = rows[rows["total_assets"].ge(min_total_assets)]
    out = rows[["cik", "quarter"]].copy()
    out["distress_probability"] = bundle.predict(rows)
    if credit_bundle is not None:
        out[CREDIT_COLUMN] = credit_bundle.predict(rows)
    return out


def run_batch_scoring(
    bundle: ModelBundle,
    features: pd.DataFrame,
    out_dir: Path,
    min_total_assets: float = 0.0,
    credit_bundle: ModelBundle | None = None,
    serving_quarters: int | None = 12,
) -> Path:
    """Write latest scores, full score history and a scoring manifest.

    With a `credit_bundle` (the bankruptcy model) each row also gets a
    one-year bankruptcy probability next to the accounting-distress score.
    With `serving_quarters`, also writes the API's recent-feature snapshot.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if serving_quarters:
        snap = serving_snapshot(features, serving_quarters)
        snap.assign(quarter=snap["quarter"].astype(str)).to_parquet(
            out_dir / SERVING_SNAPSHOT, index=False
        )
    rows = latest_rows(features, min_total_assets)
    latest = score_frame(bundle, rows)
    if credit_bundle is not None:
        latest[CREDIT_COLUMN] = credit_bundle.predict(rows)
    latest = latest.assign(quarter=latest["quarter"].astype(str))
    latest.to_parquet(out_dir / "latest_scores.parquet", index=False)

    history = score_history(bundle, features, min_total_assets, credit_bundle)
    history.assign(quarter=history["quarter"].astype(str)).to_parquet(
        out_dir / "score_history.parquet", index=False
    )

    manifest = {
        "model_version": bundle.version,
        "scored_at": latest["scored_at"].iloc[0] if len(latest) else None,
        "n_companies": len(latest),
        "n_high_risk": int((latest["risk_level"] == "high").sum()),
        "latest_quarter": latest["quarter"].max() if len(latest) else None,
        "threshold": bundle.threshold,
        "credit_model_version": credit_bundle.version if credit_bundle is not None else None,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("Scored %d companies (%d high risk)", len(latest), manifest["n_high_risk"])
    return out_dir
