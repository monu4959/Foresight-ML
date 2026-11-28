"""Data and prediction drift monitoring with a retraining trigger.

Compares the training-period population (reference) with the most recent
quarters (current):

* **Feature drift**: PSI per firm-level feature. Macro features are reported
  but excluded from the trigger, because a new economic regime is exactly what
  the model is meant to score, not a data defect.
* **Importance-weighted drift**: drift in the features the model relies on
  most matters more than drift in unused ones.
* **Prediction drift**: PSI of the model's score distribution.

A retrain is recommended when drift crosses the thresholds below or when the
production model is older than `max_model_age_days`. The decision is written
to ``retrain_flag.json`` so an orchestrator (Airflow) can act on it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from foresight.features.bias import PSI_ALERT, feature_psi, psi

logger = logging.getLogger(__name__)


@dataclass
class DriftThresholds:
    """When to call drift and recommend retraining."""

    max_alert_share: float = 0.20  # share of firm features with PSI >= 0.25
    max_weighted_psi: float = 0.15  # importance-weighted mean PSI
    max_prediction_psi: float = 0.25
    max_model_age_days: int = 180


@dataclass
class DriftReport:
    """Monitoring outcome, serialised for the API and dashboard."""

    generated_at: str
    reference_period: str
    current_period: str
    n_reference: int
    n_current: int
    n_firm_features: int
    n_alert: int
    alert_share: float
    weighted_psi: float
    prediction_psi: float | None
    model_age_days: int | None
    drift_detected: bool
    retrain_recommended: bool
    reasons: list[str] = field(default_factory=list)
    top_features: list[dict[str, Any]] = field(default_factory=list)
    macro_features: list[dict[str, Any]] = field(default_factory=list)


def _period(df: pd.DataFrame) -> str:
    return f"{df['quarter'].min()}..{df['quarter'].max()}" if len(df) else "empty"


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    importance: pd.DataFrame | None = None,
    reference_scores: np.ndarray | None = None,
    current_scores: np.ndarray | None = None,
    trained_at: str | None = None,
    thresholds: DriftThresholds | None = None,
) -> DriftReport:
    """Compare current data to the reference window and decide on retraining."""
    th = thresholds or DriftThresholds()
    table = feature_psi(reference, current, features)
    firm = table[(table["kind"] == "firm") & table["psi"].notna()]
    macro = table[table["kind"] == "macro"]

    n_alert = int((firm["psi"] >= PSI_ALERT).sum())
    alert_share = n_alert / len(firm) if len(firm) else 0.0

    if importance is not None and len(firm):
        w = firm.merge(importance[["feature", "mean_abs_shap"]], on="feature", how="left")
        weights = w["mean_abs_shap"].fillna(0)
        weighted = float(np.average(w["psi"], weights=weights)) if weights.sum() else 0.0
    else:
        weighted = float(firm["psi"].mean()) if len(firm) else 0.0

    pred_psi = None
    if reference_scores is not None and current_scores is not None:
        pred_psi = psi(pd.Series(reference_scores), pd.Series(current_scores))

    age = None
    if trained_at:
        age = (datetime.now(UTC) - datetime.fromisoformat(trained_at)).days

    reasons = []
    if alert_share > th.max_alert_share:
        reasons.append(f"{alert_share:.0%} of firm features in PSI alert")
    if weighted > th.max_weighted_psi:
        reasons.append(f"importance-weighted PSI {weighted:.3f} > {th.max_weighted_psi}")
    if pred_psi is not None and np.isfinite(pred_psi) and pred_psi > th.max_prediction_psi:
        reasons.append(f"prediction PSI {pred_psi:.3f} > {th.max_prediction_psi}")
    drift = bool(reasons)
    if age is not None and age > th.max_model_age_days:
        reasons.append(f"model is {age} days old (> {th.max_model_age_days})")

    return DriftReport(
        generated_at=datetime.now(UTC).isoformat(),
        reference_period=_period(reference),
        current_period=_period(current),
        n_reference=len(reference),
        n_current=len(current),
        n_firm_features=len(firm),
        n_alert=n_alert,
        alert_share=round(alert_share, 4),
        weighted_psi=round(weighted, 4),
        prediction_psi=None if pred_psi is None else round(float(pred_psi), 4),
        model_age_days=age,
        drift_detected=drift,
        retrain_recommended=bool(reasons),
        reasons=reasons,
        top_features=firm.head(10).round(4).to_dict("records"),
        macro_features=macro.round(4).to_dict("records"),
    )


def write_report(report: DriftReport, out_dir: Path) -> Path:
    """Persist the report; write or clear the retrain flag accordingly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "drift_report.json"
    path.write_text(json.dumps(asdict(report), indent=2, default=str))
    flag = out_dir / "retrain_flag.json"
    if report.retrain_recommended:
        flag.write_text(json.dumps({"created_at": report.generated_at, "reasons": report.reasons}))
        logger.warning("Retrain recommended: %s", "; ".join(report.reasons))
    else:
        flag.unlink(missing_ok=True)
        logger.info("No retrain needed")
    return path
