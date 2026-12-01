"""Data access for the dashboard: reads the artifacts the pipeline writes.

Kept free of Streamlit imports so it can be unit-tested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class DashboardData:
    """Everything the dashboard pages need, loaded once."""

    manifest: dict[str, Any] | None
    latest: pd.DataFrame | None
    history: pd.DataFrame | None
    shap: pd.DataFrame | None
    slices: pd.DataFrame | None
    drift: dict[str, Any] | None
    score_manifest: dict[str, Any] | None

    @property
    def ready(self) -> bool:
        """True when a model and batch scores exist."""
        return self.manifest is not None and self.latest is not None


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def _csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def load_dashboard_data(artifacts_dir: Path) -> DashboardData:
    """Load model, scores, explanations and monitoring outputs if present."""
    model, scores = artifacts_dir / "model", artifacts_dir / "scores"
    return DashboardData(
        manifest=_json(model / "manifest.json"),
        latest=_parquet(scores / "latest_scores.parquet"),
        history=_parquet(scores / "score_history.parquet"),
        shap=_csv(model / "shap_importance.csv"),
        slices=_csv(model / "slice_metrics.csv"),
        drift=_json(artifacts_dir / "monitoring" / "drift_report.json"),
        score_manifest=_json(scores / "manifest.json"),
    )


def watchlist(
    latest: pd.DataFrame,
    threshold: float,
    sectors: list[str] | None = None,
    sizes: list[str] | None = None,
) -> pd.DataFrame:
    """Companies at or above `threshold`, filtered and sorted by risk."""
    df = latest[latest["distress_probability"] >= threshold]
    if sectors:
        df = df[df["sector"].isin(sectors)]
    if sizes:
        df = df[df["size_bucket"].isin(sizes)]
    cols = [
        c
        for c in (
            "ticker",
            "company_name",
            "sector",
            "size_bucket",
            "quarter",
            "distress_probability",
            "bankruptcy_probability_1y",
            "risk_level",
            "cik",
        )
        if c in df
    ]
    return df.sort_values("distress_probability", ascending=False)[cols].reset_index(drop=True)


def company_trend(history: pd.DataFrame, cik: str) -> pd.DataFrame:
    """Score history for one company, oldest first."""
    df = history[history["cik"] == cik].copy()
    return df.sort_values("quarter").reset_index(drop=True)


def top_drivers(latest: pd.DataFrame, cik: str) -> pd.DataFrame:
    """Parsed SHAP contributors for a company's latest score."""
    row = latest[latest["cik"] == cik]
    if row.empty:
        return pd.DataFrame(columns=["feature", "shap"])
    return pd.DataFrame(json.loads(row["top_features"].iloc[0]))


def model_comparison(manifest: dict[str, Any], split: str = "test") -> pd.DataFrame:
    """Baselines vs. model on one split, from the training manifest."""
    rows = {
        k.rsplit("_", 1)[0]: v for k, v in manifest["metrics"].items() if k.endswith(f"_{split}")
    }
    cols = ["roc_auc", "pr_auc", "recall_at_5pct", "precision_at_5pct", "brier", "onset_roc_auc"]
    return pd.DataFrame(rows).T.reindex(columns=cols).round(4)
