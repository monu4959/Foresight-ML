"""Load a packaged model and score feature rows with explanations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from foresight.modeling.calibration import PlattCalibrator
from foresight.modeling.preprocess import Winsorizer


@dataclass
class ModelBundle:
    """Booster + train-fitted preprocessor + manifest, as written by training."""

    booster: xgb.Booster
    winsorizer: Winsorizer
    features: list[str]
    manifest: dict[str, Any]
    calibrator: PlattCalibrator | None = None

    @classmethod
    def load(cls, model_dir: Path) -> ModelBundle:
        """Load all model artifacts from `model_dir`."""
        booster = xgb.Booster()
        booster.load_model(model_dir / "model.json")
        prep = joblib.load(model_dir / "preprocessor.joblib")
        manifest = json.loads((model_dir / "manifest.json").read_text())
        return cls(booster, prep["winsorizer"], prep["features"], manifest, prep.get("calibrator"))

    @property
    def version(self) -> str:
        """Model version string from the manifest."""
        return str(self.manifest["version"])

    @property
    def threshold(self) -> float:
        """Decision threshold tuned on validation."""
        return float(self.manifest["threshold"])

    def risk_level(self, p: float) -> str:
        """Map a probability to a coarse risk band anchored on the tuned threshold."""
        if p >= self.threshold:
            return "high"
        if p >= self.threshold / 3:
            return "elevated"
        return "low"

    def _matrix(self, rows: pd.DataFrame) -> xgb.DMatrix:
        missing = [f for f in self.features if f not in rows.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing[:5]}")
        X = self.winsorizer.transform(rows[self.features])
        return xgb.DMatrix(X, feature_names=self.features)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Calibrated distress probability for each row."""
        p = self.booster.predict(self._matrix(rows))
        return self.calibrator.transform(p) if self.calibrator is not None else p

    def explain(self, rows: pd.DataFrame, top_n: int = 3) -> list[list[dict[str, float | str]]]:
        """Top-`top_n` SHAP contributors per row (positive = pushes risk up).

        Contributions are on the model's raw log-odds scale; calibration is a
        monotone rescaling applied afterwards, so their ranking is unaffected.
        """
        contribs = self.booster.predict(self._matrix(rows), pred_contribs=True)[:, :-1]
        out = []
        for row in contribs:
            idx = np.argsort(-np.abs(row))[:top_n]
            out.append(
                [{"feature": self.features[i], "shap": round(float(row[i]), 4)} for i in idx]
            )
        return out


def score_frame(bundle: ModelBundle, rows: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Score rows and attach risk level, explanations and versioning columns."""
    keep = [
        c
        for c in ("cik", "quarter", "company_name", "ticker", "sector", "size_bucket")
        if c in rows
    ]
    out = rows[keep].copy()
    p = bundle.predict(rows)
    out["distress_probability"] = p
    out["risk_level"] = [bundle.risk_level(x) for x in p]
    out["top_features"] = [json.dumps(e) for e in bundle.explain(rows, top_n)]
    out["model_version"] = bundle.version
    out["scored_at"] = datetime.now(UTC).isoformat()
    return out
