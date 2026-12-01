"""Probability calibration.

Class weighting (``scale_pos_weight`` ~ 46) makes XGBoost rank well but
inflates its scores: a raw 0.8 is nowhere near an 80% chance of distress.
Platt scaling fits ``p_cal = sigmoid(a * logit(p) + b)`` on validation
predictions. It is monotone, so ROC-AUC, PR-AUC and top-k metrics are
unchanged; only the probability scale moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator:
    """Two-parameter logistic recalibration of a score."""

    slope: float = 1.0
    intercept: float = 0.0

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Fit slope and intercept by (almost) unregularised logistic regression."""
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(_logit(p).reshape(-1, 1), np.asarray(y, dtype=int))
        self.slope = float(lr.coef_[0, 0])
        self.intercept = float(lr.intercept_[0])
        return self

    def transform(self, p: np.ndarray | float) -> np.ndarray:
        """Map raw scores to calibrated probabilities."""
        z = self.slope * _logit(np.atleast_1d(p)) + self.intercept
        return 1 / (1 + np.exp(-z))


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Observed vs predicted rate per equal-count bin of the predicted probability."""
    df = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return (
        df.groupby("bin")
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
        .reset_index()
    )


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Row-weighted mean |observed - predicted| over equal-count bins."""
    t = reliability_table(y, p, n_bins)
    return float((t["n"] * (t["observed_rate"] - t["mean_predicted"]).abs()).sum() / t["n"].sum())
