"""Reference models every learned model must beat.

* ``persistence``: "distressed next = distressed now" (binary).
* ``signal_count``: number of warning signals active today (ordinal rule).
* ``logistic``: regularised logistic regression on all features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from foresight.modeling.preprocess import Winsorizer


def persistence_scores(df: pd.DataFrame) -> np.ndarray:
    """Score 1 if the company is in distress today, else 0."""
    return df["distress_now"].fillna(False).astype(float).to_numpy()


def signal_count_scores(df: pd.DataFrame) -> np.ndarray:
    """Score by the number of active warning signals today, scaled to [0, 1]."""
    return (df["signal_count_now"].fillna(0) / 5.0).to_numpy()


def logistic_pipeline(seed: int = 42) -> Pipeline:
    """Winsorise -> median-impute (with missing flags) -> scale -> logistic."""
    return Pipeline(
        [
            ("winsor", Winsorizer()),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.1, class_weight="balanced", max_iter=2000, random_state=seed
                ),
            ),
        ]
    )
