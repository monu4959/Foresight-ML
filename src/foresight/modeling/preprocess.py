"""Train-fitted preprocessing.

Clip limits are learned on the training split only and then applied unchanged
to validation, test and production data, so no distribution information from
evaluation periods leaks into the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its [lower, upper] training quantiles. NaN is preserved."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X: pd.DataFrame, y: object = None) -> Winsorizer:
        """Learn per-column clip bounds."""
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.lo_ = X.quantile(self.lower)
        self.hi_ = X.quantile(self.upper)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the learned bounds."""
        X = pd.DataFrame(X)[self.columns_]
        return X.clip(lower=self.lo_, upper=self.hi_, axis=1).replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Feature names for sklearn pipelines."""
        return np.asarray(self.columns_, dtype=object)
