"""Out-of-time train / validation / test splits.

Rows are company-quarters that were actually reported and whose forward label is
observed. Splits are by calendar year so the model is always evaluated on
quarters strictly after everything it was trained on.

**Embargo.** A label at quarter ``t`` looks ``horizon`` quarters ahead. The last
``horizon`` quarters before a split boundary therefore carry labels from inside
the next split; those rows are dropped from the earlier split so no outcome is
seen during training that is also scored in evaluation. The test set is *not*
embargoed against the later holdout: both are evaluation-only, so no outcome
in either is ever trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    """Calendar-year boundaries (inclusive) and label horizon."""

    train_years: tuple[int, int]
    val_years: tuple[int, int]
    test_years: tuple[int, int]
    horizon: int = 2
    holdout_from: int | None = None  # optional extra out-of-time period after test
    min_total_assets: float = 0.0  # universe filter, evaluated point-in-time at quarter t


@dataclass
class Splits:
    """Container for the split frames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    holdout: pd.DataFrame | None = None

    def sizes(self) -> dict[str, dict[str, float]]:
        """Row counts and positive rates per split."""
        out = {}
        for name in ("train", "val", "test", "holdout"):
            df = getattr(self, name)
            if df is None:
                continue
            out[name] = {
                "rows": len(df),
                "positives": int(df["distress_label"].sum()),
                "positive_rate": round(float(df["distress_label"].mean()), 4) if len(df) else 0,
            }
        return out


def modelling_rows(df: pd.DataFrame, min_total_assets: float = 0.0) -> pd.DataFrame:
    """Keep reported quarters with an observed label inside the asset-size universe."""
    keep = df["is_reported"].astype(bool) & df["distress_label"].notna()
    if min_total_assets > 0:
        keep &= df["total_assets"].ge(min_total_assets)
    out = df.loc[keep].copy()
    out["distress_label"] = out["distress_label"].astype(int)
    return out


def _in_years(q: pd.Series, years: tuple[int, int]) -> pd.Series:
    return (q.dt.year >= years[0]) & (q.dt.year <= years[1])


def _embargo(part: pd.DataFrame, next_start_year: int, horizon: int) -> pd.DataFrame:
    boundary = pd.Period(f"{next_start_year}Q1", freq="Q")
    return part[part["quarter"] + horizon < boundary]


def make_splits(df: pd.DataFrame, cfg: SplitConfig) -> Splits:
    """Split labeled features into out-of-time sets with an embargo."""
    rows = modelling_rows(df, cfg.min_total_assets)
    q = rows["quarter"]
    train = _embargo(rows[_in_years(q, cfg.train_years)], cfg.val_years[0], cfg.horizon)
    val = _embargo(rows[_in_years(q, cfg.val_years)], cfg.test_years[0], cfg.horizon)
    test = rows[_in_years(q, cfg.test_years)]
    holdout = None
    if cfg.holdout_from is not None:
        test = test[test["quarter"].dt.year < cfg.holdout_from]
        holdout = rows[q.dt.year >= cfg.holdout_from]
    return Splits(train=train, val=val, test=test, holdout=holdout)
