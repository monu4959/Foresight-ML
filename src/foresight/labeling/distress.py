"""Accounting-based composite distress label.

A company-quarter is *in distress* when at least ``min_signals`` (default 2) of
five accounting warning signals are active:

1. ``neg_income``     net income < 0 for 2 consecutive quarters
2. ``neg_ocf``        operating cash flow < 0 for 2 consecutive quarters
3. ``leverage_spike`` liabilities/equity up >= 20% versus 4 quarters earlier
4. ``low_coverage``   operating income / interest expense < 1.5 for 2 quarters
5. ``re_decline``     retained earnings fell in each of the last 3 quarters

The training target is that state ``horizon`` quarters ahead:
``distress_label(t) = in_distress(t + horizon)``.

Leakage and censoring rules
---------------------------
* Signals at ``t`` only use data up to ``t`` (backward shifts).
* The panel is a complete calendar grid per company, so a shift of ``k`` rows is
  exactly ``k`` quarters.
* If quarter ``t + horizon`` lies past the company's last report, or the company
  did not report that quarter, the label is **unknown (NaN)**, not 0. Those
  rows are excluded from training rather than silently counted as healthy.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SIGNALS = ("neg_income", "neg_ocf", "leverage_spike", "low_coverage", "re_decline")


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.where(den != 0)


def _check_grid(panel: pd.DataFrame) -> None:
    """Ensure each company has one row per consecutive quarter, sorted."""
    q = panel["quarter"]
    same_firm = panel["cik"].eq(panel["cik"].shift())
    step = (q - q.shift()).where(same_firm)
    bad = step.dropna().map(lambda off: off.n != 1)
    if bad.any():
        raise ValueError("Panel must be sorted by (cik, quarter) on a complete quarterly grid")


def compute_signals(panel: pd.DataFrame) -> pd.DataFrame:
    """Add one boolean column per warning signal (NaN inputs -> signal off)."""
    _check_grid(panel)
    df = panel.copy()
    g = df.groupby("cik", sort=False)

    def lag(col: str | pd.Series, k: int) -> pd.Series:
        s = df[col] if isinstance(col, str) else col
        return s.groupby(df["cik"], sort=False).shift(k)

    neg_ni = df["net_income"] < 0
    df["neg_income"] = neg_ni & lag(neg_ni.astype(float), 1).eq(1)

    neg_ocf = df["operating_cash_flow"] < 0
    df["neg_ocf"] = neg_ocf & lag(neg_ocf.astype(float), 1).eq(1)

    lev = _ratio(df["total_liabilities"], df["total_equity"])
    lev_4q = lag(lev, 4)
    df["leverage_spike"] = _ratio(lev - lev_4q, lev_4q.abs()) >= 0.20

    low_cov = _ratio(df["operating_income"], df["interest_expense"]) < 1.5
    # coverage is undefined without reported interest expense
    low_cov &= df["interest_expense"].gt(0)
    df["low_coverage"] = low_cov & lag(low_cov.astype(float), 1).eq(1)

    re_down = g["retained_earnings"].diff() < 0
    df["re_decline"] = (
        re_down & lag(re_down.astype(float), 1).eq(1) & lag(re_down.astype(float), 2).eq(1)
    )

    for s in SIGNALS:
        df[s] = df[s].fillna(False).astype(bool)
    return df


def add_distress_label(
    panel: pd.DataFrame,
    horizon: int = 2,
    min_signals: int = 2,
) -> pd.DataFrame:
    """Return the panel with signals, current state and forward label.

    New columns: the five signal flags, ``signal_count``, ``distress_now``
    (state at t, used by the naive baseline) and ``distress_label`` (state at
    t + horizon; NaN when the future quarter is not observed).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1 quarter")
    df = compute_signals(panel)
    df["signal_count"] = df[list(SIGNALS)].sum(axis=1).astype(int)

    reported = df["is_reported"].astype(bool)
    df["distress_now"] = (df["signal_count"] >= min_signals).where(reported)

    future_state = df.groupby("cik", sort=False)["distress_now"].shift(-horizon)
    df["distress_label"] = future_state.astype("Float64")

    known = df["distress_label"].notna()
    rate = float(df.loc[known, "distress_label"].mean()) if known.any() else np.nan
    logger.info(
        "Labels: horizon=%d, %d known / %d rows, positive rate %.2f%%",
        horizon,
        int(known.sum()),
        len(df),
        rate * 100,
    )
    return df


def label_summary(df: pd.DataFrame, min_total_assets: float = 0.0) -> dict[str, float | int]:
    """Class balance and signal prevalence (optionally within the size universe)."""
    if min_total_assets > 0:
        df = df[df["total_assets"].ge(min_total_assets)]
    known = df[df["distress_label"].notna() & df["is_reported"]]
    reported = df[df["is_reported"]]
    out: dict[str, float | int] = {
        "rows_total": len(df),
        "rows_labeled": len(known),
        "positives": int(known["distress_label"].sum()),
        "positive_rate": round(float(known["distress_label"].mean()), 4) if len(known) else 0.0,
        "currently_distressed_rate": round(float(reported["distress_now"].mean()), 4),
    }
    # How often does today's state persist? (sets the bar a naive baseline sets)
    both = known[known["distress_now"].notna()]
    if len(both):
        now = both["distress_now"].astype(bool)
        future = both["distress_label"].astype(bool)
        out["persistence_given_distressed"] = round(float(future[now].mean()), 4)
        out["onset_rate_given_healthy"] = round(float(future[~now].mean()), 4)
    for s in SIGNALS:
        out[f"signal_rate_{s}"] = round(float(reported[s].mean()), 4)
    return out
