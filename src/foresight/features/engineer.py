"""Point-in-time features for each company-quarter.

Every feature at quarter ``t`` uses only information reported at or before
``t``. Because the panel is a complete calendar grid per company, shifts and
rolling windows are true calendar offsets.

Outlier handling (winsorising) is *not* done here: clip limits must be fitted
on the training split only, so that happens in the modelling preprocessor.

Feature groups
--------------
* ``ratios``     liquidity, leverage, profitability, efficiency, cash flow
* ``altman``     Altman Z''-score components (non-manufacturer version)
* ``scale``      log size and raw profit/cash anchors
* ``dynamics``   q/q and y/y changes, 4q/8q rolling mean & volatility
* ``streaks``    consecutive loss / negative-cash-flow quarters, current signals
* ``history``    reporting age and regularity
* ``market``     public float (market value of equity) vs. book and debt,
                 its change, share dilution, prior credit events
* ``macro``      FRED levels, y/y changes and firm x macro interactions
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from foresight.labeling.distress import SIGNALS

logger = logging.getLogger(__name__)

ROLLING_BASE = ("roa", "net_margin", "ocf_to_assets", "debt_to_assets", "current_ratio")
CHANGE_BASE = ("roa", "debt_to_assets", "current_ratio", "ocf_to_assets", "net_margin")
MACRO_COLS = (
    "fed_funds",
    "cpi",
    "unemployment",
    "gdp",
    "credit_spread",
    "vix",
    "term_spread",
)

# Columns that identify rows or carry the target; never model inputs.
NON_FEATURES = frozenset(
    {
        "cik",
        "quarter",
        "period_end",
        "filed_date",
        "company_name",
        "ticker",
        "exchange",
        "sic",
        "sic_description",
        "sector",
        "state_of_incorporation",
        "size_bucket",
        "distress_label",
        "distress_now",
        "credit_label",
        "credit_in_episode",
        "prev_public_float",
        "shares_outstanding",
        "is_reported",
        "n_derived",
    }
)


def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise division returning NaN where the denominator is 0 or missing."""
    den = den.where(den != 0)
    out = num / den
    return out.replace([np.inf, -np.inf], np.nan)


def _by_firm(df: pd.DataFrame, s: pd.Series) -> Any:
    return s.groupby(df["cik"], sort=False)


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Classic financial-statement ratios."""
    a = df["total_assets"]
    liab = df["total_liabilities"]
    eq = df["total_equity"]
    df["current_ratio"] = safe_div(df["current_assets"], df["current_liabilities"])
    df["quick_ratio"] = safe_div(
        df["current_assets"] - df["inventory"].fillna(0), df["current_liabilities"]
    )
    df["cash_ratio"] = safe_div(df["cash"], df["current_liabilities"])
    df["cash_to_assets"] = safe_div(df["cash"], a)
    df["working_capital_to_assets"] = safe_div(df["current_assets"] - df["current_liabilities"], a)
    df["debt_to_assets"] = safe_div(liab, a)
    df["debt_to_equity"] = safe_div(liab, eq)
    df["lt_debt_to_assets"] = safe_div(df["long_term_debt"], a)
    df["negative_equity"] = (eq < 0).astype(float).where(eq.notna())
    df["roa"] = safe_div(df["net_income"], a)
    df["roe"] = safe_div(df["net_income"], eq.where(eq > 0))
    df["net_margin"] = safe_div(df["net_income"], df["revenue"].where(df["revenue"] > 0))
    df["operating_margin"] = safe_div(
        df["operating_income"], df["revenue"].where(df["revenue"] > 0)
    )
    df["gross_margin"] = safe_div(df["gross_profit"], df["revenue"].where(df["revenue"] > 0))
    df["asset_turnover"] = safe_div(df["revenue"], a)
    df["interest_coverage"] = safe_div(
        df["operating_income"], df["interest_expense"].where(df["interest_expense"] > 0)
    )
    df["interest_to_assets"] = safe_div(df["interest_expense"], a)
    df["ocf_to_assets"] = safe_div(df["operating_cash_flow"], a)
    df["ocf_to_liabilities"] = safe_div(df["operating_cash_flow"], liab)
    df["capex_to_assets"] = safe_div(df["capex"], a)
    df["accruals_to_assets"] = safe_div(df["net_income"] - df["operating_cash_flow"], a)
    df["retained_earnings_to_assets"] = safe_div(df["retained_earnings"], a)
    df["goodwill_to_assets"] = safe_div(df["goodwill"], a)
    df["sbc_to_revenue"] = safe_div(df["share_based_comp"], df["revenue"].where(df["revenue"] > 0))
    # cash runway in quarters when burning cash (inf/neg -> NaN)
    burn = (-df["operating_cash_flow"]).where(df["operating_cash_flow"] < 0)
    df["cash_runway_quarters"] = safe_div(df["cash"], burn)
    return df


def add_altman(df: pd.DataFrame) -> pd.DataFrame:
    """Altman Z''-score (1995 version for non-manufacturers / private firms).

    Quarterly EBIT is annualised x4 so the coefficients keep their meaning.
    """
    a = df["total_assets"]
    ebit = df["operating_income"].fillna(df["pretax_income"])
    df["altman_x1"] = df["working_capital_to_assets"]
    df["altman_x2"] = df["retained_earnings_to_assets"]
    df["altman_x3"] = safe_div(4 * ebit, a)
    df["altman_x4"] = safe_div(df["total_equity"], df["total_liabilities"])
    df["altman_z"] = (
        6.56 * df["altman_x1"]
        + 3.26 * df["altman_x2"]
        + 6.72 * df["altman_x3"]
        + 1.05 * df["altman_x4"]
    )
    return df


def add_scale(df: pd.DataFrame) -> pd.DataFrame:
    """Size and raw anchors (signed log keeps sign, compresses magnitude)."""
    df["log_assets"] = np.log1p(df["total_assets"].clip(lower=0))
    df["log_revenue"] = np.log1p(df["revenue"].clip(lower=0))
    for col in ("net_income", "operating_cash_flow", "retained_earnings", "operating_income"):
        df[f"slog_{col}"] = np.sign(df[col]) * np.log1p(df[col].abs())
    return df


def add_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    """Add changes and rolling statistics (calendar-exact thanks to the grid)."""
    for col in CHANGE_BASE:
        g = _by_firm(df, df[col])
        df[f"{col}_chg_1q"] = df[col] - g.shift(1)
        df[f"{col}_chg_4q"] = df[col] - g.shift(4)
    for col in ("revenue", "total_assets", "cash"):
        prev = _by_firm(df, df[col]).shift(4)
        df[f"{col}_growth_yoy"] = safe_div(df[col] - prev, prev.abs())
    for col in ROLLING_BASE:
        g = _by_firm(df, df[col])
        for w in (4, 8):
            df[f"{col}_mean_{w}q"] = g.transform(
                lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).mean()
            )
            df[f"{col}_std_{w}q"] = g.transform(
                lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).std()
            )
    return df


def _streak(flag: pd.Series, cik: pd.Series) -> pd.Series:
    """Length of the current run of True values per firm (0 when False/NaN)."""
    f = flag.fillna(False).astype(bool)
    # a new block starts whenever the flag flips or the firm changes
    block = (f != f.groupby(cik, sort=False).shift()).cumsum()
    run = f.groupby([cik, block], sort=False).cumsum()
    return run.where(f, 0).astype(float)


def add_streaks(df: pd.DataFrame) -> pd.DataFrame:
    """Add persistence features: loss streaks and today's distress signals."""
    df["loss_streak"] = _streak(df["net_income"] < 0, df["cik"])
    df["neg_ocf_streak"] = _streak(df["operating_cash_flow"] < 0, df["cik"])
    df["losses_last_4q"] = _by_firm(df, (df["net_income"] < 0).astype(float)).transform(
        lambda s: s.rolling(4, min_periods=1).sum()
    )
    for s in SIGNALS:
        df[f"sig_{s}"] = df[s].astype(float)
    df["signal_count_now"] = df["signal_count"].astype(float)
    return df


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """How long and how regularly the company has been reporting."""
    # capped: beyond 5 years "age" only encodes calendar time (the panel starts in 2009)
    df["quarters_since_first"] = (
        _by_firm(df, df["is_reported"]).cumcount().clip(upper=20).astype(float)
    )
    df["reported_last_8q"] = _by_firm(df, df["is_reported"].astype(float)).transform(
        lambda s: s.rolling(8, min_periods=1).sum()
    )
    return df


def add_market(df: pd.DataFrame) -> pd.DataFrame:
    """Market-value features from point-in-time cover-page public float."""
    if "public_float" not in df:
        return df
    pf = df["public_float"]
    df["log_public_float"] = np.log1p(pf.clip(lower=0))
    df["float_to_assets"] = safe_div(pf, df["total_assets"])
    df["float_to_liabilities"] = safe_div(pf, df["total_liabilities"])  # market Altman X4
    df["float_to_book"] = safe_div(pf, df["total_equity"].where(df["total_equity"] > 0))
    df["public_float_change"] = safe_div(pf - df["prev_public_float"], df["prev_public_float"])
    prev_shares = _by_firm(df, df["shares_outstanding"]).shift(4)
    df["shares_growth_yoy"] = safe_div(df["shares_outstanding"] - prev_shares, prev_shares)
    return df


def add_macro(df: pd.DataFrame) -> pd.DataFrame:
    """Macro levels are already joined; add y/y changes and interactions."""
    present = [c for c in MACRO_COLS if c in df.columns]
    if not present:
        return df
    macro = df[["quarter", *present]].drop_duplicates("quarter").sort_values("quarter")
    macro = macro.set_index("quarter")
    yoy = pd.DataFrame(index=macro.index)
    if "cpi" in macro:
        yoy["inflation_yoy"] = macro["cpi"].pct_change(4, fill_method=None) * 100
    if "gdp" in macro:
        yoy["gdp_growth_yoy"] = macro["gdp"].pct_change(4, fill_method=None) * 100
    for c in ("fed_funds", "unemployment", "credit_spread"):
        if c in macro:
            yoy[f"{c}_chg_4q"] = macro[c].diff(4)
    df = df.merge(yoy.reset_index(), on="quarter", how="left")
    df = df.drop(columns=[c for c in ("cpi", "gdp") if c in df.columns])  # non-stationary

    if "fed_funds" in df:
        df["fed_funds_x_leverage"] = df["fed_funds"] * df["debt_to_assets"]
    if "credit_spread" in df:
        df["credit_spread_x_leverage"] = df["credit_spread"] * df["debt_to_assets"]
    if "unemployment" in df:
        df["unemployment_x_margin"] = df["unemployment"] * df["net_margin"]
    return df


SIZE_BANDS = (0, 1e9, 5e9, 20e9, np.inf)
SIZE_LABELS = ("<$1B", "$1-5B", "$5-20B", "$20B+")


def add_size_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Fixed total-asset bands (a slice for fairness checks, not a model feature)."""
    df["size_bucket"] = pd.cut(
        df["total_assets"], SIZE_BANDS, labels=list(SIZE_LABELS), right=False
    ).astype("string")
    return df


def engineer_features(labeled: pd.DataFrame) -> pd.DataFrame:
    """Run every feature group in order and return the enriched frame."""
    df = labeled.sort_values(["cik", "quarter"]).reset_index(drop=True).copy()
    for step in (
        add_ratios,
        add_altman,
        add_scale,
        add_dynamics,
        add_streaks,
        add_history,
        add_market,
        add_macro,
        add_size_bucket,
    ):
        df = step(df).copy()  # defragment after many column inserts
        logger.info("%s -> %d columns", step.__name__, df.shape[1])
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric model inputs: everything except ids, slices, raw signals and target."""
    excluded = NON_FEATURES | set(SIGNALS) | {"signal_count"}
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
