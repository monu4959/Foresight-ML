"""FRED macroeconomic series ingestion.

Uses FRED's public ``fredgraph.csv`` endpoint, which needs no API key. Series of
any native frequency (daily, monthly, quarterly) are aggregated to calendar
quarters so they can be joined onto the company-quarter panel.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pandas as pd

from foresight.ingestion.http import RateLimitedSession

logger = logging.getLogger(__name__)

FREDGRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# feature name -> FRED series id
SERIES: dict[str, str] = {
    "fed_funds": "DFF",  # effective federal funds rate, daily
    "cpi": "CPIAUCSL",  # consumer price index, monthly
    "unemployment": "UNRATE",  # unemployment rate, monthly
    "gdp": "GDP",  # nominal GDP, quarterly
    "credit_spread": "BAA10Y",  # Moody's Baa yield minus 10y Treasury, daily
    "vix": "VIXCLS",  # CBOE volatility index, daily
    "term_spread": "T10Y3M",  # 10y minus 3m Treasury (recession signal), daily
}


def parse_fredgraph_csv(text: str, series_id: str) -> pd.Series:
    """Parse a fredgraph CSV into a float series indexed by date.

    FRED marks missing observations with ``.``; those become NaN.
    """
    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]
    value_col = series_id if series_id in df.columns else df.columns[1]
    out = pd.Series(
        pd.to_numeric(df[value_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(df[date_col]),
        name=series_id,
    )
    return out.sort_index()


def to_quarterly(series: pd.Series) -> pd.Series:
    """Average any-frequency series into calendar quarters (period index)."""
    q = series.dropna().groupby(series.dropna().index.to_period("Q")).mean()
    q.index.name = "quarter"
    return q


def fetch_series(
    session: RateLimitedSession, series_id: str, start: str = "2000-01-01"
) -> pd.Series:
    """Download one FRED series."""
    resp = session.get(FREDGRAPH_URL, params={"id": series_id, "cosd": start})
    return parse_fredgraph_csv(resp.text, series_id)


def fetch_macro_panel(
    session: RateLimitedSession,
    series: dict[str, str] = SERIES,
    start: str = "2000-01-01",
) -> pd.DataFrame:
    """Fetch every configured series and return one quarterly frame.

    Columns are the feature names in `series`; index is a quarterly PeriodIndex.
    """
    cols: dict[str, pd.Series] = {}
    for name, series_id in series.items():
        raw = fetch_series(session, series_id, start)
        cols[name] = to_quarterly(raw)
        logger.info(
            "FRED %s (%s): %d obs, %s -> %s",
            name,
            series_id,
            raw.notna().sum(),
            raw.index.min().date(),
            raw.index.max().date(),
        )
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "quarter"
    return df


def save_macro_panel(df: pd.DataFrame, raw_dir: Path) -> Path:
    """Persist the quarterly macro frame as parquet."""
    out = raw_dir / "fred" / "macro_quarterly.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().assign(quarter=lambda d: d["quarter"].astype(str)).to_parquet(out, index=False)
    return out
