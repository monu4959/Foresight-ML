"""Point-in-time market value of equity from 10-K / 10-Q cover pages.

``dei:EntityPublicFloat`` is the market value of shares held by
non-affiliates, measured at the end of the second fiscal quarter but only
*published* with the 10-K, often 8-9 months later. Attaching it to the quarter
it measures would leak the future, so every cover-page fact is keyed by the
quarter it was **filed** and carried forward as-of: at quarter ``t`` a company
has the latest value filed on or before the end of ``t``.

``dei:EntityCommonStockSharesOutstanding`` (on every 10-Q and 10-K cover) is
handled the same way and gives share issuance / dilution.

Delisted and bankrupt filers are included, unlike free price feeds, so these
features have no survivorship bias.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

MAX_STALENESS_Q = 6  # drop a value once it is more than ~1.5 years old


def cover_page_facts_sql(facts_path: Path) -> str:
    """SQL returning one row per (cik, filed quarter) with the latest cover values."""
    path = str(facts_path).replace("\\", "/").replace("'", "''")
    return f"""
    WITH f AS (
        SELECT cik, tag, value, "end" AS measured, filed, accn
        FROM read_parquet('{path}')
        WHERE tag IN ('EntityPublicFloat', 'EntityCommonStockSharesOutstanding')
          AND value > 0 AND filed IS NOT NULL
    ),
    -- a filing can report several share classes: sum them per filing
    per_filing AS (
        SELECT cik, tag, accn, max(filed) AS filed, max(measured) AS measured,
               sum(value) AS value
        FROM f GROUP BY cik, tag, accn
    ),
    latest AS (
        SELECT *,
               date_trunc('quarter', filed) AS filed_q
        FROM per_filing
        QUALIFY row_number() OVER (
            PARTITION BY cik, tag, date_trunc('quarter', filed)
            ORDER BY filed DESC, measured DESC
        ) = 1
    )
    SELECT cik, filed_q,
           max(CASE WHEN tag = 'EntityPublicFloat' THEN value END) AS public_float,
           max(CASE WHEN tag = 'EntityPublicFloat' THEN measured END) AS float_measured,
           max(CASE WHEN tag = 'EntityCommonStockSharesOutstanding' THEN value END)
               AS shares_outstanding
    FROM latest
    GROUP BY cik, filed_q
    ORDER BY cik, filed_q
    """


def _asof_column(panel: pd.DataFrame, cover: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Latest non-null `cols` filed at or before each panel quarter (per company)."""
    src = cover.dropna(subset=[cols[0]])[["cik", "q_ord", *cols]].rename(
        columns={"q_ord": f"{cols[0]}_filed_q"}
    )
    left = panel[["cik", "q_ord"]].reset_index()
    merged = pd.merge_asof(
        left.sort_values("q_ord"),
        src.sort_values(f"{cols[0]}_filed_q"),
        left_on="q_ord",
        right_on=f"{cols[0]}_filed_q",
        by="cik",
        direction="backward",
    ).set_index("index")
    stale = (merged["q_ord"] - merged[f"{cols[0]}_filed_q"]) > MAX_STALENESS_Q
    merged.loc[stale, cols] = None
    return merged.loc[panel.index, cols + [f"{cols[0]}_filed_q"]]


def attach_market_values(panel: pd.DataFrame, cover: pd.DataFrame) -> pd.DataFrame:
    """Add as-of ``public_float``, its age, prior value and ``shares_outstanding``."""
    df = panel.copy()
    df["q_ord"] = pd.PeriodIndex(df["quarter"], freq="Q").asi8
    cover = cover.copy()
    cover["cik"] = cover["cik"].astype(str)
    cover["q_ord"] = pd.PeriodIndex(pd.to_datetime(cover["filed_q"]), freq="Q").asi8
    cover = cover.sort_values(["cik", "q_ord"])

    # previous published float, for a year-over-year change at the same horizon
    floats = cover.dropna(subset=["public_float"]).copy()
    floats["prev_public_float"] = floats.groupby("cik")["public_float"].shift()
    floats["float_measured_q"] = pd.PeriodIndex(
        pd.to_datetime(floats["float_measured"]), freq="Q"
    ).asi8
    cover = cover.merge(
        floats[["cik", "q_ord", "prev_public_float", "float_measured_q"]],
        on=["cik", "q_ord"],
        how="left",
    )

    pf = _asof_column(df, cover, ["public_float", "prev_public_float", "float_measured_q"])
    sh = _asof_column(df, cover, ["shares_outstanding"])
    df["public_float"] = pf["public_float"].astype(float)
    df["prev_public_float"] = pf["prev_public_float"].astype(float)
    df["public_float_age_q"] = (df["q_ord"] - pf["float_measured_q"]).astype(float)
    df["shares_outstanding"] = sh["shares_outstanding"].astype(float)
    return df.drop(columns=["q_ord"])


def load_cover_page_facts(facts_path: Path) -> pd.DataFrame:
    """Run the cover-page query with DuckDB."""
    return duckdb.connect().execute(cover_page_facts_sql(facts_path)).df()
