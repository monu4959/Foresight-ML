"""Build a point-in-time company-quarter panel from long-format XBRL facts.

Key decisions
-------------
* **Point-in-time values.** When a period is reported more than once (original
  filing, later comparatives, amendments) we keep the *first-filed* value, i.e.
  what the market actually knew at the time, not a later restatement.
* **Discrete quarters from year-to-date facts.** Cash-flow statements in 10-Qs
  are usually cumulative (3/6/9 months) and Q4 is almost never reported on its
  own. For additive flow items, quarterly values are recovered by differencing
  consecutive cumulative facts that share a fiscal-year start
  (Q2 = 6M - 3M, ..., Q4 = 12M - 9M); failing that, Q4 = annual minus the
  three reported quarters. Directly reported 3-month facts always win.
* **Calendar quarters.** Each period end is mapped to the calendar quarter it
  (mostly) covers, using ``end - 20 days`` so 52/53-week years ending in the
  first days of a month (e.g. 2021-01-02) land in the right quarter.
* **Complete quarterly grid.** Each company gets one row per quarter between
  its first and last report, with ``is_reported = False`` for gaps, so that
  lags and forward labels are true calendar offsets rather than row offsets.
* **No imputation here.** Missing stays missing; the model handles NaN.
"""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from foresight.panel.market import attach_market_values, load_cover_page_facts

logger = logging.getLogger(__name__)

# XBRL tag -> panel column
TAG_COLUMNS: dict[str, str] = {
    # balance sheet (instant)
    "Assets": "total_assets",
    "AssetsCurrent": "current_assets",
    "Liabilities": "total_liabilities",
    "LiabilitiesCurrent": "current_liabilities",
    "LiabilitiesAndStockholdersEquity": "liabilities_and_equity",
    "StockholdersEquity": "total_equity",
    "RetainedEarningsAccumulatedDeficit": "retained_earnings",
    "CashAndCashEquivalentsAtCarryingValue": "cash",
    "AccountsReceivableNetCurrent": "receivables",
    "InventoryNet": "inventory",
    "PropertyPlantAndEquipmentNet": "ppe_net",
    "Goodwill": "goodwill",
    "OtherAssetsNoncurrent": "other_assets_noncurrent",
    "AccountsPayableCurrent": "accounts_payable",
    "LongTermDebt": "long_term_debt_total",
    "LongTermDebtNoncurrent": "long_term_debt_noncurrent",
    "LongTermDebtCurrent": "long_term_debt_current",
    "OtherLiabilitiesNoncurrent": "other_liabilities_noncurrent",
    "CommonStockValue": "common_stock_value",
    "AccumulatedOtherComprehensiveIncomeLossNetOfTax": "aoci",
    "CommonStockSharesOutstanding": "shares_outstanding",
    "CommonStockSharesIssued": "shares_issued",
    "CommonStockSharesAuthorized": "shares_authorized",
    # income statement (duration)
    "Revenues": "revenues_tag",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue_contract_tag",
    "SalesRevenueNet": "sales_revenue_tag",
    "CostOfRevenue": "cost_of_revenue",
    "GrossProfit": "gross_profit",
    "OperatingIncomeLoss": "operating_income",
    "InterestExpense": "interest_expense",
    "InterestExpenseNonoperating": "interest_expense_nonoperating_tag",
    "InterestExpenseOperating": "interest_expense_operating_tag",
    "InterestExpenseDebt": "interest_expense_debt_tag",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": (
        "pretax_income"
    ),
    "IncomeTaxExpenseBenefit": "income_tax",
    "NetIncomeLoss": "net_income",
    "ProfitLoss": "profit_loss",
    "ComprehensiveIncomeNetOfTax": "comprehensive_income",
    "OtherNonoperatingIncomeExpense": "other_nonoperating",
    "DepreciationDepletionAndAmortization": "depreciation_amortization",
    "ShareBasedCompensation": "share_based_comp",
    "EarningsPerShareBasic": "eps_basic",
    "EarningsPerShareDiluted": "eps_diluted",
    # cash flow (duration, usually year-to-date in 10-Qs)
    "NetCashProvidedByUsedInOperatingActivities": "operating_cash_flow",
    "NetCashProvidedByUsedInInvestingActivities": "investing_cash_flow",
    "NetCashProvidedByUsedInFinancingActivities": "financing_cash_flow",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capex",
    "IncreaseDecreaseInAccountsReceivable": "change_in_receivables",
    "WeightedAverageNumberOfSharesOutstandingBasic": "weighted_shares_basic",
    "WeightedAverageNumberOfDilutedSharesOutstanding": "weighted_shares_diluted",
}

SHARE_TAGS = frozenset(
    {
        "CommonStockSharesOutstanding",
        "CommonStockSharesIssued",
        "CommonStockSharesAuthorized",
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    }
)
PER_SHARE_TAGS = frozenset({"EarningsPerShareBasic", "EarningsPerShareDiluted"})
# Averages / ratios cannot be differenced across cumulative periods.
NON_ADDITIVE_TAGS = SHARE_TAGS | PER_SHARE_TAGS

MIN_QUARTER = "2009Q1"


def _unit_case() -> str:
    shares = ", ".join(f"'{t}'" for t in SHARE_TAGS)
    per_share = ", ".join(f"'{t}'" for t in PER_SHARE_TAGS)
    return (
        f"CASE WHEN tag IN ({per_share}) THEN 'USD/shares' "
        f"WHEN tag IN ({shares}) THEN 'shares' ELSE 'USD' END"
    )


def quarterly_facts_sql(facts_path: Path) -> str:
    """Return SQL yielding one point-in-time value per (cik, tag, period end)."""
    non_additive = ", ".join(f"'{t}'" for t in NON_ADDITIVE_TAGS)
    tags = ", ".join(f"'{t}'" for t in TAG_COLUMNS)
    path = str(facts_path).replace("\\", "/").replace("'", "''")
    return f"""
    WITH facts AS (
        SELECT cik, tag, start, "end", value, filed
        FROM read_parquet('{path}')
        WHERE "end" IS NOT NULL AND filed IS NOT NULL
          AND tag IN ({tags})
          AND unit = {_unit_case()}
          AND "end" >= DATE '2007-01-01'
    ),
    -- first-filed value for each exact period (point-in-time)
    pit AS (
        SELECT cik, tag, start, "end",
               arg_min(value, filed) AS value,
               min(filed)            AS filed
        FROM facts
        GROUP BY cik, tag, start, "end"
    ),
    instant AS (
        SELECT cik, tag, "end", value, filed, 0 AS derived
        FROM pit WHERE start IS NULL
    ),
    dur AS (
        SELECT *, datediff('day', start, "end") AS days
        FROM pit WHERE start IS NOT NULL
    ),
    direct AS (
        SELECT cik, tag, start, "end", value, filed, 0 AS derived
        FROM dur WHERE days BETWEEN 70 AND 110
    ),
    cumulative AS (
        SELECT cik, tag, "end", value, filed,
               lag(value) OVER w AS prev_value,
               lag("end") OVER w AS prev_end,
               lag(filed) OVER w AS prev_filed
        FROM dur
        WHERE days BETWEEN 70 AND 380 AND tag NOT IN ({non_additive})
        WINDOW w AS (PARTITION BY cik, tag, start ORDER BY "end")
    ),
    derived AS (
        SELECT cik, tag, "end", value - prev_value AS value,
               greatest(filed, prev_filed) AS filed, 1 AS derived
        FROM cumulative
        WHERE prev_end IS NOT NULL
          AND datediff('day', prev_end, "end") BETWEEN 70 AND 110
    ),
    -- fallback when no 9-month YTD exists: Q4 = annual - (three direct quarters)
    annual AS (
        SELECT cik, tag, start, "end", value, filed
        FROM dur WHERE days BETWEEN 350 AND 380 AND tag NOT IN ({non_additive})
    ),
    residual AS (
        SELECT a.cik, a.tag, a."end", a.value - sum(d.value) AS value,
               greatest(a.filed, max(d.filed)) AS filed, 2 AS derived
        FROM annual a
        JOIN direct d
          ON d.cik = a.cik AND d.tag = a.tag
         AND d.start >= a.start - INTERVAL 7 DAY
         AND d."end" <= a."end" - INTERVAL 70 DAY
        GROUP BY a.cik, a.tag, a."end", a.value, a.filed
        HAVING count(*) = 3
    ),
    flows AS (
        SELECT * FROM (
            SELECT cik, tag, "end", value, filed, derived FROM direct
            UNION ALL SELECT * FROM derived
            UNION ALL SELECT * FROM residual
        )
        QUALIFY row_number() OVER (
            PARTITION BY cik, tag, "end" ORDER BY derived, filed
        ) = 1
    ),
    combined AS (
        SELECT * FROM instant UNION ALL SELECT * FROM flows
    ),
    quartered AS (
        SELECT *,
               date_trunc('quarter', "end" - INTERVAL 20 DAY) AS quarter_start
        FROM combined
    )
    -- if a company reports two period ends in one calendar quarter (e.g. a
    -- fiscal-year change), keep the later end, then the first filing
    SELECT cik, tag, quarter_start, "end", value, filed, derived
    FROM quartered
    QUALIFY row_number() OVER (
        PARTITION BY cik, tag, quarter_start ORDER BY "end" DESC, filed
    ) = 1
    """


def pivot_wide(long_q: pd.DataFrame) -> pd.DataFrame:
    """Pivot (cik, quarter, tag) rows into one wide row per company-quarter."""
    long_q = long_q.copy()
    long_q["column"] = long_q["tag"].map(TAG_COLUMNS)
    wide = long_q.pivot_table(
        index=["cik", "quarter_start"], columns="column", values="value", aggfunc="first"
    )
    meta = long_q.groupby(["cik", "quarter_start"]).agg(
        period_end=("end", "max"),
        filed_date=("filed", "min"),
        n_derived=("derived", "sum"),
    )
    wide = wide.join(meta).reset_index()
    for col in TAG_COLUMNS.values():
        if col not in wide.columns:
            wide[col] = np.nan
    wide.columns.name = None
    return wide


def _coalesce(df: pd.DataFrame, *cols: str) -> pd.Series:
    out = df[cols[0]].copy()
    for c in cols[1:]:
        out = out.fillna(df[c])
    return out


def harmonise(df: pd.DataFrame) -> pd.DataFrame:
    """Merge alternative tags and repair totals from the accounting identity."""
    df = df.copy()
    df["revenue"] = _coalesce(df, "revenues_tag", "revenue_contract_tag", "sales_revenue_tag")
    debt_parts = df[["long_term_debt_noncurrent", "long_term_debt_current"]].sum(
        axis=1, min_count=1
    )
    df["long_term_debt"] = df["long_term_debt_total"].fillna(debt_parts)
    df["net_income"] = df["net_income"].fillna(df["profit_loss"])

    # Filers moved from `InterestExpense` to split tags in newer US-GAAP taxonomies
    # (found by the drift monitor). Total = operating + non-operating parts, else
    # interest on debt.
    split_parts = df[["interest_expense_nonoperating_tag", "interest_expense_operating_tag"]].sum(
        axis=1, min_count=1
    )
    df["interest_expense"] = (
        df["interest_expense"].fillna(split_parts).fillna(df["interest_expense_debt_tag"])
    )

    # Many filers never tag total Liabilities; recover it from the balance sheet.
    df["total_liabilities"] = (
        df["total_liabilities"]
        .fillna(df["liabilities_and_equity"] - df["total_equity"])
        .fillna(df["total_assets"] - df["total_equity"])
    )
    df["total_assets"] = df["total_assets"].fillna(df["liabilities_and_equity"])
    df["total_equity"] = df["total_equity"].fillna(df["total_assets"] - df["total_liabilities"])

    return df.drop(
        columns=[
            "revenues_tag",
            "revenue_contract_tag",
            "sales_revenue_tag",
            "long_term_debt_total",
            "long_term_debt_noncurrent",
            "long_term_debt_current",
            "profit_loss",
            "interest_expense_nonoperating_tag",
            "interest_expense_operating_tag",
            "interest_expense_debt_tag",
        ]
    )


def complete_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Insert empty rows for quarters a company skipped between first and last report."""
    df = df.copy()
    df["is_reported"] = True
    if df.empty:
        return df
    frames = []
    for cik, g in df.groupby("cik", sort=False):
        full = pd.period_range(g["quarter"].min(), g["quarter"].max(), freq="Q")
        g = g.set_index("quarter").reindex(full)
        g.index.name = "quarter"
        g["cik"] = cik
        frames.append(g.reset_index())
    out = pd.concat(frames, ignore_index=True)
    out["is_reported"] = out["is_reported"].astype("boolean").fillna(False).astype(bool)
    return out


def build_panel(
    facts_path: Path,
    macro_path: Path | None = None,
    entities: pd.DataFrame | None = None,
    min_quarter: str = MIN_QUARTER,
    max_quarter: str | None = None,
    min_reported_quarters: int = 4,
) -> pd.DataFrame:
    """Build the company-quarter panel.

    Args:
        facts_path: long-format facts parquet from ingestion.
        macro_path: quarterly FRED parquet (joined on calendar quarter, no fill).
        entities: optional frame with ``cik`` plus ``name``/``ticker``/``exchange``.
        min_quarter: first calendar quarter kept.
        max_quarter: last calendar quarter kept (default: last *completed* quarter).
        min_reported_quarters: drop companies with fewer reported quarters.

    """
    con = duckdb.connect()
    long_q = con.execute(quarterly_facts_sql(facts_path)).df()
    logger.info("Quarterly facts: %d rows", len(long_q))

    wide = harmonise(pivot_wide(long_q))
    wide["quarter"] = pd.PeriodIndex(pd.to_datetime(wide["quarter_start"]), freq="Q")
    wide = wide.drop(columns=["quarter_start"])

    if max_quarter is None:
        max_quarter = str(pd.Timestamp.today().to_period("Q") - 1)
    lo, hi = pd.Period(min_quarter, "Q"), pd.Period(max_quarter, "Q")
    wide = wide[(wide["quarter"] >= lo) & (wide["quarter"] <= hi)]

    # A usable row must at least have the size and profitability anchors.
    wide = wide[wide["total_assets"].gt(0) & wide["net_income"].notna()]
    counts = wide.groupby("cik")["quarter"].transform("size")
    wide = wide[counts >= min_reported_quarters]

    panel = complete_grid(wide)
    panel = attach_market_values(panel, load_cover_page_facts(facts_path))

    if macro_path is not None:
        macro = pd.read_parquet(macro_path)
        macro["quarter"] = pd.PeriodIndex(macro["quarter"], freq="Q")
        panel = panel.merge(macro, on="quarter", how="left")

    if entities is not None:
        panel = panel.merge(entities, on="cik", how="left")

    panel = panel.sort_values(["cik", "quarter"]).reset_index(drop=True)
    logger.info(
        "Panel: %d rows, %d companies, %s -> %s",
        len(panel),
        panel["cik"].nunique(),
        panel["quarter"].min(),
        panel["quarter"].max(),
    )
    return panel


def save_panel(panel: pd.DataFrame, out_path: Path) -> Path:
    """Write the panel as parquet (quarter stored as 'YYYYQn' string)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.assign(quarter=panel["quarter"].astype(str)).to_parquet(out_path, index=False)
    return out_path


def load_panel(path: Path) -> pd.DataFrame:
    """Read a saved panel, restoring the quarterly Period dtype."""
    df = pd.read_parquet(path)
    df["quarter"] = pd.PeriodIndex(df["quarter"], freq="Q")
    return df
