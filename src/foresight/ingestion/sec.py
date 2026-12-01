"""SEC EDGAR XBRL ingestion.

Uses the nightly bulk archive ``companyfacts.zip`` (one JSON per filer) instead
of ~15k individual API calls. Each JSON is flattened to a long table of
``(cik, tag, unit, value, period, filing metadata)`` rows for a curated set of
US-GAAP tags and written to a single parquet file.

The universe is *every* filer in the archive, not only currently-listed tickers,
so companies that later went bankrupt or were delisted are retained (avoids
survivorship bias in a distress model).
"""

from __future__ import annotations

import json
import logging
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from foresight.ingestion.http import RateLimitedSession

logger = logging.getLogger(__name__)

COMPANYFACTS_ZIP_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"

FORMS = frozenset({"10-Q", "10-K", "10-Q/A", "10-K/A"})

# Curated US-GAAP tags: balance sheet, income statement, cash flow and share data.
TAGS: tuple[str, ...] = (
    # Balance sheet
    "Assets",
    "AssetsCurrent",
    "Liabilities",
    "LiabilitiesCurrent",
    "LiabilitiesAndStockholdersEquity",
    "StockholdersEquity",
    "RetainedEarningsAccumulatedDeficit",
    "CashAndCashEquivalentsAtCarryingValue",
    "AccountsReceivableNetCurrent",
    "InventoryNet",
    "PropertyPlantAndEquipmentNet",
    "Goodwill",
    "OtherAssetsNoncurrent",
    "AccountsPayableCurrent",
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "LongTermDebtCurrent",
    "OtherLiabilitiesNoncurrent",
    "CommonStockValue",
    "AccumulatedOtherComprehensiveIncomeLossNetOfTax",
    # Income statement
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "CostOfRevenue",
    "GrossProfit",
    "OperatingIncomeLoss",
    "InterestExpense",
    # newer taxonomies split interest expense; filers migrated from 2023 onward
    "InterestExpenseNonoperating",
    "InterestExpenseOperating",
    "InterestExpenseDebt",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeTaxExpenseBenefit",
    "NetIncomeLoss",
    "ProfitLoss",
    "ComprehensiveIncomeNetOfTax",
    "OtherNonoperatingIncomeExpense",
    "DepreciationDepletionAndAmortization",
    "ShareBasedCompensation",
    "EarningsPerShareBasic",
    "EarningsPerShareDiluted",
    # Cash flow
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInInvestingActivities",
    "NetCashProvidedByUsedInFinancingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "IncreaseDecreaseInAccountsReceivable",
    # Shares
    "WeightedAverageNumberOfSharesOutstandingBasic",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "CommonStockSharesOutstanding",
    "CommonStockSharesIssued",
    "CommonStockSharesAuthorized",
)

# Cover-page (dei) facts. EntityPublicFloat is the market value of shares held
# by non-affiliates, reported on each 10-K as of the end of the second fiscal
# quarter: a free, survivorship-bias-free market-value signal.
DEI_TAGS: tuple[str, ...] = (
    "EntityPublicFloat",
    "EntityCommonStockSharesOutstanding",
)

FACTS_SCHEMA = pa.schema(
    [
        ("cik", pa.string()),
        ("entity_name", pa.string()),
        ("tag", pa.string()),
        ("unit", pa.string()),
        ("value", pa.float64()),
        ("start", pa.date32()),
        ("end", pa.date32()),
        ("fy", pa.int32()),
        ("fp", pa.string()),
        ("form", pa.string()),
        ("filed", pa.date32()),
        ("frame", pa.string()),
        ("accn", pa.string()),
    ]
)


def _to_date(value: str | None) -> Any:
    if not value:
        return None
    try:
        return pd.Timestamp(value).date()
    except (ValueError, TypeError):
        return None


def parse_companyfacts(
    payload: dict[str, Any],
    tags: Iterable[str] = TAGS,
    forms: frozenset[str] = FORMS,
    dei_tags: Iterable[str] = DEI_TAGS,
) -> list[dict[str, Any]]:
    """Flatten one companyfacts JSON document into long-format records.

    Only US-GAAP `tags` (and cover-page `dei_tags`) reported on the requested
    `forms` are kept. Every reported period is retained (including the prior-year
    comparatives inside each filing); de-duplication into one value per
    company-quarter happens later when the panel is built.
    """
    cik_raw = payload.get("cik")
    if cik_raw is None:
        return []
    cik = str(cik_raw).zfill(10)
    entity_name = payload.get("entityName") or ""
    facts = payload.get("facts", {})
    wanted = [("us-gaap", t) for t in tags] + [("dei", t) for t in dei_tags]

    records: list[dict[str, Any]] = []
    for namespace, tag in wanted:
        tag_data = facts.get(namespace, {}).get(tag)
        if not tag_data:
            continue
        for unit, entries in tag_data.get("units", {}).items():
            for e in entries:
                if e.get("form") not in forms or e.get("val") is None:
                    continue
                fy = e.get("fy")
                records.append(
                    {
                        "cik": cik,
                        "entity_name": entity_name,
                        "tag": tag,
                        "unit": unit,
                        "value": float(e["val"]),
                        "start": _to_date(e.get("start")),
                        "end": _to_date(e.get("end")),
                        "fy": int(fy) if fy is not None else None,
                        "fp": e.get("fp"),
                        "form": e.get("form"),
                        "filed": _to_date(e.get("filed")),
                        "frame": e.get("frame"),
                        "accn": e.get("accn"),
                    }
                )
    return records


def iter_zip_payloads(zip_path: Path) -> Iterator[dict[str, Any]]:
    """Yield the parsed JSON for every company in the bulk archive."""
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue
            with zf.open(name) as fh:
                try:
                    yield json.load(fh)
                except json.JSONDecodeError:
                    logger.warning("Skipping unreadable member %s", name)


def companyfacts_zip_to_parquet(
    zip_path: Path,
    out_path: Path,
    tags: Iterable[str] = TAGS,
    batch_rows: int = 500_000,
) -> dict[str, int]:
    """Stream the bulk archive into one long-format parquet file.

    Returns summary counts (companies seen, companies with facts, rows written).
    """
    tags = tuple(tags)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.part")

    stats = {"companies": 0, "companies_with_facts": 0, "rows": 0}
    buffer: list[dict[str, Any]] = []

    with pq.ParquetWriter(tmp, FACTS_SCHEMA, compression="zstd") as writer:

        def flush() -> None:
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=FACTS_SCHEMA))
                stats["rows"] += len(buffer)
                buffer.clear()

        for payload in iter_zip_payloads(zip_path):
            stats["companies"] += 1
            records = parse_companyfacts(payload, tags)
            if records:
                stats["companies_with_facts"] += 1
                buffer.extend(records)
            if len(buffer) >= batch_rows:
                flush()
            if stats["companies"] % 2000 == 0:
                logger.info("Parsed %d companies, %d rows", stats["companies"], stats["rows"])
        flush()

    tmp.replace(out_path)
    logger.info("Wrote %s: %s", out_path, stats)
    return stats


def download_companyfacts(session: RateLimitedSession, raw_dir: Path, force: bool = False) -> Path:
    """Download the SEC bulk companyfacts archive (~1+ GB) unless already present."""
    dest = raw_dir / "sec" / "companyfacts.zip"
    if dest.exists() and not force:
        logger.info("Using cached %s", dest)
        return dest
    return session.download(COMPANYFACTS_ZIP_URL, dest)


def fetch_company_tickers(session: RateLimitedSession) -> pd.DataFrame:
    """Return current ticker / exchange / name for listed SEC filers."""
    payload = session.get(COMPANY_TICKERS_URL).json()
    df = pd.DataFrame(payload["data"], columns=payload["fields"])
    df = df.rename(columns={"cik": "cik", "name": "name", "ticker": "ticker"})
    df["cik"] = df["cik"].astype(str).str.zfill(10)
    return df


SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

# SIC division boundaries (inclusive lower bound) -> sector name
SIC_DIVISIONS: tuple[tuple[int, str], ...] = (
    (100, "Agriculture"),
    (1000, "Mining"),
    (1500, "Construction"),
    (2000, "Manufacturing"),
    (4000, "Transportation & Utilities"),
    (5000, "Wholesale Trade"),
    (5200, "Retail Trade"),
    (6000, "Finance, Insurance & Real Estate"),
    (7000, "Services"),
    (9100, "Public Administration & Other"),
)


def sic_to_sector(sic: int | float | str | None) -> str:
    """Map a 4-digit SIC code to its SIC division name."""
    try:
        code = int(float(sic))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "Unknown"
    if code < SIC_DIVISIONS[0][0]:
        return "Unknown"
    sector = "Unknown"
    for lower, name in SIC_DIVISIONS:
        if code >= lower:
            sector = name
    return sector


def parse_submission(payload: dict[str, Any]) -> dict[str, Any]:
    """Pick the static company attributes we need from a submissions JSON."""
    return {
        "cik": str(payload.get("cik", "")).zfill(10),
        "company_name": payload.get("name"),
        "sic": payload.get("sic") or None,
        "sic_description": payload.get("sicDescription") or None,
        "sector": sic_to_sector(payload.get("sic")),
        "state_of_incorporation": payload.get("stateOfIncorporation") or None,
        "ticker": (payload.get("tickers") or [None])[0],
        "exchange": (payload.get("exchanges") or [None])[0],
    }


def fetch_company_profiles(
    session: RateLimitedSession,
    ciks: Iterable[str],
    out_path: Path,
    checkpoint_every: int = 500,
) -> pd.DataFrame:
    """Fetch SIC/sector and listing info per company, resuming from `out_path`."""
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["cik"])
    have = set(done["cik"])
    todo = [c for c in dict.fromkeys(ciks) if c not in have]
    logger.info("Company profiles: %d cached, %d to fetch", len(have), len(todo))

    rows: list[dict[str, Any]] = []

    def save() -> pd.DataFrame:
        merged = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.drop_duplicates("cik", keep="last").to_parquet(out_path, index=False)
        return merged

    for i, cik in enumerate(todo, 1):
        try:
            rows.append(parse_submission(session.get(SUBMISSIONS_URL.format(cik=cik)).json()))
        except Exception as exc:  # noqa: BLE001 - one bad filer must not stop the run
            logger.warning("Profile fetch failed for %s: %s", cik, exc)
        if i % checkpoint_every == 0:
            save()
            logger.info("Profiles fetched: %d / %d", i, len(todo))
    return save()
