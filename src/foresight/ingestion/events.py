"""Credit events from SEC filing histories.

The accounting label is built from the same ratios the model sees, so part of
its accuracy is mechanical. A *credit event* label instead uses what companies
are legally required to disclose on Form 8-K:

* Item 1.03 - Bankruptcy or receivership (the label)
* Item 2.04 - Triggering events that accelerate or increase a direct financial
  obligation (kept as a feature only)

Item 2.04 is too noisy to be a label: among large companies only ~10% of
first 2.04 filings are followed by bankruptcy within two years, because the
item is also used for routine early redemptions and refinancings. Item 3.01
(delisting notice) is excluded for the same reason: it is also filed for
voluntary exchange transfers and completed mergers.

Source: SEC's nightly bulk archive ``submissions.zip``, one JSON per filer
(plus overflow pages for long filing histories). Delisted and bankrupt filers
are included, so the label has no survivorship bias.
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from foresight.ingestion.http import RateLimitedSession

logger = logging.getLogger(__name__)

SUBMISSIONS_ZIP_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"

CREDIT_EVENT_ITEMS: dict[str, str] = {
    "1.03": "bankruptcy",
    "2.04": "debt_acceleration",
}
EVENT_FORMS = frozenset({"8-K", "8-K/A"})

_MEMBER = re.compile(r"CIK(\d{10})(?:-submissions-\d+)?\.json$")
EVENT_COLUMNS = ["cik", "filed", "form", "items", "event_type", "accession"]


def _columnar(payload: dict[str, Any]) -> dict[str, list[Any]]:
    """Return the columnar filing arrays from a main or overflow submissions file."""
    if "filings" in payload:
        return payload["filings"].get("recent", {})
    return payload


def parse_filing_events(cik: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract credit-event filings from one submissions JSON document."""
    cols = _columnar(payload)
    forms = cols.get("form", [])
    items = cols.get("items", [""] * len(forms))
    dates = cols.get("filingDate", [])
    accns = cols.get("accessionNumber", [None] * len(forms))
    out = []
    for form, item_str, filed, accn in zip(forms, items, dates, accns, strict=False):
        if form not in EVENT_FORMS or not item_str:
            continue
        codes = {c.strip() for c in str(item_str).split(",")}
        hits = [CREDIT_EVENT_ITEMS[c] for c in CREDIT_EVENT_ITEMS if c in codes]
        if not hits:
            continue
        out.append(
            {
                "cik": cik,
                "filed": pd.Timestamp(filed),
                "form": form,
                "items": item_str,
                # bankruptcy dominates when both items are in the same filing
                "event_type": hits[0],
                "accession": accn,
            }
        )
    return out


def submissions_zip_to_events(
    zip_path: Path, out_path: Path, ciks: Iterable[str] | None = None
) -> pd.DataFrame:
    """Scan the bulk archive and write one row per credit-event filing."""
    wanted = set(ciks) if ciks is not None else None
    rows: list[dict[str, Any]] = []
    n_files = 0
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            m = _MEMBER.search(name)
            if not m or (wanted is not None and m.group(1) not in wanted):
                continue
            n_files += 1
            with zf.open(name) as fh:
                try:
                    payload = json.load(fh)
                except json.JSONDecodeError:
                    logger.warning("Skipping unreadable member %s", name)
                    continue
            rows.extend(parse_filing_events(m.group(1), payload))
            if n_files % 5000 == 0:
                logger.info("Scanned %d filer files, %d events", n_files, len(rows))
    events = (
        pd.DataFrame(rows, columns=EVENT_COLUMNS)
        .drop_duplicates("accession")
        .sort_values(["cik", "filed"])
        .reset_index(drop=True)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out_path, index=False)
    logger.info(
        "Wrote %s: %d events from %d filer files (%s)",
        out_path,
        len(events),
        n_files,
        events["event_type"].value_counts().to_dict(),
    )
    return events


def download_submissions(session: RateLimitedSession, raw_dir: Path, force: bool = False) -> Path:
    """Download the SEC bulk submissions archive (~1.6 GB) unless already present."""
    dest = raw_dir / "sec" / "submissions.zip"
    if dest.exists() and not force:
        logger.info("Using cached %s", dest)
        return dest
    return session.download(SUBMISSIONS_ZIP_URL, dest)
