"""Command-line entry point: ``uv run foresight <command>``."""

from __future__ import annotations

import argparse
import logging
import sys

from foresight.config import get_settings


def _ingest_sec(force: bool) -> None:
    from foresight.ingestion.http import RateLimitedSession
    from foresight.ingestion.sec import (
        companyfacts_zip_to_parquet,
        download_companyfacts,
        fetch_company_tickers,
    )

    s = get_settings()
    session = RateLimitedSession(s.sec_user_agent)
    zip_path = download_companyfacts(session, s.raw_dir, force=force)
    companyfacts_zip_to_parquet(zip_path, s.interim_dir / "sec_facts_long.parquet")
    tickers = fetch_company_tickers(session)
    out = s.raw_dir / "sec" / "company_tickers.parquet"
    tickers.to_parquet(out, index=False)
    logging.info("Saved %d tickers to %s", len(tickers), out)


def _ingest_fred() -> None:
    from foresight.ingestion.fred import fetch_macro_panel, save_macro_panel
    from foresight.ingestion.http import RateLimitedSession

    s = get_settings()
    # FRED's CDN stalls on some non-browser User-Agent strings; this form is accepted.
    session = RateLimitedSession("Mozilla/5.0 (compatible; Foresight-ML/0.1)", max_per_second=2)
    df = fetch_macro_panel(session)
    out = save_macro_panel(df, s.raw_dir)
    logging.info("Saved %d quarters x %d series to %s", len(df), df.shape[1], out)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch."""
    parser = argparse.ArgumentParser(prog="foresight")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Download raw data")
    ingest.add_argument("source", choices=["sec", "fred", "all"])
    ingest.add_argument("--force", action="store_true", help="Re-download even if cached")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
    )

    if args.command == "ingest":
        if args.source in ("fred", "all"):
            _ingest_fred()
        if args.source in ("sec", "all"):
            _ingest_sec(args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
