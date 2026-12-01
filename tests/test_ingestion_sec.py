import json
import zipfile

import pandas as pd
import pytest

from foresight.ingestion.sec import (
    companyfacts_zip_to_parquet,
    parse_companyfacts,
)


def _fact(val, form="10-Q", fp="Q1", fy=2020, start="2020-01-01", end="2020-03-31", frame=None):
    return {
        "val": val,
        "form": form,
        "fp": fp,
        "fy": fy,
        "start": start,
        "end": end,
        "filed": "2020-05-01",
        "frame": frame,
        "accn": "0000000000-20-000001",
    }


@pytest.fixture
def payload():
    return {
        "cik": 320193,
        "entityName": "Example Corp",
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            _fact(-5.0, frame="CY2020Q1"),
                            _fact(10.0, form="8-K"),  # wrong form, dropped
                            _fact(None),  # missing value, dropped
                        ]
                    }
                },
                "Assets": {
                    "units": {"USD": [_fact(100.0, start=None, frame="CY2020Q1I")]},
                },
                "SomeIrrelevantTag": {"units": {"USD": [_fact(1.0)]}},
            },
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact(1.0)]}}},
        },
    }


def test_parse_keeps_only_requested_tags_and_forms(payload):
    rows = parse_companyfacts(payload)
    assert {r["tag"] for r in rows} == {
        "NetIncomeLoss",
        "Assets",
        "EntityCommonStockSharesOutstanding",  # cover-page (dei) tag
    }
    assert len(rows) == 3
    assert parse_companyfacts(payload, dei_tags=()) == [r for r in rows if r["unit"] != "shares"]


def test_parse_normalises_fields(payload):
    rows = {r["tag"]: r for r in parse_companyfacts(payload)}
    ni = rows["NetIncomeLoss"]
    assert ni["cik"] == "0000320193"
    assert ni["value"] == -5.0
    assert ni["end"].isoformat() == "2020-03-31"
    assert ni["frame"] == "CY2020Q1"
    assert rows["Assets"]["start"] is None  # instant facts have no start


def test_parse_handles_missing_cik():
    assert parse_companyfacts({"facts": {}}) == []


def test_zip_to_parquet_roundtrip(tmp_path, payload):
    zip_path = tmp_path / "companyfacts.zip"
    second = {**payload, "cik": 1, "entityName": "Other Inc"}
    empty = {"cik": 2, "entityName": "No Facts LLC", "facts": {}}
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("CIK0000320193.json", json.dumps(payload))
        zf.writestr("CIK0000000001.json", json.dumps(second))
        zf.writestr("CIK0000000002.json", json.dumps(empty))
        zf.writestr("CIK0000000003.json", "{not json")

    out = tmp_path / "facts.parquet"
    stats = companyfacts_zip_to_parquet(zip_path, out, batch_rows=1)

    assert stats == {"companies": 3, "companies_with_facts": 2, "rows": 6}
    df = pd.read_parquet(out)
    assert len(df) == 6
    assert set(df["cik"]) == {"0000320193", "0000000001"}
    assert df["value"].dtype == "float64"
    assert not out.with_suffix(".parquet.part").exists()


@pytest.mark.parametrize(
    ("sic", "sector"),
    [
        (3674, "Manufacturing"),
        ("6022", "Finance, Insurance & Real Estate"),
        (7372, "Services"),
        (1311, "Mining"),
        (5812, "Retail Trade"),
        (None, "Unknown"),
        ("", "Unknown"),
        (50, "Unknown"),
    ],
)
def test_sic_to_sector(sic, sector):
    from foresight.ingestion.sec import sic_to_sector

    assert sic_to_sector(sic) == sector


def test_parse_submission():
    from foresight.ingestion.sec import parse_submission

    row = parse_submission(
        {"cik": "320193", "name": "X", "sic": "3571", "tickers": ["XX"], "exchanges": []}
    )
    assert row["cik"] == "0000320193"
    assert row["sector"] == "Manufacturing"
    assert row["ticker"] == "XX" and row["exchange"] is None
