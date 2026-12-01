from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from foresight.ingestion.sec import FACTS_SCHEMA
from foresight.panel.build import build_panel, complete_grid, harmonise, pivot_wide
from foresight.panel.validate import PanelValidationError, validate_panel

CIK = "0000000001"


def fact(tag, value, end, start=None, filed=None, unit="USD", cik=CIK):
    end_d = date.fromisoformat(end)
    return {
        "cik": cik,
        "entity_name": "Test Co",
        "tag": tag,
        "unit": unit,
        "value": float(value),
        "start": date.fromisoformat(start) if start else None,
        "end": end_d,
        "fy": end_d.year,
        "fp": "Q",
        "form": "10-Q",
        "filed": date.fromisoformat(filed) if filed else end_d + pd.Timedelta(days=40),
        "frame": None,
        "accn": "x",
    }


def write(tmp_path, rows):
    path = tmp_path / "facts.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=FACTS_SCHEMA), path)
    return path


def year_of_facts(year=2019, cik=CIK, ni=(-1, -2, -3, None), annual_ni=-10):
    """Calendar-year filer: direct quarterly NI for Q1-Q3, annual NI, YTD cash flow."""
    q_ends = [f"{year}-03-31", f"{year}-06-30", f"{year}-09-30", f"{year}-12-31"]
    q_starts = [f"{year}-01-01", f"{year}-04-01", f"{year}-07-01", f"{year}-10-01"]
    rows = []
    for i, (s, e) in enumerate(zip(q_starts, q_ends, strict=True)):
        rows.append(fact("Assets", 100 + i, e, cik=cik))
        rows.append(fact("Liabilities", 60, e, cik=cik))
        rows.append(fact("StockholdersEquity", 40 + i, e, cik=cik))
        if ni[i] is not None:
            rows.append(fact("NetIncomeLoss", ni[i], e, start=s, cik=cik))
    rows.append(fact("NetIncomeLoss", annual_ni, q_ends[3], start=q_starts[0], cik=cik))
    # cumulative operating cash flow: 10, 25, 45, 70 -> quarters 10, 15, 20, 25
    for cum, e in zip((10, 25, 45, 70), q_ends, strict=True):
        rows.append(
            fact("NetCashProvidedByUsedInOperatingActivities", cum, e, start=q_starts[0], cik=cik)
        )
    return rows


def test_q4_and_cash_flow_derived_from_cumulative(tmp_path):
    path = write(tmp_path, year_of_facts())
    panel = build_panel(path, max_quarter="2019Q4")
    panel = panel.set_index(panel["quarter"].astype(str))

    assert panel["net_income"].tolist() == [-1, -2, -3, -4]  # Q4 = -10 - (-6)
    assert panel["operating_cash_flow"].tolist() == [10, 15, 20, 25]
    assert panel.loc["2019Q4", "n_derived"] >= 1


def test_point_in_time_keeps_first_filed_value(tmp_path):
    rows = year_of_facts()
    # a restatement of Q1 net income filed a year later must be ignored
    rows.append(fact("NetIncomeLoss", 999, "2019-03-31", start="2019-01-01", filed="2020-05-01"))
    panel = build_panel(write(tmp_path, rows), max_quarter="2019Q4")
    assert panel["net_income"].iloc[0] == -1


def test_direct_quarter_beats_derived(tmp_path):
    rows = year_of_facts(ni=(-1, -2, -3, -5), annual_ni=-10)  # direct Q4 = -5, derived = -4
    panel = build_panel(write(tmp_path, rows), max_quarter="2019Q4")
    assert panel["net_income"].iloc[-1] == -5


def test_52_53_week_year_end_maps_to_right_quarter(tmp_path):
    rows = [
        fact("Assets", 10, "2021-01-02"),
        fact("NetIncomeLoss", 1, "2021-01-02", start="2020-10-04"),
    ]
    for e, s in [("2020-04-04", "2020-01-05"), ("2020-07-04", "2020-04-05")]:
        rows += [fact("Assets", 10, e), fact("NetIncomeLoss", 1, e, start=s)]
    rows += [fact("Assets", 10, "2020-10-03"), fact("NetIncomeLoss", 1, "2020-10-03", "2020-07-05")]
    panel = build_panel(write(tmp_path, rows), max_quarter="2021Q4")
    assert panel["quarter"].astype(str).tolist() == ["2020Q1", "2020Q2", "2020Q3", "2020Q4"]


def test_gaps_become_unreported_rows(tmp_path):
    rows = year_of_facts(2019) + year_of_facts(2021)
    panel = build_panel(write(tmp_path, rows), max_quarter="2021Q4")
    assert len(panel) == 12
    assert panel["is_reported"].sum() == 8
    gap = panel[panel["quarter"].astype(str) == "2020Q2"].iloc[0]
    assert not gap["is_reported"] and np.isnan(gap["net_income"])


def test_short_history_companies_dropped(tmp_path):
    rows = year_of_facts(cik="0000000001")
    rows += [fact("Assets", 5, "2019-03-31", cik="0000000002")]
    rows += [fact("NetIncomeLoss", 1, "2019-03-31", start="2019-01-01", cik="0000000002")]
    panel = build_panel(write(tmp_path, rows), max_quarter="2019Q4")
    assert set(panel["cik"]) == {"0000000001"}


def test_macro_join_has_no_backfill(tmp_path):
    macro = pd.DataFrame({"quarter": ["2019Q2", "2019Q3"], "vix": [15.0, 20.0]})
    macro_path = tmp_path / "macro.parquet"
    macro.to_parquet(macro_path)
    panel = build_panel(write(tmp_path, year_of_facts()), macro_path, max_quarter="2019Q4")
    assert np.isnan(panel["vix"].iloc[0])  # 2019Q1 not available -> stays NaN
    assert panel["vix"].iloc[1] == 15.0


def test_harmonise_recovers_liabilities_and_revenue():
    df = pivot_wide(
        pd.DataFrame(
            {
                "cik": [CIK] * 4,
                "quarter_start": [pd.Timestamp("2019-01-01")] * 4,
                "tag": [
                    "LiabilitiesAndStockholdersEquity",
                    "StockholdersEquity",
                    "RevenueFromContractWithCustomerExcludingAssessedTax",
                    "NetIncomeLoss",
                ],
                "end": [pd.Timestamp("2019-03-31")] * 4,
                "value": [100.0, 30.0, 50.0, 1.0],
                "filed": [pd.Timestamp("2019-05-01")] * 4,
                "derived": [0] * 4,
            }
        )
    )
    out = harmonise(df).iloc[0]
    assert out["total_assets"] == 100
    assert out["total_liabilities"] == 70
    assert out["revenue"] == 50


def test_complete_grid_single_company():
    df = pd.DataFrame(
        {"cik": [CIK, CIK], "quarter": pd.PeriodIndex(["2019Q1", "2019Q4"], freq="Q"), "x": [1, 2]}
    )
    out = complete_grid(df)
    assert out["quarter"].astype(str).tolist() == ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]
    assert out["is_reported"].tolist() == [True, False, False, True]


def _valid_panel():
    return pd.DataFrame(
        {
            "cik": [CIK, CIK],
            "quarter": pd.PeriodIndex(["2019Q1", "2019Q2"], freq="Q"),
            "is_reported": [True, True],
            "total_assets": [100.0, 100.0],
            "total_liabilities": [60.0, 60.0],
            "total_equity": [40.0, 40.0],
            "net_income": [1.0, -1.0],
            "revenue": [10.0, np.nan],
        }
    )


def test_validation_passes_and_reports():
    report = validate_panel(_valid_panel())
    assert report.n_companies == 1
    assert report.balance_identity_violation_rate == 0
    assert report.missing_rate["revenue"] == 0.5


def test_validation_rejects_duplicates():
    df = pd.concat([_valid_panel(), _valid_panel().iloc[[0]]])
    with pytest.raises(PanelValidationError, match="duplicate"):
        validate_panel(df)


def test_validation_rejects_nonpositive_assets():
    df = _valid_panel()
    df.loc[0, "total_assets"] = 0
    with pytest.raises(PanelValidationError, match="assets"):
        validate_panel(df)


def test_harmonise_interest_expense_from_newer_tags():
    def wide(tags_values):
        tags, values = zip(*tags_values, strict=True)
        n = len(tags)
        return pivot_wide(
            pd.DataFrame(
                {
                    "cik": [CIK] * n,
                    "quarter_start": [pd.Timestamp("2025-01-01")] * n,
                    "tag": list(tags),
                    "end": [pd.Timestamp("2025-03-31")] * n,
                    "value": list(values),
                    "filed": [pd.Timestamp("2025-05-01")] * n,
                    "derived": [0] * n,
                }
            )
        )

    split = wide([("InterestExpenseNonoperating", 7.0), ("InterestExpenseOperating", 3.0),
                  ("NetIncomeLoss", 1.0)])  # fmt: skip
    assert harmonise(split).iloc[0]["interest_expense"] == 10
    debt_only = wide([("InterestExpenseDebt", 4.0), ("NetIncomeLoss", 1.0)])
    assert harmonise(debt_only).iloc[0]["interest_expense"] == 4
    legacy = wide([("InterestExpense", 5.0), ("InterestExpenseDebt", 4.0), ("NetIncomeLoss", 1.0)])
    assert harmonise(legacy).iloc[0]["interest_expense"] == 5


def test_public_float_is_keyed_by_filing_date_not_measurement_date(tmp_path):
    from foresight.panel.market import attach_market_values, load_cover_page_facts

    rows = year_of_facts(2019) + year_of_facts(2020)
    # float measured at 2019-06-30 but only published with the 10-K in Feb 2020
    cover_rows = [fact("EntityPublicFloat", 500, "2019-06-30", filed="2020-02-20")]
    # two share classes on one cover page are summed
    for v in (30, 10):
        cover_rows.append(
            fact("EntityCommonStockSharesOutstanding", v, "2020-02-10", filed="2020-02-20")
        )
    # next year's 10-K
    cover_rows.append(fact("EntityPublicFloat", 250, "2020-06-30", filed="2021-02-20"))
    for r in cover_rows:
        r["accn"] = f"10k-{r['filed'].year}"
    rows += cover_rows
    path = write(tmp_path, rows)

    cover = load_cover_page_facts(path)
    grid = pd.DataFrame({"cik": CIK, "quarter": pd.period_range("2019Q1", "2022Q4", freq="Q")})
    out = attach_market_values(grid, cover).set_index(grid["quarter"].astype(str))

    assert out.loc["2019Q1":"2019Q4", "public_float"].isna().all()  # not yet published
    assert out.loc["2020Q1", "public_float"] == 500
    assert out.loc["2020Q1", "public_float_age_q"] == 3  # measured 2019Q2
    assert out.loc["2020Q1", "shares_outstanding"] == 40
    assert out.loc["2020Q4", "public_float"] == 500  # carried forward
    assert out.loc["2021Q1", "public_float"] == 250
    assert out.loc["2021Q1", "prev_public_float"] == 500
    # more than MAX_STALENESS_Q quarters after the last filing -> dropped
    assert np.isnan(out.loc["2022Q4", "public_float"])
