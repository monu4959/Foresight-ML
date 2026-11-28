import pandas as pd
import pytest

from foresight.ingestion.fred import parse_fredgraph_csv, save_macro_panel, to_quarterly


def test_parse_handles_missing_marker():
    text = "observation_date,DFF\n2020-01-01,1.5\n2020-01-02,.\n2020-01-03,1.7\n"
    s = parse_fredgraph_csv(text, "DFF")
    assert len(s) == 3
    assert s.isna().sum() == 1
    assert s.iloc[0] == pytest.approx(1.5)


def test_to_quarterly_averages_within_quarter():
    idx = pd.to_datetime(["2020-01-15", "2020-02-15", "2020-03-15", "2020-04-15"])
    s = pd.Series([1.0, 2.0, 3.0, 10.0], index=idx)
    q = to_quarterly(s)
    assert list(q.index.astype(str)) == ["2020Q1", "2020Q2"]
    assert q.iloc[0] == pytest.approx(2.0)
    assert q.iloc[1] == pytest.approx(10.0)


def test_to_quarterly_ignores_nans():
    idx = pd.to_datetime(["2020-01-15", "2020-02-15"])
    q = to_quarterly(pd.Series([float("nan"), 4.0], index=idx))
    assert q.iloc[0] == pytest.approx(4.0)


def test_save_macro_panel(tmp_path):
    df = pd.DataFrame(
        {"fed_funds": [1.0, 2.0]},
        index=pd.PeriodIndex(["2020Q1", "2020Q2"], freq="Q", name="quarter"),
    )
    out = save_macro_panel(df, tmp_path)
    back = pd.read_parquet(out)
    assert back["quarter"].tolist() == ["2020Q1", "2020Q2"]
