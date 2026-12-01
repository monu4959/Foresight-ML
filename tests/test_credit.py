import json
import zipfile

import numpy as np
import pandas as pd

from foresight.ingestion.events import parse_filing_events, submissions_zip_to_events
from foresight.labeling.credit import add_credit_label, episode_onsets

CIK = "0000000001"


def _payload(rows):
    forms, dates, items = zip(*rows, strict=True)
    return {
        "form": list(forms),
        "filingDate": list(dates),
        "items": list(items),
        "accessionNumber": [f"a{i}" for i in range(len(rows))],
    }


def test_parse_keeps_only_credit_items_on_8k():
    cols = _payload(
        [
            ("8-K", "2020-05-26", "1.01,1.03,2.04,9.01"),
            ("8-K", "2020-03-01", "2.04"),
            ("8-K", "2020-02-01", "5.02,9.01"),
            ("10-Q", "2020-04-01", "1.03"),  # items only matter on 8-Ks
            ("8-K", "2019-01-01", "3.01"),  # delisting notice is not a credit event
        ]
    )
    events = parse_filing_events(CIK, {"filings": {"recent": cols}})
    assert [e["event_type"] for e in events] == ["bankruptcy", "debt_acceleration"]


def test_zip_reads_main_and_overflow_files(tmp_path):
    path = tmp_path / "submissions.zip"
    with zipfile.ZipFile(path, "w") as zf:
        main = {"filings": {"recent": _payload([("8-K", "2020-05-26", "1.03")])}}
        page = _payload([("8-K", "2012-01-10", "2.04")])
        page["accessionNumber"] = ["b0"]
        zf.writestr(f"CIK{CIK}.json", json.dumps(main))
        zf.writestr(f"CIK{CIK}-submissions-001.json", json.dumps(page))
        zf.writestr("CIK0000000002.json", json.dumps(main))  # not in the universe
    events = submissions_zip_to_events(path, tmp_path / "ev.parquet", ciks=[CIK])
    assert len(events) == 2 and set(events["cik"]) == {CIK}
    assert pd.read_parquet(tmp_path / "ev.parquet").shape[0] == 2


def _grid(start="2018Q1", end="2021Q4"):
    q = pd.period_range(start, end, freq="Q")
    return pd.DataFrame({"cik": CIK, "quarter": q, "is_reported": True, "total_assets": 2e9})


def _events(rows):
    return pd.DataFrame([{"cik": CIK, "filed": pd.Timestamp(d), "event_type": t} for d, t in rows])


def test_label_window_episode_and_censoring():
    events = _events(
        [
            ("2020-05-26", "bankruptcy"),
            ("2021-06-16", "bankruptcy"),
            ("2019-03-01", "debt_acceleration"),
        ]
    )
    out = add_credit_label(_grid(), events, horizon=4, cooldown=8, data_end=pd.Period("2021Q4"))
    lab = out.set_index(out["quarter"].astype(str))

    # positive for exactly the four quarters before the filing quarter (2020Q2)
    assert lab.loc["2019Q1":"2020Q1", "credit_label"].tolist() == [0, 1, 1, 1, 1]
    # from the filing quarter on the company is in an episode -> unknown
    assert lab.loc["2020Q2":, "credit_label"].isna().all()
    # emergence 8-K (2021) is inside the cooldown, so it is not a new onset
    assert episode_onsets(events[events["event_type"] == "bankruptcy"])["is_onset"].tolist() == [
        True,
        False,
    ]
    # event history features are point in time
    assert lab.loc["2020Q1", "prior_credit_events"] == 0
    assert lab.loc["2020Q2", "prior_credit_events"] == 1
    assert lab.loc["2019Q1", "debt_accel_last_4q"] == 1
    assert lab.loc["2018Q4", "debt_accel_last_4q"] == 0


def test_label_unknown_past_data_end_and_zero_without_events():
    out = add_credit_label(_grid(), _events([]).reindex(columns=["cik", "filed", "event_type"]),
                           horizon=4, data_end=pd.Period("2021Q4"))  # fmt: skip
    known = out["credit_label"].notna()
    assert out.loc[known, "quarter"].max() == pd.Period("2020Q4")
    assert np.all(out.loc[known, "credit_label"] == 0)


def test_label_needs_no_future_report():
    """Bankrupt firms often stop filing; the label must still see the event."""
    grid = _grid("2018Q1", "2019Q4")  # last 10-Q in 2019Q4
    out = add_credit_label(
        grid, _events([("2020-09-01", "bankruptcy")]), data_end=pd.Period("2021Q4")
    )
    assert out.set_index(out["quarter"].astype(str)).loc["2019Q4", "credit_label"] == 1
