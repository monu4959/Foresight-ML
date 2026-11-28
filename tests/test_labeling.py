import numpy as np
import pandas as pd
import pytest

from foresight.labeling.distress import add_distress_label, compute_signals, label_summary


def make_panel(n=8, cik="A", **cols):
    base = {
        "net_income": [1.0] * n,
        "operating_cash_flow": [1.0] * n,
        "total_liabilities": [50.0] * n,
        "total_equity": [50.0] * n,
        "operating_income": [10.0] * n,
        "interest_expense": [1.0] * n,
        "retained_earnings": [100.0] * n,
        "is_reported": [True] * n,
    }
    base.update(cols)
    return pd.DataFrame(
        {
            "cik": [cik] * n,
            "quarter": pd.period_range("2015Q1", periods=n, freq="Q"),
            **base,
        }
    )


def test_healthy_company_has_no_signals():
    df = compute_signals(make_panel())
    assert not df[["neg_income", "neg_ocf", "leverage_spike", "low_coverage", "re_decline"]].any(
        axis=None
    )


def test_two_consecutive_losses_needed():
    df = compute_signals(make_panel(net_income=[1, -1, 1, -1, -1, 1, 1, 1]))
    assert df["neg_income"].tolist() == [False, False, False, False, True, False, False, False]


def test_leverage_spike_vs_four_quarters_ago():
    liab = [50, 50, 50, 50, 65, 50, 50, 50]  # ratio 1.0 -> 1.3 at index 4
    df = compute_signals(make_panel(total_liabilities=liab))
    assert df["leverage_spike"].tolist()[4] is True
    assert df["leverage_spike"].sum() == 1


def test_low_coverage_requires_interest_expense():
    df = compute_signals(make_panel(operating_income=[0.0] * 8, interest_expense=[0.0] * 8))
    assert not df["low_coverage"].any()


def test_retained_earnings_three_declines():
    re = [100, 90, 80, 70, 75, 70, 60, 50]
    df = compute_signals(make_panel(retained_earnings=re))
    assert df["re_decline"].tolist() == [False, False, False, True, False, False, False, True]


def test_label_is_future_state():
    ni = [1, 1, 1, -1, -1, -1, 1, 1]
    ocf = [1, 1, 1, -1, -1, -1, 1, 1]
    df = add_distress_label(make_panel(net_income=ni, operating_cash_flow=ocf), horizon=2)
    # distressed now at idx 4,5 (two signals each) -> label at idx 2,3
    assert df["distress_now"].tolist()[4:6] == [True, True]
    assert df["distress_label"].tolist()[:6] == [0, 0, 1, 1, 0, 0]


def test_label_unknown_past_end_of_history_not_zero():
    df = add_distress_label(make_panel(), horizon=2)
    assert df["distress_label"].iloc[-2:].isna().all()
    assert df["distress_label"].iloc[:-2].notna().all()


def test_label_unknown_when_future_quarter_unreported():
    reported = [True] * 8
    reported[5] = False
    panel = make_panel(is_reported=reported)
    panel.loc[5, ["net_income", "operating_cash_flow"]] = np.nan
    df = add_distress_label(panel, horizon=2)
    assert pd.isna(df["distress_label"].iloc[3])


def test_labels_do_not_bleed_across_companies():
    a = make_panel(cik="A", n=4)
    b = make_panel(cik="B", n=4, net_income=[-1.0] * 4, operating_cash_flow=[-1.0] * 4)
    df = add_distress_label(pd.concat([a, b], ignore_index=True), horizon=1)
    assert df.loc[df["cik"] == "A", "distress_label"].iloc[:3].eq(0).all()
    assert pd.isna(df.loc[df["cik"] == "A", "distress_label"].iloc[3])


def test_rejects_panel_with_gaps():
    panel = make_panel().drop(index=3).reset_index(drop=True)
    with pytest.raises(ValueError, match="grid"):
        compute_signals(panel)


def test_summary_reports_persistence():
    ni = [1, 1, -1, -1, -1, -1, -1, -1]
    df = add_distress_label(make_panel(net_income=ni, operating_cash_flow=ni), horizon=1)
    s = label_summary(df)
    assert s["rows_labeled"] == 7
    assert s["persistence_given_distressed"] == 1.0
    assert 0 < s["positive_rate"] < 1
