import numpy as np
import pandas as pd
import pytest

from foresight.features.engineer import (
    _streak,
    engineer_features,
    feature_columns,
    safe_div,
)
from foresight.labeling.distress import add_distress_label

RNG = np.random.default_rng(0)


def synthetic_panel(n_firms=3, n_q=16):
    frames = []
    for i in range(n_firms):
        n = n_q
        assets = 1000 + RNG.normal(0, 50, n).cumsum()
        frames.append(
            pd.DataFrame(
                {
                    "cik": f"{i:010d}",
                    "quarter": pd.period_range("2012Q1", periods=n, freq="Q"),
                    "is_reported": True,
                    "total_assets": assets,
                    "total_liabilities": assets * 0.6,
                    "total_equity": assets * 0.4,
                    "current_assets": assets * 0.3,
                    "current_liabilities": assets * 0.2,
                    "inventory": 10.0,
                    "cash": 50.0 + RNG.normal(0, 5, n),
                    "long_term_debt": assets * 0.2,
                    "net_income": RNG.normal(5, 10, n),
                    "operating_income": RNG.normal(8, 10, n),
                    "pretax_income": RNG.normal(6, 10, n),
                    "interest_expense": 2.0,
                    "revenue": 200 + RNG.normal(0, 10, n),
                    "gross_profit": 80.0,
                    "operating_cash_flow": RNG.normal(6, 10, n),
                    "capex": 5.0,
                    "retained_earnings": 300 + RNG.normal(0, 10, n).cumsum(),
                    "goodwill": 20.0,
                    "share_based_comp": 1.0,
                    "fed_funds": np.linspace(0.1, 2, n),
                    "cpi": np.linspace(230, 250, n),
                    "gdp": np.linspace(16000, 18000, n),
                    "unemployment": 5.0,
                    "credit_spread": 2.0,
                    "vix": 15.0,
                    "term_spread": 1.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def build(panel):
    return engineer_features(add_distress_label(panel, horizon=2))


def test_safe_div_handles_zero_and_nan():
    out = safe_div(pd.Series([1.0, 1.0, np.nan]), pd.Series([0.0, 2.0, 1.0]))
    assert np.isnan(out[0]) and out[1] == 0.5 and np.isnan(out[2])


def test_streak_resets_and_respects_firm_boundary():
    flag = pd.Series([True, True, False, True, True, True])
    cik = pd.Series(["a", "a", "a", "a", "b", "b"])
    assert _streak(flag, cik).tolist() == [1, 2, 0, 1, 1, 2]


def test_no_lookahead_in_features():
    panel = synthetic_panel()
    base = build(panel)

    cut = pd.Period("2014Q2", freq="Q")
    shocked = panel.copy()
    future = shocked["quarter"] > cut
    for col in ("net_income", "operating_cash_flow", "total_assets", "revenue", "cash"):
        shocked.loc[future, col] *= -7.3
    shocked.loc[future, ["fed_funds", "cpi", "gdp"]] *= 3
    after = build(shocked)

    cols = feature_columns(base)
    past = base["quarter"] <= cut
    pd.testing.assert_frame_equal(
        base.loc[past, cols].reset_index(drop=True),
        after.loc[past, cols].reset_index(drop=True),
    )


def test_feature_columns_exclude_target_and_ids():
    df = build(synthetic_panel())
    cols = feature_columns(df)
    for banned in ("distress_label", "distress_now", "cik", "quarter", "size_bucket"):
        assert banned not in cols
    assert {"roa", "altman_z", "loss_streak", "roa_mean_8q", "inflation_yoy"} <= set(cols)


def test_ratios_values():
    df = build(synthetic_panel())
    row = df.iloc[5]
    assert row["debt_to_assets"] == pytest.approx(0.6)
    assert row["current_ratio"] == pytest.approx(1.5)
    assert row["roa"] == pytest.approx(row["net_income"] / row["total_assets"])


def test_size_buckets_use_fixed_bands():
    from foresight.features.engineer import add_size_bucket

    df = add_size_bucket(pd.DataFrame({"total_assets": [5e8, 1e9, 6e9, 3e10, np.nan]}))
    assert df["size_bucket"].tolist()[:4] == ["<$1B", "$1-5B", "$5-20B", "$20B+"]
    assert pd.isna(df["size_bucket"].iloc[4])
