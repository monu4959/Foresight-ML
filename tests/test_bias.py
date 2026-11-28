import numpy as np
import pandas as pd
import pytest

from foresight.features.bias import bias_report, feature_psi, psi, slice_label_rates

RNG = np.random.default_rng(0)


def test_psi_zero_for_same_distribution():
    x = pd.Series(RNG.normal(size=5000))
    assert psi(x, x) == pytest.approx(0, abs=1e-6)


def test_psi_large_for_shift():
    a = pd.Series(RNG.normal(size=5000))
    b = pd.Series(RNG.normal(loc=2, size=5000))
    assert psi(a, b) > 0.25


def test_psi_detects_missingness_change():
    a = pd.Series(RNG.normal(size=5000))
    b = a.copy()
    b[:2500] = np.nan
    assert psi(a, b) > 0.25


def test_psi_nan_for_degenerate():
    assert np.isnan(psi(pd.Series([1.0] * 100), pd.Series([1.0] * 100)))


def test_feature_psi_flags():
    ref = pd.DataFrame({"same": RNG.normal(size=3000), "moved": RNG.normal(size=3000)})
    cur = pd.DataFrame({"same": RNG.normal(size=3000), "moved": RNG.normal(3, size=3000)})
    out = feature_psi(ref, cur, ["same", "moved"]).set_index("feature")
    assert out.loc["moved", "status"] == "alert"
    assert out.loc["same", "status"] == "ok"
    assert out.loc["same", "kind"] == "firm"


def test_macro_detection():
    from foresight.features.bias import is_macro

    assert is_macro("fed_funds_x_leverage") and is_macro("inflation_yoy")
    assert not is_macro("roa_mean_4q")


def test_slice_rates_and_report(tmp_path):
    n = 400
    df = pd.DataFrame(
        {
            "quarter": pd.PeriodIndex(["2015Q1"] * (n // 2) + ["2021Q1"] * (n // 2), freq="Q"),
            "sector": ["A", "B"] * (n // 2),
            "size_bucket": ["small"] * n,
            "distress_label": ([1, 0, 0, 0] * (n // 4)),
            "revenue": [1.0, np.nan] * (n // 2),
            "x": RNG.normal(size=n),
        }
    )
    rates = slice_label_rates(df, ["sector"]).set_index("value")
    assert rates.loc["A", "positive_rate"] == 0.5
    assert rates.loc["B", "missing_revenue"] == 1.0

    year = df["quarter"].dt.year
    path = bias_report(df, ["x"], year < 2020, year >= 2020, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "PSI" in text and (tmp_path / "feature_psi.csv").exists()
