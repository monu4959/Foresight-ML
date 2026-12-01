import numpy as np
import pandas as pd

from foresight.modeling.splits import SplitConfig, make_splits


def quarterly_rows(start="2017Q1", end="2023Q4", ciks=("a", "b")):
    qs = pd.period_range(start, end, freq="Q")
    df = pd.DataFrame([(c, q) for c in ciks for q in qs], columns=["cik", "quarter"]).assign(
        is_reported=True, distress_label=0.0, distress_now=False
    )
    df.loc[::5, "distress_label"] = 1.0
    return df


def test_splits_are_out_of_time_with_embargo():
    cfg = SplitConfig(train_years=(2017, 2019), val_years=(2020, 2021), test_years=(2022, 2023))
    s = make_splits(quarterly_rows(), cfg)
    assert s.train["quarter"].max() == pd.Period("2019Q2", "Q")  # 2019Q3/Q4 embargoed
    assert s.val["quarter"].min() == pd.Period("2020Q1", "Q")
    assert s.val["quarter"].max() == pd.Period("2021Q2", "Q")
    assert s.test["quarter"].max() == pd.Period("2023Q4", "Q")
    assert s.train["quarter"].max() + cfg.horizon < s.val["quarter"].min()


def test_splits_drop_unlabeled_and_unreported():
    df = quarterly_rows()
    df.loc[0, "distress_label"] = np.nan
    df.loc[1, "is_reported"] = False
    cfg = SplitConfig((2017, 2019), (2020, 2021), (2022, 2023))
    s = make_splits(df, cfg)
    assert 0 not in s.train.index and 1 not in s.train.index
    assert s.train["distress_label"].dtype == int


def test_holdout_split():
    cfg = SplitConfig((2017, 2018), (2019, 2019), (2020, 2021), holdout_from=2022)
    s = make_splits(quarterly_rows(), cfg)
    assert s.holdout is not None and s.holdout["quarter"].min() == pd.Period("2022Q1", "Q")
    # evaluation-only splits need no embargo between them
    assert s.test["quarter"].max() == pd.Period("2021Q4", "Q")


def test_universe_filter_is_point_in_time():
    df = quarterly_rows()
    df["total_assets"] = 5e8
    df.loc[df["quarter"] >= pd.Period("2018Q1", "Q"), "total_assets"] = 2e9
    cfg = SplitConfig((2017, 2019), (2020, 2021), (2022, 2023), min_total_assets=1e9)
    s = make_splits(df, cfg)
    assert s.train["quarter"].min() == pd.Period("2018Q1", "Q")
    assert (s.train["total_assets"] >= 1e9).all()
