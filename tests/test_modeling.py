import numpy as np
import pandas as pd
import pytest

from foresight.modeling.baselines import logistic_pipeline, persistence_scores
from foresight.modeling.metrics import (
    best_f1_threshold,
    evaluate,
    precision_recall_at_k,
    slice_metrics,
)
from foresight.modeling.preprocess import Winsorizer


def test_precision_recall_at_k():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05])
    prec, rec = precision_recall_at_k(y, p, k=0.3)
    assert prec == pytest.approx(2 / 3)
    assert rec == pytest.approx(2 / 3)


def test_evaluate_perfect_and_onset():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    now = np.array([False, False, True, False, False, True])
    m = evaluate(y, p, distress_now=now, threshold=0.5)
    assert m["roc_auc"] == 1.0
    assert m["onset_roc_auc"] == 1.0
    assert m["f1_at_threshold"] == 1.0


def test_best_f1_threshold_separates():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < best_f1_threshold(y, p) <= 0.8


def test_slice_metrics_gap():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "distress_label": rng.integers(0, 2, 1000),
            "grp": ["a"] * 500 + ["b"] * 500,
        }
    )
    df["score"] = df["distress_label"] * 0.5 + rng.random(1000) * np.where(df["grp"] == "a", 0.1, 2)
    out = slice_metrics(df, "score", ["grp"], min_rows=100)
    a = out.set_index("value").loc["a"]
    b = out.set_index("value").loc["b"]
    assert a["roc_auc"] > b["roc_auc"]
    assert b["auc_gap_vs_overall"] > 0


def test_winsorizer_fits_on_train_only():
    train = pd.DataFrame({"x": np.arange(1000, dtype=float)})
    w = Winsorizer(0.01, 0.99).fit(train)
    out = w.transform(pd.DataFrame({"x": [-1e9, 500.0, 1e9, np.nan]}))
    assert out["x"].iloc[0] == pytest.approx(train["x"].quantile(0.01))
    assert out["x"].iloc[2] == pytest.approx(train["x"].quantile(0.99))
    assert np.isnan(out["x"].iloc[3])


def test_logistic_and_persistence_baselines_run():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    X.loc[::7, "b"] = np.nan
    y = (X["a"] > 0.5).astype(int)
    model = logistic_pipeline().fit(X, y)
    assert evaluate(y, model.predict_proba(X)[:, 1])["roc_auc"] > 0.9

    df = pd.DataFrame({"distress_now": [True, None, False]})
    assert persistence_scores(df).tolist() == [1.0, 0.0, 0.0]
