import numpy as np
import pandas as pd


def test_shrink_for_training_filters_and_downcasts():
    from foresight.modeling.train import shrink_for_training

    df = pd.DataFrame(
        {
            "is_reported": [True, True, False, True],
            "distress_label": [0.0, np.nan, 1.0, 1.0],
            "total_assets": [2e9, 2e9, 2e9, 5e8],
            "x": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = shrink_for_training(df, min_total_assets=1e9)
    assert len(out) == 1 and out["x"].dtype == "float32"


def test_train_model_end_to_end(tmp_path):
    """Tiny synthetic run through the whole pipeline (2 Optuna trials)."""
    from foresight.modeling.splits import SplitConfig
    from foresight.modeling.train import TrainConfig, train_model

    rng = np.random.default_rng(0)
    rows = []
    for c in range(60):
        for q in pd.period_range("2012Q1", "2021Q4", freq="Q"):
            roa = rng.normal(0.01, 0.05)
            rows.append(
                {
                    "cik": f"{c:010d}",
                    "quarter": q,
                    "is_reported": True,
                    "total_assets": 2e9,
                    "roa": roa,
                    "lev": rng.uniform(0, 1),
                    "signal_count_now": float(roa < -0.05),
                    "distress_now": roa < -0.05,
                    "distress_label": float(roa < -0.04),
                    "sector": "Manufacturing",
                    "size_bucket": "$1-5B",
                }
            )
    df = pd.DataFrame(rows)
    split = SplitConfig((2012, 2016), (2017, 2018), (2019, 2021), horizon=2)
    cfg = TrainConfig(n_trials=2, max_trees=50, early_stopping_rounds=10)
    res = train_model(df, split, cfg, tmp_path / "model", mlflow_uri=f"sqlite:///{tmp_path}/m.db")
    assert res.metrics["xgb_final_test"]["roc_auc"] > 0.9
    assert {"persistence_test", "logistic_test", "xgb_tuned_val"} <= set(res.metrics)
    for f in (
        "model.json",
        "preprocessor.joblib",
        "manifest.json",
        "metrics.json",
        "calibration.csv",
    ):
        assert (tmp_path / "model" / f).exists()
    test = res.metrics["xgb_final_test"]
    assert {"ece", "ece_uncalibrated", "brier_uncalibrated"} <= set(test)

    from foresight.serving.model import ModelBundle

    bundle = ModelBundle.load(tmp_path / "model")
    assert bundle.calibrator is not None
    assert bundle.manifest["calibration"]["method"] == "platt"
