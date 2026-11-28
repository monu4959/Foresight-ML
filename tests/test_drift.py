import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from foresight.monitoring.drift import DriftThresholds, compute_drift, write_report

RNG = np.random.default_rng(0)


def frame(n, shift=0.0, quarter="2015Q1"):
    return pd.DataFrame(
        {
            "quarter": pd.PeriodIndex([quarter] * n, freq="Q"),
            "roa": RNG.normal(shift, 1, n),
            "debt_to_assets": RNG.normal(0, 1, n),
            "fed_funds": RNG.normal(shift * 5, 1, n),
        }
    )


FEATS = ["roa", "debt_to_assets", "fed_funds"]


def test_no_drift_when_same_distribution():
    r = compute_drift(frame(3000), frame(3000, quarter="2026Q1"), FEATS)
    assert not r.drift_detected and not r.retrain_recommended
    assert r.n_firm_features == 2  # macro excluded from the trigger


def test_firm_drift_triggers_retrain():
    r = compute_drift(frame(3000), frame(3000, shift=3, quarter="2026Q1"), FEATS)
    assert r.drift_detected and r.n_alert == 1
    assert any("PSI" in reason for reason in r.reasons)
    assert {m["feature"] for m in r.macro_features} == {"fed_funds"}


def test_importance_weighting_ignores_unused_features():
    imp = pd.DataFrame({"feature": ["roa", "debt_to_assets"], "mean_abs_shap": [0.0, 1.0]})
    th = DriftThresholds(max_alert_share=1.0)
    r = compute_drift(frame(3000), frame(3000, shift=3), FEATS, importance=imp, thresholds=th)
    assert r.weighted_psi < 0.05 and not r.drift_detected


def test_prediction_drift_and_model_age():
    old = (datetime.now(UTC) - timedelta(days=400)).isoformat()
    r = compute_drift(
        frame(2000),
        frame(2000),
        FEATS,
        reference_scores=RNG.beta(1, 30, 2000),
        current_scores=RNG.beta(5, 5, 2000),
        trained_at=old,
    )
    assert r.prediction_psi > 0.25 and r.drift_detected
    assert r.model_age_days >= 400 and any("days old" in x for x in r.reasons)


def test_write_report_manages_flag(tmp_path):
    drifted = compute_drift(frame(2000), frame(2000, shift=3), FEATS)
    write_report(drifted, tmp_path)
    assert json.loads((tmp_path / "retrain_flag.json").read_text())["reasons"]
    stable = compute_drift(frame(2000), frame(2000), FEATS)
    write_report(stable, tmp_path)
    assert not (tmp_path / "retrain_flag.json").exists()
    assert json.loads((tmp_path / "drift_report.json").read_text())["n_alert"] == 0
