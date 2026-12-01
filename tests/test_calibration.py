import numpy as np
from sklearn.metrics import roc_auc_score

from foresight.modeling.calibration import (
    PlattCalibrator,
    expected_calibration_error,
    reliability_table,
)


def _inflated_scores(n=20_000, seed=0):
    """True probabilities ~3%, reported through an over-confident (class-weighted) score."""
    rng = np.random.default_rng(seed)
    z = rng.normal(-3.8, 1.2, n)
    p_true = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, p_true)
    p_raw = 1 / (1 + np.exp(-(1.3 * z + 3.5)))
    return p_raw, y


def test_platt_fixes_inflated_scores_and_keeps_ranking():
    p_raw, y = _inflated_scores()
    cal = PlattCalibrator().fit(p_raw, y)
    p_cal = cal.transform(p_raw)

    assert expected_calibration_error(y, p_raw) > 0.2
    assert expected_calibration_error(y, p_cal) < 0.01
    assert abs(p_cal.mean() - y.mean()) < 0.005
    assert roc_auc_score(y, p_cal) == roc_auc_score(y, p_raw)


def test_identity_calibrator_and_scalar_input():
    cal = PlattCalibrator()
    assert np.allclose(cal.transform(np.array([0.1, 0.5, 0.9])), [0.1, 0.5, 0.9])
    assert cal.transform(0.25).shape == (1,)


def test_reliability_table_bins_are_equal_count():
    p_raw, y = _inflated_scores(n=1000)
    t = reliability_table(y, p_raw, n_bins=10)
    assert len(t) == 10
    assert t["n"].tolist() == [100] * 10
    assert t["mean_predicted"].is_monotonic_increasing
