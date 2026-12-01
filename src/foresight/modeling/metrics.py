"""Evaluation metrics for a rare-event ranking problem.

ROC-AUC measures ranking; Recall/Precision@k reflect the real use case (an
analyst reviews the top k% riskiest companies); Brier score and expected
calibration error (ECE) check whether the probabilities can be taken literally.
``onset`` metrics restrict evaluation to companies *not* currently in distress,
i.e. whether the model can flag new trouble rather than persistence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

from foresight.modeling.calibration import expected_calibration_error


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def precision_recall_at_k(y: np.ndarray, p: np.ndarray, k: float = 0.05) -> tuple[float, float]:
    """Precision and recall when flagging the top `k` fraction by score."""
    n_flag = max(1, int(np.ceil(k * len(p))))
    top = np.argsort(-p, kind="stable")[:n_flag]
    hits = y[top].sum()
    precision = hits / n_flag
    recall = hits / y.sum() if y.sum() else float("nan")
    return float(precision), float(recall)


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Score threshold maximising F1 (fit on validation, applied to test)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


def evaluate(
    y: np.ndarray | pd.Series,
    p: np.ndarray | pd.Series,
    distress_now: np.ndarray | pd.Series | None = None,
    threshold: float | None = None,
    k: float = 0.05,
) -> dict[str, float]:
    """Compute the full metric set for one scored dataset."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    prec_k, rec_k = precision_recall_at_k(y, p, k)
    out = {
        "roc_auc": _safe_auc(y, p),
        "pr_auc": float(average_precision_score(y, p)) if y.sum() else float("nan"),
        f"precision_at_{int(k * 100)}pct": prec_k,
        f"recall_at_{int(k * 100)}pct": rec_k,
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "ece": expected_calibration_error(y, np.clip(p, 0, 1)),
        "positive_rate": float(y.mean()),
        "n": int(len(y)),
    }
    if threshold is not None:
        out["threshold"] = float(threshold)
        out["f1_at_threshold"] = float(f1_score(y, (p >= threshold).astype(int), zero_division=0))
    if distress_now is not None:
        now = np.asarray(pd.Series(distress_now).fillna(False), dtype=bool)
        healthy = ~now
        out["onset_roc_auc"] = _safe_auc(y[healthy], p[healthy])
        out["onset_pr_auc"] = (
            float(average_precision_score(y[healthy], p[healthy]))
            if y[healthy].sum()
            else float("nan")
        )
        out["onset_positive_rate"] = float(y[healthy].mean()) if healthy.any() else float("nan")
    return out


def slice_metrics(
    df: pd.DataFrame,
    score_col: str,
    slice_cols: list[str],
    k: float = 0.05,
    min_rows: int = 200,
) -> pd.DataFrame:
    """ROC-AUC and Recall@k per slice value, with the gap to the overall AUC."""
    overall = _safe_auc(df["distress_label"].to_numpy(), df[score_col].to_numpy())
    rows = []
    for col in slice_cols:
        for value, g in df.groupby(col, dropna=False, observed=True):
            if len(g) < min_rows:
                continue
            y, p = g["distress_label"].to_numpy(), g[score_col].to_numpy()
            _, rec = precision_recall_at_k(y, p, k)
            auc = _safe_auc(y, p)
            rows.append(
                {
                    "slice": col,
                    "value": str(value),
                    "n": len(g),
                    "positive_rate": float(y.mean()),
                    "roc_auc": auc,
                    f"recall_at_{int(k * 100)}pct": rec,
                    "auc_gap_vs_overall": overall - auc,
                }
            )
    return pd.DataFrame(rows)
