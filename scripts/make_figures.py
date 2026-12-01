"""Regenerate the README figures from the current model package.

Usage: uv run python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "model"
OUT = ROOT / "docs" / "images"

HIGHLIGHT = "#2e6f9e"
MUTED = "#9aa5b1"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def model_vs_baselines(metrics: dict[str, dict[str, float]]) -> None:
    """Bar chart of test ROC-AUC for the model and its baselines."""
    rows = [  # bottom to top
        ("Persistence rule", metrics["persistence_test"]["roc_auc"]),
        ("Signal-count rule", metrics["signal_count_test"]["roc_auc"]),
        ("Logistic regression", metrics["logistic_test"]["roc_auc"]),
        ("XGBoost (tuned)", metrics["xgb_final_test"]["roc_auc"]),
    ]
    labels, values = zip(*rows, strict=True)
    colors = [MUTED] * (len(rows) - 1) + [HIGHLIGHT]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.barh(labels, values, color=colors)
    for i, v in enumerate(values):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center")
    ax.set_xlim(0.70, 1.0)
    ax.set_xlabel("ROC-AUC, 2022–23 test set")
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "model_vs_baselines.png")
    plt.close(fig)


def shap_importance(shap: pd.DataFrame, top: int = 15) -> None:
    """Bar chart of the top features by mean absolute SHAP value."""
    shap = shap.nlargest(top, "mean_abs_shap").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=150)
    ax.barh(shap["feature"], shap["mean_abs_shap"], color=HIGHLIGHT)
    ax.set_xlabel("mean |SHAP| (log-odds), 2022–23 test set")
    ax.set_title(f"Top {top} drivers of predicted distress")
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "shap_importance.png")
    plt.close(fig)


def main() -> None:
    """Write both figures to docs/images."""
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((MODEL / "manifest.json").read_text())
    model_vs_baselines(manifest["metrics"])
    shap_importance(pd.read_csv(MODEL / "shap_importance.csv"))
    print(f"Figures written to {OUT} (model {manifest['version']})")


if __name__ == "__main__":
    main()
