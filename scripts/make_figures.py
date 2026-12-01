"""Regenerate the README figures from the current model packages.

Usage: uv run python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUT = ROOT / "docs" / "images"

HIGHLIGHT = "#2e6f9e"
MUTED = "#9aa5b1"
TEST = "2022–23 test set"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def model_vs_baselines(
    metrics: dict[str, dict[str, float]], out_name: str, xmin: float = 0.70
) -> None:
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
    ax.set_xlim(xmin, 1.0)
    ax.set_xlabel(f"ROC-AUC, {TEST}")
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def shap_importance(shap: pd.DataFrame, out_name: str, title: str, top: int = 15) -> None:
    """Bar chart of the top features by mean absolute SHAP value."""
    shap = shap.nlargest(top, "mean_abs_shap").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2), dpi=150)
    ax.barh(shap["feature"], shap["mean_abs_shap"], color=HIGHLIGHT)
    ax.set_xlabel(f"mean |SHAP| (log-odds), {TEST}")
    ax.set_title(title)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def calibration_curve(table: pd.DataFrame) -> None:
    """Reliability diagram: observed vs predicted rate per decile, before and after Platt."""
    t = table[table["split"] == "test"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    lim = max(t["mean_predicted"].max(), t["observed_rate"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=MUTED, linestyle="--", linewidth=1, label="perfect")
    styles = {"uncalibrated": (MUTED, "raw XGBoost score"), "calibrated": (HIGHLIGHT, "calibrated")}
    for kind, (color, label) in styles.items():
        g = t[t["kind"] == kind]
        ax.plot(g["mean_predicted"], g["observed_rate"], marker="o", color=color, label=label)
    ax.set_xlabel("mean predicted probability (decile)")
    ax.set_ylabel("observed distress rate")
    ax.set_title(f"Calibration, {TEST}")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png")
    plt.close(fig)


def main() -> None:
    """Write every figure to docs/images."""
    OUT.mkdir(parents=True, exist_ok=True)
    model = ARTIFACTS / "model"
    manifest = json.loads((model / "manifest.json").read_text())
    model_vs_baselines(manifest["metrics"], "model_vs_baselines.png")
    shap_importance(
        pd.read_csv(model / "shap_importance.csv"),
        "shap_importance.png",
        "Top 15 drivers of predicted distress",
    )
    if (model / "calibration.csv").exists():
        calibration_curve(pd.read_csv(model / "calibration.csv"))

    credit = ARTIFACTS / "model_credit"
    if (credit / "manifest.json").exists():
        cm = json.loads((credit / "manifest.json").read_text())
        model_vs_baselines(cm["metrics"], "credit_vs_baselines.png", xmin=0.5)
        shap_importance(
            pd.read_csv(credit / "shap_importance.csv"),
            "credit_shap_importance.png",
            "Top 15 drivers of predicted bankruptcy",
        )
    print(f"Figures written to {OUT} (model {manifest['version']})")


if __name__ == "__main__":
    main()
