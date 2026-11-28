"""Data-level bias and stability analysis.

Before any model is trained we check whether the data itself treats groups
differently:

* **Label base rates per slice** (sector, size, era): a model can only be as
  fair as the label it learns; large gaps here explain later per-slice metrics.
* **Missingness per slice**: if a group's key fields are mostly missing, the
  model sees a degraded picture of that group.
* **Population Stability Index (PSI)** of each feature between the training
  period and a later period: high PSI means the model will be applied to data
  that looks different from what it learned on. The same function powers the
  production drift monitor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PSI_WARN = 0.10
PSI_ALERT = 0.25
KEY_FIELDS = ("revenue", "operating_cash_flow", "interest_expense", "current_assets")


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index using quantile bins of `expected`.

    Missing values get their own bin, so a change in missingness also registers.
    """
    e = pd.to_numeric(expected, errors="coerce").replace([np.inf, -np.inf], np.nan)
    a = pd.to_numeric(actual, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if e.notna().sum() < bins or a.notna().sum() == 0:
        return float("nan")
    edges = np.unique(np.nanquantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf

    def dist(s: pd.Series) -> np.ndarray:
        counts = np.histogram(s.dropna(), bins=edges)[0].astype(float)
        counts = np.append(counts, s.isna().sum())
        return np.clip(counts / max(len(s), 1), eps, None)

    pe, pa = dist(e), dist(a)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


MACRO_PREFIXES = (
    "fed_funds",
    "unemployment",
    "credit_spread",
    "vix",
    "term_spread",
    "inflation",
    "gdp",
)


def is_macro(feature: str) -> bool:
    """Macro features share one value per quarter; their drift is regime change."""
    return feature.startswith(MACRO_PREFIXES)


def feature_psi(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """PSI for every feature, sorted descending, with a status flag and kind."""
    rows = [
        {
            "feature": c,
            "kind": "macro" if is_macro(c) else "firm",
            "psi": psi(reference[c], current[c]),
        }
        for c in columns
    ]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False, na_position="last")
    out["status"] = np.select(
        [out["psi"] >= PSI_ALERT, out["psi"] >= PSI_WARN], ["alert", "warn"], "ok"
    )
    return out.reset_index(drop=True)


def slice_label_rates(df: pd.DataFrame, slice_cols: list[str]) -> pd.DataFrame:
    """Rows, positive rate and key-field missingness for each slice value."""
    overall = df["distress_label"].mean()
    rows = []
    for col in slice_cols:
        for value, g in df.groupby(col, dropna=False, observed=True):
            row = {
                "slice": col,
                "value": str(value),
                "rows": len(g),
                "positive_rate": round(float(g["distress_label"].mean()), 4),
                "rate_ratio_vs_overall": round(float(g["distress_label"].mean() / overall), 2)
                if overall
                else np.nan,
            }
            for f in KEY_FIELDS:
                if f in g:
                    row[f"missing_{f}"] = round(float(g[f].isna().mean()), 3)
            rows.append(row)
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def bias_report(
    rows: pd.DataFrame,
    features: list[str],
    train_mask: pd.Series,
    later_mask: pd.Series,
    out_dir: Path,
) -> Path:
    """Write slice rates, PSI table and a markdown summary to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = rows.assign(era=np.where(rows["quarter"].dt.year < 2020, "2010-2019", "2020+"))
    slices = slice_label_rates(rows, ["sector", "size_bucket", "era"])
    drift = feature_psi(rows[train_mask], rows[later_mask], features)
    slices.to_csv(out_dir / "slice_label_rates.csv", index=False)
    drift.to_csv(out_dir / "feature_psi.csv", index=False)

    firm = drift[drift["kind"] == "firm"]
    macro = drift[drift["kind"] == "macro"]
    n_alert = int((firm["status"] == "alert").sum())
    n_warn = int((firm["status"] == "warn").sum())
    md = [
        "# Data bias & stability report",
        "",
        f"Rows analysed: {len(rows):,}. Overall positive rate: "
        f"{rows['distress_label'].mean():.2%}.",
        "",
        "## Label base rate and missingness by slice",
        "",
        _md_table(slices),
        "",
        "## Feature drift: training period vs. later period (PSI)",
        "",
        f"Firm-level features: {n_alert} at PSI >= {PSI_ALERT} (alert), "
        f"{n_warn} at >= {PSI_WARN} (warn), {len(firm)} total.",
        "",
        _md_table(firm.head(15).round(3)),
        "",
        "Macro features take one value per quarter, so their PSI measures a change of",
        "economic regime rather than data quality (e.g. the 2022-23 inflation and rate",
        "shock lies outside the 2010-19 training range).",
        "",
        _md_table(macro.round(3)),
        "",
    ]
    path = out_dir / "bias_report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
