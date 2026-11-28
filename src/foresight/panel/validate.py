"""Data-quality checks for the company-quarter panel.

Hard checks raise :class:`PanelValidationError` (the pipeline must stop);
soft checks are recorded in the report for monitoring.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

KEY_COLUMNS = ["total_assets", "total_liabilities", "total_equity", "net_income", "revenue"]


class PanelValidationError(ValueError):
    """Raised when the panel violates a hard invariant."""


@dataclass
class ValidationReport:
    """Summary of panel quality checks."""

    n_rows: int
    n_companies: int
    n_reported_rows: int
    first_quarter: str
    last_quarter: str
    duplicate_keys: int
    nonpositive_assets: int
    balance_identity_violation_rate: float
    missing_rate: dict[str, float] = field(default_factory=dict)
    companies_per_quarter_min: int = 0
    companies_per_quarter_median: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_json(self, path: Path) -> Path:
        """Write the report as pretty JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def validate_panel(panel: pd.DataFrame, identity_tolerance: float = 0.05) -> ValidationReport:
    """Run all checks and return a report; raise on hard failures."""
    reported = panel[panel["is_reported"]]

    duplicates = int(panel.duplicated(["cik", "quarter"]).sum())
    nonpositive_assets = int((reported["total_assets"] <= 0).sum())

    # Assets = Liabilities + Equity, checked only where all three were present.
    ok = reported[["total_assets", "total_liabilities", "total_equity"]].dropna()
    gap = (ok["total_assets"] - ok["total_liabilities"] - ok["total_equity"]).abs()
    violation_rate = float((gap / ok["total_assets"] > identity_tolerance).mean()) if len(ok) else 0

    per_quarter = reported.groupby("quarter")["cik"].nunique()
    missing: dict[str, Any] = {
        c: round(float(reported[c].isna().mean()), 4) for c in KEY_COLUMNS if c in reported
    }

    report = ValidationReport(
        n_rows=len(panel),
        n_companies=int(panel["cik"].nunique()),
        n_reported_rows=len(reported),
        first_quarter=str(panel["quarter"].min()),
        last_quarter=str(panel["quarter"].max()),
        duplicate_keys=duplicates,
        nonpositive_assets=nonpositive_assets,
        balance_identity_violation_rate=round(violation_rate, 4),
        missing_rate=missing,
        companies_per_quarter_min=int(per_quarter.min()) if len(per_quarter) else 0,
        companies_per_quarter_median=float(per_quarter.median()) if len(per_quarter) else 0.0,
    )

    if violation_rate > 0.10:
        report.warnings.append(f"Balance-sheet identity fails on {violation_rate:.1%} of rows")
    for col, rate in missing.items():
        if col == "net_income" and rate > 0:
            report.warnings.append("net_income missing on reported rows")
        elif rate > 0.5:
            report.warnings.append(f"{col} missing on {rate:.0%} of reported rows")

    if duplicates:
        raise PanelValidationError(f"{duplicates} duplicate (cik, quarter) keys")
    if nonpositive_assets:
        raise PanelValidationError(f"{nonpositive_assets} reported rows with assets <= 0")
    if report.n_companies == 0:
        raise PanelValidationError("Panel is empty")

    return report
