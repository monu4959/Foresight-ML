"""Streamlit dashboard.

Run:  ``uv run streamlit run src/foresight/dashboard/app.py``
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from foresight.config import get_settings
from foresight.dashboard.data import (
    DashboardData,
    company_trend,
    load_dashboard_data,
    model_comparison,
    top_drivers,
    watchlist,
)

st.set_page_config(page_title="Foresight-ML", page_icon="📉", layout="wide")


@st.cache_data(ttl=300)
def _load() -> DashboardData:
    return load_dashboard_data(get_settings().artifacts_dir)


def page_watchlist(d: DashboardData) -> None:
    """Filterable list of companies above a risk threshold."""
    st.header("High-risk watchlist")
    assert d.latest is not None and d.manifest is not None
    default = float(d.manifest["threshold"])
    c1, c2, c3 = st.columns([2, 3, 2])
    thr = c1.slider("Probability threshold", 0.0, 1.0, round(default, 2), 0.01)
    sectors = c2.multiselect("Sector", sorted(d.latest["sector"].dropna().unique()))
    sizes = c3.multiselect("Size", sorted(d.latest["size_bucket"].dropna().unique()))
    wl = watchlist(d.latest, thr, sectors, sizes)

    m1, m2, m3 = st.columns(3)
    m1.metric("Companies scored", f"{len(d.latest):,}")
    m2.metric("Above threshold", f"{len(wl):,}")
    m3.metric("Latest quarter", str(d.latest["quarter"].max()))
    st.dataframe(
        wl,
        width="stretch",
        hide_index=True,
        column_config={
            "distress_probability": st.column_config.ProgressColumn(
                "P(distress in 2q)", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "bankruptcy_probability_1y": st.column_config.NumberColumn(
                "P(bankruptcy in 1y)", format="%.3f"
            ),
        },
    )
    st.download_button("Download CSV", wl.to_csv(index=False), "watchlist.csv", "text/csv")


def page_company(d: DashboardData) -> None:
    """One company: current score, trend and SHAP drivers."""
    st.header("Company risk explorer")
    assert d.latest is not None
    latest = d.latest.assign(
        label=lambda x: x["ticker"].fillna("—") + " · " + x["company_name"].fillna(x["cik"])
    ).sort_values("label")
    choice = st.selectbox("Company", latest["label"].tolist())
    row = latest[latest["label"] == choice].iloc[0]

    has_bk = pd.notna(row.get("bankruptcy_probability_1y"))
    cols = st.columns(5 if has_bk else 4)
    cols[0].metric("P(distress in 2 quarters)", f"{row['distress_probability']:.1%}")
    if has_bk:
        cols[-4].metric("P(bankruptcy in 1 year)", f"{row['bankruptcy_probability_1y']:.1%}")
    cols[-3].metric("Risk level", str(row["risk_level"]).title())
    cols[-2].metric("Sector", str(row.get("sector") or "—"))
    cols[-1].metric("As of", str(row["quarter"]))

    left, right = st.columns(2)
    if d.history is not None:
        trend = company_trend(d.history, row["cik"])
        fig = px.line(trend, x="quarter", y="distress_probability", markers=True)
        fig.update_layout(yaxis_tickformat=".0%", yaxis_title=None, xaxis_title=None)
        left.subheader("Risk over time")
        left.plotly_chart(fig, width="stretch")
    drivers = top_drivers(d.latest, row["cik"])
    if not drivers.empty:
        drivers["direction"] = drivers["shap"].map(
            lambda v: "raises risk" if v > 0 else "lowers risk"
        )
        fig = px.bar(
            drivers.iloc[::-1], x="shap", y="feature", color="direction", orientation="h",
            color_discrete_map={"raises risk": "#d1495b", "lowers risk": "#2e86ab"},
        )  # fmt: skip
        fig.update_layout(yaxis_title=None, xaxis_title="SHAP (log-odds)", legend_title=None)
        right.subheader("Main drivers of the latest score")
        right.plotly_chart(fig, width="stretch")


def page_model(d: DashboardData) -> None:
    """Model card, baseline comparison, importance and slices."""
    st.header("Model health")
    m = d.manifest
    assert m is not None
    test = m["metrics"]["xgb_final_test"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test ROC-AUC", f"{test['roc_auc']:.3f}")
    c2.metric("Recall @ top 5%", f"{test['recall_at_5pct']:.2f}")
    c3.metric("PR-AUC", f"{test['pr_auc']:.3f}")
    c4.metric("Quality gate", "passed" if m.get("passed_quality_gate") else "failed")
    st.caption(f"Model version {m['version']} · trained {m['trained_at'][:19]} UTC")

    st.subheader("Against baselines (2022–23 test set)")
    st.dataframe(model_comparison(m), width="stretch")

    left, right = st.columns(2)
    if d.shap is not None:
        top = d.shap.head(15).iloc[::-1]
        fig = px.bar(top, x="mean_abs_shap", y="feature", orientation="h")
        fig.update_layout(yaxis_title=None, xaxis_title="mean |SHAP|")
        left.subheader("Global feature importance")
        left.plotly_chart(fig, width="stretch")
    if d.slices is not None:
        right.subheader("Performance by slice")
        right.dataframe(d.slices.round(3), width="stretch", hide_index=True)


def page_monitoring(d: DashboardData) -> None:
    """Latest drift report."""
    st.header("Data drift monitoring")
    if d.drift is None:
        st.info("No drift report yet. Run `foresight drift`.")
        return
    dr = d.drift
    c1, c2, c3 = st.columns(3)
    c1.metric("Drift status", "DRIFT" if dr.get("drift_detected") else "stable")
    c2.metric("Firm features in alert", dr.get("n_alert", 0))
    c3.metric("Retrain recommended", "yes" if dr.get("retrain_recommended") else "no")
    st.caption(f"Reference: {dr.get('reference_period')} · current: {dr.get('current_period')}")
    if dr.get("top_features"):
        st.dataframe(pd.DataFrame(dr["top_features"]), width="stretch", hide_index=True)


def main() -> None:
    """Sidebar navigation."""
    st.sidebar.title("Foresight-ML")
    st.sidebar.caption("Corporate distress early warning · SEC XBRL + FRED")
    d = _load()
    if not d.ready:
        st.warning("No model or scores found. Run `foresight train` then `foresight score`.")
        return
    pages = {
        "Watchlist": page_watchlist,
        "Company explorer": page_company,
        "Model health": page_model,
        "Monitoring": page_monitoring,
    }
    choice = st.sidebar.radio("Page", list(pages))
    pages[choice](d)


main()
