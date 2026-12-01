"""Credit-event label: bankruptcy disclosed on Form 8-K (Item 1.03).

``credit_label(t) = 1`` when the company files the *first* bankruptcy event of
an episode in quarters ``t+1 .. t+horizon`` (default 4, the usual one-year
horizon for default prediction). An event is the first of an episode when the
company had no other bankruptcy event in the preceding ``cooldown`` quarters,
so the plan-confirmation or emergence 8-K that follows a filing does not count
twice.

Unlike the accounting label, the future quarter does not need to be reported:
bankrupt companies often stop filing 10-Qs, and requiring a report would drop
exactly the positives.

Unknown (NaN) labels
--------------------
* the company is already inside an episode (a credit event in quarters
  ``t-cooldown+1 .. t``): its outcome is ambiguous and the model would only
  learn persistence;
* ``t + horizon`` lies past the last complete quarter of event data.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def episode_onsets(events: pd.DataFrame, cooldown: int = 8) -> pd.DataFrame:
    """Flag each event that starts a new episode (no event in the prior `cooldown` quarters)."""
    ev = events.copy()
    ev["event_q"] = pd.PeriodIndex(pd.to_datetime(ev["filed"]), freq="Q").asi8
    ev = ev.sort_values(["cik", "event_q"])
    gap = ev.groupby("cik", sort=False)["event_q"].diff()
    ev["is_onset"] = gap.isna() | gap.gt(cooldown)
    return ev


def _per_company(
    q: np.ndarray, all_q: np.ndarray, onset_q: np.ndarray, horizon: int, cooldown: int
):
    # counts of events with ordinal in (lo, hi] via sorted searches
    def count(arr: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return np.searchsorted(arr, hi, side="right") - np.searchsorted(arr, lo, side="right")

    future_onsets = count(onset_q, q, q + horizon)
    in_episode = count(all_q, q - cooldown, q) > 0
    prior = np.searchsorted(all_q, q, side="right")
    return future_onsets > 0, in_episode, prior


def _recent_counts(
    df: pd.DataFrame, q: np.ndarray, events: pd.DataFrame, window: int
) -> np.ndarray:
    """Number of `events` per row filed in quarters ``t-window+1 .. t``."""
    out = np.zeros(len(df))
    if events.empty:
        return out
    eq = pd.PeriodIndex(pd.to_datetime(events["filed"]), freq="Q").asi8
    by = pd.Series(eq, index=events["cik"].to_numpy()).groupby(level=0)
    arrays = {k: np.sort(g.to_numpy()) for k, g in by}
    for cik, idx in df.groupby("cik", sort=False).indices.items():
        arr = arrays.get(cik)
        if arr is not None:
            qi = q[idx]
            out[idx] = np.searchsorted(arr, qi, side="right") - np.searchsorted(
                arr, qi - window, side="right"
            )
    return out


def add_credit_label(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    horizon: int = 4,
    cooldown: int = 8,
    data_end: pd.Period | None = None,
    label_events: tuple[str, ...] = ("bankruptcy",),
) -> pd.DataFrame:
    """Add the credit label plus point-in-time event-history features.

    New columns: ``credit_label``, ``credit_in_episode``,
    ``prior_credit_events`` (label events filed up to ``t``) and
    ``debt_accel_last_4q`` (Item 2.04 filings in ``t-3 .. t``).
    `data_end` is the last complete quarter covered by `events`; by default the
    quarter before the latest filing date.
    """
    df = panel.copy()
    accel = events[events["event_type"].eq("debt_acceleration")]
    events = events[events["event_type"].isin(label_events)]
    q = pd.PeriodIndex(df["quarter"], freq="Q").asi8
    if data_end is None:
        if len(events):
            data_end = pd.Period(pd.to_datetime(events["filed"]).max(), freq="Q") - 1
        else:
            data_end = pd.PeriodIndex(df["quarter"], freq="Q").max()
    end_ord = pd.Period(data_end, freq="Q").ordinal

    ev = episode_onsets(events, cooldown)
    all_by = {k: g["event_q"].to_numpy() for k, g in ev.groupby("cik", sort=False)}
    on_by = {
        k: g.loc[g["is_onset"], "event_q"].to_numpy() for k, g in ev.groupby("cik", sort=False)
    }
    empty = np.array([], dtype=np.int64)

    label = np.zeros(len(df), dtype=bool)
    episode = np.zeros(len(df), dtype=bool)
    prior = np.zeros(len(df), dtype=np.int64)
    for cik, idx in df.groupby("cik", sort=False).indices.items():
        lab, epi, pri = _per_company(
            q[idx], all_by.get(cik, empty), on_by.get(cik, empty), horizon, cooldown
        )
        label[idx], episode[idx], prior[idx] = lab, epi, pri

    known = ~episode & (q + horizon <= end_ord)
    df["credit_label"] = pd.Series(label.astype(float), index=df.index).where(known)
    df["credit_label"] = df["credit_label"].astype("Float64")
    df["credit_in_episode"] = episode
    df["prior_credit_events"] = prior.astype(float)
    df["debt_accel_last_4q"] = _recent_counts(df, q, accel, window=4)

    n_known = int(known.sum())
    logger.info(
        "Credit labels: horizon=%d, %d known / %d rows, positive rate %.2f%%, data end %s",
        horizon,
        n_known,
        len(df),
        100 * float(label[known].mean()) if n_known else float("nan"),
        data_end,
    )
    return df


def credit_label_summary(df: pd.DataFrame, min_total_assets: float = 0.0) -> dict[str, float | int]:
    """Class balance of the credit label within the reported size universe."""
    if min_total_assets > 0:
        df = df[df["total_assets"].ge(min_total_assets)]
    rep = df[df["is_reported"].astype(bool)]
    known = rep[rep["credit_label"].notna()]
    y = known["credit_label"].astype(float)
    out: dict[str, float | int] = {
        "credit_rows_labeled": len(known),
        "credit_positives": int(y.sum()),
        "credit_positive_rate": round(float(y.mean()), 4) if len(known) else 0.0,
        "credit_rows_in_episode": int(rep["credit_in_episode"].sum()),
    }
    if "distress_now" in known:
        now = known["distress_now"].fillna(False).astype(bool)
        out["credit_rate_given_accounting_distress"] = round(float(y[now].mean()), 4)
        out["credit_rate_given_accounting_healthy"] = round(float(y[~now].mean()), 4)
    return out
