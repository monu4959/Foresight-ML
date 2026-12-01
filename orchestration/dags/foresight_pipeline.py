"""Airflow DAGs for Foresight-ML.

``foresight_refresh`` (weekly): pull new SEC/FRED data, rebuild the panel,
labels and features, re-score every company and check for drift. If drift or
model age crosses its thresholds, the monitor writes ``retrain_flag.json``
and the branch triggers ``foresight_retrain``.

``foresight_retrain`` (on demand / triggered): tune and train a new model.
Training exits non-zero when the quality gate fails, so a weak model is never
promoted; on success the new model re-scores the universe.

Each task shells out to the ``foresight`` CLI in its own virtualenv, so the
DAG file has no heavy imports and parses instantly in the scheduler.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

FORESIGHT = os.environ.get("FORESIGHT_BIN", "foresight")
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", "/opt/foresight/artifacts"))

DEFAULT_ARGS = {
    "owner": "foresight",
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(hours=3),
}


def step(task_id: str, command: str) -> BashOperator:
    """One CLI step as a task."""
    return BashOperator(task_id=task_id, bash_command=f"{FORESIGHT} {command}")


def _needs_retrain() -> str:
    flag = ARTIFACTS / "monitoring" / "retrain_flag.json"
    return "trigger_retrain" if flag.exists() else "no_retrain"


with DAG(
    dag_id="foresight_refresh",
    description="Ingest -> panel -> label -> features -> score -> drift check",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="0 6 * * 1",  # Mondays 06:00 UTC; SEC bulk data refreshes nightly
    catchup=False,
    max_active_runs=1,
    tags=["foresight", "data"],
) as refresh:
    ingest_fred = step("ingest_fred", "ingest fred")
    ingest_sec = step("ingest_sec", "ingest sec --force")
    ingest_events = step("ingest_credit_events", "ingest events --force")
    panel = step("build_panel", "panel")
    label = step("label", "label")
    profiles = step("company_profiles", "profiles")
    features = step("features", "features")
    score = step("batch_score", "score")
    drift = step("drift_check", "drift")
    branch = BranchPythonOperator(task_id="retrain_needed", python_callable=_needs_retrain)
    trigger = TriggerDagRunOperator(task_id="trigger_retrain", trigger_dag_id="foresight_retrain")
    skip = EmptyOperator(task_id="no_retrain")

    [ingest_fred, ingest_sec] >> panel
    ingest_sec >> ingest_events
    [panel, ingest_events] >> label >> profiles >> features >> score >> drift
    drift >> branch >> [trigger, skip]


with DAG(
    dag_id="foresight_retrain",
    description="Tune + train + quality gate, then re-score",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["foresight", "training"],
) as retrain:
    train = step("train_with_quality_gate", "train --trials 25")
    train_credit = step("train_bankruptcy_model", "train --target credit --trials 25")
    rescore = step("rescore", "score")
    recheck = step("drift_baseline", "drift")
    train >> rescore >> recheck
    train >> train_credit
