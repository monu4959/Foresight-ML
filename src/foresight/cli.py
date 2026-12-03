"""Command-line entry point: ``uv run foresight <command>``."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from foresight.config import get_settings


def _ingest_sec(force: bool) -> None:
    from foresight.ingestion.http import RateLimitedSession
    from foresight.ingestion.sec import (
        companyfacts_zip_to_parquet,
        download_companyfacts,
        fetch_company_tickers,
    )

    s = get_settings()
    session = RateLimitedSession(s.sec_user_agent)
    zip_path = download_companyfacts(session, s.raw_dir, force=force)
    companyfacts_zip_to_parquet(zip_path, s.interim_dir / "sec_facts_long.parquet")
    tickers = fetch_company_tickers(session)
    out = s.raw_dir / "sec" / "company_tickers.parquet"
    tickers.to_parquet(out, index=False)
    logging.info("Saved %d tickers to %s", len(tickers), out)


def _ingest_events(force: bool) -> None:
    import pyarrow.parquet as pq

    from foresight.ingestion.events import download_submissions, submissions_zip_to_events
    from foresight.ingestion.http import RateLimitedSession

    s = get_settings()
    zip_path = download_submissions(RateLimitedSession(s.sec_user_agent), s.raw_dir, force=force)
    facts = s.interim_dir / "sec_facts_long.parquet"
    ciks = pq.read_table(facts, columns=["cik"]).column("cik").unique().to_pylist()
    submissions_zip_to_events(zip_path, s.interim_dir / "sec_events.parquet", ciks)


def _ingest_fred() -> None:
    import requests

    from foresight.ingestion.fred import fetch_macro_panel, save_macro_panel
    from foresight.ingestion.http import RateLimitedSession

    s = get_settings()
    cached = s.raw_dir / "fred" / "macro_quarterly.parquet"
    # FRED's CDN stalls on some non-browser User-Agent strings; this form is accepted.
    # It also stalls requests from some cloud IP ranges, so with a cached panel we
    # retry less and fall back to it: macro series move slowly and are context only.
    session = RateLimitedSession(
        "Mozilla/5.0 (compatible; Foresight-ML/0.1)",
        max_per_second=2,
        total_retries=1 if cached.exists() else 5,
    )
    try:
        df = fetch_macro_panel(session)
    except requests.RequestException as exc:
        if not cached.exists():
            raise
        logging.warning("FRED unreachable (%s); keeping cached %s", type(exc).__name__, cached)
        return
    out = save_macro_panel(df, s.raw_dir)
    logging.info("Saved %d quarters x %d series to %s", len(df), df.shape[1], out)


def _build_panel() -> None:
    import pandas as pd

    from foresight.panel.build import build_panel, save_panel
    from foresight.panel.validate import validate_panel

    s = get_settings()
    tickers_path = s.raw_dir / "sec" / "company_tickers.parquet"
    entities = None
    if tickers_path.exists():
        entities = (
            pd.read_parquet(tickers_path)
            .drop_duplicates("cik")
            .rename(columns={"name": "company_name"})[["cik", "company_name", "ticker", "exchange"]]
        )
    panel = build_panel(
        s.interim_dir / "sec_facts_long.parquet",
        macro_path=s.raw_dir / "fred" / "macro_quarterly.parquet",
        entities=entities,
    )
    report = validate_panel(panel)
    out = save_panel(panel, s.processed_dir / "panel.parquet")
    report.to_json(s.artifacts_dir / "reports" / "panel_validation.json")
    logging.info("Saved panel to %s", out)
    for w in report.warnings:
        logging.warning(w)


def _label() -> None:
    import json

    import pandas as pd

    from foresight.labeling.credit import add_credit_label, credit_label_summary
    from foresight.labeling.distress import add_distress_label, label_summary
    from foresight.panel.build import load_panel, save_panel

    s = get_settings()
    panel = load_panel(s.processed_dir / "panel.parquet")
    labeled = add_distress_label(
        panel, horizon=s.prediction_horizon, min_signals=s.distress_min_signals
    )
    labeled = add_credit_label(
        labeled,
        pd.read_parquet(s.interim_dir / "sec_events.parquet"),
        horizon=s.credit_horizon,
        cooldown=s.credit_cooldown,
    )
    out = save_panel(labeled, s.processed_dir / "labeled_panel.parquet")
    summary = label_summary(labeled, s.min_total_assets)
    summary |= credit_label_summary(labeled, s.credit_min_total_assets)
    report = s.artifacts_dir / "reports" / "label_summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2))
    logging.info("Saved %s; summary: %s", out, summary)


def _profiles() -> None:
    from foresight.ingestion.http import RateLimitedSession
    from foresight.ingestion.sec import fetch_company_profiles
    from foresight.panel.build import load_panel

    s = get_settings()
    ciks = load_panel(s.processed_dir / "panel.parquet")["cik"].unique().tolist()
    session = RateLimitedSession(s.sec_user_agent)
    df = fetch_company_profiles(session, ciks, s.raw_dir / "sec" / "company_profiles.parquet")
    sectors = df["sector"].value_counts().to_dict()
    logging.info("Profiles: %d companies, sectors: %s", len(df), sectors)


def _features() -> None:
    import pandas as pd

    from foresight.features.engineer import engineer_features, feature_columns
    from foresight.panel.build import load_panel, save_panel

    s = get_settings()
    labeled = load_panel(s.processed_dir / "labeled_panel.parquet")
    profiles_path = s.raw_dir / "sec" / "company_profiles.parquet"
    if profiles_path.exists():
        prof = pd.read_parquet(profiles_path)[
            ["cik", "company_name", "sic", "sic_description", "sector"]
        ].rename(columns={"company_name": "profile_name"})
        labeled = labeled.merge(prof, on="cik", how="left")
        labeled["sector"] = labeled["sector"].fillna("Unknown")
        # ticker list only covers listed companies; SEC profiles also name delisted ones
        if "company_name" not in labeled:
            labeled["company_name"] = pd.NA
        labeled["company_name"] = labeled["company_name"].fillna(labeled.pop("profile_name"))
    feats = engineer_features(labeled)
    out = save_panel(feats, s.processed_dir / "features.parquet")
    names = feature_columns(feats)
    logging.info("Saved %s: %d rows, %d features", out, len(feats), len(names))

    from foresight.features.bias import bias_report
    from foresight.modeling.splits import modelling_rows

    rows = modelling_rows(feats, s.min_total_assets)
    year = rows["quarter"].dt.year
    train = year.between(*s.train_years)
    later = year.between(s.test_years[0], s.test_years[1])
    report = bias_report(rows, names, train, later, s.artifacts_dir / "reports" / "bias")
    logging.info("Bias report: %s", report)


def _train(n_trials: int, target: str) -> None:
    from foresight.modeling.splits import SplitConfig
    from foresight.modeling.train import (
        TrainConfig,
        metrics_table,
        shrink_for_training,
        train_model,
    )
    from foresight.panel.build import load_panel

    s = get_settings()
    feats = load_panel(s.processed_dir / "features.parquet")
    if target == "credit":
        # the training pipeline always fits `distress_label`; point it at the bankruptcy label
        feats["distress_label"] = feats["credit_label"]
        universe, horizon, out_dir = s.credit_min_total_assets, s.credit_horizon, "model_credit"
    else:
        universe, horizon, out_dir = s.min_total_assets, s.prediction_horizon, "model"
    feats = shrink_for_training(feats, universe)
    split_cfg = SplitConfig(
        train_years=s.train_years,
        val_years=s.val_years,
        test_years=s.test_years,
        horizon=horizon,
        holdout_from=s.test_years[1] + 1,
        min_total_assets=universe,
    )
    # train into a candidate folder; the served package is replaced only if the gate passes
    final_dir = s.artifacts_dir / out_dir
    candidate = s.artifacts_dir / f"{out_dir}_candidate"
    shutil.rmtree(candidate, ignore_errors=True)
    result = train_model(
        feats,
        split_cfg,
        TrainConfig(n_trials=n_trials, seed=s.random_seed, target=target),
        out_dir=candidate,
        mlflow_uri=s.mlflow_uri,
        experiment=f"foresight-{target}",
    )
    print("\nTest-set comparison:\n" + metrics_table(result.metrics, "test").to_string())
    if "xgb_final_holdout" in result.metrics:
        print("\nLater holdout:\n" + metrics_table(result.metrics, "holdout").to_string())
    if not result.passed_gate:
        raise SystemExit(
            f"Quality gate failed for {target}: test ROC-AUC below threshold; "
            f"{final_dir} left unchanged"
        )
    _promote(candidate, final_dir)


def _promote(candidate: Path, final_dir: Path) -> None:
    """Copy a gated model package over the served one, file by file.

    Copying (not renaming the folder) also works on a Cloud Storage FUSE mount,
    which also refuses timestamp changes, so only contents are copied (no copy2).
    The manifest goes last, so a half-copied package still reports the old version.
    """
    final_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(candidate.iterdir(), key=lambda p: p.name == "manifest.json")
    for f in files:
        shutil.copyfile(f, final_dir / f.name)
    shutil.rmtree(candidate, ignore_errors=True)
    logging.info("Promoted %s -> %s", candidate.name, final_dir)


def _score() -> None:
    from foresight.panel.build import load_panel
    from foresight.serving.model import ModelBundle
    from foresight.serving.scoring import run_batch_scoring

    s = get_settings()
    bundle = ModelBundle.load(s.artifacts_dir / "model")
    credit_dir = s.artifacts_dir / "model_credit"
    credit = ModelBundle.load(credit_dir) if (credit_dir / "model.json").exists() else None
    feats = load_panel(s.processed_dir / "features.parquet")
    out = run_batch_scoring(
        bundle,
        feats,
        s.artifacts_dir / "scores",
        s.min_total_assets,
        credit_bundle=credit,
        serving_quarters=s.serving_quarters,
    )
    logging.info("Batch scores written to %s", out)


def _drift() -> None:
    import pandas as pd

    from foresight.monitoring.drift import compute_drift, write_report
    from foresight.panel.build import load_panel
    from foresight.serving.model import ModelBundle

    s = get_settings()
    model_dir = s.artifacts_dir / "model"
    bundle = ModelBundle.load(model_dir)
    feats = load_panel(s.processed_dir / "features.parquet")
    feats = feats[feats["is_reported"].astype(bool) & feats["total_assets"].ge(s.min_total_assets)]
    year = feats["quarter"].dt.year
    reference = feats[year.between(*s.train_years)]
    last_q = feats["quarter"].max()
    current = feats[feats["quarter"] > last_q - 4]  # most recent four quarters
    ref_sample = reference.sample(min(len(reference), 20000), random_state=s.random_seed)
    report = compute_drift(
        ref_sample,
        current,
        bundle.features,
        importance=pd.read_csv(model_dir / "shap_importance.csv"),
        reference_scores=bundle.predict(ref_sample),
        current_scores=bundle.predict(current),
        trained_at=bundle.manifest["trained_at"],
    )
    path = write_report(report, s.artifacts_dir / "monitoring")
    logging.info("Drift report: %s (drift=%s)", path, report.drift_detected)


def _pipeline(n_trials: int) -> None:
    """Every stage in order with fresh SEC downloads (the scheduled cloud job).

    If one model fails its quality gate the previous package keeps serving,
    scoring still runs, and the command exits non-zero at the end.
    """
    _ingest_fred()
    _ingest_sec(force=True)
    _ingest_events(force=True)
    _build_panel()
    _label()
    _profiles()
    _features()
    failures: list[str] = []
    for target in ("distress", "credit"):
        try:
            _train(n_trials, target)
        except SystemExit as exc:
            logging.error("%s", exc)
            failures.append(str(exc))
    _score()
    _drift()
    if failures:
        raise SystemExit("; ".join(failures))


def _serve(host: str, port: int) -> None:
    import uvicorn

    uvicorn.run("foresight.serving.api:app", host=host, port=port)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch."""
    parser = argparse.ArgumentParser(prog="foresight")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Download raw data")
    ingest.add_argument("source", choices=["sec", "events", "fred", "all"])
    ingest.add_argument("--force", action="store_true", help="Re-download even if cached")

    sub.add_parser("panel", help="Build and validate the company-quarter panel")
    sub.add_parser("label", help="Attach forward-looking distress labels")
    sub.add_parser("profiles", help="Fetch SIC/sector per company from SEC submissions")
    sub.add_parser("features", help="Engineer model features")
    train = sub.add_parser("train", help="Tune, train, evaluate and package the model")
    train.add_argument("--trials", type=int, default=25)
    train.add_argument(
        "--target",
        choices=["distress", "credit"],
        default="distress",
        help="distress: accounting label (2q ahead); credit: bankruptcy filing (4q ahead)",
    )
    sub.add_parser("score", help="Batch-score every company's latest quarter")
    sub.add_parser("drift", help="Data/prediction drift check and retrain flag")
    pipeline = sub.add_parser(
        "pipeline", help="Run every stage with fresh downloads (scheduled cloud job)"
    )
    pipeline.add_argument("--trials", type=int, default=25)
    serve = sub.add_parser("serve", help="Run the FastAPI inference service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
    )

    if args.command == "ingest":
        if args.source in ("fred", "all"):
            _ingest_fred()
        if args.source in ("sec", "all"):
            _ingest_sec(args.force)
        if args.source in ("events", "all"):
            _ingest_events(args.force)
    elif args.command == "panel":
        _build_panel()
    elif args.command == "label":
        _label()
    elif args.command == "profiles":
        _profiles()
    elif args.command == "features":
        _features()
    elif args.command == "train":
        _train(args.trials, args.target)
    elif args.command == "score":
        _score()
    elif args.command == "drift":
        _drift()
    elif args.command == "pipeline":
        _pipeline(args.trials)
    elif args.command == "serve":
        _serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
