import json
from types import SimpleNamespace

import pandas as pd
import pytest

from foresight import cli
from foresight.config import Settings


def _package(folder, version):
    folder.mkdir(parents=True)
    (folder / "model.json").write_text(f"model {version}")
    (folder / "manifest.json").write_text(json.dumps({"version": version}))


def test_promote_replaces_package_and_removes_candidate(tmp_path):
    final, candidate = tmp_path / "model", tmp_path / "model_candidate"
    _package(final, "old")
    _package(candidate, "new")
    cli._promote(candidate, final)
    assert json.loads((final / "manifest.json").read_text())["version"] == "new"
    assert (final / "model.json").read_text() == "model new"
    assert not candidate.exists()


def test_promote_works_where_timestamps_cannot_be_set(tmp_path, monkeypatch):
    # Cloud Storage FUSE: writes are fine, utime raises EPERM
    import os

    def no_utime(*args, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    final, candidate = tmp_path / "model", tmp_path / "model_candidate"
    _package(final, "old")
    _package(candidate, "new")
    monkeypatch.setattr(os, "utime", no_utime)
    cli._promote(candidate, final)
    assert json.loads((final / "manifest.json").read_text())["version"] == "new"


@pytest.fixture
def fake_training(tmp_path, monkeypatch):
    """Stub out data loading and training; `passed` controls the quality gate."""
    import foresight.modeling.train as train_mod
    import foresight.panel.build as build_mod

    cfg = Settings(artifacts_dir=tmp_path / "artifacts", data_dir=tmp_path / "data")
    monkeypatch.setattr(cli, "get_settings", lambda: cfg)
    frame = pd.DataFrame({"distress_label": [0, 1], "credit_label": [0, 1]})
    monkeypatch.setattr(build_mod, "load_panel", lambda path: frame.copy())
    monkeypatch.setattr(train_mod, "shrink_for_training", lambda df, universe: df)
    monkeypatch.setattr(train_mod, "metrics_table", lambda m, split: pd.DataFrame())
    outcome = {"passed": True}

    def fake_train(feats, split_cfg, train_cfg, out_dir, mlflow_uri, experiment):
        _package(out_dir, "new")
        return SimpleNamespace(metrics={}, passed_gate=outcome["passed"])

    monkeypatch.setattr(train_mod, "train_model", fake_train)
    _package(cfg.artifacts_dir / "model", "old")
    return cfg, outcome


def test_train_promotes_when_gate_passes(fake_training):
    cfg, _ = fake_training
    cli._train(1, "distress")
    manifest = json.loads((cfg.artifacts_dir / "model" / "manifest.json").read_text())
    assert manifest["version"] == "new"


def test_train_keeps_served_model_when_gate_fails(fake_training):
    cfg, outcome = fake_training
    outcome["passed"] = False
    with pytest.raises(SystemExit, match="left unchanged"):
        cli._train(1, "distress")
    manifest = json.loads((cfg.artifacts_dir / "model" / "manifest.json").read_text())
    assert manifest["version"] == "old"


def test_pipeline_scores_even_if_a_gate_fails(monkeypatch):
    calls = []
    for step in (
        "_ingest_fred",
        "_build_panel",
        "_label",
        "_profiles",
        "_features",
        "_score",
        "_drift",
    ):
        monkeypatch.setattr(cli, step, lambda step=step: calls.append(step))
    monkeypatch.setattr(cli, "_ingest_sec", lambda force: calls.append(("sec", force)))
    monkeypatch.setattr(cli, "_ingest_events", lambda force: calls.append(("events", force)))

    def train(n, target):
        calls.append(target)
        if target == "credit":
            raise SystemExit("Quality gate failed for credit")

    monkeypatch.setattr(cli, "_train", train)
    with pytest.raises(SystemExit, match="credit"):
        cli._pipeline(3)
    assert ("sec", True) in calls and ("events", True) in calls
    assert calls[-4:] == ["distress", "credit", "_score", "_drift"]


def test_mlflow_uri_defaults_to_sqlite_in_artifacts(tmp_path):
    assert Settings(artifacts_dir=tmp_path).mlflow_uri.endswith("/mlflow.db")
    assert Settings(mlflow_tracking_uri="sqlite:////tmp/x.db").mlflow_uri == "sqlite:////tmp/x.db"


@pytest.mark.parametrize("cached", [True, False])
def test_fred_outage_falls_back_to_cache(tmp_path, monkeypatch, cached):
    import requests

    import foresight.ingestion.fred as fred_mod

    cfg = Settings(data_dir=tmp_path)
    monkeypatch.setattr(cli, "get_settings", lambda: cfg)
    path = cfg.raw_dir / "fred" / "macro_quarterly.parquet"
    if cached:
        path.parent.mkdir(parents=True)
        pd.DataFrame({"x": [1.0]}).to_parquet(path)

    def unreachable(session):
        raise requests.ReadTimeout("stalled")

    monkeypatch.setattr(fred_mod, "fetch_macro_panel", unreachable)
    if cached:
        cli._ingest_fred()
        assert pd.read_parquet(path)["x"].tolist() == [1.0]
    else:
        with pytest.raises(requests.ReadTimeout):
            cli._ingest_fred()
