"""Train, tune, evaluate and package the distress model.

Pipeline
--------
1. Out-of-time splits with embargo (``splits.py``).
2. Winsoriser fitted on train only.
3. Baselines: persistence rule, signal-count rule, logistic regression.
4. XGBoost default model, then Optuna TPE search on validation ROC-AUC with
   early stopping deciding the number of trees.
5. Platt calibration and the decision threshold (max F1), both fitted on
   validation predictions of the train-only tuned model.
6. Final model refit on train + validation with the tuned parameters.
7. Test (and optional later holdout) evaluation, slice metrics, SHAP.
8. Everything logged to MLflow; model + manifest written to ``artifacts/model``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from foresight.features.engineer import feature_columns
from foresight.modeling.baselines import (
    logistic_pipeline,
    persistence_scores,
    signal_count_scores,
)
from foresight.modeling.calibration import PlattCalibrator, reliability_table
from foresight.modeling.metrics import best_f1_threshold, evaluate, slice_metrics
from foresight.modeling.preprocess import Winsorizer
from foresight.modeling.splits import SplitConfig, Splits, make_splits

logger = logging.getLogger(__name__)

MODEL_NAME = "foresight-distress-xgb"
SLICE_COLUMNS = ["size_bucket", "sector", "year"]


@dataclass
class TrainConfig:
    """Training knobs."""

    n_trials: int = 25
    max_trees: int = 2000
    early_stopping_rounds: int = 100
    seed: int = 42
    top_k: float = 0.05
    use_class_weight: bool = True
    min_roc_auc: float = 0.80  # quality gate on test ROC-AUC
    target: str = "distress"  # recorded in the manifest: "distress" or "credit"
    search_space: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainResult:
    """What a training run produced."""

    metrics: dict[str, dict[str, float]]
    best_params: dict[str, Any]
    feature_names: list[str]
    model_dir: Path
    passed_gate: bool


def _xgb_params(params: dict[str, Any], spw: float, seed: int) -> dict[str, Any]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "seed": seed,
        "scale_pos_weight": spw,
        "nthread": -1,
        **params,
    }


def _fit_booster(
    params: dict[str, Any],
    dtrain: xgb.DMatrix,
    dval: xgb.DMatrix | None,
    num_rounds: int,
    early_stopping: int | None,
) -> xgb.Booster:
    evals = [(dval, "val")] if dval is not None else []
    return xgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        evals=evals,
        early_stopping_rounds=early_stopping if dval is not None else None,
        verbose_eval=False,
    )


def _predict(booster: xgb.Booster, d: xgb.DMatrix) -> np.ndarray:
    best = getattr(booster, "best_iteration", None)
    if best is not None:
        return booster.predict(d, iteration_range=(0, best + 1))
    return booster.predict(d)


def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    """Hyperparameter search space."""
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5, log=True),
        "gamma": trial.suggest_float("gamma", 0, 5),
    }


def shap_importance(booster: xgb.Booster, d: xgb.DMatrix, names: list[str]) -> pd.DataFrame:
    """Mean |SHAP| and mean signed SHAP per feature (XGBoost TreeSHAP)."""
    contribs = booster.predict(d, pred_contribs=True)[:, :-1]  # drop bias column
    return (
        pd.DataFrame(
            {
                "feature": names,
                "mean_abs_shap": np.abs(contribs).mean(axis=0),
                "mean_shap": contribs.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def shrink_for_training(features: pd.DataFrame, min_total_assets: float = 0.0) -> pd.DataFrame:
    """Drop rows that can never be modelled and downcast floats to float32.

    Cuts peak memory several-fold on the full panel (most rows are outside the
    size universe or unlabeled), which matters on a laptop.
    """
    keep = features["is_reported"].astype(bool) & features["distress_label"].notna()
    if min_total_assets > 0:
        keep &= features["total_assets"].ge(min_total_assets)
    out = features.loc[keep]
    floats = out.select_dtypes("float64").columns
    return out.astype(dict.fromkeys(floats, "float32"))


def _data_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df[["cik", "quarter"]].astype(str)).values)
    return h.hexdigest()[:16]


def _add_slice_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["year"] = df["quarter"].dt.year
    if "sector" not in df:
        df["sector"] = "Unknown"
    return df


def train_model(
    features: pd.DataFrame,
    split_cfg: SplitConfig,
    cfg: TrainConfig,
    out_dir: Path,
    mlflow_uri: str | None = None,
    experiment: str = "foresight-distress",
) -> TrainResult:
    """Run the full training pipeline and return the result."""
    import mlflow

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment)

    splits: Splits = make_splits(features, split_cfg)
    names = feature_columns(features)
    logger.info("Splits: %s | %d features", splits.sizes(), len(names))

    winsor = Winsorizer().fit(splits.train[names])
    X = {k: winsor.transform(getattr(splits, k)[names]) for k in ("train", "val", "test")}
    y = {k: getattr(splits, k)["distress_label"].to_numpy() for k in ("train", "val", "test")}
    if splits.holdout is not None and len(splits.holdout):
        X["holdout"] = winsor.transform(splits.holdout[names])
        y["holdout"] = splits.holdout["distress_label"].to_numpy()

    pos = y["train"].sum()
    spw = float((len(y["train"]) - pos) / pos) if cfg.use_class_weight and pos else 1.0
    dm = {k: xgb.DMatrix(X[k], label=y[k], feature_names=names) for k in X}

    metrics: dict[str, dict[str, float]] = {}
    with mlflow.start_run(run_name=f"train-{datetime.now(UTC):%Y%m%d-%H%M%S}") as run:
        mlflow.log_params(
            {
                "horizon": split_cfg.horizon,
                "train_years": split_cfg.train_years,
                "val_years": split_cfg.val_years,
                "test_years": split_cfg.test_years,
                "n_features": len(names),
                "scale_pos_weight": round(spw, 3),
                "n_trials": cfg.n_trials,
                "target": cfg.target,
                "data_fingerprint": _data_fingerprint(features),
            }
        )
        for split_name, s in splits.sizes().items():
            mlflow.log_metrics({f"{split_name}_{k}": v for k, v in s.items()})

        # ---- baselines --------------------------------------------------
        for split_name in ("val", "test"):
            df = getattr(splits, split_name)
            now = df["distress_now"]
            metrics[f"persistence_{split_name}"] = evaluate(
                y[split_name], persistence_scores(df), now, k=cfg.top_k
            )
            metrics[f"signal_count_{split_name}"] = evaluate(
                y[split_name], signal_count_scores(df), now, k=cfg.top_k
            )
        logit = logistic_pipeline(cfg.seed).fit(splits.train[names], y["train"])
        for split_name in ("val", "test"):
            df = getattr(splits, split_name)
            metrics[f"logistic_{split_name}"] = evaluate(
                y[split_name], logit.predict_proba(df[names])[:, 1], df["distress_now"], k=cfg.top_k
            )

        # ---- XGBoost default -------------------------------------------
        t0 = time.time()
        default = _fit_booster(
            _xgb_params({"max_depth": 6, "learning_rate": 0.05}, spw, cfg.seed),
            dm["train"],
            dm["val"],
            cfg.max_trees,
            cfg.early_stopping_rounds,
        )
        metrics["xgb_default_val"] = evaluate(
            y["val"], _predict(default, dm["val"]), splits.val["distress_now"], k=cfg.top_k
        )
        logger.info(
            "Default XGB val AUC %.4f (%.0fs)",
            metrics["xgb_default_val"]["roc_auc"],
            time.time() - t0,
        )

        # ---- Optuna ------------------------------------------------------
        def objective(trial: optuna.Trial) -> float:
            params = suggest_params(trial)
            booster = _fit_booster(
                _xgb_params(params, spw, cfg.seed),
                dm["train"],
                dm["val"],
                cfg.max_trees,
                cfg.early_stopping_rounds,
            )
            trial.set_user_attr("best_iteration", int(booster.best_iteration))
            auc = float(booster.best_score)
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                mlflow.log_params(params)
                mlflow.log_metrics({"val_roc_auc": auc, "best_iteration": booster.best_iteration})
            return auc

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.seed)
        )
        study.enqueue_trial({"max_depth": 6, "learning_rate": 0.05, "subsample": 0.8,
                             "colsample_bytree": 0.8, "min_child_weight": 5, "reg_lambda": 1.0,
                             "reg_alpha": 0.01, "gamma": 0.0})  # fmt: skip
        study.optimize(objective, n_trials=cfg.n_trials)
        best_params = dict(study.best_params)
        best_iter = int(study.best_trial.user_attrs["best_iteration"])
        logger.info(
            "Best val AUC %.4f with %s (%d trees)", study.best_value, best_params, best_iter
        )
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_val_roc_auc", study.best_value)

        # validation-fitted model -> calibration, threshold and honest val metrics
        tuned = _fit_booster(
            _xgb_params(best_params, spw, cfg.seed), dm["train"], dm["val"], cfg.max_trees, None
        )
        tuned_val_raw = tuned.predict(dm["val"], iteration_range=(0, best_iter + 1))
        calibrator = PlattCalibrator().fit(tuned_val_raw, y["val"])
        tuned_val = calibrator.transform(tuned_val_raw)
        threshold = best_f1_threshold(y["val"], tuned_val)
        logger.info(
            "Platt calibration: slope %.3f, intercept %.3f; threshold %.3f",
            calibrator.slope,
            calibrator.intercept,
            threshold,
        )
        metrics["xgb_tuned_val"] = evaluate(
            y["val"], tuned_val, splits.val["distress_now"], threshold, cfg.top_k
        )

        # ---- refit on train+val -----------------------------------------
        X_tv = pd.concat([X["train"], X["val"]])
        y_tv = np.concatenate([y["train"], y["val"]])
        n_rounds = int((best_iter + 1) * len(y_tv) / len(y["train"]))
        final = _fit_booster(
            _xgb_params(best_params, spw, cfg.seed),
            xgb.DMatrix(X_tv, label=y_tv, feature_names=names),
            None,
            n_rounds,
            None,
        )

        scored = {}
        reliability = []
        for split_name in [k for k in ("test", "holdout") if k in dm]:
            df = getattr(splits, split_name)
            p_raw = final.predict(dm[split_name])
            p = calibrator.transform(p_raw)
            m = evaluate(y[split_name], p, df["distress_now"], threshold, cfg.top_k)
            raw = evaluate(y[split_name], p_raw, k=cfg.top_k)
            m["brier_uncalibrated"], m["ece_uncalibrated"] = raw["brier"], raw["ece"]
            metrics[f"xgb_final_{split_name}"] = m
            scored[split_name] = _add_slice_cols(df).assign(score=p)
            for kind, scores in (("uncalibrated", p_raw), ("calibrated", p)):
                reliability.append(
                    reliability_table(y[split_name], scores).assign(split=split_name, kind=kind)
                )

        for name, m in metrics.items():
            mlflow.log_metrics({f"{name}_{k}": v for k, v in m.items() if np.isfinite(v)})

        # ---- explainability & slices -------------------------------------
        out_dir.mkdir(parents=True, exist_ok=True)
        shap_df = shap_importance(final, dm["test"], names)
        shap_df.to_csv(out_dir / "shap_importance.csv", index=False)
        slices = slice_metrics(scored["test"], "score", SLICE_COLUMNS, k=cfg.top_k)
        slices.to_csv(out_dir / "slice_metrics.csv", index=False)
        pd.concat(reliability).to_csv(out_dir / "calibration.csv", index=False)

        # ---- package -----------------------------------------------------
        passed = metrics["xgb_final_test"]["roc_auc"] >= cfg.min_roc_auc
        final.save_model(out_dir / "model.json")
        joblib.dump(
            {"winsorizer": winsor, "features": names, "calibrator": calibrator},
            out_dir / "preprocessor.joblib",
        )
        manifest = {
            "model_name": MODEL_NAME if cfg.target == "distress" else f"{MODEL_NAME}-{cfg.target}",
            "target": cfg.target,
            "version": datetime.now(UTC).strftime("%Y%m%d%H%M%S"),
            "trained_at": datetime.now(UTC).isoformat(),
            "mlflow_run_id": run.info.run_id,
            "horizon_quarters": split_cfg.horizon,
            "threshold": threshold,
            "calibration": {
                "method": "platt",
                "slope": calibrator.slope,
                "intercept": calibrator.intercept,
            },
            "n_trees": n_rounds,
            "best_params": best_params,
            "scale_pos_weight": spw,
            "features": names,
            "splits": splits.sizes(),
            "metrics": metrics,
            "passed_quality_gate": passed,
            "data_fingerprint": _data_fingerprint(features),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        flat = {
            f"{split}_{k}": round(v, 4)
            for split in ("test", "holdout")
            for k, v in metrics.get(f"xgb_final_{split}", {}).items()
            if isinstance(v, float) and np.isfinite(v)
        }
        (out_dir / "metrics.json").write_text(json.dumps(flat, indent=2))
        mlflow.log_artifacts(str(out_dir), artifact_path="model_package")
        mlflow.set_tag("quality_gate", "passed" if passed else "failed")

    return TrainResult(metrics, best_params, names, out_dir, passed)


def metrics_table(metrics: dict[str, dict[str, float]], split: str = "test") -> pd.DataFrame:
    """Compact comparison of all models on one split."""
    rows = {k.rsplit("_", 1)[0]: v for k, v in metrics.items() if k.endswith(f"_{split}")}
    cols = ["roc_auc", "pr_auc", "recall_at_5pct", "precision_at_5pct", "brier", "onset_roc_auc"]
    return pd.DataFrame(rows).T.reindex(columns=cols).round(4)
