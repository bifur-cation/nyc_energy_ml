"""
train.py — train XGBoost / LightGBM on NYC energy data, log everything to MLflow.

Usage:
    python src/train.py                   # single run with defaults
    python src/train.py --tune            # Optuna HPO (100 trials)
    python src/train.py --model lightgbm  # swap model backend
"""

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.xgboost
import mlflow.lightgbm
import numpy as np
import optuna
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import sys
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    PROCESSED_PARQUET, RAW_CSV, MLFLOW_TRACKING_URI, EXPERIMENT_NAME,
    RANDOM_STATE, TEST_SIZE, VAL_SIZE, XGB_DEFAULTS,
    OPTUNA_N_TRIALS, OPTUNA_TIMEOUT,
)
from ingest import load_or_build_parquet
from features import build_preprocessor, prepare_Xy, engineer_extra_features
from evaluate import compute_metrics, log_feature_importance


# ── Model factories ───────────────────────────────────────────────────────────

def make_xgb_pipeline(params: dict) -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", xgb.XGBRegressor(**params)),
    ])


def make_lgb_pipeline(params: dict) -> Pipeline:
    lgb_params = {k: v for k, v in params.items()
                  if k not in ("colsample_bytree",)}
    lgb_params["feature_fraction"] = params.get("colsample_bytree", 0.8)
    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", lgb.LGBMRegressor(**lgb_params)),
    ])


# ── Optuna objective ──────────────────────────────────────────────────────────

def make_objective(X_tr, y_tr, X_val, y_val, model_type: str):
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        pipe = make_xgb_pipeline(params) if model_type == "xgboost" else make_lgb_pipeline(params)
        pipe.fit(X_tr, y_tr)
        return pipe.score(X_val, y_val)   # R²; Optuna maximizes

    return objective


# ── Main training routine ─────────────────────────────────────────────────────

def train(model_type: str = "xgboost", tune: bool = False) -> str:
    """
    Full training run. Returns the MLflow run_id.
    """
    # ── Data ──────────────────────────────────────────────────────────────────
    print("Loading data…")
    df = load_or_build_parquet()
    df_pd = engineer_extra_features(df.to_pandas())
    X, y = prepare_Xy(df_pd)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VAL_SIZE, random_state=RANDOM_STATE)

    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    # ── Hyperparameter tuning (optional) ──────────────────────────────────────
    if tune:
        print(f"\nRunning Optuna HPO ({OPTUNA_N_TRIALS} trials)…")
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(
            make_objective(X_train, y_train, X_val, y_val, model_type),
            n_trials=OPTUNA_N_TRIALS,
            timeout=OPTUNA_TIMEOUT,
            show_progress_bar=True,
            n_jobs=1,
        )
        best_params = {**study.best_params, "random_state": RANDOM_STATE, "n_jobs": -1}
        print(f"\nBest R² (val): {study.best_value:.4f}")
        print(f"Best params:   {json.dumps(best_params, indent=2)}")
    else:
        best_params = XGB_DEFAULTS

    # ── MLflow run ────────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.log_params({"model_type": model_type, "tuned": tune, **best_params})
        mlflow.log_param("train_rows", len(X_train_full))
        mlflow.log_param("test_rows", len(X_test))

        # Fit on full train set (train + val) with best params
        print(f"\nFitting {model_type} on {len(X_train_full):,} samples…")
        pipe = (make_xgb_pipeline(best_params) if model_type == "xgboost"
                else make_lgb_pipeline(best_params))
        pipe.fit(X_train_full, y_train_full)

        # Evaluate
        metrics = compute_metrics(pipe, X_test, y_test)
        mlflow.log_metrics(metrics)
        print(f"\nTest metrics: {metrics}")

        # Feature importance
        log_feature_importance(pipe, model_type, run)

        # Log model artifact
        if model_type == "xgboost":
            mlflow.xgboost.log_model(pipe["model"], "model")
        else:
            mlflow.lightgbm.log_model(pipe["model"], "model")

        # Also save full sklearn pipeline with joblib
        import joblib
        pipeline_path = Path("model_pipeline.joblib")
        joblib.dump(pipe, pipeline_path)
        mlflow.log_artifact(str(pipeline_path))
        pipeline_path.unlink()

    print(f"\nRun complete. MLflow run_id: {run_id}")
    print(f"View at: mlflow ui --backend-store-uri {MLFLOW_TRACKING_URI}")
    return run_id


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["xgboost", "lightgbm"], default="xgboost")
    parser.add_argument("--tune", action="store_true", help="Run Optuna HPO")
    args = parser.parse_args()
    train(model_type=args.model, tune=args.tune)
