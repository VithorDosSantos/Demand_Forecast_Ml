"""
src/models/train.py — Training and experimentation for demand forecasting.

What this module provides:
  1. Walk-forward cross-validation (time-safe, avoids leakage)
  2. Baseline historical-mean benchmark
  3. Multi-model benchmark (Linear, RF, XGB, LGBM, CatBoost)
  4. Optional Optuna tuning for LightGBM
  5. Optional MLflow tracking + model registry
"""

from __future__ import annotations

import joblib
import importlib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any
from loguru import logger
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    DATE_COL,
    LGBM_PARAMS,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_STATE,
    REPORTS_DIR,
    SKU_COL,
    TARGET_COL,
)
from src.features.engineering import get_feature_cols

def _optional_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


lgb = _optional_import("lightgbm")
xgb = _optional_import("xgboost")
catboost = _optional_import("catboost")
optuna = _optional_import("optuna")
mlflow = _optional_import("mlflow")
mlflow_lightgbm = _optional_import("mlflow.lightgbm")
shap = _optional_import("shap")

CatBoostRegressor = getattr(catboost, "CatBoostRegressor", None) if catboost else None

if optuna is not None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute core regression metrics used in reports and model selection."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = float("nan")

    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "mape": float(mape)}


def _fold_boundaries(dates: np.ndarray, n_splits: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Create expanding-window fold boundaries with non-overlapping validation windows."""
    min_required = n_splits + 2
    if len(dates) < min_required:
        # Reduce splits if dataset is too small
        n_splits = max(1, len(dates) - 2)
        logger.warning(f"Reducing n_splits to {n_splits} ({len(dates)} dates available)")
    
    if len(dates) < n_splits + 2:
        raise ValueError(f"Not enough unique dates for walk-forward CV: {len(dates)} dates < {n_splits + 2} required")

    fold_size = max(1, len(dates) // (n_splits + 1))
    bounds: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for fold in range(n_splits):
        train_end_idx = (fold + 1) * fold_size
        val_end_idx = min((fold + 2) * fold_size, len(dates) - 1)

        train_end = dates[train_end_idx]
        val_end = dates[val_end_idx]
        bounds.append((train_end, val_end))

    return bounds


def _fit_predict(
    model_name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> np.ndarray:
    """Train one model family and return validation predictions."""
    if model_name == "linear":
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model.predict(X_val)

    if model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=params.get("n_estimators", 300),
            max_depth=params.get("max_depth"),
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model.predict(X_val)

    if model_name == "lightgbm":
        if lgb is None:
            raise RuntimeError("lightgbm is not installed")

        model = lgb.LGBMRegressor(**params)
        callbacks = [lgb.log_evaluation(period=-1)]
        if params.get("early_stopping_rounds"):
            callbacks.append(lgb.early_stopping(params["early_stopping_rounds"], verbose=False))

        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=callbacks)
        return model.predict(X_val)

    if model_name == "xgboost":
        if xgb is None:
            raise RuntimeError("xgboost is not installed")

        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_estimators=params.get("n_estimators", 400),
            learning_rate=params.get("learning_rate", 0.05),
            max_depth=params.get("max_depth", 6),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        return model.predict(X_val)

    if model_name == "catboost":
        if CatBoostRegressor is None:
            raise RuntimeError("catboost is not installed")

        model = CatBoostRegressor(
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            depth=params.get("depth", 6),
            learning_rate=params.get("learning_rate", 0.05),
            iterations=params.get("iterations", 600),
            verbose=False,
        )
        model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True, verbose=False)
        return model.predict(X_val)

    raise ValueError(f"Unsupported model_name: {model_name}")


def walk_forward_cv_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    params: dict[str, Any],
    n_splits: int = N_SPLITS,
) -> dict[str, float]:
    """Evaluate a specific model family with walk-forward validation."""
    dates = df[DATE_COL].sort_values().unique()
    scores: list[dict[str, float]] = []

    for fold, (train_end, val_end) in enumerate(_fold_boundaries(dates, n_splits), start=1):
        train_mask = df[DATE_COL] < train_end
        val_mask = (df[DATE_COL] >= train_end) & (df[DATE_COL] < val_end)

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, TARGET_COL]
        X_val = df.loc[val_mask, feature_cols]
        y_val = df.loc[val_mask, TARGET_COL]

        if X_train.empty or X_val.empty:
            continue

        preds = _fit_predict(model_name, params, X_train, y_train, X_val, y_val)
        metrics = compute_metrics(y_val.values, preds)
        scores.append(metrics)

        logger.info(
            f"{model_name} fold {fold}/{n_splits} - RMSE: {metrics['rmse']:.2f} | MAPE: {metrics['mape']:.2f}%"
        )

    if not scores:
        raise RuntimeError(f"No valid folds generated for model '{model_name}'.")

    return {k: float(np.mean([row[k] for row in scores])) for k in scores[0]}


def compute_conformal_quantile(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    params: dict[str, Any],
    alpha: float = 0.1,
    n_splits: int = N_SPLITS,
) -> float:
    """Estimate conformal interval half-width from walk-forward absolute residuals."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    dates = df[DATE_COL].sort_values().unique()
    abs_residuals: list[float] = []

    for train_end, val_end in _fold_boundaries(dates, n_splits):
        train_mask = df[DATE_COL] < train_end
        val_mask = (df[DATE_COL] >= train_end) & (df[DATE_COL] < val_end)

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, TARGET_COL]
        X_val = df.loc[val_mask, feature_cols]
        y_val = df.loc[val_mask, TARGET_COL]

        if X_train.empty or X_val.empty:
            continue

        preds = _fit_predict(model_name, params, X_train, y_train, X_val, y_val)
        abs_residuals.extend(np.abs(y_val.values - preds).tolist())

    if not abs_residuals:
        raise RuntimeError("Unable to compute conformal residuals from CV folds.")

    return float(np.quantile(np.asarray(abs_residuals, dtype=float), 1 - alpha))


def baseline_historical_mean_cv(
    df: pd.DataFrame,
    n_splits: int = N_SPLITS,
) -> dict[str, float]:
    """Baseline that predicts each SKU with its historical mean from training window."""
    dates = df[DATE_COL].sort_values().unique()
    scores: list[dict[str, float]] = []

    for fold, (train_end, val_end) in enumerate(_fold_boundaries(dates, n_splits), start=1):
        train_mask = df[DATE_COL] < train_end
        val_mask = (df[DATE_COL] >= train_end) & (df[DATE_COL] < val_end)

        train_df = df.loc[train_mask, [SKU_COL, TARGET_COL]]
        val_df = df.loc[val_mask, [SKU_COL, TARGET_COL]]

        if train_df.empty or val_df.empty:
            continue

        sku_means = train_df.groupby(SKU_COL)[TARGET_COL].mean()
        global_mean = float(train_df[TARGET_COL].mean())

        preds = val_df[SKU_COL].map(sku_means).fillna(global_mean).values
        metrics = compute_metrics(val_df[TARGET_COL].values, preds)
        scores.append(metrics)

        logger.info(f"baseline fold {fold}/{n_splits} - RMSE: {metrics['rmse']:.2f} | MAPE: {metrics['mape']:.2f}%")

    if not scores:
        raise RuntimeError("No valid folds generated for baseline model.")

    return {k: float(np.mean([row[k] for row in scores])) for k in scores[0]}


def benchmark_models(df: pd.DataFrame, feature_cols: list[str], n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Run side-by-side walk-forward benchmark for all supported models."""
    candidates: list[tuple[str, dict[str, Any]]] = [
        ("linear", {}),
        ("random_forest", {"n_estimators": 300, "max_depth": 16}),
        ("xgboost", {}),
        ("lightgbm", LGBM_PARAMS.copy()),
        ("catboost", {}),
    ]

    rows: list[dict[str, Any]] = [{"model": "baseline_historical_mean", **baseline_historical_mean_cv(df, n_splits)}]

    for name, params in candidates:
        try:
            metrics = walk_forward_cv_model(df, feature_cols, name, params, n_splits=n_splits)
            rows.append({"model": name, **metrics})
        except Exception as exc:
            logger.warning(f"Skipping benchmark for {name}: {exc}")

    benchmark_df = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    out_path = REPORTS_DIR / "model_benchmark.csv"
    benchmark_df.to_csv(out_path, index=False)
    logger.info(f"Model benchmark saved to {out_path}")
    return benchmark_df


def optimise_hyperparams(df: pd.DataFrame, feature_cols: list[str], n_trials: int = 50) -> dict[str, Any]:
    """Tune LightGBM with Optuna using walk-forward CV score (RMSE)."""
    if n_trials <= 0:
        logger.info("Optuna disabled (n_trials <= 0). Using default LightGBM params.")
        return LGBM_PARAMS.copy()

    if optuna is None:
        logger.warning("optuna is not installed. Falling back to default LightGBM params.")
        return LGBM_PARAMS.copy()

    if lgb is None:
        raise RuntimeError("lightgbm is required for optimisation and final training.")

    logger.info(f"Starting Optuna optimisation ({n_trials} trials)")

    def objective(trial: Any) -> float:
        params = {
            **LGBM_PARAMS,
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.1, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
            "n_estimators": trial.suggest_int("n_estimators", 150, 1200),
        }
        cv_scores = walk_forward_cv_model(df, feature_cols, "lightgbm", params, n_splits=3)
        return cv_scores["rmse"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = {**LGBM_PARAMS, **study.best_params}
    logger.info(f"Optuna best RMSE: {study.best_value:.2f}")
    return best


def train_final_model(df: pd.DataFrame, feature_cols: list[str], params: dict[str, Any]):
    """Train final LightGBM model on all available training data."""
    if lgb is None:
        raise RuntimeError("lightgbm is required for final model training.")

    X = df[feature_cols]
    y = df[TARGET_COL]

    fit_params = params.copy()
    fit_params.pop("early_stopping_rounds", None)

    model = lgb.LGBMRegressor(**fit_params)
    model.fit(X, y, callbacks=[lgb.log_evaluation(period=-1)])
    return model


def compute_shap_values(model, X_sample: pd.DataFrame, save_path: Path | None = None) -> None:
    """Generate SHAP summary artifact when dependency is available."""
    if shap is None:
        logger.warning("shap is not installed. Skipping SHAP artifact.")
        return

    try:
        plt = importlib.import_module("matplotlib.pyplot")

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        shap.summary_plot(shap_values, X_sample, show=False)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"SHAP summary saved to {save_path}")
        plt.close()
    except Exception as exc:
        logger.warning(f"Failed to generate SHAP artifact: {exc}")


def run_experiment(
    df: pd.DataFrame,
    n_trials: int = 50,
    register_model: bool = True,
    enable_mlflow: bool = True,
    run_benchmark: bool = True,
) -> tuple[Any, dict[str, float]]:
    """
    Full training pipeline.

    Returns
    -------
    (trained_model, cv_metrics)
    """
    feature_cols = get_feature_cols(df)
    logger.info(f"Training with {len(feature_cols)} engineered features")

    benchmark_df = None
    if run_benchmark:
        benchmark_df = benchmark_models(df, feature_cols, n_splits=N_SPLITS)

    best_params = optimise_hyperparams(df, feature_cols, n_trials=n_trials)
    cv_metrics = walk_forward_cv_model(df, feature_cols, "lightgbm", best_params, n_splits=N_SPLITS)
    conformal_alpha = 0.1
    conformal_q = compute_conformal_quantile(
        df,
        feature_cols,
        "lightgbm",
        best_params,
        alpha=conformal_alpha,
        n_splits=N_SPLITS,
    )

    model = train_final_model(df, feature_cols, best_params)

    model_path = MODELS_DIR / "lgbm_demand_forecast.pkl"
    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "residual_std": cv_metrics["rmse"],
        "cv_metrics": cv_metrics,
        "conformal_alpha": conformal_alpha,
        "conformal_quantile": conformal_q,
    }
    joblib.dump(bundle, model_path)
    logger.info(f"Model bundle saved to {model_path}")

    shap_path = MODELS_DIR / "shap_summary.png"
    sample = df[feature_cols].sample(min(500, len(df)), random_state=RANDOM_STATE)
    compute_shap_values(model, sample, save_path=shap_path)

    if enable_mlflow:
        if mlflow is None:
            logger.warning("MLflow requested but package not installed. Skipping MLflow logging.")
        else:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment(MLFLOW_EXPERIMENT)
            with mlflow.start_run() as run:
                mlflow.log_params(best_params)
                mlflow.log_metrics(cv_metrics)
                mlflow.log_artifact(str(model_path))

                if benchmark_df is not None:
                    benchmark_path = REPORTS_DIR / "model_benchmark.csv"
                    mlflow.log_artifact(str(benchmark_path))

                if shap_path.exists():
                    mlflow.log_artifact(str(shap_path))

                if register_model and mlflow_lightgbm is not None:
                    mlflow_lightgbm.log_model(
                        lgb_model=model,
                        artifact_path="model",
                        registered_model_name="demand-forecast-lgbm",
                    )
                elif register_model:
                    logger.warning("mlflow.lightgbm is not available. Skipping model registry step.")

                logger.info(f"MLflow run id: {run.info.run_id}")

    return model, cv_metrics
