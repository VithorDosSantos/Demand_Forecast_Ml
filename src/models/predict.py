"""
src/models/predict.py — Load model and generate predictions with confidence intervals.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger

from src.config import MODELS_DIR


def load_model(path: Path | None = None) -> dict:
    """Load serialised model bundle (model + feature_cols)."""
    path = path or MODELS_DIR / "lgbm_demand_forecast.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model not found at {path}. Run training first.")
    bundle = joblib.load(path)
    logger.info(f"Model loaded from {path}")
    return bundle


def predict(
    features: pd.DataFrame,
    bundle: dict | None = None,
    alpha: float = 0.1,
) -> pd.DataFrame:
    """
    Generate point predictions and approximate confidence intervals.

    Parameters
    ----------
    features : DataFrame with the same columns used during training
    bundle   : Pre-loaded model bundle (loaded if None)
    alpha    : Significance level for CI (default 0.1 → 90% CI)

    Returns
    -------
    DataFrame with columns: prediction, ci_lower, ci_upper
    """
    if bundle is None:
        bundle = load_model()

    model        = bundle["model"]
    feature_cols = bundle["feature_cols"]

    missing = set(feature_cols) - set(features.columns)
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X    = features[feature_cols]
    pred = np.asarray(model.predict(X), dtype=float).reshape(-1)
    if len(pred) == 1 and len(X) > 1:
        pred = np.repeat(pred, len(X))
    if len(pred) != len(X):
        raise ValueError(f"Model returned {len(pred)} predictions for {len(X)} rows")

    # Use conformal interval if available for the requested alpha.
    conformal_alpha = bundle.get("conformal_alpha")
    conformal_q = bundle.get("conformal_quantile")

    if conformal_alpha is not None and conformal_q is not None and abs(float(conformal_alpha) - alpha) < 1e-9:
        half_width = float(conformal_q)
    else:
        # Fallback to Gaussian approximation when conformal stats are unavailable.
        residual_std = float(bundle.get("residual_std", np.std(pred)))
        if residual_std <= 0:
            residual_std = float(np.std(pred) if len(pred) > 1 else 1.0)
        z_score = 1.645 if alpha == 0.1 else 1.96
        half_width = z_score * residual_std

    result = pd.DataFrame({
        "prediction": pred,
        "ci_lower":   np.maximum(0, pred - half_width),
        "ci_upper":   pred + half_width,
    })
    return result
