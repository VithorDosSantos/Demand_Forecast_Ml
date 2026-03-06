"""
src/features/engineering.py — Feature engineering for demand forecasting.

Creates 40+ features:
  - Lag features (1, 4, 8, 12 weeks)
  - Rolling statistics (mean, std)
  - Calendar features (week, month, holidays, day of week)
  - Promotion interactions
  - Weather features
"""

import pandas as pd
import numpy as np
from loguru import logger

from src.config import DATE_COL, SKU_COL, TARGET_COL, LAG_WEEKS, ROLLING_WINDOWS

# Brazilian national holidays (simplified)
BR_HOLIDAYS = pd.to_datetime([
    "2023-01-01", "2023-04-07", "2023-04-21", "2023-05-01",
    "2023-06-08", "2023-09-07", "2023-10-12", "2023-11-02",
    "2023-11-15", "2023-12-25",
    "2024-01-01",
])


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag features per SKU to capture autocorrelation."""
    for lag in LAG_WEEKS:
        col = f"lag_{lag}w"
        df[col] = df.groupby(SKU_COL)[TARGET_COL].shift(lag)
        logger.debug(f"Added {col}")
    return df


def add_rolling_features(df: pd.DataFrame, adaptive_lags: list[int] | None = None) -> pd.DataFrame:
    """Rolling mean and std per SKU."""
    windows = [w for w in ROLLING_WINDOWS if (adaptive_lags is None or w < max(adaptive_lags) if adaptive_lags else True)]
    windows = windows if windows else [1]
    
    for window in windows:
        grp = df.groupby(SKU_COL)[TARGET_COL]
        df[f"rolling_mean_{window}w"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).mean()
        )
        df[f"rolling_std_{window}w"] = grp.transform(
            lambda x: x.shift(1).rolling(window, min_periods=1).std()
        )
        logger.debug(f"Added rolling features for window={window}w")
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar-based features."""
    dt = df[DATE_COL]
    df["week_of_year"]  = dt.dt.isocalendar().week.astype(int)
    df["month"]         = dt.dt.month
    df["quarter"]       = dt.dt.quarter
    df["day_of_week"]   = dt.dt.dayofweek
    df["is_month_start"] = dt.dt.is_month_start.astype(int)
    df["is_month_end"]   = dt.dt.is_month_end.astype(int)
    df["is_holiday"]     = dt.isin(BR_HOLIDAYS).astype(int)

    # Cyclic encoding (prevents ordinal leakage)
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    logger.debug("Added calendar features")
    return df


def add_promotion_features(df: pd.DataFrame) -> pd.DataFrame:
    """Promotion-related features and interactions."""
    if "is_promotion" not in df.columns:
        return df

    df["promo_x_discount"] = df["is_promotion"] * df.get("discount_pct", 0)
    df["lag1_promo"]       = df.groupby(SKU_COL)["is_promotion"].shift(1).fillna(0)
    if "discount_pct" in df.columns:
        df["lag1_discount"] = df.groupby(SKU_COL)["discount_pct"].shift(1).fillna(0)
    else:
        df["lag1_discount"] = 0.0
    logger.debug("Added promotion features")
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """Weather-based features."""
    if "temp_mean" not in df.columns:
        return df

    df["temp_lag1w"]   = df.groupby(SKU_COL)["temp_mean"].shift(1)
    df["temp_rolling4"] = df.groupby(SKU_COL)["temp_mean"].transform(
        lambda x: x.shift(1).rolling(4, min_periods=1).mean()
    )
    logger.debug("Added weather features")
    return df


def build_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Parameters
    ----------
    df       : Raw merged DataFrame (output of ingestion.build_raw_dataset)
    drop_na  : Drop rows with NaN introduced by lags (recommended for training)

    Returns
    -------
    DataFrame with all features ready for modelling.
    """
    logger.info("Starting feature engineering…")
    df = df.copy()
    
    # Detect dataset size and adjust lags accordingly
    n_weeks = df[DATE_COL].nunique()
    max_lag = max(LAG_WEEKS) if LAG_WEEKS else 1
    
    if n_weeks <= max_lag:
        # Small dataset: reduce lags to fit data size
        adaptive_lags = [w for w in LAG_WEEKS if w < n_weeks]
        adaptive_lags = adaptive_lags if adaptive_lags else [1]
        logger.warning(f"Small dataset detected ({n_weeks} weeks) — using lags {adaptive_lags} instead of {LAG_WEEKS}")
    else:
        adaptive_lags = LAG_WEEKS
    
    # Create lags with adaptive window
    for lag in adaptive_lags:
        df = _add_single_lag(df, lag)
    
    df = add_rolling_features(df, adaptive_lags)
    df = add_calendar_features(df)
    df = add_promotion_features(df)
    df = add_weather_features(df)

    if drop_na:
        before = len(df)
        # Use the actual max lag (might be reduced)
        max_used_lag = max(adaptive_lags) if adaptive_lags else 1
        lag_col = f"lag_{max_used_lag}w"
        if lag_col in df.columns:
            df.dropna(subset=[lag_col], inplace=True)
        logger.info(f"Dropped {before - len(df)} rows with NaN lags — {len(df):,} rows remaining")

    logger.info(f"Feature engineering complete — {df.shape[1]} columns")
    return df


def _add_single_lag(df: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Add single lag feature for a specific window size."""
    df[f"lag_{lag}w"] = df.groupby(SKU_COL)["demand"].shift(lag)
    logger.debug(f"Added lag_{lag}w")
    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return feature columns (exclude target, date, sku)."""
    exclude = {TARGET_COL, DATE_COL, SKU_COL}
    return [c for c in df.columns if c not in exclude]
