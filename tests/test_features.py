"""
tests/test_features.py — Unit tests for feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from src.features.engineering import (
    add_lag_features, add_rolling_features,
    add_calendar_features, build_features, get_feature_cols,
)
from src.config import SKU_COL, DATE_COL, TARGET_COL, LAG_WEEKS


@pytest.fixture
def sample_df():
    """Minimal synthetic DataFrame for testing."""
    dates = pd.date_range("2022-01-03", periods=30, freq="W-MON")
    df = pd.DataFrame({
        DATE_COL:  list(dates) * 2,
        SKU_COL:   ["SKU-A"] * 30 + ["SKU-B"] * 30,
        TARGET_COL: np.random.default_rng(0).integers(100, 500, 60).astype(float),
    })
    return df.sort_values([SKU_COL, DATE_COL]).reset_index(drop=True)


def test_lag_features_created(sample_df):
    df = add_lag_features(sample_df)
    for lag in LAG_WEEKS:
        assert f"lag_{lag}w" in df.columns


def test_lag_no_data_leakage(sample_df):
    """Lag values must be strictly from the past."""
    df = add_lag_features(sample_df)
    sku_df = df[df[SKU_COL] == "SKU-A"].reset_index(drop=True)
    for lag in LAG_WEEKS:
        col = f"lag_{lag}w"
        for i in range(lag, len(sku_df)):
            expected = sku_df.loc[i - lag, TARGET_COL]
            assert sku_df.loc[i, col] == pytest.approx(expected), \
                f"Data leakage detected in {col} at row {i}"


def test_rolling_features_created(sample_df):
    df = add_rolling_features(sample_df)
    assert "rolling_mean_4w" in df.columns
    assert "rolling_std_4w" in df.columns


def test_calendar_features(sample_df):
    df = add_calendar_features(sample_df)
    for col in ["week_of_year", "month", "quarter", "week_sin", "week_cos"]:
        assert col in df.columns
    assert df["month"].between(1, 12).all()


def test_build_features_drops_nan(sample_df):
    df = build_features(sample_df, drop_na=True)
    max_lag = max(LAG_WEEKS)
    assert df[f"lag_{max_lag}w"].isna().sum() == 0


def test_get_feature_cols_excludes_target(sample_df):
    df = build_features(sample_df, drop_na=True)
    cols = get_feature_cols(df)
    assert TARGET_COL not in cols
    assert DATE_COL   not in cols
    assert SKU_COL    not in cols
    assert len(cols) > 10
