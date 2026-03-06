"""
src/data/ingestion.py — Load and merge data from multiple sources.

Sources:
  1. Sales history (CSV / database)
  2. Promotions calendar (CSV)
  3. Weather data (public API)
"""

import requests
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger

from src.config import RAW_DIR, DATE_COL, SKU_COL


# ── Helpers ────────────────────────────────────────────────────────────────────

def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    return df


# ── 1. Sales history ──────────────────────────────────────────────────────────

def load_sales(path: Path | None = None) -> pd.DataFrame:
    """Load sales history from CSV or generate synthetic data."""
    path = path or RAW_DIR / "sales.csv"

    if not path.exists():
        logger.warning(f"Sales file not found at {path}. Generating synthetic data.")
        return _generate_synthetic_sales()

    logger.info(f"Loading sales data from {path}")
    df = pd.read_csv(path)
    df = _parse_dates(df)
    
    # Rename 'sku' to 'sku_id' if needed (from M5 dataset)
    if "sku" in df.columns and SKU_COL not in df.columns:
        df = df.rename(columns={"sku": SKU_COL})
    
    logger.info(f"Loaded {len(df):,} rows — {df[SKU_COL].nunique()} SKUs, {df[DATE_COL].nunique()} weeks")
    return df


def _generate_synthetic_sales(n_skus: int = 50, n_weeks: int = 78) -> pd.DataFrame:
    """Generate reproducible synthetic sales data for demonstration."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(end="2024-01-01", periods=n_weeks, freq="W-MON")
    skus  = [f"SKU-{i:04d}" for i in range(n_skus)]

    records = []
    for sku in skus:
        base     = rng.integers(50, 500)
        trend    = rng.uniform(-0.5, 1.5)
        for t, date in enumerate(dates):
            seasonal = 1 + 0.3 * np.sin(2 * np.pi * t / 52)
            noise    = rng.normal(0, base * 0.1)
            demand   = max(0, base * seasonal + trend * t + noise)
            records.append({DATE_COL: date, SKU_COL: sku, "demand": round(demand, 2)})

    df = pd.DataFrame(records)
    logger.info(f"Generated synthetic sales: {len(df):,} rows, {n_skus} SKUs, {n_weeks} weeks")
    return df


# ── 2. Promotions ─────────────────────────────────────────────────────────────

def load_promotions(path: Path | None = None) -> pd.DataFrame:
    """Load promotions calendar from CSV or generate synthetic data."""
    path = path or RAW_DIR / "promotions.csv"

    if not path.exists():
        logger.warning("Promotions file not found. Generating synthetic promotions.")
        return _generate_synthetic_promotions()

    logger.info(f"Loading promotions from {path}")
    df = pd.read_csv(path)
    df = _parse_dates(df)
    
    # Rename 'sku' to 'sku_id' if needed (from M5 dataset)
    if "sku" in df.columns and SKU_COL not in df.columns:
        df = df.rename(columns={"sku": SKU_COL})
    
    logger.info(f"Loaded {len(df):,} rows")
    return df


def _generate_synthetic_promotions(n_skus: int = 50, n_weeks: int = 78) -> pd.DataFrame:
    """Generate random promotion flags."""
    rng   = np.random.default_rng(99)
    dates = pd.date_range(end="2024-01-01", periods=n_weeks, freq="W-MON")
    skus  = [f"SKU-{i:04d}" for i in range(n_skus)]

    records = [
        {
            DATE_COL:        date,
            SKU_COL:         sku,
            "is_promotion":  int(rng.random() < 0.15),
            "discount_pct":  round(rng.uniform(5, 40), 1) if rng.random() < 0.15 else 0.0,
        }
        for date in dates
        for sku  in skus
    ]
    return pd.DataFrame(records)


# ── 3. Weather ────────────────────────────────────────────────────────────────

def load_weather(
    lat: float = -23.55,
    lon: float = -46.63,
    start: str = "2022-07-01",
    end:   str = "2024-01-01",
) -> pd.DataFrame:
    """
    Fetch weekly average temperature from Open-Meteo (free, no API key).
    Falls back to synthetic data if the request fails.
    """
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start}&end_date={end}"
        "&daily=temperature_2m_mean&timezone=America%2FSao_Paulo"
    )
    try:
        logger.info("Fetching weather data from Open-Meteo…")
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
        df = pd.DataFrame({"date": payload["daily"]["time"],
                            "temp_mean": payload["daily"]["temperature_2m_mean"]})
        df["date"] = pd.to_datetime(df["date"])
        # Resample to weekly
        df = df.set_index("date").resample("W-MON").mean().reset_index()
        logger.info(f"Weather data loaded: {len(df)} weeks")
        return df
    except Exception as exc:
        logger.warning(f"Weather API failed ({exc}). Using synthetic temperatures.")
        return _generate_synthetic_weather(start, end)


def _generate_synthetic_weather(start: str, end: str) -> pd.DataFrame:
    rng   = np.random.default_rng(7)
    dates = pd.date_range(start=start, end=end, freq="W-MON")
    temps = [20 + 8 * np.sin(2 * np.pi * i / 52) + rng.normal(0, 2)
             for i in range(len(dates))]
    return pd.DataFrame({DATE_COL: dates, "temp_mean": temps})


# ── Merge all sources ─────────────────────────────────────────────────────────

def build_raw_dataset() -> pd.DataFrame:
    """Merge sales, promotions, and weather into a single DataFrame."""
    sales  = load_sales()
    promos = load_promotions()
    weather = load_weather()

    df = sales.merge(promos,   on=[DATE_COL, SKU_COL], how="left")
    df = df.merge(weather,     on=DATE_COL,             how="left")

    df["is_promotion"] = df["is_promotion"].fillna(0).astype(int)
    df["discount_pct"] = df["discount_pct"].fillna(0.0)
    df["temp_mean"]    = df["temp_mean"].fillna(method="ffill")

    df.sort_values([SKU_COL, DATE_COL], inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(f"Raw dataset built: {df.shape}")
    return df
