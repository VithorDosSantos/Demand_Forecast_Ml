"""
src/monitoring/dashboard.py — Streamlit dashboard for supply chain team.

Run with: streamlit run src/monitoring/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import TARGET_COL, SKU_COL, DATE_COL, MAPE_THRESHOLD
from src.data.ingestion import build_raw_dataset
from src.features.engineering import build_features, get_feature_cols
from src.models.predict import load_model, predict

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Demand Forecast Dashboard",
    page_icon="📦",
    layout="wide",
)

st.title("📦 Demand Forecast — Supply Chain Dashboard")
st.caption("Powered by LightGBM · MLflow · Evidently AI")

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def get_data():
    raw = build_raw_dataset()
    df  = build_features(raw)
    return df

@st.cache_resource
def get_bundle():
    try:
        return load_model()
    except FileNotFoundError:
        return None

df     = get_data()
bundle = get_bundle()

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.header("Filters")
skus = sorted(df[SKU_COL].unique())
selected_skus = st.sidebar.multiselect("SKU", skus, default=skus[:5])

date_min = df[DATE_COL].min().date()
date_max = df[DATE_COL].max().date()
date_range = st.sidebar.date_input("Date range", value=(date_min, date_max))

filtered = df[
    df[SKU_COL].isin(selected_skus) &
    (df[DATE_COL].dt.date >= date_range[0]) &
    (df[DATE_COL].dt.date <= date_range[1])
]

# ── KPI cards ─────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

if bundle:
    feature_cols = get_feature_cols(filtered)
    preds        = predict(filtered, bundle=bundle)
    y_true = filtered[TARGET_COL].values
    y_pred = preds["prediction"].values
    mask   = y_true != 0
    mape   = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    rmse   = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae    = float(np.mean(np.abs(y_true - y_pred)))
else:
    mape = rmse = mae = float("nan")

col1.metric("MAPE",   f"{mape:.1f}%",  delta=f"Threshold: {MAPE_THRESHOLD}%",
            delta_color="inverse" if mape > MAPE_THRESHOLD else "normal")
col2.metric("RMSE",   f"R$ {rmse:,.0f}")
col3.metric("MAE",    f"R$ {mae:,.0f}")
col4.metric("SKUs",   len(selected_skus))

st.divider()

# ── Forecast vs Actual chart ──────────────────────────────────────────────────
st.subheader("📈 Forecast vs Actual")

if bundle and len(selected_skus) == 1:
    sku_df   = filtered[filtered[SKU_COL] == selected_skus[0]].copy()
    sku_pred = predict(sku_df, bundle=bundle)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sku_df[DATE_COL], sku_df[TARGET_COL], label="Actual",     color="#2196F3", linewidth=2)
    ax.plot(sku_df[DATE_COL], sku_pred["prediction"], label="Forecast", color="#FF5722", linewidth=2, linestyle="--")
    ax.fill_between(sku_df[DATE_COL], sku_pred["ci_lower"], sku_pred["ci_upper"],
                    alpha=0.2, color="#FF5722", label="90% CI")
    ax.set_xlabel("Date"); ax.set_ylabel("Demand (units)")
    ax.set_title(f"SKU: {selected_skus[0]}")
    ax.legend(); ax.grid(alpha=0.3)
    st.pyplot(fig)
elif len(selected_skus) > 1:
    st.info("Select a single SKU to see the forecast vs actual chart.")
else:
    st.warning("No model loaded. Run training first.")

# ── Feature importance ────────────────────────────────────────────────────────
st.subheader("🔍 Feature Importance (Top 15)")
if bundle:
    model        = bundle["model"]
    feature_cols = bundle["feature_cols"]
    importances  = pd.Series(model.feature_importances_, index=feature_cols).nlargest(15)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    importances.sort_values().plot.barh(ax=ax2, color="#4CAF50")
    ax2.set_xlabel("Importance"); ax2.set_title("LightGBM Feature Importance")
    ax2.grid(axis="x", alpha=0.3)
    st.pyplot(fig2)

# ── Raw data table ────────────────────────────────────────────────────────────
with st.expander("📋 Raw Data"):
    st.dataframe(filtered[[DATE_COL, SKU_COL, TARGET_COL]].tail(100), use_container_width=True)

st.caption("Last updated: live | Retrain: every Monday 02:00 AM")
