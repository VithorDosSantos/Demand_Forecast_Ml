"""
config.py — Centralized project configuration.
"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).resolve().parent.parent
DATA_DIR        = ROOT_DIR / "data"
RAW_DIR         = DATA_DIR / "raw"
PROCESSED_DIR   = DATA_DIR / "processed"
MODELS_DIR      = ROOT_DIR / "models"
REPORTS_DIR     = ROOT_DIR / "reports"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Data ───────────────────────────────────────────────────────────────────────
TARGET_COL      = "demand"
DATE_COL        = "date"
SKU_COL         = "sku_id"
LAG_WEEKS       = [1, 4, 8, 12]
ROLLING_WINDOWS = [4, 8, 12]

# ── Model ──────────────────────────────────────────────────────────────────────
RANDOM_STATE    = 42
N_SPLITS        = 5          # walk-forward CV splits
TEST_SIZE       = 0.15
MAPE_THRESHOLD  = 15.0       # alert threshold (%)

LGBM_PARAMS = {
    "objective":        "regression",
    "metric":           "rmse",
    "learning_rate":    0.05,
    "num_leaves":       63,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "n_estimators":     500,
    "early_stopping_rounds": 50,
    "verbose":          -1,
    "random_state":     RANDOM_STATE,
}

# ── MLflow ─────────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT   = "demand-forecast"

# ── API ────────────────────────────────────────────────────────────────────────
API_HOST        = "0.0.0.0"
API_PORT        = 8000

# ── Monitoring ─────────────────────────────────────────────────────────────────
DRIFT_REPORT_DIR = REPORTS_DIR / "drift"
DRIFT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
