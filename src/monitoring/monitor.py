"""
src/monitoring/monitor.py — Model monitoring: data drift detection and MAPE alerting.

Uses Evidently AI for drift reports and sends e-mail alerts when MAPE > threshold.
"""

import smtplib
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from email.mime.text import MIMEText
from loguru import logger

from src.config import MAPE_THRESHOLD, DRIFT_REPORT_DIR, TARGET_COL


# ── Drift detection ───────────────────────────────────────────────────────────

def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df:   pd.DataFrame,
    report_name:  str = "drift_report",
) -> Path:
    """
    Generate an Evidently data drift HTML report.

    Parameters
    ----------
    reference_df : Training data (baseline)
    current_df   : Recent production data
    report_name  : Output filename (without extension)

    Returns
    -------
    Path to the generated HTML report.
    """
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, RegressionPreset

        report = Report(metrics=[DataDriftPreset(), RegressionPreset()])
        report.run(reference_data=reference_df, current_data=current_df)

        output_path = DRIFT_REPORT_DIR / f"{report_name}_{datetime.now():%Y%m%d_%H%M}.html"
        report.save_html(str(output_path))
        logger.info(f"Drift report saved: {output_path}")
        return output_path

    except ImportError:
        logger.warning("Evidently not installed. Skipping drift report.")
        return None


# ── MAPE monitoring ───────────────────────────────────────────────────────────

def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def check_mape_alert(
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    threshold: float = MAPE_THRESHOLD,
) -> tuple[bool, float]:
    """Return (alert_triggered, mape_value)."""
    mape      = compute_mape(y_true, y_pred)
    triggered = mape > threshold
    if triggered:
        logger.warning(f"⚠️  MAPE alert! {mape:.2f}% > {threshold}% threshold")
    else:
        logger.info(f"MAPE OK: {mape:.2f}% (threshold: {threshold}%)")
    return triggered, mape


# ── E-mail alert ──────────────────────────────────────────────────────────────

def send_alert_email(
    mape:          float,
    smtp_host:     str,
    smtp_port:     int,
    sender:        str,
    recipient:     str,
    password:      str,
    threshold:     float = MAPE_THRESHOLD,
) -> bool:
    """Send e-mail when MAPE exceeds threshold."""
    subject = f"[ALERT] Demand Forecast MAPE {mape:.1f}% > {threshold}% threshold"
    body    = (
        f"The monthly MAPE for the demand forecast model has reached {mape:.2f}%,\n"
        f"exceeding the defined threshold of {threshold}%.\n\n"
        f"Please review the Streamlit dashboard and Evidently drift reports.\n\n"
        f"Generated at: {datetime.now():%Y-%m-%d %H:%M}"
    )
    msg             = MIMEText(body)
    msg["Subject"]  = subject
    msg["From"]     = sender
    msg["To"]       = recipient

    try:
        with smtplib.SMTP_SSL(smtp_host, smtp_port) as server:
            server.login(sender, password)
            server.sendmail(sender, recipient, msg.as_string())
        logger.info(f"Alert e-mail sent to {recipient}")
        return True
    except Exception as exc:
        logger.error(f"Failed to send alert e-mail: {exc}")
        return False


# ── Prediction logger ─────────────────────────────────────────────────────────

class PredictionLogger:
    """Log predictions to a JSONL file for monitoring."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        sku_id:     str,
        prediction: float,
        actual:     float | None = None,
        features:   dict | None  = None,
    ) -> None:
        record = {
            "timestamp":  datetime.now().isoformat(),
            "sku_id":     sku_id,
            "prediction": prediction,
            "actual":     actual,
            "features":   features or {},
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def load(self) -> pd.DataFrame:
        if not self.log_path.exists():
            return pd.DataFrame()
        records = [json.loads(line) for line in open(self.log_path)]
        return pd.DataFrame(records)
