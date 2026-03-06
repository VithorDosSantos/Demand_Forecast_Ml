"""
scripts/retrain.py — Weekly automated retraining script (triggered via cron).

Cron entry (every Monday at 02:00):
  0 2 * * 1 /usr/bin/python /app/scripts/retrain.py >> /var/log/retrain.log 2>&1
"""

import sys
import joblib
import os
from pathlib import Path
from datetime import datetime
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.ingestion import build_raw_dataset
from src.features.engineering import build_features, get_feature_cols
from src.models.train import optimise_hyperparams, train_final_model, walk_forward_cv_model
from src.config import MODELS_DIR, MAPE_THRESHOLD, N_SPLITS
from src.monitoring.monitor import generate_drift_report, send_alert_email


BACKUP_DIR = MODELS_DIR / "backups"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)


def retrain():
    logger.info(f"[{datetime.now():%Y-%m-%d %H:%M}] Starting weekly retrain…")

    # Load fresh data
    raw = build_raw_dataset()
    df  = build_features(raw)
    feature_cols = get_feature_cols(df)

    # Evaluate candidate model with walk-forward CV
    best_params = optimise_hyperparams(df, feature_cols, n_trials=30)
    cv_metrics  = walk_forward_cv_model(df, feature_cols, "lightgbm", best_params, n_splits=N_SPLITS)

    if cv_metrics["mape"] > MAPE_THRESHOLD * 1.5:
        logger.error(
            f"New model MAPE {cv_metrics['mape']:.2f}% is too high "
            f"(>{MAPE_THRESHOLD * 1.5:.1f}%). Aborting retrain."
        )
        return False

    # Backup current model
    current = MODELS_DIR / "lgbm_demand_forecast.pkl"
    if current.exists():
        backup = BACKUP_DIR / f"lgbm_demand_forecast_{datetime.now():%Y%m%d}.pkl"
        backup.write_bytes(current.read_bytes())
        logger.info(f"Backed up current model to {backup}")

    # Generate drift report using older and most recent windows.
    split_idx = int(len(df) * 0.8)
    reference_df = df.iloc[:split_idx]
    current_df = df.iloc[split_idx:]
    generate_drift_report(reference_df=reference_df, current_df=current_df, report_name="weekly_retrain")

    # Train and save new model
    model      = train_final_model(df, feature_cols, best_params)
    bundle     = {
        "model": model,
        "feature_cols": feature_cols,
        "residual_std": cv_metrics["rmse"],
        "cv_metrics": cv_metrics,
    }
    joblib.dump(bundle, current)

    # Trigger monitoring alert logic using validation MAPE.
    mape_value = float(cv_metrics["mape"])
    alert_triggered = mape_value > MAPE_THRESHOLD

    if alert_triggered:
        smtp_host = os.getenv("ALERT_SMTP_HOST")
        smtp_port = int(os.getenv("ALERT_SMTP_PORT", "465"))
        sender = os.getenv("ALERT_SENDER")
        recipient = os.getenv("ALERT_RECIPIENT")
        password = os.getenv("ALERT_PASSWORD")

        if all([smtp_host, sender, recipient, password]):
            send_alert_email(
                mape=mape_value,
                smtp_host=smtp_host,
                smtp_port=smtp_port,
                sender=sender,
                recipient=recipient,
                password=password,
                threshold=MAPE_THRESHOLD,
            )
        else:
            logger.warning("MAPE alert triggered but SMTP environment variables are not fully configured.")

    logger.info(
        f"Retrain complete — RMSE: {cv_metrics['rmse']:.2f} | "
        f"MAPE: {cv_metrics['mape']:.2f}% | Model saved to {current}"
    )
    return True


if __name__ == "__main__":
    success = retrain()
    sys.exit(0 if success else 1)
