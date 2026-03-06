"""
scripts/run_pipeline.py — Full training pipeline entrypoint.

Usage:
  python scripts/run_pipeline.py               # full run (50 trials)
  python scripts/run_pipeline.py --trials 10   # quick run
  python scripts/run_pipeline.py --no-optuna   # use default params
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger
from src.data.ingestion import build_raw_dataset
from src.features.engineering import build_features
from src.models.train import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Demand Forecast Training Pipeline")
    parser.add_argument("--trials",    type=int,  default=50,    help="Optuna trials")
    parser.add_argument("--no-optuna", action="store_true",      help="Skip Optuna, use defaults")
    parser.add_argument("--no-mlflow", action="store_true",      help="Skip MLflow logging")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip baseline/multi-model benchmark")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("  DEMAND FORECAST — TRAINING PIPELINE")
    logger.info("=" * 60)

    # 1. Data
    logger.info("Step 1/3 — Loading and merging data…")
    raw = build_raw_dataset()

    # 2. Features
    logger.info("Step 2/3 — Feature engineering…")
    df = build_features(raw)

    # 3. Train
    logger.info("Step 3/3 — Training model…")
    n_trials = 0 if args.no_optuna else args.trials
    _, metrics = run_experiment(
        df,
        n_trials=n_trials,
        enable_mlflow=not args.no_mlflow,
        run_benchmark=not args.skip_benchmark,
    )

    logger.info("=" * 60)
    logger.info("  TRAINING COMPLETE")
    logger.info(f"  RMSE : {metrics['rmse']:.2f}")
    logger.info(f"  MAE  : {metrics['mae']:.2f}")
    logger.info(f"  R²   : {metrics['r2']:.3f}")
    logger.info(f"  MAPE : {metrics['mape']:.2f}%")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
