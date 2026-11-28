"""Phase 4 CLI: train and evaluate the 1-6 hour PyTorch BiLSTM forecaster."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.forecast_features import ForecastPreprocessor
from src.models.bilstm.train import BiLSTMTrainConfig, train_bilstm
from src.utils.config import resolve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed/forecast")
    parser.add_argument("--model-dir", default="data/processed/forecast/bilstm")
    parser.add_argument("--report", default="reports/bilstm_evaluation.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--loss", choices=["huber", "mse"], default="huber")
    args = parser.parse_args()

    data_dir = resolve(args.data_dir)
    model_dir = resolve(args.model_dir)
    report_path = resolve(args.report)

    summary = json.loads((data_dir / "preprocess_summary.json").read_text(encoding="utf-8"))
    split = summary["split"]

    feat_df = pd.read_parquet(data_dir / "features_hourly.parquet")
    raw_targets_df = pd.read_parquet(data_dir / "raw_targets_hourly.parquet")
    prep = ForecastPreprocessor.load(data_dir / "artifacts")

    cfg = BiLSTMTrainConfig(
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        train_stride=args.train_stride,
        learning_rate=args.lr,
        loss_type=args.loss,
    )
    report = train_bilstm(
        feat_df,
        raw_targets_df,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=model_dir,
        report_path=report_path,
        config=cfg,
    )
    print("BiLSTM 6h test metrics:")
    print(json.dumps(report["test"].get("by_horizon", {}).get("6h", {}), indent=2))


if __name__ == "__main__":
    main()
