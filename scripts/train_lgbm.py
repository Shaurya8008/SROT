"""Phase 5 CLI: train and evaluate the 12 LightGBM regressors (24h, 48h, 72h)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.forecast_features import ForecastPreprocessor
from src.models.lgbm.train import LightGBMTrainConfig, train_lgbm_suite
from src.utils.config import resolve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed/forecast")
    parser.add_argument("--model-dir", default="data/processed/forecast/lgbm")
    parser.add_argument("--report", default="reports/lgbm_evaluation.json")
    parser.add_argument("--no-quantiles", action="store_true")
    args = parser.parse_args()

    data_dir = resolve(args.data_dir)
    model_dir = resolve(args.model_dir)
    report_path = resolve(args.report)

    summary = json.loads((data_dir / "preprocess_summary.json").read_text(encoding="utf-8"))
    split = summary["split"]

    feat_df = pd.read_parquet(data_dir / "features_hourly.parquet")
    raw_targets_df = pd.read_parquet(data_dir / "raw_targets_hourly.parquet")
    prep = ForecastPreprocessor.load(data_dir / "artifacts")

    cfg = LightGBMTrainConfig(train_quantiles=not args.no_quantiles)
    report = train_lgbm_suite(
        feat_df,
        raw_targets_df,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=model_dir,
        report_path=report_path,
        config=cfg,
    )
    print("LightGBM test metrics by horizon:")
    print(json.dumps({h: report["test"]["by_horizon"][h]["overall"] for h in ("24h", "48h", "72h")}, indent=2))


if __name__ == "__main__":
    main()
