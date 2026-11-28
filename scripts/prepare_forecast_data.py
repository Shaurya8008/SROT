"""Phase 3 CLI: load CPCB 2024-2026 + Open-Meteo meteorology, build leakage-free forecast datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.sample import sample_station_hourly, sample_stations, sample_wards
from src.data.stations import load_cpcb_dir
from src.data.weather import load_or_fetch_weather
from src.features.forecast_features import (
    ForecastPreprocessor,
    add_temporal_and_lag_features,
    chronological_split,
    prepare_station_hourly,
)
from src.utils.config import load_config, resolve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use synthetic sample data instead of CPCB CSVs")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--out-dir", default="data/processed/forecast")
    args = parser.parse_args()

    cfg = load_config()
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.sample:
        wards = sample_wards(n=8, seed=7)
        stations_meta = sample_stations(wards, n=4, seed=7)
        stations_df = sample_station_hourly(stations_meta, "2025-10-01 00:00", "2025-12-31 23:00", seed=11)
        weather_df = None
    else:
        cpcb_dir = resolve(cfg["stations"]["cpcb_dir"])
        meta_csv = resolve(cfg["stations"]["meta_csv"])
        stations_df = load_cpcb_dir(cpcb_dir, meta_csv, include_met=True)
        weather_cache = resolve(cfg["paths"]["processed"]) / "weather_hourly.parquet"
        weather_df = load_or_fetch_weather(
            str(pd.to_datetime(stations_df["ts"]).min().date()),
            str(pd.to_datetime(stations_df["ts"]).max().date()),
            cache_path=weather_cache,
        )

    inputs_df, raw_targets_df = prepare_station_hourly(stations_df, weather_df, max_ffill_hours=3)
    feat_df = add_temporal_and_lag_features(inputs_df)
    train_df, val_df, test_df, split_meta = chronological_split(
        feat_df, val_fraction=args.val_fraction, test_fraction=args.test_fraction
    )

    val_cutoff = pd.Timestamp(split_meta["val_start"])
    train_targets = raw_targets_df[pd.to_datetime(raw_targets_df["ts"]) < val_cutoff].copy()
    prep = ForecastPreprocessor()
    prep.fit(train_df, train_targets)
    prep.save(out_dir / "artifacts")

    feat_df.to_parquet(out_dir / "features_hourly.parquet", index=False)
    raw_targets_df.to_parquet(out_dir / "raw_targets_hourly.parquet", index=False)
    summary = {
        "total_rows": len(feat_df),
        "stations": int(feat_df["station_id"].nunique()),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "split": split_meta,
        "n_seq_features": len(prep.seq_feature_cols),
        "n_tab_features": len(prep.tab_feature_cols),
    }
    (out_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
