"""Unit and integration tests for 250-ward spatial IDW AQI forecasting."""
from __future__ import annotations

import pandas as pd
import pytest
from src.data.sample import sample_station_hourly, sample_stations, sample_wards
from src.features.forecast_features import (
    ForecastPreprocessor,
    add_temporal_and_lag_features,
    chronological_split,
    prepare_station_hourly,
)
from src.models.bilstm import BiLSTMTrainConfig, load_bilstm_bundle, train_bilstm
from src.models.hybrid_predictor import HybridPredictor
from src.models.lgbm import LightGBMTrainConfig, load_lgbm_bundle, train_lgbm_suite
from src.models.ward_forecaster import (
    build_ward_detail_from_grid,
    load_ward_registry,
    predict_all_250_wards,
    resolve_ward,
)


def test_ward_registry_loads_all_250_delhi_wards():
    reg = load_ward_registry()
    assert len(reg) == 250
    assert reg["ward"].nunique() == 250
    assert (reg["ward_name"].astype(str).str.len() > 0).all()
    assert reg["lat"].between(28.3, 29.0).all()
    assert reg["lon"].between(76.7, 77.5).all()

    by_id = resolve_ward(reg, ward="206")
    assert by_id["ward"] == "206"
    by_name = resolve_ward(reg, ward_name=by_id["ward_name"])
    assert by_name["ward"] == "206"

    with pytest.raises(ValueError):
        resolve_ward(reg, ward="99999")


def test_predict_all_250_wards_and_detail_extraction(tmp_path):
    wards = sample_wards(n=4, seed=7)
    stations = sample_stations(wards, n=3, seed=7)
    end_ts = pd.Timestamp("2025-11-01") + pd.Timedelta(days=20) - pd.Timedelta(hours=1)
    raw_st = sample_station_hourly(stations, "2025-11-01 00:00", str(end_ts), seed=11)

    inputs, raw_targets = prepare_station_hourly(raw_st)
    feat = add_temporal_and_lag_features(inputs)
    train_df, _val_df, _test_df, split = chronological_split(feat, val_fraction=0.2, test_fraction=0.2)

    prep = ForecastPreprocessor()
    prep.fit(train_df, raw_targets[raw_targets["ts"] < pd.Timestamp(split["val_start"])])

    fdir = tmp_path / "forecast"
    rdir = tmp_path / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    train_bilstm(
        feat,
        raw_targets,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=fdir / "bilstm",
        report_path=rdir / "bilstm_evaluation.json",
        config=BiLSTMTrainConfig(max_epochs=2, batch_size=32, patience=2),
    )
    train_lgbm_suite(
        feat,
        raw_targets,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=fdir / "lgbm",
        report_path=rdir / "lgbm_evaluation.json",
        config=LightGBMTrainConfig(n_estimators=20, early_stopping_rounds=10, min_child_samples=5, quantile_estimators=15),
    )
    feat.to_parquet(fdir / "features_hourly.parquet", index=False)

    meta_csv = tmp_path / "stations_meta.csv"
    pd.DataFrame({
        "station_id": stations["station_id"],
        "station_name": [f"Station {i}" for i in range(len(stations))],
        "lat": stations["lat"],
        "lon": stations["lon"],
    }).to_csv(meta_csv, index=False)

    predictor = HybridPredictor(
        load_bilstm_bundle(fdir / "bilstm"),
        load_lgbm_bundle(fdir / "lgbm"),
        meta_csv=meta_csv,
        forecast_dir=fdir,
    )

    grid = predict_all_250_wards(predictor, prefer_live=False)
    assert grid["ward_count"] == 250
    assert grid["station_count"] == len(stations)
    assert len(grid["wards"]) == 250

    sample_row = grid["wards"][0]
    for h_key in ("6h", "24h", "48h", "72h"):
        assert sample_row[h_key]["aqi"] >= 0
        assert sample_row[h_key]["pm25"] >= 0
        assert sample_row[h_key]["pm10"] >= 0
    assert sample_row["nearest_km"] >= 0
    assert len(sample_row["top_contributing_stations"]) >= 1

    detail = build_ward_detail_from_grid(grid, ward="206")
    assert detail["ward"] == "206"
    assert set(detail["horizons"]) == {"6h", "24h", "48h", "72h"}
    assert len(detail["forecasts"]) == 9
    assert len(detail["recent_history"]) == 48
    assert detail["nearest_km"] >= 0
    assert detail["nearest_station_name"]
