"""Tests for Phase 6 HybridPredictor (BiLSTM 1-6h + LightGBM 24/48/72h)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.data.sample import sample_station_hourly, sample_stations, sample_wards
from src.features.forecast_features import (
    PRIMARY_DRIVERS,
    ForecastPreprocessor,
    add_temporal_and_lag_features,
    chronological_split,
    prepare_station_hourly,
)
from src.models.bilstm import BiLSTMTrainConfig, load_bilstm_bundle, train_bilstm
from src.models.hybrid_predictor import HybridPredictor, resolve_station
from src.models.lgbm import LightGBMTrainConfig, load_lgbm_bundle, train_lgbm_suite


def test_hybrid_predictor_combines_bilstm_and_lgbm_without_negative_values(tmp_path):
    wards = sample_wards(n=4, seed=7)
    stations = sample_stations(wards, n=2, seed=7)
    end_ts = pd.Timestamp("2025-11-01") + pd.Timedelta(days=20) - pd.Timedelta(hours=1)
    raw_st = sample_station_hourly(stations, "2025-11-01 00:00", str(end_ts), seed=11)

    inputs, raw_targets = prepare_station_hourly(raw_st)
    feat = add_temporal_and_lag_features(inputs)
    train_df, _val_df, _test_df, split = chronological_split(feat, val_fraction=0.2, test_fraction=0.2)

    prep = ForecastPreprocessor()
    prep.fit(train_df, raw_targets[raw_targets["ts"] < pd.Timestamp(split["val_start"])])

    bilstm_dir = tmp_path / "bilstm"
    lgbm_dir = tmp_path / "lgbm"
    train_bilstm(
        feat,
        raw_targets,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=bilstm_dir,
        config=BiLSTMTrainConfig(max_epochs=2, batch_size=32, patience=2),
    )
    train_lgbm_suite(
        feat,
        raw_targets,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=lgbm_dir,
        config=LightGBMTrainConfig(n_estimators=20, early_stopping_rounds=10, min_child_samples=5, quantile_estimators=15),
    )

    meta_csv = tmp_path / "stations_meta.csv"
    pd.DataFrame({
        "station_id": stations["station_id"],
        "station_name": [f"Station {i}" for i in range(len(stations))],
        "lat": stations["lat"],
        "lon": stations["lon"],
    }).to_csv(meta_csv, index=False)

    predictor = HybridPredictor(
        load_bilstm_bundle(bilstm_dir),
        load_lgbm_bundle(lgbm_dir),
        meta_csv=meta_csv,
    )

    sid = str(stations["station_id"].iloc[0])
    recent_raw = raw_st[raw_st["station_id"] == sid].tail(72).copy()
    result = predictor.predict(station_id=sid, observations_df=recent_raw, prefer_live=False)

    payload = result.to_dict()
    assert payload["station_id"] == sid
    assert payload["data_source"] == "caller_observations"
    assert payload["data_quality"]["window_complete"] is True
    assert [row["horizon_hours"] for row in payload["forecasts"]] == [1, 2, 3, 4, 5, 6, 24, 48, 72]

    for row in payload["forecasts"]:
        expected_family = "BiLSTM" if row["horizon_hours"] <= 6 else "LightGBM"
        assert row["model_family"] == expected_family
        for pol in PRIMARY_DRIVERS:
            val = row["concentrations"][pol]
            assert np.isfinite(val) and val >= 0.0
        if expected_family == "LightGBM":
            assert row["intervals"] is not None
            for pol in PRIMARY_DRIVERS:
                assert row["intervals"][pol]["lo"] <= row["concentrations"][pol] <= row["intervals"][pol]["hi"]
        else:
            assert row["intervals"] is None

    # Verify station lookup by name & coordinates
    by_name = resolve_station(predictor.station_meta, location="Station 0")
    assert by_name["station_id"] == sid
    by_coord = resolve_station(predictor.station_meta, lat=float(stations["lat"].iloc[0]), lon=float(stations["lon"].iloc[0]))
    assert by_coord["station_id"] == sid
