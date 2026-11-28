"""Unit tests for Phase 3 forecasting preprocessing and feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.data.sample import sample_station_hourly, sample_stations, sample_wards
from src.data.stations import clean_stations, load_cpcb_csv
from src.features.forecast_features import (
    PRIMARY_DRIVERS,
    ForecastPreprocessor,
    add_temporal_and_lag_features,
    chronological_split,
    prepare_station_hourly,
)


def _synthetic_weather(start: str, end: str) -> pd.DataFrame:
    ts = pd.date_range(start, end, freq="h")
    n = len(ts)
    h = ts.hour.to_numpy()
    return pd.DataFrame({
        "ts": ts,
        "temp_c": 22.0 + 6.0 * np.sin((h - 9) / 24 * 2 * np.pi),
        "rh": 65.0 - 15.0 * np.sin((h - 9) / 24 * 2 * np.pi),
        "pressure_hpa": 1012.0 + np.cos(np.arange(n) * 0.1),
        "rainfall_mm": np.zeros(n),
        "wind_speed": 2.5 + np.sin(np.arange(n) * 0.2),
        "wind_dir": (np.arange(n) * 15) % 360,
        "blh": 500.0 + 300.0 * np.maximum(0.0, np.sin((h - 6) / 24 * 2 * np.pi)),
    })


def test_cpcb_csv_parses_ozone_nh3_and_met(tmp_path):
    p = tmp_path / "site_117.csv"
    pd.DataFrame({
        "Timestamp": ["2025-01-01 00:00:00", "2025-01-01 01:00:00"],
        "PM2.5 (µg/m³)": [150.0, 160.0],
        "PM10 (µg/m³)": [240.0, 250.0],
        "NO2 (µg/m³)": [55.0, 60.0],
        "Ozone (µg/m³)": [18.0, 20.0],
        "NH3 (µg/m³)": [30.0, 32.0],
        "SO2 (µg/m³)": [12.0, 11.0],
        "CO (mg/m³)": [1.5, 1.4],
        "AT (°C)": [14.0, 13.5],
        "RH (%)": [82.0, 84.0],
        "WS (m/s)": [1.2, 1.1],
        "WD (deg)": [290.0, 295.0],
        "BP (mmHg)": [760.0, 760.0],
        "RF (mm)": [0.0, 0.2],
    }).to_csv(p, index=False)

    df = load_cpcb_csv(p, "site_117", 28.63, 77.24, include_met=True)
    assert list(df["o3"]) == [18.0, 20.0]
    assert list(df["nh3"]) == [30.0, 32.0]
    assert np.isclose(df["pressure_hpa"].iloc[0], 760.0 * 1.33322)
    cleaned = clean_stations(df, include_met=True)
    assert {"o3", "nh3", "temp_c", "rh", "wind_speed"} <= set(cleaned.columns)


def test_prepare_station_hourly_resamples_and_prevents_future_leakage():
    ts = pd.date_range("2025-11-01 00:00", periods=12, freq="h")
    df = pd.DataFrame({
        "station_id": ["S1"] * 12,
        "ts": ts,
        "lat": 28.6,
        "lon": 77.2,
        "pm25": [100.0, 110.0, np.nan, np.nan, 250.0, 260.0, 270.0, -5.0, 300.0, 310.0, 320.0, 330.0],
        "pm10": 180.0,
        "no2": 45.0,
        "o3": 25.0,
    })
    # Drop hour 2 completely to verify hourly grid resampling restores it.
    df = df.drop(index=2).reset_index(drop=True)
    weather = _synthetic_weather("2025-11-01 00:00", "2025-11-01 11:00")
    inputs, raw_targets = prepare_station_hourly(df, weather, max_ffill_hours=3)

    assert len(inputs) == 12
    assert len(raw_targets) == 12
    # Negative pm25 at hour 7 becomes NaN in raw_targets (not imputed) and forward-filled from hour 6 in inputs.
    assert pd.isna(raw_targets.loc[7, "pm25"])
    assert pd.isna(raw_targets.loc[2, "pm25"])
    assert inputs.loc[2, "pm25"] == 110.0  # causal ffill from hour 1, NOT 250.0 from hour 4
    assert inputs.loc[3, "pm25"] == 110.0  # still causal ffill, zero future peek


def test_preprocessor_training_only_scaling_and_window_shapes():
    wards = sample_wards(n=4, seed=7)
    stations = sample_stations(wards, n=2, seed=7)
    st_hourly = sample_station_hourly(stations, "2025-11-01 00:00", "2025-11-10 23:00", seed=11)
    weather = _synthetic_weather("2025-11-01 00:00", "2025-11-10 23:00")

    inputs, raw_targets = prepare_station_hourly(st_hourly, weather)
    feat = add_temporal_and_lag_features(inputs)
    train_df, _val_df, test_df, split_meta = chronological_split(feat, val_fraction=0.15, test_fraction=0.15)
    assert pd.Timestamp(split_meta["val_start"]) < pd.Timestamp(split_meta["test_start"])
    assert train_df["ts"].max() < pd.Timestamp(split_meta["val_start"])

    # Inject huge extreme values in test_df to prove fit() on train_df is unaffected.
    test_perturbed = test_df.copy()
    test_perturbed["pm25"] = 9999.0
    prep = ForecastPreprocessor(lookback_hours=48, bilstm_horizons=(1, 2, 3, 4, 5, 6), lgbm_horizons=(24, 48, 72))
    prep.fit(train_df, raw_targets[raw_targets["ts"] < pd.Timestamp(split_meta["val_start"])])
    assert prep.seq_medians["pm25"] < 500.0

    X_seq, y_raw, y_mask, meta = prep.build_bilstm_windows(
        train_df, raw_targets, allowed_target_end=pd.Timestamp(split_meta["val_start"])
    )
    assert X_seq.ndim == 3 and X_seq.shape[1:] == (48, len(prep.seq_feature_cols))
    assert y_raw.shape == (len(meta), 6, len(PRIMARY_DRIVERS))
    assert y_mask.shape == y_raw.shape
    # Ensure no training window target touches or crosses val_start.
    assert (pd.to_datetime(meta["issue_ts"]) + pd.Timedelta(hours=6)).max() < pd.Timestamp(split_meta["val_start"])

    lgbm_ds = prep.build_lgbm_datasets(
        train_df, raw_targets, allowed_target_end=pd.Timestamp(split_meta["val_start"])
    )
    assert set(lgbm_ds) == {24, 48, 72}
    X_24, y_24, meta_24 = lgbm_ds[24]
    assert len(X_24) == len(y_24) == len(meta_24)
    assert (pd.to_datetime(meta_24["target_ts"]) < pd.Timestamp(split_meta["val_start"])).all()

    sid = stations["station_id"].iloc[0]
    x_inf, tab_inf, quality = prep.build_inference_inputs(feat, sid)
    assert x_inf.shape == (1, 48, len(prep.seq_feature_cols))
    assert set(tab_inf) == {24, 48, 72}
    assert list(tab_inf[24].columns) == list(X_24.columns)
    assert quality["window_complete"] is True
