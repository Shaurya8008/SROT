"""Tests for Phase 5 LightGBM 12-regressor suite (24h, 48h, 72h)."""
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
from src.models.lgbm import (
    LightGBMTrainConfig,
    load_lgbm_bundle,
    predict_lgbm_station,
    train_lgbm_suite,
)


def test_lgbm_12_regressors_train_save_load_and_predict(tmp_path):
    wards = sample_wards(n=4, seed=7)
    stations = sample_stations(wards, n=2, seed=7)
    end_ts = pd.Timestamp("2025-11-01") + pd.Timedelta(days=20) - pd.Timedelta(hours=1)
    st = sample_station_hourly(stations, "2025-11-01 00:00", str(end_ts), seed=11)
    inputs, raw_targets = prepare_station_hourly(st)
    feat = add_temporal_and_lag_features(inputs)

    train_df, _val_df, _test_df, split = chronological_split(feat, val_fraction=0.2, test_fraction=0.2)
    prep = ForecastPreprocessor()
    prep.fit(train_df, raw_targets[raw_targets["ts"] < pd.Timestamp(split["val_start"])])

    model_dir = tmp_path / "lgbm"
    report_path = tmp_path / "lgbm_eval.json"
    cfg = LightGBMTrainConfig(
        n_estimators=25,
        early_stopping_rounds=10,
        min_child_samples=5,
        train_quantiles=True,
        quantile_estimators=20,
    )
    report = train_lgbm_suite(
        feat,
        raw_targets,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=model_dir,
        report_path=report_path,
        config=cfg,
    )
    assert report["metadata"]["n_models"] == 12
    assert set(report["test"]["by_horizon"]) == {"24h", "48h", "72h"}
    assert set(PRIMARY_DRIVERS) <= set(report["test"]["by_pollutant"])
    assert len(report["feature_importance_top15"]) == 12
    assert report_path.is_file()

    bundle = load_lgbm_bundle(model_dir)
    assert len(bundle.models) == 12
    sid = stations["station_id"].iloc[0]
    preds, quality = predict_lgbm_station(bundle, feat, sid)
    assert list(preds["horizon_hours"]) == [24, 48, 72]
    assert (preds[list(PRIMARY_DRIVERS)].to_numpy() >= 0.0).all()
    assert np.isfinite(preds[list(PRIMARY_DRIVERS)].to_numpy()).all()
    for pol in PRIMARY_DRIVERS:
        assert (preds[f"{pol}_lo"] <= preds[pol]).all()
        assert (preds[pol] <= preds[f"{pol}_hi"]).all()
    assert quality["window_complete"] is True
