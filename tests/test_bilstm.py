"""Tests for Phase 4 PyTorch BiLSTM architecture, training, serialization, and evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from src.data.sample import sample_station_hourly, sample_stations, sample_wards
from src.features.forecast_features import (
    PRIMARY_DRIVERS,
    ForecastPreprocessor,
    add_temporal_and_lag_features,
    chronological_split,
    prepare_station_hourly,
)
from src.models.bilstm import (
    BiLSTMForecasterNet,
    BiLSTMTrainConfig,
    load_bilstm_bundle,
    predict_bilstm_station,
    train_bilstm,
)


def _sample_forecast_frames(days: int = 16):
    wards = sample_wards(n=4, seed=7)
    stations = sample_stations(wards, n=2, seed=7)
    end_ts = pd.Timestamp("2025-11-01") + pd.Timedelta(days=days) - pd.Timedelta(hours=1)
    st = sample_station_hourly(stations, "2025-11-01 00:00", str(end_ts), seed=11)
    inputs, raw_targets = prepare_station_hourly(st)
    feat = add_temporal_and_lag_features(inputs)
    return feat, raw_targets, stations


def test_bilstm_net_forward_shape():
    net = BiLSTMForecasterNet(input_size=22, hidden_size=64, num_layers=2, dropout=0.2, horizon=6, num_targets=4)
    x = torch.randn(8, 48, 22)
    y = net(x)
    assert y.shape == (8, 6, 4)


def test_bilstm_train_save_load_and_predict(tmp_path):
    feat, raw_targets, stations = _sample_forecast_frames(days=16)
    train_df, _val_df, _test_df, split = chronological_split(feat, val_fraction=0.2, test_fraction=0.2)
    val_cutoff = pd.Timestamp(split["val_start"])
    prep = ForecastPreprocessor()
    prep.fit(train_df, raw_targets[raw_targets["ts"] < val_cutoff])

    model_dir = tmp_path / "bilstm"
    report_path = tmp_path / "bilstm_eval.json"
    cfg = BiLSTMTrainConfig(max_epochs=2, batch_size=32, patience=2)
    report = train_bilstm(
        feat,
        raw_targets,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=model_dir,
        report_path=report_path,
        config=cfg,
    )
    assert report_path.is_file()
    assert (model_dir / "weights.pt").is_file()
    assert "6h" in report["test"]["by_horizon"]
    assert set(PRIMARY_DRIVERS) <= set(report["test"]["by_pollutant"])

    bundle = load_bilstm_bundle(model_dir)
    sid = stations["station_id"].iloc[0]
    preds, quality = predict_bilstm_station(bundle, feat, sid)
    assert len(preds) == 6
    assert list(preds["horizon_hours"]) == [1, 2, 3, 4, 5, 6]
    assert (preds[list(PRIMARY_DRIVERS)].to_numpy() >= 0.0).all()
    assert np.isfinite(preds[list(PRIMARY_DRIVERS)].to_numpy()).all()
    assert quality["window_complete"] is True
