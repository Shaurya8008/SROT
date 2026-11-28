"""Integration tests for Phase 8 backend forecast API endpoints."""
from __future__ import annotations

import json
from http.server import ThreadingHTTPServer
from threading import Thread

import pandas as pd
import requests
from app.municipal_api import Handler
from src.data.sample import sample_station_hourly, sample_stations, sample_wards
from src.features.forecast_features import (
    PRIMARY_DRIVERS,
    ForecastPreprocessor,
    add_temporal_and_lag_features,
    chronological_split,
    prepare_station_hourly,
)
from src.models.bilstm import BiLSTMTrainConfig, load_bilstm_bundle, train_bilstm
from src.models.hybrid_predictor import HybridPredictor
from src.models.lgbm import LightGBMTrainConfig, load_lgbm_bundle, train_lgbm_suite


def _build_test_predictor_and_reports(tmp_path):
    wards = sample_wards(n=4, seed=7)
    stations = sample_stations(wards, n=2, seed=7)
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

    bilstm_report = train_bilstm(
        feat,
        raw_targets,
        prep,
        val_start=split["val_start"],
        test_start=split["test_start"],
        output_dir=fdir / "bilstm",
        report_path=rdir / "bilstm_evaluation.json",
        config=BiLSTMTrainConfig(max_epochs=2, batch_size=32, patience=2),
    )
    lgbm_report = train_lgbm_suite(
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
        "station_name": ["Test Station Alpha", "Test Station Beta"][: len(stations)],
        "lat": stations["lat"],
        "lon": stations["lon"],
    }).to_csv(meta_csv, index=False)

    predictor = HybridPredictor(
        load_bilstm_bundle(fdir / "bilstm"),
        load_lgbm_bundle(fdir / "lgbm"),
        meta_csv=meta_csv,
        forecast_dir=fdir,
    )
    return predictor, rdir, str(stations["station_id"].iloc[0]), bilstm_report, lgbm_report


def test_forecast_api_endpoints_serve_predictions_and_performance(tmp_path):
    test_predictor, rdir, sid, _br, _lr = _build_test_predictor_and_reports(tmp_path)

    class ForecastHandler(Handler):
        db_path = tmp_path / "municipal.sqlite3"
        predictor = test_predictor
        reports_dir = rdir

    server = ThreadingHTTPServer(("127.0.0.1", 0), ForecastHandler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"

    try:
        health = requests.get(f"{base}/health", timeout=5)
        assert health.status_code == 200

        for horizon, expected_family in ((6, "BiLSTM"), (24, "LightGBM"), (48, "LightGBM"), (72, "LightGBM")):
            resp = requests.get(
                f"{base}/api/forecast/{horizon}h",
                params={"station_id": sid, "prefer_live": "false"},
                timeout=10,
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["station_id"] == sid
            assert data["forecast_horizon_hours"] == horizon
            assert data["model_family"] == expected_family
            assert set(PRIMARY_DRIVERS) <= set(data["predicted_concentrations"])
            assert data["predicted_aqi"] is not None
            assert data["aqi_category"] in {"Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"}
            assert data["is_forecast"] is True
            assert data["is_official_daily_aqi"] is False
            assert data["data_quality"]["status"] == "ok"
            if expected_family == "LightGBM":
                assert data["prediction_interval"] is not None
            else:
                assert "hourly_trajectory_1_to_6h" in data
                assert len(data["hourly_trajectory_1_to_6h"]) == 6

        all_resp = requests.get(
            f"{base}/api/forecast/all",
            params={"location": "Test Station Alpha", "prefer_live": "false"},
            timeout=10,
        )
        assert all_resp.status_code == 200
        all_data = all_resp.json()
        assert set(all_data["horizons"]) == {"6h", "24h", "48h", "72h"}
        assert len(all_data["forecasts"]) == 9
        assert len(all_data["recent_history"]) == 48

        perf_resp = requests.get(f"{base}/api/forecast/model-performance", timeout=5)
        assert perf_resp.status_code == 200
        perf_data = perf_resp.json()
        assert set(perf_data["models"]) == {"bilstm", "lightgbm"}
        assert perf_data["models"]["bilstm"]["test"]["by_horizon"]["6h"]["overall"]["mae"] >= 0

        wards_resp = requests.get(f"{base}/api/forecast/wards", params={"prefer_live": "false"}, timeout=20)
        assert wards_resp.status_code == 200
        wards_data = wards_resp.json()
        assert wards_data["ward_count"] == 250
        assert len(wards_data["wards"]) == 250

        ward_all_resp = requests.get(
            f"{base}/api/forecast/all",
            params={"ward": "206", "prefer_live": "false"},
            timeout=20,
        )
        assert ward_all_resp.status_code == 200
        ward_all = ward_all_resp.json()
        assert ward_all["ward"] == "206"
        assert set(ward_all["horizons"]) == {"6h", "24h", "48h", "72h"}
        assert ward_all["nearest_km"] >= 0

        ward_24_resp = requests.get(
            f"{base}/api/forecast/24h",
            params={"ward": "206", "prefer_live": "false"},
            timeout=20,
        )
        assert ward_24_resp.status_code == 200
        ward_24 = ward_24_resp.json()
        assert ward_24["ward"] == "206"
        assert ward_24["forecast_horizon_hours"] == 24

        # Ensure existing municipal auth still rejects unauthenticated /alerts requests
        assert requests.get(f"{base}/alerts", timeout=5).status_code == 401
        assert requests.get(f"{base}/api/forecast/invalid", timeout=5).status_code == 404
        assert requests.get(f"{base}/api/forecast/6h", params={"lat": "bad"}, timeout=5).status_code == 400
        assert requests.get(f"{base}/api/forecast/6h", params={"ward": "9999", "prefer_live": "false"}, timeout=10).status_code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_model_performance_returns_503_when_reports_missing(tmp_path):
    class MissingReportsHandler(Handler):
        db_path = tmp_path / "municipal.sqlite3"
        reports_dir = tmp_path / "missing_reports"

    server = ThreadingHTTPServer(("127.0.0.1", 0), MissingReportsHandler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        resp = requests.get(f"{base}/api/forecast/model-performance", timeout=5)
        assert resp.status_code == 503
        assert "error" in json.loads(resp.text)
    finally:
        server.shutdown()
        server.server_close()
