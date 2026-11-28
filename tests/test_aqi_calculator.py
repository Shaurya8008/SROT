"""Tests for Phase 7 CPCB NAQI calculator and hybrid AQI qualification."""
from __future__ import annotations

import pandas as pd
from src.models.aqi_calculator import (
    aqi_category_and_advisory,
    calculate_aqi_from_concentrations,
    compute_sub_index,
    estimate_forecast_aqi_rows,
)


def test_cpcb_sub_index_exact_breakpoints():
    assert compute_sub_index("pm25", 0.0) == 0
    assert compute_sub_index("pm25", 30.0) == 50
    assert compute_sub_index("pm25", 60.0) == 100
    assert compute_sub_index("pm25", 90.0) == 200
    assert compute_sub_index("pm25", 120.0) == 300
    assert compute_sub_index("pm25", 250.0) == 400
    assert compute_sub_index("pm25", 500.0) == 500  # clamped at 500
    assert compute_sub_index("pm25", -1.0) is None

    assert compute_sub_index("pm10", 100.0) == 100
    assert compute_sub_index("no2", 80.0) == 100
    assert compute_sub_index("o3", 100.0) == 100
    assert compute_sub_index("co", 2.0) == 100


def test_cpcb_distinguishes_rolling_window_from_single_point_proxy():
    concs = {"pm25": 110.0, "pm10": 220.0, "no2": 60.0, "o3": 45.0}
    point_res = calculate_aqi_from_concentrations(concs, is_averaged_windows=False, is_forecast=True)
    assert point_res.is_forecast is True
    assert point_res.is_official_daily_aqi is False
    assert point_res.completeness_status == "partial_point_estimate"
    assert point_res.dominant_pollutant == "PM2.5"
    assert 201 <= point_res.aqi <= 300
    assert point_res.category == "Poor"

    # Full 24h/8h averaged window with complete hours
    full_res = calculate_aqi_from_concentrations(
        concs,
        is_averaged_windows=True,
        is_forecast=False,
        valid_hour_counts={"pm25": 24, "pm10": 24, "no2": 24, "o3": 8},
    )
    assert full_res.is_official_daily_aqi is True
    assert full_res.completeness_status == "official_24h_8h"

    # Missing PM2.5 & PM10 -> partial even with >= 16h of NO2/O3
    no_pm_res = calculate_aqi_from_concentrations(
        {"no2": 90.0, "o3": 60.0, "so2": 20.0},
        is_averaged_windows=True,
        is_forecast=True,
        valid_hour_counts={"no2": 24, "o3": 8, "so2": 24},
    )
    assert no_pm_res.is_official_daily_aqi is False
    assert no_pm_res.completeness_status == "partial_estimate"


def test_estimate_forecast_aqi_rows_with_rolling_history_and_lgbm_intervals():
    issue_ts = pd.Timestamp("2026-09-30 23:00:00")
    hist_times = pd.date_range(issue_ts - pd.Timedelta(hours=23), issue_ts, freq="1h")
    history = pd.DataFrame({
        "ts": hist_times,
        "pm25": 50.0,
        "pm10": 150.0,
        "no2": 30.0,
        "o3": 20.0,
    })

    forecast_rows = [
        {
            "station_id": "site_301",
            "issue_ts": issue_ts.isoformat(),
            "horizon_hours": 1,
            "target_ts": (issue_ts + pd.Timedelta(hours=1)).isoformat(),
            "model": "BiLSTM-v1.0.0",
            "model_family": "BiLSTM",
            "concentrations": {"pm25": 55.0, "pm10": 160.0, "no2": 32.0, "o3": 18.0},
            "intervals": None,
        },
        {
            "station_id": "site_301",
            "issue_ts": issue_ts.isoformat(),
            "horizon_hours": 6,
            "target_ts": (issue_ts + pd.Timedelta(hours=6)).isoformat(),
            "model": "BiLSTM-v1.0.0",
            "model_family": "BiLSTM",
            "concentrations": {"pm25": 62.0, "pm10": 170.0, "no2": 35.0, "o3": 15.0},
            "intervals": None,
        },
        {
            "station_id": "site_301",
            "issue_ts": issue_ts.isoformat(),
            "horizon_hours": 24,
            "target_ts": (issue_ts + pd.Timedelta(hours=24)).isoformat(),
            "model": "LightGBM-v1.0.0",
            "model_family": "LightGBM",
            "concentrations": {"pm25": 65.0, "pm10": 180.0, "no2": 40.0, "o3": 22.0},
            "intervals": {
                "pm25": {"lo": 30.0, "hi": 100.0},
                "pm10": {"lo": 90.0, "hi": 260.0},
                "no2": {"lo": 20.0, "hi": 60.0},
                "o3": {"lo": 10.0, "hi": 40.0},
            },
        },
    ]

    enriched = estimate_forecast_aqi_rows(forecast_rows, history)
    assert enriched[0]["aqi_completeness_status"] == "complete_rolling_forecast"
    assert enriched[0]["is_forecast"] is True
    assert enriched[0]["is_official_daily_aqi"] is False
    assert enriched[2]["aqi_completeness_status"] == "partial_point_estimate"
    assert enriched[2]["aqi_interval"]["lo"] <= enriched[2]["aqi"] <= enriched[2]["aqi_interval"]["hi"]
    cat, advisory = aqi_category_and_advisory(enriched[2]["aqi"])
    assert cat == enriched[2]["aqi_category"] and advisory
