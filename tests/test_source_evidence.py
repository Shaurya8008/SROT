"""Nearby pollutant context uses fresh station data only."""

import pandas as pd

from app.source_evidence import nearest_fresh_pollutant


def test_nearest_fresh_station_skips_stale_and_missing_pollutant():
    rows = pd.DataFrame({
        "station_name": ["Stale nearby", "Fresh unknown", "Fresh reported"],
        "status": ["Delayed", "Fresh", "Fresh"],
        "predominant_pollutant": ["PM2.5", None, "NO2"],
        "lat": [28.6, 28.601, 28.61],
        "lon": [77.2, 77.2, 77.2],
        "aqi": [300, 310, 320],
        "updated": pd.to_datetime(["2026-11-28T06:00:00Z"] * 3),
    })
    selected = nearest_fresh_pollutant(rows, 28.6, 77.2)
    assert selected["station_name"] == "Fresh reported"
    assert selected["predominant_pollutant"] == "NO2"
