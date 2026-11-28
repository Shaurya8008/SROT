"""Distance audit uses only other monitors reporting in the same hour."""

import pandas as pd

from scripts.audit_pm25_coverage import audit


def test_station_holdout_distance_audit():
    rows = pd.DataFrame({
        "station_id": ["A", "B", "C"],
        "ts": pd.to_datetime(["2025-11-01"] * 3),
        "lat": [28.6, 28.61, 28.7],
        "lon": [77.2, 77.2, 77.2],
        "pm25": [100.0, 120.0, 200.0],
    })
    result = audit(rows)
    assert result["station_hours"] == 3
    assert result["stations"] == 3
    assert "0–2 km" in result["distance_to_nearest_other_reporting_monitor"]
