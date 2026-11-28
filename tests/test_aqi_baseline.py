"""The forecast baseline joins only the same station exactly one day later."""

import pandas as pd

from scripts.evaluate_aqi_baseline import evaluate


def test_persistence_uses_exact_next_day_and_held_out_target():
    rows = pd.DataFrame({
        "station_id": ["A", "A", "A", "B"],
        "issue_ts": pd.to_datetime([
            "2026-01-31T06:30:00", "2026-02-01T06:30:00",
            "2026-02-03T06:30:00", "2026-02-01T06:30:00",
        ]),
        "aqi": [200, 250, 300, 400],
        "valid_label": [True] * 4,
    })
    result = evaluate(rows, "2026-02-01")
    assert result["test_station_days"] == 1
    assert result["mae_aqi_points"] == 50
    assert result["stations"] == 1
