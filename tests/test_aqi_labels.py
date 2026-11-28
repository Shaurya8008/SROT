"""Daily AQI labels require a same-hour reported station reading."""

import pandas as pd

from scripts import backfill_aqi_labels as labels


def test_label_rejects_stale_station_reading(monkeypatch):
    monkeypatch.setattr(labels, "fetch_live_aqi", lambda *args, **kwargs: {})
    monkeypatch.setattr(labels, "normalise_live_aqi", lambda payload: pd.DataFrame({
        "station_id": ["fresh", "stale"],
        "ts": pd.to_datetime(["2025-11-01T06:30:00Z", "2025-11-01T05:30:00Z"]).tz_localize(None),
        "aqi": [220, 240],
        "is_reporting": [True, True],
    }))
    rows = labels.collect_day(pd.Timestamp("2025-11-01", tz="Asia/Kolkata"), 12)
    assert rows.valid_label.tolist() == [True, False]
