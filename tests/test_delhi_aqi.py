import pandas as pd

from src.data.delhi_aqi import (
    attach_site_ids,
    delhi_summary,
    format_at,
    normalise_live_aqi,
)

PAYLOAD = {
    "success": True,
    "data": {
        "delhi": {"current_aqi": 225, "category": "Poor", "grap_stage": "Stage I (Poor)"},
        "last_updated": "2026-11-27T07:30:00Z",
        "reporting_stations_count": 2,
        "total_stations_count": 2,
        "legend_counts": {"Poor": 2},
        "stations": [
            {"station_id": "uuid-1", "station_name": "ITO", "latitude": 28.629,
             "longitude": 77.241, "aqi_value": 310.0, "category": "Very Poor",
             "predominant_pollutant": "PM10", "last_reading_time": "2026-11-27T07:30:00Z",
             "is_reporting": True, "wind_speed": 1.5, "wind_direction": 200.0},
            {"station_id": "uuid-2", "station_name": "Unknown Site", "latitude": 28.7,
             "longitude": 77.1, "aqi_value": None, "category": "Not reporting",
             "predominant_pollutant": None, "last_reading_time": None,
             "is_reporting": False, "wind_speed": None, "wind_direction": None},
        ],
    },
}


def test_format_at_uses_ist():
    assert format_at("2025-11-01T12:00") == "2025-11-01T12:00"
    assert format_at("2025-11-01T06:30:00Z") == "2025-11-01T12:00"


def test_normalise_live_aqi():
    df = normalise_live_aqi(PAYLOAD)
    assert len(df) == 2
    assert list(df.columns) == [
        "station_id", "station_name", "ts", "lat", "lon", "aqi", "category",
        "predominant_pollutant", "is_reporting", "wind_speed", "wind_direction",
    ]
    ito = df.iloc[0]
    assert ito["aqi"] == 310.0 and ito["ts"] == pd.Timestamp("2026-11-27 07:30")
    assert df.iloc[1]["ts"] == pd.Timestamp("2026-11-27 07:30")  # falls back to last_updated


def test_attach_site_ids(tmp_path):
    meta = tmp_path / "meta.csv"
    pd.DataFrame({"station_id": ["site_117"], "station_name": ["ITO"],
                  "lat": [28.629], "lon": [77.241]}).to_csv(meta, index=False)
    out = attach_site_ids(normalise_live_aqi(PAYLOAD), meta)
    assert out.loc[0, "site_id"] == "site_117"
    assert out.loc[0, "api_station_id"] == "uuid-1"
    assert pd.isna(out.loc[1, "site_id"])


def test_delhi_summary():
    s = delhi_summary(PAYLOAD)
    assert s["current_aqi"] == 225 and s["grap_stage"] == "Stage I (Poor)"
    assert s["reporting_stations_count"] == 2


def test_match_station_name_exact_then_unique_prefix():
    from src.data.delhi_aqi import match_station_name

    lookup = {"ito": "site_117", "ihbasdilshadgarden": "site_114", "buraricrossing": "site_104"}
    assert match_station_name("ITO", lookup) == "site_117"
    assert match_station_name("IHBAS", lookup) == "site_114"
    assert match_station_name("Burari", lookup) == "site_104"
    assert match_station_name("Unknown Site", lookup) is None


def test_match_station_name_ambiguous_prefix_returns_none():
    from src.data.delhi_aqi import match_station_name

    lookup = {"pusa": "site_107", "pusadpcc": "site_1563"}
    assert match_station_name("Pusa", lookup) == "site_107"  # exact wins
    assert match_station_name("Pus", lookup) is None  # two candidates
