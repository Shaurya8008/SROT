import pandas as pd

from scripts import run_live_pm25


def test_live_snapshot_uses_latest_well_covered_common_hour(monkeypatch):
    now = pd.Timestamp("2026-11-27 11:00:00Z")
    starts = [now - pd.Timedelta(hours=3), now - pd.Timedelta(hours=2)]
    locations = [
        {
            "id": index,
            "isMonitor": True,
            "coordinates": {"latitude": 28.5 + index * 0.01, "longitude": 77.2},
            "datetimeLast": {"utc": now.isoformat()},
            "sensors": [{"id": index, "parameter": {"id": 2, "units": "µg/m³"}}],
        }
        for index in range(1, 5)
    ]

    class Response:
        def __init__(self, rows):
            self.rows = rows
            self.headers = {}

        def json(self):
            return {"results": self.rows}

    def request(path, key, **params):
        if path == "locations":
            return Response(locations)
        sensor = int(path.split("/")[1])
        return Response(
            [
                {
                    "value": value,
                    "period": {
                        "datetimeFrom": {"utc": start.isoformat()},
                        "datetimeTo": {
                            "utc": (start + pd.Timedelta(hours=1)).isoformat()
                        },
                    },
                    "coverage": {
                        "percentCoverage": 50 if sensor == 4 and index == 1 else 100
                    },
                }
                for index, (start, value) in enumerate(zip(starts, (40, 160)))
            ]
        )

    monkeypatch.setattr(run_live_pm25, "request", request)
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda path: pd.DataFrame({"ward": ["1"], "lat": [28.51], "lon": [77.2]}),
    )
    cfg = {
        "bbox": {"west": 76.8, "south": 28.38, "east": 77.4, "north": 28.92},
        "paths": {"processed": "data/processed"},
    }
    snapshot = run_live_pm25.build_snapshot(cfg, "test", now)
    assert snapshot["monitors"] == 3
    assert pd.Timestamp(snapshot["window_end_ist"]) == now - pd.Timedelta(hours=1)
    assert snapshot["wards"] == [
        {
            "ward": "1",
            "estimated_pm25": 160.0,
            "nearest_km": 0,
            "monitors_within_5km": 3,
        }
    ]
    assert snapshot["ward_monitor_inputs"]["1"] == [
        {
            "station": "OpenAQ 1",
            "distance_km": 0.0,
            "measured_pm25": 160.0,
            "weight": 1.0,
        }
    ]


def test_ncr_coverage_compares_the_same_monitor_hour_by_distance():
    wards = pd.DataFrame({"ward": ["1", "2"], "lat": [28.5, 28.9], "lon": [77.2, 77.2]})
    baseline = pd.DataFrame({"lat": [28.5], "lon": [77.2]})
    added = pd.DataFrame({"lat": [28.92], "lon": [77.2]})
    box = {"west": 76.8, "south": 28.38, "east": 77.4, "north": 28.91}
    compared = run_live_pm25.compare_ncr(
        wards, baseline, pd.concat([baseline, added]), box
    )
    assert compared["additional_monitors"] == 1
    assert compared["baseline_wards_without_monitor_5km"] == 1
    assert compared["expanded_wards_without_monitor_5km"] == 0
    assert compared["wards_with_closer_monitor"] == 1
