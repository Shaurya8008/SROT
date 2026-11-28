from datetime import date
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_atlas_station_overlay_and_archive_edges():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=15).run()
    app.segmented_control[0].set_value("Ward atlas").run()
    if (ROOT / "data/processed/station_daily.csv").is_file():
        app.checkbox[0].check().run()
    else:
        assert any("local research data" in caption.value for caption in app.caption)

    assert not app.exception
    app.selectbox(key="atlas_ward").select("140").run()
    app.selectbox[1].select("206").run()

    for day in (date(2025, 10, 1), date(2026, 2, 28)):
        app.date_input[0].set_value(day).run()
        assert not app.exception
        assert len(app.get("download_button")) == 1


def test_atlas_views_and_scenario_controls():
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=15).run()
    app.segmented_control[0].set_value("Station benchmark").run()
    app.radio[0].set_value("RMSE").run()
    assert not app.exception
    if (ROOT / "reports/model_a_folds.csv").is_file():
        assert len(app.dataframe[0].value) == 32
    else:
        assert any("local research dashboard" in info.value for info in app.info)
    app.segmented_control[0].set_value("Source scenarios").run()
    app.selectbox[0].select("Diwali night").run()
    app.slider[0].set_value(8).run()
    assert not app.exception
    assert any("Synthetic data" in c.value for c in app.caption)


def test_today_view_distinguishes_fresh_delayed_and_unreported(monkeypatch):
    import pandas as pd

    from app import today

    now = pd.Timestamp.now(tz="Asia/Kolkata")

    def station(name, timestamp, aqi, reporting=True):
        return {
            "station_name": name,
            "last_reading_time": timestamp,
            "aqi_value": aqi,
            "is_reporting": reporting,
        }

    payload = {
        "data": {
            "last_updated": now.isoformat(),
            "delhi": {"current_aqi": 225},
            "stations": [
                station("Fresh monitor", now.isoformat(), 225),
                station(
                    "Delayed monitor", (now - pd.Timedelta(hours=3)).isoformat(), 310
                ),
                station("Timestamp missing", None, 250),
                station("Offline monitor", now.isoformat(), 444, False),
            ],
        }
    }

    def fetch():
        return payload

    monkeypatch.setattr(today, "portal_snapshot", fetch)
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=15).run()
    app.segmented_control[0].set_value("Today").run()
    assert not app.exception
    assert any("No fresh hotspot to review" in m.value for m in app.markdown)
    assert app.metric[0].value == "225"
    assert app.metric[1].value == "1 / 4"
    assert list(app.dataframe[0].value["Station"]) == ["Fresh monitor"]
    app.checkbox[0].uncheck().run()
    rows = app.dataframe[0].value.set_index("Station")
    assert rows.loc["Delayed monitor", "Status"] == "Delayed"
    assert rows.loc["Timestamp missing", "Status"] == "Timestamp unverified"
    assert pd.isna(rows.loc["Offline monitor", "AQI"])

    def offline():
        raise RuntimeError("Portal unavailable")

    monkeypatch.setattr(today, "portal_snapshot", offline)
    app.button[0].click().run()
    assert not app.exception
    assert "previous snapshot" in app.metric[0].label
    assert any("last snapshot" in warning.value for warning in app.warning)
    clean = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=15).run()
    clean.segmented_control[0].set_value("Today").run()
    assert not clean.exception and not clean.metric and not clean.dataframe
    assert any("AQI feed unavailable" in m.value for m in clean.markdown)
    assert any("could not be reached" in warning.value for warning in clean.warning)


def test_today_shows_saved_ward_coverage_during_portal_outage(tmp_path, monkeypatch):
    import json

    import pandas as pd

    from app import today

    def offline():
        raise RuntimeError("Portal unavailable")

    monkeypatch.setattr(today, "portal_snapshot", offline)
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    snapshot = {
        "window_start_ist": (now - pd.Timedelta(hours=5)).isoformat(),
        "window_end_ist": (now - pd.Timedelta(hours=4)).isoformat(),
        "monitors": 8,
        "failed_sensor_requests": 0,
        "wards": [
            {
                "ward": "206",
                "estimated_pm25": 116.1,
                "nearest_km": 6.5,
                "monitors_within_5km": 0,
            }
        ],
    }
    data = tmp_path / "live_pm25_snapshot.json"
    data.write_text(json.dumps(snapshot))
    script = (
        (ROOT / "app/main.py")
        .read_text()
        .replace(
            'LIVE_PM25 = ROOT / "data/processed/live_pm25_snapshot.json"',
            "LIVE_PM25 = Path(" + repr(str(data)) + ")",
        )
    )
    app_file = tmp_path / "app.py"
    app_file.write_text(
        script.replace(
            "ROOT = Path(__file__).resolve().parents[1]", f"ROOT = Path({str(ROOT)!r})"
        )
    )
    app = AppTest.from_file(str(app_file), default_timeout=15).run()
    app.segmented_control[0].set_value("Today").run()
    assert not app.exception
    assert app.selectbox(key="recent_ward").value == "206"
    assert any("snapshot is older" in warning.value for warning in app.warning)
    assert any("Low local coverage" in warning.value for warning in app.warning)

    assert any("A regenerated snapshot" in caption.value for caption in app.caption)
    snapshot["ward_monitor_inputs"] = {
        "206": [
            {
                "station": "Test monitor",
                "distance_km": 6.5,
                "measured_pm25": 150.0,
                "weight": 0.55,
            }
        ]
    }
    data.write_text(json.dumps(snapshot))
    app.run()
    assert not app.exception
    assert any("Test monitor · 150.0" in item.value for item in app.markdown)
    assert any("55.0% model weight" in item.value for item in app.caption)
    assert any(
            "No measured source percentages are available" in item.value
        for item in app.markdown
    )

    source_panel = next(
        item.proto.body
        for item in app.get("html")
        if "source-evidence" in item.proto.body and "<ul " in item.proto.body
    )
    for source in ("Traffic", "Dust", "Burning", "Industry", "Regional smoke"):
        assert f"<strong>{source}</strong>" in source_panel
    assert "Needs live evidence" in source_panel


def test_daily_actions_use_fresh_measured_hotspots_only(monkeypatch):
    import pandas as pd

    from app import today

    now = pd.Timestamp.now(tz="Asia/Kolkata")
    monitors = [
        ("Fresh severe", 412, now, True),
        ("Fresh very poor", 312, now, True),
        ("Fresh below cutoff", 300, now, True),
        ("Stale severe", 480, now - pd.Timedelta(hours=3), True),
        ("Offline severe", 499, now, False),
    ]
    payload = {
        "data": {
            "last_updated": now.isoformat(),
            "delhi": {"current_aqi": 320},
            "stations": [
                {
                    "station_name": name,
                    "aqi_value": aqi,
                    "is_reporting": reporting,
                    "last_reading_time": when.isoformat(),
                    "predominant_pollutant": "PM10",
                }
                for name, aqi, when, reporting in monitors
            ],
        }
    }
    monkeypatch.setattr(today, "portal_snapshot", lambda: payload)
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=15).run()
    app.segmented_control[0].set_value("Today").run()
    assert not app.exception
    cards = [element.body for element in app.get("html") if '<div class="hotspot-banner' in element.body]
    assert len(cards) == 2
    assert "Fresh severe" in cards[0] and "AQI 412 · Severe" in cards[0]
    assert "Fresh very poor" in cards[1] and "AQI 312 · Very Poor" in cards[1]
    assert len([c for c in app.caption if "Source: unconfirmed" in c.value]) == 2
    assert any("PM10 led at 3 of 3 fresh stations" in m.value for m in app.markdown)
    assert any("cover stockpiles and loads" in m.value for m in app.markdown)
    assert any("Municipal dust team" in m.value for m in app.markdown)
    assert any("compare the next reported reading" in m.value for m in app.markdown)

    def offline():
        raise RuntimeError("Portal unavailable")

    monkeypatch.setattr(today, "portal_snapshot", offline)
    app.button[0].click().run()
    assert not app.exception
    assert not any("AQI 412" in element.value for element in app.markdown)
