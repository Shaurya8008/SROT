"""Tests for the Municipal Alerts & Dispatch Console."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Unit tests for alert generation
# ---------------------------------------------------------------------------

def test_generate_alerts_from_portal():
    from app.alerts import generate_alerts

    now = pd.Timestamp("2025-12-01 10:00", tz="Asia/Kolkata")
    portal = {
        "data": {
            "last_updated": now.isoformat(),
            "stations": [
                {"station_name": "Anand Vihar", "aqi_value": 450, "predominant_pollutant": "PM2.5",
                 "is_reporting": True, "last_reading_time": now.isoformat()},
                {"station_name": "RK Puram", "aqi_value": 320, "predominant_pollutant": "PM10",
                 "is_reporting": True, "last_reading_time": now.isoformat()},
                {"station_name": "Lodhi Road", "aqi_value": 150, "predominant_pollutant": "O3",
                 "is_reporting": True, "last_reading_time": now.isoformat()},
            ],
        }
    }
    alerts = generate_alerts(portal, None, now)
    # Lodhi Road AQI 150 < 201, should NOT generate an alert
    assert len(alerts) == 2
    # Severe first
    assert alerts[0]["severity"] == "SEVERE"
    assert alerts[0]["station_name"] == "Anand Vihar"
    assert alerts[0]["assigned_team"] == "Municipal Field Team"
    assert alerts[0]["status"] == "NEW"
    # Very Poor second
    assert alerts[1]["severity"] == "VERY_POOR"
    assert alerts[1]["station_name"] == "RK Puram"
    assert alerts[1]["assigned_team"] == "Municipal Field Team"


def test_hourly_ward_pm25_does_not_become_aqi_alert():
    from app.alerts import generate_alerts

    now = pd.Timestamp("2025-12-01 10:00", tz="Asia/Kolkata")
    ward_snapshot = {
        "wards": [
            {"ward": "206", "estimated_pm25": 350.0},
            {"ward": "140", "estimated_pm25": 180.0},
            {"ward": "100", "estimated_pm25": 90.0},
        ]
    }
    alerts = generate_alerts(None, ward_snapshot, now)
    assert alerts == []


def test_lead_pollutant_does_not_assign_emission_team():
    from app.alerts import generate_alerts

    now = pd.Timestamp("2025-12-01 10:00", tz="Asia/Kolkata")
    portal = {"data": {"stations": [{
        "station_name": "Test", "aqi_value": 450, "predominant_pollutant": "NO2",
        "is_reporting": True, "last_reading_time": now.isoformat(),
    }]}}
    assert generate_alerts(portal, None, now)[0]["assigned_team"] == "Municipal Field Team"


def test_alert_state_transitions():
    from app.alerts import transition_alert

    alert = {
        "id": "test123",
        "status": "NEW",
        "state_history": [{"status": "NEW", "at": "2025-12-01T10:00", "by": "system"}],
    }
    transition_alert(alert, "ACKNOWLEDGED", "officer_1")
    assert alert["status"] == "ACKNOWLEDGED"
    assert len(alert["state_history"]) == 2
    assert alert["state_history"][-1]["by"] == "officer_1"

    transition_alert(alert, "DISPATCHED")
    assert alert["status"] == "DISPATCHED"
    assert len(alert["state_history"]) == 3

    transition_alert(alert, "RESOLVED")
    assert alert["status"] == "RESOLVED"
    assert len(alert["state_history"]) == 4


def test_alert_log_persistence(tmp_path):
    from app.alerts import load_alert_log, save_alert_log

    log_path = tmp_path / "alert_log.json"
    assert load_alert_log(log_path) == []

    alerts = [
        {"id": "a1", "status": "NEW", "severity": "SEVERE"},
        {"id": "a2", "status": "DISPATCHED", "severity": "VERY_POOR"},
    ]
    save_alert_log(alerts, log_path)
    loaded = load_alert_log(log_path)
    assert len(loaded) == 2
    assert loaded[0]["id"] == "a1"


def test_severity_from_aqi():
    from app.alerts import _severity_from_aqi

    assert _severity_from_aqi(450) == "SEVERE"
    assert _severity_from_aqi(401) == "SEVERE"
    assert _severity_from_aqi(350) == "VERY_POOR"
    assert _severity_from_aqi(301) == "VERY_POOR"
    assert _severity_from_aqi(250) == "POOR"
    assert _severity_from_aqi(150) is None


def test_alert_deduplication():
    from app.alerts import generate_alerts

    now = pd.Timestamp("2025-12-01 10:00", tz="Asia/Kolkata")
    portal = {
        "data": {
            "stations": [
                {"station_name": "Test", "aqi_value": 450, "predominant_pollutant": "PM10",
                 "is_reporting": True, "last_reading_time": now.isoformat()},
            ],
        }
    }
    alerts_1 = generate_alerts(portal, None, now)
    alerts_2 = generate_alerts(portal, None, now)
    # Same inputs → same IDs
    assert alerts_1[0]["id"] == alerts_2[0]["id"]
    alerts_3 = generate_alerts(portal, None, now + pd.Timedelta(minutes=1))
    assert alerts_1[0]["id"] == alerts_3[0]["id"]


def test_stale_and_nonreporting_stations_do_not_trigger_dispatch():
    from app.alerts import generate_alerts

    now = pd.Timestamp("2025-12-01 10:00", tz="Asia/Kolkata")
    portal = {"data": {"stations": [
        {"station_name": "Stale", "aqi_value": 450, "predominant_pollutant": "PM10",
         "is_reporting": True, "last_reading_time": (now - pd.Timedelta(hours=3)).isoformat()},
        {"station_name": "Offline", "aqi_value": 420, "predominant_pollutant": "PM2.5",
         "is_reporting": False, "last_reading_time": now.isoformat()},
    ]}}
    assert generate_alerts(portal, None, now) == []


def test_poor_threshold():
    """AQI 201-300 should trigger POOR severity alerts."""
    from app.alerts import generate_alerts

    now = pd.Timestamp("2025-12-01 10:00", tz="Asia/Kolkata")
    portal = {
        "data": {
            "stations": [
                {"station_name": "Medium", "aqi_value": 250, "predominant_pollutant": "PM10",
                 "is_reporting": True, "last_reading_time": now.isoformat()},
            ],
        }
    }
    alerts = generate_alerts(portal, None, now)
    assert len(alerts) == 1
    assert alerts[0]["severity"] == "POOR"
