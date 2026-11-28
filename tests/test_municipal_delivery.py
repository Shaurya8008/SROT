"""End-to-end local alert delivery and action recording."""

from http.server import ThreadingHTTPServer
from threading import Thread

import pandas as pd
import pytest
import requests

from app.alerts import send_webhook
from app.municipal_api import (
    Handler,
    act,
    field_tokens,
    list_alerts,
    local_token,
    receive_alerts,
    record_escalations,
    supervisor_token,
    zone_tokens,
)


def test_receiver_records_delivery_and_ordered_actions(tmp_path):
    class TestHandler(Handler):
        db_path = tmp_path / "municipal.sqlite3"

    server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{server.server_port}"
    publisher_auth = {"Authorization": f"Bearer {local_token()}"}
    auth = {"Authorization": f"Bearer {zone_tokens()['Narela']}"}
    other_zone_auth = {"Authorization": f"Bearer {zone_tokens()['South']}"}
    supervisor_auth = {"Authorization": f"Bearer {supervisor_token()}"}
    field_auth = {"Authorization": f"Bearer {field_tokens()['Narela']}"}
    other_field_auth = {"Authorization": f"Bearer {field_tokens()['South']}"}
    alert = {
        "id": "station-2025-12-01", "station_name": "Example",
        "aqi": 320, "severity": "VERY_POOR", "status": "NEW", "mcd_zone": "Narela",
    }
    try:
        assert send_webhook([alert], f"{base}/alerts")["status_code"] == 200
        assert len(list_alerts(TestHandler.db_path)) == 1
        assert requests.get(f"{base}/alerts", headers=publisher_auth, timeout=5).status_code == 403
        assert requests.get(f"{base}/alerts", headers=supervisor_auth, timeout=5).status_code == 403
        assert requests.get(f"{base}/supervisor/overdue", headers=auth, timeout=5).status_code == 403
        assert requests.get(f"{base}/field/assignments", headers=auth, timeout=5).status_code == 403
        assert requests.post(f"{base}/alerts/{alert['id']}", json={"status": "ACKNOWLEDGED", "officer": "X"}, headers=supervisor_auth, timeout=5).status_code == 403
        assert requests.get(f"{base}/alerts", headers=auth, timeout=5).json()["alerts"][0]["id"] == alert["id"]
        assert requests.get(f"{base}/alerts", headers=other_zone_auth, timeout=5).json()["alerts"] == []
        assert requests.post(f"{base}/alerts", json={"alerts": [alert]}, headers=auth, timeout=5).status_code == 403
        assert requests.post(f"{base}/alerts/{alert['id']}", json={"status": "ACKNOWLEDGED", "officer": "X", "note": ""}, headers=other_zone_auth, timeout=5).status_code == 404
        assert requests.post(f"{base}/alerts/{alert['id']}", json={"status": "ACKNOWLEDGED", "officer": "X"}, headers=field_auth, timeout=5).status_code == 403
        for status in ("ACKNOWLEDGED", "DISPATCHED"):
            response = requests.post(
                f"{base}/alerts/{alert['id']}",
                json={"status": status, "officer": "Reviewer", "note": "Checked"}, headers=auth, timeout=5,
            )
            assert response.status_code == 200
        assert requests.get(f"{base}/field/assignments", headers=field_auth, timeout=5).json()["alerts"][0]["id"] == alert["id"]
        assert requests.get(f"{base}/field/assignments", headers=other_field_auth, timeout=5).json()["alerts"] == []
        assert requests.post(f"{base}/alerts/{alert['id']}", json={"status": "FIELD_ACCEPTED", "officer": "Other"}, headers=other_field_auth, timeout=5).status_code == 404
        assert requests.post(f"{base}/alerts/{alert['id']}", json={"status": "RESOLVED", "officer": "Reviewer", "note": "Too early"}, headers=auth, timeout=5).status_code == 400
        accepted = requests.post(
            f"{base}/alerts/{alert['id']}",
            json={"status": "FIELD_ACCEPTED", "officer": "Field member", "note": "Going to monitor"},
            headers=field_auth, timeout=5,
        )
        assert accepted.status_code == 200
        assert requests.post(
            f"{base}/alerts/{alert['id']}",
            json={"status": "RESOLVED", "officer": "Field member", "note": "Not permitted"},
            headers=field_auth, timeout=5,
        ).status_code == 403
        missing_field_note = requests.post(
            f"{base}/alerts/{alert['id']}",
            json={"status": "FIELD_REPORTED", "officer": "Field member", "note": ""},
            headers=field_auth, timeout=5,
        )
        assert missing_field_note.status_code == 400
        report = requests.post(
            f"{base}/alerts/{alert['id']}",
            json={"status": "FIELD_REPORTED", "officer": "Field member", "note": "No source verified"},
            headers=field_auth, timeout=5,
        )
        assert report.status_code == 200
        missing_note = requests.post(
            f"{base}/alerts/{alert['id']}",
            json={"status": "RESOLVED", "officer": "Reviewer", "note": ""}, headers=auth, timeout=5,
        )
        assert missing_note.status_code == 400
        response = requests.post(
            f"{base}/alerts/{alert['id']}",
            json={"status": "RESOLVED", "officer": "Reviewer", "note": "Rechecked monitor"}, headers=auth, timeout=5,
        )
        assert response.status_code == 200
        # Re-delivery updates the reading without erasing municipal history.
        assert send_webhook([{**alert, "aqi": 325}], f"{base}/alerts")["status_code"] == 200
        saved = list_alerts(TestHandler.db_path)[0]
        assert saved["aqi"] == 325
        assert saved["status"] == "RESOLVED"
        assert len(saved["state_history"]) == 6
        assert saved["officer_notes"] == "Rechecked monitor"
        assert saved["field_finding"] == "No source verified"
        assert saved["received_at"] == saved["state_history"][0]["at"]
        assert saved["last_updated_at"] != saved["received_at"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def test_overdue_event_is_once_and_zone_can_still_acknowledge(tmp_path):
    path = tmp_path / "municipal.sqlite3"
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    receive_alerts([{
        "id": "late", "mcd_zone": "Narela", "timestamp": now.isoformat(),
        "station_name": "Example", "aqi": 310,
    }], path)
    future = now + pd.Timedelta(minutes=31)
    assert record_escalations(path, future) == 1
    assert record_escalations(path, future) == 0
    saved = list_alerts(path)[0]
    assert saved["escalated_at"]
    assert [event["status"] for event in saved["state_history"]] == ["NEW", "ESCALATED_FOR_REVIEW"]
    assert act("late", "ACKNOWLEDGED", "Reviewer", "Checked", path)["status"] == "ACKNOWLEDGED"
    assert record_escalations(path, future) == 0


def test_dismissal_requires_audited_reason(tmp_path):
    path = tmp_path / "municipal.sqlite3"
    receive_alerts([{"id": "false", "mcd_zone": "South", "timestamp": pd.Timestamp.now(tz="Asia/Kolkata").isoformat()}], path)
    with pytest.raises(ValueError, match="dismissal note"):
        act("false", "DISMISSED", "Reviewer", "", path)
    assert act("false", "DISMISSED", "Reviewer", "Station outage verified", path)["status"] == "DISMISSED"
