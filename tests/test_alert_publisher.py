"""Publisher retry and stale-feed gates."""

import pandas as pd
import pytest
import requests

from scripts import run_alert_publisher as publisher


def test_delivery_retries_then_returns_receipt(monkeypatch):
    calls = []

    def send(alerts, receiver):
        calls.append((alerts, receiver))
        if len(calls) < 3:
            raise requests.ConnectionError("temporary")
        return {"status_code": 200}

    monkeypatch.setattr(publisher, "send_webhook", send)
    monkeypatch.setattr(publisher.time, "sleep", lambda seconds: None)
    assert publisher.deliver_with_retry([{"id": "a"}], "http://local", attempts=3) == {"status_code": 200}
    assert len(calls) == 3


def test_no_fresh_stations_suppresses_delivery(monkeypatch, tmp_path):
    monkeypatch.setattr(publisher, "STATUS_PATH", tmp_path / "publisher_status.json")
    monkeypatch.setattr(publisher, "fetch_live_aqi", lambda **kwargs: {"data": {"stations": []}})
    monkeypatch.setattr(publisher, "station_status", lambda payload, now: pd.DataFrame({"status": ["Delayed"]}))
    monkeypatch.setattr(publisher, "deliver_with_retry", lambda alerts, receiver: pytest.fail("stale feed was delivered"))
    with pytest.raises(ValueError, match="No fresh station"):
        publisher.publish("http://local")
    assert '"state": "failed"' in publisher.STATUS_PATH.read_text()
