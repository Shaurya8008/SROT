"""The scheduled refresh keeps the last successful ward snapshot on failure."""

import json
from subprocess import CompletedProcess

from scripts import run_live_pm25_schedule as schedule


def test_failed_refresh_keeps_last_good_snapshot(monkeypatch, tmp_path):
    snapshot = tmp_path / "live_pm25_snapshot.json"
    snapshot.write_text('{"old": true}')
    monkeypatch.setattr(schedule, "SNAPSHOT", snapshot)
    monkeypatch.setattr(schedule, "STATUS", tmp_path / "live_pm25_status.json")
    monkeypatch.setattr(schedule.subprocess, "run", lambda *args, **kwargs: CompletedProcess(args, 1, "", "API unavailable"))
    assert schedule.run_once() is False
    assert snapshot.read_text() == '{"old": true}'
    status = json.loads(schedule.STATUS.read_text())
    assert status["state"] == "failed"
    assert status["last_good_snapshot_present"] is True
