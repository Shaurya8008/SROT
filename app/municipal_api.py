"""Loopback receiver for the municipal review prototype.

Run with ``python -m app.municipal_api``. This is a local demonstration service;
an official deployment needs identity, authorization, and an approved endpoint.
"""

from __future__ import annotations

import csv
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from app.forecast_service import (
    build_all_forecasts_payload,
    build_all_wards_forecast_payload,
    build_horizon_forecast_payload,
    build_model_performance_payload,
)
from app.operations import ack_overdue

DB_PATH = Path(__file__).resolve().parents[1] / "data/processed/municipal_alerts.sqlite3"
TOKEN_PATH = DB_PATH.with_name("municipal_token")
ZONE_TOKENS_PATH = DB_PATH.with_name("municipal_zone_tokens.json")
FIELD_TOKENS_PATH = DB_PATH.with_name("municipal_field_tokens.json")
SUPERVISOR_TOKEN_PATH = DB_PATH.with_name("municipal_supervisor_token")
ZONE_CSV = Path(__file__).resolve().parents[1] / "configs/ward_zones_2022.csv"
NEXT_STATUS = {
    "NEW": "ACKNOWLEDGED", "ACKNOWLEDGED": "DISPATCHED",
    "DISPATCHED": "FIELD_ACCEPTED", "FIELD_ACCEPTED": "FIELD_REPORTED",
    "FIELD_REPORTED": "RESOLVED",
}
DISMISSABLE = {"NEW", "ACKNOWLEDGED"}
ZONE_ACTIONS = {"ACKNOWLEDGED", "DISPATCHED", "RESOLVED", "DISMISSED"}
FIELD_ACTIONS = {"FIELD_ACCEPTED", "FIELD_REPORTED"}


def local_token() -> str:
    """Publisher credential for the local receiver."""
    token = os.environ.get("SROT_MUNICIPAL_TOKEN")
    if token:
        return token
    TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(TOKEN_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as out:
            out.write(secrets.token_urlsafe(32))
    except FileExistsError:
        pass
    return TOKEN_PATH.read_text().strip()


def _role_tokens(path: Path) -> dict[str, str]:
    zones = sorted({row["mcd_zone"] for row in csv.DictReader(ZONE_CSV.open())})
    if len(zones) != 12:
        raise ValueError("Expected 12 MCD zones")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as out:
            json.dump({zone: secrets.token_urlsafe(32) for zone in zones}, out)
    except FileExistsError:
        pass
    tokens = json.loads(path.read_text())
    if set(tokens) != set(zones) or len(set(tokens.values())) != len(zones):
        raise ValueError("Invalid role credential file")
    return tokens


def zone_tokens() -> dict[str, str]:
    """Independent zone reviewer credentials, one per MCD zone."""
    return _role_tokens(ZONE_TOKENS_PATH)


def field_tokens() -> dict[str, str]:
    """Independent simulated field team credentials, one per MCD zone."""
    return _role_tokens(FIELD_TOKENS_PATH)


def supervisor_token() -> str:
    """Read-only credential for the local cross-zone supervisor queue."""
    SUPERVISOR_TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(SUPERVISOR_TOKEN_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as out:
            out.write(secrets.token_urlsafe(32))
    except FileExistsError:
        pass
    return SUPERVISOR_TOKEN_PATH.read_text().strip()


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    os.chmod(path, 0o600)
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE IF NOT EXISTS alerts ("
        "id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL, "
        "notes TEXT NOT NULL DEFAULT '', history TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    return db


def receive_alerts(alerts: list[dict], path: Path = DB_PATH) -> int:
    """Upsert measurements while preserving the municipal action history."""
    now = datetime.now(UTC).isoformat()
    with connect(path) as db:
        for alert in alerts:
            if not isinstance(alert, dict) or not alert.get("id"):
                raise ValueError("Each alert needs a stable id")
            if alert.get("mcd_zone") not in zone_tokens():
                raise ValueError("Each alert needs a mapped MCD zone")
            existing = db.execute("SELECT payload FROM alerts WHERE id = ?", (str(alert["id"]),)).fetchone()
            if existing:
                if json.loads(existing["payload"]).get("mcd_zone") != alert["mcd_zone"]:
                    raise ValueError("An alert's MCD zone cannot change after receipt")
                db.execute(
                    "UPDATE alerts SET payload = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(alert), now, str(alert["id"])),
                )
            else:
                history = [{"status": "NEW", "at": now, "by": "publisher"}]
                db.execute(
                    "INSERT INTO alerts (id, payload, status, notes, history, updated_at) "
                    "VALUES (?, ?, 'NEW', '', ?, ?)",
                    (str(alert["id"]), json.dumps(alert), json.dumps(history), now),
                )
    return len(alerts)


def list_alerts(path: Path = DB_PATH) -> list[dict]:
    with connect(path) as db:
        rows = db.execute("SELECT * FROM alerts ORDER BY updated_at DESC").fetchall()
    alerts = []
    for row in rows:
        history = json.loads(row["history"])
        alerts.append({
            **json.loads(row["payload"]), "status": row["status"],
            "officer_notes": row["notes"], "state_history": history,
            "received_at": history[0]["at"] if history else row["updated_at"],
            "last_updated_at": row["updated_at"],
            "escalated_at": next((event["at"] for event in history
                                  if event["status"] == "ESCALATED_FOR_REVIEW"), None),
            "field_finding": next((event.get("note") for event in reversed(history)
                                   if event["status"] == "FIELD_REPORTED"), None),
        })
    return alerts


def record_escalations(path: Path = DB_PATH, now: pd.Timestamp | None = None) -> int:
    """Idempotently add an audit event for same-day overdue unacknowledged cases."""
    now = now if now is not None else pd.Timestamp.now(tz="Asia/Kolkata")
    count = 0
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("SELECT * FROM alerts WHERE status = 'NEW'").fetchall()
        for row in rows:
            history = json.loads(row["history"])
            alert = {**json.loads(row["payload"]), "status": row["status"],
                     "state_history": history}
            if ack_overdue(alert, now) and not any(
                event["status"] == "ESCALATED_FOR_REVIEW" for event in history
            ):
                history.append({
                    "status": "ESCALATED_FOR_REVIEW", "at": now.tz_convert("UTC").isoformat(),
                    "by": "system", "note": "Demo supervisor queue; no person was notified.",
                })
                db.execute("UPDATE alerts SET history = ?, updated_at = ? WHERE id = ?",
                           (json.dumps(history), now.tz_convert("UTC").isoformat(), row["id"]))
                count += 1
    return count


def act(alert_id: str, status: str, officer: str, note: str, path: Path = DB_PATH,
        *, role: str = "zone") -> dict:
    if not officer.strip():
        raise ValueError("Reviewer or field team member name is required")
    if status not in (ZONE_ACTIONS if role == "zone" else FIELD_ACTIONS if role == "field" else set()):
        raise ValueError("This role cannot record that action")
    now = datetime.now(UTC).isoformat()
    with connect(path) as db:
        row = db.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if row is None:
            raise KeyError(alert_id)
        if status != NEXT_STATUS.get(row["status"]) and not (
            status == "DISMISSED" and row["status"] in DISMISSABLE
        ):
            raise ValueError(f"Next permitted action after {row['status']} is {NEXT_STATUS.get(row['status'], 'none')}")
        if status in {"DISPATCHED", "FIELD_REPORTED", "RESOLVED", "DISMISSED"} and not note.strip():
            raise ValueError("A dispatch, field finding, resolution or dismissal note is required")
        history = json.loads(row["history"])
        history.append({"status": status, "at": now, "by": officer.strip(), "note": note.strip()})
        db.execute(
            "UPDATE alerts SET status = ?, notes = ?, history = ?, updated_at = ? WHERE id = ?",
            (status, note.strip() or row["notes"], json.dumps(history), now, alert_id),
        )
    return {"id": alert_id, "status": status, "updated_at": now}


class Handler(BaseHTTPRequestHandler):
    db_path = DB_PATH
    predictor = None
    reports_dir = Path(__file__).resolve().parents[1] / "reports"

    def _parse_forecast_query(self, query: str) -> dict:
        params = parse_qs(query, keep_blank_values=False)
        ward = params.get("ward", [None])[0]
        ward_name = params.get("ward_name", [None])[0]
        station_id = params.get("station_id", [None])[0]
        location = params.get("location", [None])[0]
        lat_raw = params.get("lat", [None])[0]
        lon_raw = params.get("lon", [None])[0]
        prefer_raw = params.get("prefer_live", ["true"])[0].lower()
        prefer_live = prefer_raw not in {"0", "false", "no"}
        lat = float(lat_raw) if lat_raw is not None else None
        lon = float(lon_raw) if lon_raw is not None else None
        return {
            "ward": ward,
            "ward_name": ward_name,
            "station_id": station_id,
            "location": location,
            "lat": lat,
            "lon": lon,
            "prefer_live": prefer_live,
            "predictor": self.predictor,
        }

    def _handle_forecast_get(self, path: str, query: str) -> bool:
        if not path.startswith("/api/forecast/"):
            return False
        try:
            if path == "/api/forecast/model-performance":
                self.respond(200, build_model_performance_payload(self.reports_dir))
                return True
            if path == "/api/forecast/wards":
                kwargs = self._parse_forecast_query(query)
                grid = build_all_wards_forecast_payload(
                    prefer_live=kwargs["prefer_live"],
                    predictor=kwargs["predictor"],
                )
                self.respond(200, {
                    "issue_timestamp": grid["issue_timestamp"],
                    "generated_at_utc": grid["generated_at_utc"],
                    "data_source": grid["data_source"],
                    "station_count": grid["station_count"],
                    "ward_count": grid["ward_count"],
                    "model_versions": grid["model_versions"],
                    "wards": grid["wards"],
                })
                return True
            if path == "/api/forecast/all":
                kwargs = self._parse_forecast_query(query)
                self.respond(200, build_all_forecasts_payload(**kwargs))
                return True
            horizon_map = {
                "/api/forecast/6h": 6,
                "/api/forecast/24h": 24,
                "/api/forecast/48h": 48,
                "/api/forecast/72h": 72,
            }
            if path in horizon_map:
                kwargs = self._parse_forecast_query(query)
                self.respond(200, build_horizon_forecast_payload(horizon_map[path], **kwargs))
                return True
            self.respond(404, {"error": "Forecast endpoint not found"})
            return True
        except FileNotFoundError as exc:
            self.respond(503, {"error": str(exc)})
            return True
        except ValueError as exc:
            self.respond(400, {"error": str(exc)})
            return True

    def identity(self) -> tuple[str, str | None] | None:
        supplied = self.headers.get("Authorization", "")
        if hmac.compare_digest(supplied, f"Bearer {local_token()}"):
            return ("publisher", None)
        for zone, token in zone_tokens().items():
            if hmac.compare_digest(supplied, f"Bearer {token}"):
                return ("zone", zone)
        for zone, token in field_tokens().items():
            if hmac.compare_digest(supplied, f"Bearer {token}"):
                return ("field", zone)
        if hmac.compare_digest(supplied, f"Bearer {supervisor_token()}"):
            return ("supervisor", None)
        return None

    def respond(self, code: int, body: dict | list) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > 1_000_000:
            raise ValueError("Request body must be 1 to 1,000,000 bytes")
        value = json.loads(self.rfile.read(length))
        if not isinstance(value, dict):
            raise TypeError("Request body must be an object")
        return value

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/health":
            self.respond(200, {"status": "ok", "service": "local municipal prototype"})
            return
        if self._handle_forecast_get(path, parsed.query):
            return
        identity = self.identity()
        if identity is None:
            self.respond(401, {"error": "Unauthorized"})
            return
        if path == "/supervisor/overdue":
            if identity[0] != "supervisor":
                self.respond(403, {"error": "Supervisor credential required"})
                return
            record_escalations(self.db_path)
            now = pd.Timestamp.now(tz="Asia/Kolkata")
            self.respond(200, {"alerts": [a for a in list_alerts(self.db_path) if ack_overdue(a, now)]})
        elif path == "/me":
            self.respond(200, {"role": identity[0], "mcd_zone": identity[1]})
        elif path == "/field/assignments":
            if identity[0] != "field":
                self.respond(403, {"error": "Field credential required"})
                return
            self.respond(200, {"alerts": [a for a in list_alerts(self.db_path)
                                        if a.get("mcd_zone") == identity[1]
                                        and a["status"] in {"DISPATCHED", "FIELD_ACCEPTED", "FIELD_REPORTED"}]})
        elif identity[0] != "zone":
            self.respond(403, {"error": "Zone credential required"})
        elif path == "/alerts":
            self.respond(200, {"alerts": [a for a in list_alerts(self.db_path) if a.get("mcd_zone") == identity[1]]})
        else:
            self.respond(404, {"error": "Not found"})

    def do_POST(self) -> None:
        identity = self.identity()
        if identity is None:
            self.respond(401, {"error": "Unauthorized"})
            return
        try:
            data = self.read_json()
            if urlparse(self.path).path == "/alerts":
                if identity[0] != "publisher":
                    self.respond(403, {"error": "Publisher credential required"})
                    return
                alerts = data.get("alerts")
                if not isinstance(alerts, list):
                    raise ValueError("alerts must be a list")
                count = receive_alerts(alerts, self.db_path)
                self.respond(200, {"received": count, "ids": [a["id"] for a in alerts]})
                return
            if urlparse(self.path).path.startswith("/alerts/"):
                if identity[0] not in {"zone", "field"}:
                    self.respond(403, {"error": "Zone or field credential required"})
                    return
                alert_id = urlparse(self.path).path.split("/")[-1]
                target = next((a for a in list_alerts(self.db_path) if a["id"] == alert_id), None)
                if target is None or target.get("mcd_zone") != identity[1]:
                    self.respond(404, {"error": "Alert not found"})
                    return
                status = str(data.get("status", ""))
                allowed = ZONE_ACTIONS if identity[0] == "zone" else FIELD_ACTIONS
                if status not in allowed:
                    self.respond(403, {"error": "This role cannot record that action"})
                    return
                self.respond(200, act(
                    alert_id, status, str(data.get("officer", "")),
                    str(data.get("note", "")), self.db_path, role=identity[0],
                ))
                return
            self.respond(404, {"error": "Not found"})
        except KeyError:
            self.respond(404, {"error": "Alert not found"})
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self.respond(400, {"error": str(exc)})


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    def scan() -> None:
        while True:
            try:
                record_escalations()
            except (OSError, sqlite3.Error, ValueError):
                pass  # The next scan retries; the local desk shows publisher health separately.
            time.sleep(60)

    threading.Thread(target=scan, daemon=True).start()
    print("Municipal prototype receiver: http://127.0.0.1:8765", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
