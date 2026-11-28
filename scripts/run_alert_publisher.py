"""Poll fresh Delhi station AQI and deliver review alerts to the local municipal desk."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

from app.alerts import generate_alerts, send_webhook
from app.today import station_status
from src.data.delhi_aqi import IST, fetch_live_aqi

STATUS_PATH = Path(__file__).resolve().parents[1] / "data/processed/publisher_status.json"


def record_status(state: str, now: pd.Timestamp, **details) -> None:
    """Publish a last-check record without exposing tokens or station payloads."""
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pending = STATUS_PATH.with_suffix(".tmp")
    pending.write_text(json.dumps({"state": state, "checked_at": now.isoformat(), **details}))
    pending.chmod(0o600)
    pending.replace(STATUS_PATH)


def deliver_with_retry(alerts: list[dict], receiver: str, attempts: int = 3) -> dict:
    """Retry ambiguous transport failures; stable IDs make redelivery idempotent."""
    for attempt in range(attempts):
        try:
            return send_webhook(alerts, receiver)
        except (requests.RequestException, ValueError):
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable retry state")


def publish(receiver: str) -> int:
    now = pd.Timestamp.now(tz=IST)
    try:
        payload = fetch_live_aqi(timeout=8, retries=1)
        fresh = station_status(payload, now).status.eq("Fresh").sum()
        if fresh == 0:
            raise ValueError("No fresh station readings; alert publication suppressed")
        alerts = [a for a in generate_alerts(payload, None, now) if a.get("mcd_zone")]
        result = deliver_with_retry(alerts, receiver)
        record_status("delivered", now, fresh_stations=int(fresh), alerts=len(alerts),
                      receiver_status=result["status_code"])
        print(f"{now.isoformat()} delivered {len(alerts)} fresh station reviews; HTTP {result['status_code']}", flush=True)
        return len(alerts)
    except Exception as exc:
        record_status("failed", now, error=f"{type(exc).__name__}: {exc}"[:300])
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", default="http://127.0.0.1:8765/alerts")
    parser.add_argument("--interval", type=int, default=300, help="Polling seconds")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 60:
        parser.error("interval must be at least 60 seconds")
    while True:
        try:
            publish(args.receiver)
        except Exception as exc:  # noqa: BLE001 - keep a long-running poller alive
            print(f"Publisher check failed: {exc}", flush=True)
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
