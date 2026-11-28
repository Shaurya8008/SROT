"""Pure freshness and acknowledgement rules for the local municipal desk."""

import pandas as pd

IST = "Asia/Kolkata"
ACK_DEADLINE = pd.Timedelta(minutes=30)


def reading_time(value):
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return stamp.tz_convert(IST) if pd.notna(stamp) else pd.NaT


def is_current(alert, now):
    if alert.get("demo"):
        return False
    stamp = reading_time(alert.get("timestamp"))
    return bool(pd.notna(stamp) and stamp.date() == now.date()
                and pd.Timedelta(0) <= now - stamp <= pd.Timedelta(hours=2))


def ack_overdue(alert, now):
    """Keep same-day unacknowledged cases visible after their reading goes stale."""
    if alert.get("demo") or alert.get("status") != "NEW":
        return False
    reading = reading_time(alert.get("timestamp"))
    if pd.isna(reading) or reading.date() != now.date():
        return False
    history = alert.get("state_history") or []
    received = reading_time(history[0].get("at")) if history else pd.NaT
    return bool(pd.notna(received) and now - received > ACK_DEADLINE)
