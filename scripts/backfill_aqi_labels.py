"""Resumable daily-noon Delhi station AQI labels for a 24-hour forecast pilot."""

import argparse
import time
from pathlib import Path

import pandas as pd

from src.data.delhi_aqi import IST, fetch_live_aqi, normalise_live_aqi

OUT = Path(__file__).resolve().parents[1] / "data/processed/aqi_labels_daily.parquet"


def collect_day(day: pd.Timestamp, hour: int) -> pd.DataFrame:
    requested = day.replace(hour=hour)
    rows = normalise_live_aqi(fetch_live_aqi(requested, timeout=15, retries=2))
    rows["issue_ts"] = requested.tz_convert("UTC").tz_localize(None)
    rows["reading_ts"] = rows.pop("ts")
    rows["aqi"] = pd.to_numeric(rows.aqi, errors="coerce")
    rows["valid_label"] = (
        rows.is_reporting.eq(True)
        & rows.aqi.between(0, 500)
        & rows.reading_ts.eq(rows.issue_ts)
    )
    return rows


def backfill(start: str, end: str, hour: int, pause: float = 0.5) -> tuple[int, int]:
    days = pd.date_range(start, end, freq="D", tz=IST)
    if len(days) == 0:
        raise ValueError("End must be on or after start")
    existing = pd.read_parquet(OUT) if OUT.is_file() else pd.DataFrame()
    completed = set(existing.issue_ts.dt.date) if len(existing) else set()
    success = failed = 0
    for day in days:
        if day.date() in completed:
            continue
        try:
            rows = collect_day(day, hour)
            if rows.empty:
                raise ValueError("Portal returned no stations")
            existing = pd.concat([existing, rows], ignore_index=True)
            existing = existing.drop_duplicates(["station_id", "issue_ts"], keep="last")
            OUT.parent.mkdir(parents=True, exist_ok=True)
            pending = OUT.with_suffix(".tmp")
            existing.to_parquet(pending, index=False)
            pending.replace(OUT)
            success += 1
        except (RuntimeError, ValueError) as exc:
            failed += 1
            print(f"{day.date()} failed: {exc}", flush=True)
        time.sleep(pause)
    return success, failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2025-10-01")
    parser.add_argument("--end", default="2026-02-28")
    parser.add_argument("--hour", type=int, default=12)
    args = parser.parse_args()
    if not 0 <= args.hour <= 23:
        parser.error("hour must be 0–23 IST")
    success, failed = backfill(args.start, args.end, args.hour)
    print(f"New days: {success}; failed days: {failed}; labels: {OUT}")


if __name__ == "__main__":
    main()
