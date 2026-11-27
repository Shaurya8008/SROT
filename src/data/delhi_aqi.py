"""Delhi AQI portal (aqi.delhi.gov.in) live + historical station AQI.

The Department of Environment (GNCTD) portal exposes a public, keyless JSON
endpoint. ``?at=<ISO-IST>`` returns the snapshot for that hour, so it doubles as
a historical AQI feed (verified back to at least Nov 2025).

What it gives us: AQI, category, predominant pollutant, wind speed/direction and
station coordinates. It does **not** give pollutant concentrations — use the
CPCB CSVs in :mod:`src.data.stations` for PM2.5.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

DELHI_AQI_URL = "https://aqi.delhi.gov.in/api/v1/aqi-analytics/public/live-aqi-at"
DELHI_WEATHER_URL = "https://aqi.delhi.gov.in/api/v1/weather/public/current-conditions"
IST = "Asia/Kolkata"

AQI_COLS = [
    "station_id", "station_name", "ts", "lat", "lon", "aqi", "category",
    "predominant_pollutant", "is_reporting", "wind_speed", "wind_direction",
]


def format_at(at: str | pd.Timestamp | None = None) -> str:
    """Format an instant as the portal expects it (``YYYY-MM-DDTHH:MM``, IST)."""
    ts = pd.Timestamp(at) if at is not None else pd.Timestamp.now(tz=IST)
    ts = ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)
    return ts.strftime("%Y-%m-%dT%H:%M")


def fetch_live_aqi(
    at: str | pd.Timestamp | None = None,
    timeout: int = 60,
    retries: int = 3,
    backoff: float = 2.0,
) -> dict:
    """Fetch the raw JSON snapshot for ``at`` (default: now, IST).

    Retries on network errors and 5xx responses; the portal is occasionally slow.
    """
    import requests

    params = {"at": format_at(at)}
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(DELHI_AQI_URL, params=params, headers={"Accept": "application/json"},
                             timeout=timeout)
            if r.status_code >= 500:
                raise RuntimeError(f"Delhi AQI API {r.status_code}")
            r.raise_for_status()
            payload = r.json()
            if not payload.get("success") or not payload.get("data"):
                raise RuntimeError(f"Delhi AQI API returned no data: {str(payload)[:200]}")
            return payload
        except Exception as exc:  # noqa: BLE001 - retried below
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"Delhi AQI API failed after {retries} attempts: {last_exc}")


def normalise_live_aqi(payload: dict) -> pd.DataFrame:
    """Flatten one API payload into a station-level DataFrame."""
    data = payload.get("data") or {}
    fallback_ts = data.get("last_updated")
    rows = []
    for s in data.get("stations") or []:
        ts = s.get("last_reading_time") or fallback_ts
        rows.append({
            "station_id": s.get("station_id"),
            "station_name": s.get("station_name"),
            "ts": pd.to_datetime(ts, utc=True, errors="coerce").tz_localize(None) if ts else pd.NaT,
            "lat": s.get("latitude"),
            "lon": s.get("longitude"),
            "aqi": s.get("aqi_value"),
            "category": s.get("category"),
            "predominant_pollutant": s.get("predominant_pollutant"),
            "is_reporting": s.get("is_reporting"),
            "wind_speed": s.get("wind_speed"),
            "wind_direction": s.get("wind_direction"),
        })
    return pd.DataFrame(rows, columns=AQI_COLS)


def delhi_summary(payload: dict) -> dict:
    """City-level summary block (current AQI, GRAP stage, counts)."""
    data = payload.get("data") or {}
    return {
        **(data.get("delhi") or {}),
        "last_updated": data.get("last_updated"),
        "reporting_stations_count": data.get("reporting_stations_count"),
        "total_stations_count": data.get("total_stations_count"),
        "legend_counts": data.get("legend_counts") or {},
    }


def normalise_name(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def match_station_name(name: str, lookup: dict[str, str]) -> str | None:
    """Exact normalised match first, then a unique prefix match (either way).

    The portal uses shortened names ("IHBAS", "Burari") where the CPCB metadata
    has the full name ("IHBAS Dilshad Garden", "Burari Crossing").
    """
    key = normalise_name(name)
    if key in lookup:
        return lookup[key]
    candidates = {
        sid for full, sid in lookup.items()
        if full.startswith(key) or key.startswith(full)
    }
    return candidates.pop() if len(candidates) == 1 else None


def attach_site_ids(df: pd.DataFrame, meta_csv: str | Path) -> pd.DataFrame:
    """Map portal station names onto CPCB ``site_*`` ids from ``stations_meta.csv``.

    Adds ``site_id`` (NaN when there is no match) and keeps the portal uuid in
    ``api_station_id``.
    """
    meta = pd.read_csv(meta_csv)
    lookup = {normalise_name(n): sid for sid, n in zip(meta["station_id"], meta["station_name"])}
    out = df.copy()
    out["api_station_id"] = out["station_id"]
    out["site_id"] = out["station_name"].map(lambda n: match_station_name(n, lookup))
    return out


def fetch_aqi_frame(at: str | pd.Timestamp | None = None, meta_csv: str | Path | None = None) -> pd.DataFrame:
    """Fetch + normalise one snapshot, optionally attaching CPCB site ids."""
    df = normalise_live_aqi(fetch_live_aqi(at))
    if meta_csv is not None and len(df):
        df = attach_site_ids(df, meta_csv)
    return df


__all__ = [
    "AQI_COLS", "DELHI_AQI_URL", "DELHI_WEATHER_URL", "attach_site_ids",
    "delhi_summary", "fetch_aqi_frame", "fetch_live_aqi", "format_at",
    "match_station_name", "normalise_live_aqi", "normalise_name",
]
