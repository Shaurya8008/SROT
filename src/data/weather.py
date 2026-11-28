"""Hourly meteorological and live multi-pollutant station loaders for forecasting.

Provides:
- Open-Meteo Archive & Forecast hourly weather for Delhi (temperature, RH,
  surface pressure, precipitation, wind speed/direction, boundary layer height),
  with local Parquet caching so offline runs reuse cached weather cleanly.
- OpenAQ v3 recent multi-pollutant station observations (PM2.5, PM10, NO2, O3,
  SO2, CO) mapped onto ``configs/stations_meta.csv`` for live inference.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.data.delhi_aqi import IST, match_station_name, normalise_name
from src.utils.geo import haversine_km

logger = logging.getLogger(__name__)

OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENAQ_BASE_URL = "https://api.openaq.org/v3"
CPCB_PROVIDER_ID = 168

OPENMETEO_HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
]

WEATHER_COLS = [
    "ts",
    "temp_c",
    "rh",
    "pressure_hpa",
    "rainfall_mm",
    "wind_speed",
    "wind_dir",
    "blh",
]

# OpenAQ v3 parameter IDs -> canonical pollutant name and unit-conversion to ug/m3 (or mg/m3 for CO).
OPENAQ_PARAM_MAP = {
    2: ("pm25", "µg/m³", 1.0),
    1: ("pm10", "µg/m³", 1.0),
    5: ("no2", "µg/m³", 1.0),
    15: ("no2", "ppb", 1.88),     # 1 ppb NO2 ≈ 1.88 µg/m³ at 25°C, 1 atm
    3: ("o3", "µg/m³", 1.0),
    10: ("o3", "ppb", 1.96),      # 1 ppb O3 ≈ 1.96 µg/m³
    6: ("so2", "µg/m³", 1.0),
    101: ("so2", "ppb", 2.62),    # 1 ppb SO2 ≈ 2.62 µg/m³
    4: ("co", "µg/m³", 0.001),    # convert µg/m³ -> mg/m³ to match CPCB CO units
    102: ("co", "ppb", 0.00115),  # 1 ppb CO ≈ 1.15 µg/m³ = 0.00115 mg/m³
}


def _parse_openmeteo_payload(payload: dict) -> pd.DataFrame:
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame(columns=WEATHER_COLS)
    df = pd.DataFrame({
        "ts": pd.to_datetime(times, errors="coerce"),
        "temp_c": pd.to_numeric(hourly.get("temperature_2m"), errors="coerce"),
        "rh": pd.to_numeric(hourly.get("relative_humidity_2m"), errors="coerce"),
        "pressure_hpa": pd.to_numeric(hourly.get("surface_pressure"), errors="coerce"),
        "rainfall_mm": pd.to_numeric(hourly.get("precipitation"), errors="coerce"),
        # Open-Meteo wind_speed_10m defaults to km/h unless wind_speed_unit=ms is passed.
        "wind_speed": pd.to_numeric(hourly.get("wind_speed_10m"), errors="coerce"),
        "wind_dir": pd.to_numeric(hourly.get("wind_direction_10m"), errors="coerce"),
        "blh": pd.to_numeric(hourly.get("boundary_layer_height"), errors="coerce"),
    })
    return df.dropna(subset=["ts"]).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def fetch_openmeteo_archive(
    start_date: str,
    end_date: str,
    *,
    lat: float = 28.6139,
    lon: float = 77.2090,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch historical hourly meteorology in IST from Open-Meteo Archive."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": pd.Timestamp(start_date).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(end_date).strftime("%Y-%m-%d"),
        "hourly": ",".join(OPENMETEO_HOURLY_VARS),
        "wind_speed_unit": "ms",
        "timezone": IST,
    }
    resp = requests.get(OPENMETEO_ARCHIVE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return _parse_openmeteo_payload(resp.json())


def fetch_openmeteo_recent_and_forecast(
    *,
    lat: float = 28.6139,
    lon: float = 77.2090,
    past_days: int = 3,
    forecast_days: int = 4,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch recent observed + NWP forecast hourly meteorology in IST."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(OPENMETEO_HOURLY_VARS),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "wind_speed_unit": "ms",
        "timezone": IST,
    }
    resp = requests.get(OPENMETEO_FORECAST_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return _parse_openmeteo_payload(resp.json())


def load_or_fetch_weather(
    start_date: str,
    end_date: str,
    *,
    cache_path: str | Path | None = None,
    lat: float = 28.6139,
    lon: float = 77.2090,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load cached weather Parquet or download historical Open-Meteo chunks."""
    cache = Path(cache_path) if cache_path else None
    start_ts = pd.Timestamp(start_date).floor("h")
    end_ts = pd.Timestamp(end_date).floor("h")

    if cache and cache.is_file() and not refresh:
        cached = pd.read_parquet(cache)
        cached["ts"] = pd.to_datetime(cached["ts"])
        if cached["ts"].min() <= start_ts and cached["ts"].max() >= end_ts:
            return cached[cached["ts"].between(start_ts, end_ts)].reset_index(drop=True)

    # Open-Meteo archive handles multi-month chunks cleanly; split by year for reliability.
    frames: list[pd.DataFrame] = []
    cur = start_ts.normalize()
    last = end_ts.normalize()
    while cur <= last:
        chunk_end = min(last, cur + pd.Timedelta(days=180))
        try:
            frames.append(
                fetch_openmeteo_archive(
                    cur.strftime("%Y-%m-%d"),
                    chunk_end.strftime("%Y-%m-%d"),
                    lat=lat,
                    lon=lon,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Open-Meteo archive chunk %s..%s failed: %s", cur.date(), chunk_end.date(), exc)
        cur = chunk_end + pd.Timedelta(days=1)
        if cur <= last:
            time.sleep(0.3)

    if not frames:
        if cache and cache.is_file():
            cached = pd.read_parquet(cache)
            cached["ts"] = pd.to_datetime(cached["ts"])
            return cached
        return pd.DataFrame(columns=WEATHER_COLS)

    out = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["ts"])
        .drop_duplicates("ts", keep="last")
        .sort_values("ts")
        .reset_index(drop=True)
    )
    if cache is not None and not out.empty:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache, index=False)
    return out[out["ts"].between(start_ts, end_ts)].reset_index(drop=True)


def _match_openaq_location(loc: dict, meta: pd.DataFrame, lookup: dict[str, str]) -> tuple[str, float, float] | None:
    coords = loc.get("coordinates") or {}
    lat, lon = coords.get("latitude"), coords.get("longitude")
    if lat is None or lon is None:
        return None
    name = loc.get("name") or ""
    matched = match_station_name(name, lookup)
    if matched is None and name:
        # Try stripping common suffixes like ", Delhi - DPCC" or "- CPCB"
        cleaned = name.split(",")[0].split(" - ")[0].strip()
        matched = match_station_name(cleaned, lookup)
    if matched is None:
        dists = haversine_km(float(lat), float(lon), meta["lat"].to_numpy(float), meta["lon"].to_numpy(float))
        idx = int(np.argmin(dists))
        if dists[idx] <= 1.2:
            matched = str(meta.iloc[idx]["station_id"])
    if matched is None:
        return None
    return matched, float(lat), float(lon)


def fetch_openaq_recent_history(
    api_key: str,
    meta_csv: str | Path,
    bbox: dict,
    *,
    hours: int = 72,
    station_ids: list[str] | None = None,
    as_of: pd.Timestamp | None = None,
    timeout: int = 15,
) -> pd.DataFrame:
    """Fetch recent hourly multi-pollutant measurements from OpenAQ v3 in IST.

    Maps OpenAQ locations to canonical ``station_id`` values from ``meta_csv``.
    """
    if not api_key:
        raise ValueError("OPENAQ_API_KEY is required")
    meta = pd.read_csv(meta_csv)
    if station_ids:
        meta = meta[meta["station_id"].isin(set(station_ids))].copy()
    lookup = {normalise_name(n): sid for sid, n in zip(meta["station_id"], meta["station_name"])}

    end_utc = (
        pd.Timestamp(as_of).tz_localize(IST).tz_convert("UTC")
        if as_of is not None and pd.Timestamp(as_of).tzinfo is None
        else (pd.Timestamp(as_of).tz_convert("UTC") if as_of is not None else pd.Timestamp.now(tz="UTC"))
    )
    start_utc = end_utc - pd.Timedelta(hours=hours)
    headers = {"X-API-Key": api_key}
    box = f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']}"

    resp = requests.get(
        f"{OPENAQ_BASE_URL}/locations",
        headers=headers,
        params={"bbox": box, "providers_id": CPCB_PROVIDER_ID, "limit": 500},
        timeout=timeout,
    )
    resp.raise_for_status()
    locations = resp.json().get("results") or []

    tasks: list[tuple[str, float, float, str, int, float]] = []
    for loc in locations:
        if not loc.get("isMonitor"):
            continue
        matched = _match_openaq_location(loc, meta, lookup)
        if matched is None:
            continue
        sid, lat, lon = matched
        # Prefer ug/m3 sensors per pollutant when multiple sensors exist.
        chosen_sensors: dict[str, tuple[dict, float]] = {}
        for s in loc.get("sensors") or []:
            pid = (s.get("parameter") or {}).get("id")
            if pid not in OPENAQ_PARAM_MAP:
                continue
            pname, expected_unit, scale = OPENAQ_PARAM_MAP[pid]
            if pname not in chosen_sensors or expected_unit == "µg/m³":
                chosen_sensors[pname] = (s, scale)

        for pname, (sensor, scale) in chosen_sensors.items():
            tasks.append((sid, lat, lon, pname, int(sensor["id"]), scale))

    req_timeout = min(timeout, 5)
    limit = min(1000, hours + 12)
    from_iso = start_utc.isoformat()
    to_iso = end_utc.isoformat()

    session = requests.Session()
    session.headers.update(headers)

    def _fetch_sensor(item: tuple[str, float, float, str, int, float]) -> list[dict]:
        sid, lat, lon, pname, sensor_id, scale = item
        out_rows: list[dict] = []
        try:
            sr = session.get(
                f"{OPENAQ_BASE_URL}/sensors/{sensor_id}/hours",
                params={"datetime_from": from_iso, "datetime_to": to_iso, "limit": limit},
                timeout=req_timeout,
            )
            if sr.status_code != 200:
                return out_rows
            for rec in sr.json().get("results") or []:
                val = rec.get("value")
                if val is None:
                    continue
                cov = (rec.get("coverage") or {}).get("percentCoverage")
                if cov is not None and cov < 50:
                    continue
                ts_utc = pd.to_datetime(rec["period"]["datetimeFrom"]["utc"], utc=True, errors="coerce")
                if pd.isna(ts_utc):
                    continue
                ts_ist = ts_utc.tz_convert(IST).tz_localize(None).floor("h")
                out_rows.append({
                    "station_id": sid,
                    "ts": ts_ist,
                    "lat": lat,
                    "lon": lon,
                    "pname": pname,
                    "val": float(val) * scale,
                })
        except requests.RequestException:
            return out_rows
        return out_rows

    rows: list[dict] = []
    if tasks:
        with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as pool:
            futures = [pool.submit(_fetch_sensor, t) for t in tasks]
            done, pending = wait(futures, timeout=10)
            for fut in pending:
                fut.cancel()
            for fut in done:
                for rec in fut.result():
                    rows.append({
                        "station_id": rec["station_id"],
                        "ts": rec["ts"],
                        "lat": rec["lat"],
                        "lon": rec["lon"],
                        rec["pname"]: rec["val"],
                    })
    session.close()

    if not rows:
        return pd.DataFrame(columns=["station_id", "ts", "lat", "lon", "pm25", "pm10", "no2", "o3", "co", "so2"])

    raw = pd.DataFrame(rows)
    agg: dict[str, str] = {"lat": "first", "lon": "first"}
    for col in ("pm25", "pm10", "no2", "o3", "co", "so2"):
        if col in raw.columns:
            agg[col] = "mean"
        else:
            raw[col] = np.nan
            agg[col] = "mean"
    return raw.groupby(["station_id", "ts"], as_index=False).agg(agg).sort_values(["station_id", "ts"]).reset_index(drop=True)


__all__ = [
    "OPENAQ_PARAM_MAP",
    "WEATHER_COLS",
    "fetch_openaq_recent_history",
    "fetch_openmeteo_archive",
    "fetch_openmeteo_recent_and_forecast",
    "load_or_fetch_weather",
]
