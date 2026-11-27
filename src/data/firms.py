"""NASA FIRMS active fires (needs a free MAP_KEY: https://firms.modaps.eosdis.nasa.gov/api/).
URL pattern and day limits can change: verify against the FIRMS API docs before a long pull."""
import io
import time

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
FIRMS_COLUMNS = {"latitude", "longitude", "acq_date", "acq_time", "frp", "confidence"}


def fetch_firms(map_key: str, source: str, bbox: dict, start: str, end: str, chunk_days: int = 5, pause_s: float = 1.0) -> pd.DataFrame:
    area = f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']}"
    first, last = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    frames = []
    retry = Retry(total=2, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for d0 in pd.date_range(first, last, freq=f"{chunk_days}D"):
            n = min(chunk_days, (last - d0).days + 1)
            url = f"{BASE}/{map_key}/{source}/{area}/{n}/{d0:%Y-%m-%d}"
            try:
                response = session.get(url, timeout=60)
                response.raise_for_status()
            except requests.RequestException as exc:
                # FIRMS embeds credentials in the URL, including in requests exceptions.
                raise RuntimeError(f"FIRMS request for {d0:%Y-%m-%d} failed ({type(exc).__name__})") from None
            try:
                chunk = pd.read_csv(io.StringIO(response.text))
            except (pd.errors.ParserError, pd.errors.EmptyDataError):
                raise ValueError(f"FIRMS returned invalid CSV for {d0:%Y-%m-%d}") from None
            if not FIRMS_COLUMNS.issubset(chunk.columns):
                raise ValueError(f"FIRMS returned an unexpected response for {d0:%Y-%m-%d}")
            frames.append(chunk)
            time.sleep(pause_s)
    if not frames:
        return pd.DataFrame(columns=["lat", "lon", "acq_ts", "frp", "confidence"])
    return normalise_firms(pd.concat(frames, ignore_index=True))


def normalise_firms(df: pd.DataFrame) -> pd.DataFrame:
    """FIRMS CSV -> lat, lon, acq_ts (UTC), frp, confidence. Drops low-confidence VIIRS detections."""
    d = df.copy()
    t = d["acq_time"].astype(int).astype(str).str.zfill(4)
    d["acq_ts"] = pd.to_datetime(d["acq_date"].astype(str) + " " + t.str[:2] + ":" + t.str[2:], utc=True).dt.tz_localize(None)
    d = d.rename(columns={"latitude": "lat", "longitude": "lon"})
    if "confidence" in d.columns:
        if pd.api.types.is_numeric_dtype(d["confidence"]):      # MODIS-style 0-100
            d = d[d["confidence"] >= 30]
        else:                                                    # VIIRS-style l / n / h
            d = d[d["confidence"].astype(str).str.lower().isin(["n", "h", "nominal", "high"])]
    keep = [c for c in ["lat", "lon", "acq_ts", "frp", "confidence"] if c in d.columns]
    return d[keep].drop_duplicates().reset_index(drop=True)
