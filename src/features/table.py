"""Phase 4: build the ward x hour feature table.

Joins static ward features, station targets, fire features, and (optional) wind/met
features into a single parquet keyed by (ward, ts). Every stage is optional so the
builder degrades gracefully when a source is missing (e.g. no ERA5 yet).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.geo import haversine_km

TIME_FEATURES = ("hour", "weekday", "month")


def _ensure_ts(df: pd.DataFrame, col: str = "ts") -> pd.DataFrame:
    d = df.copy()
    d[col] = pd.to_datetime(d[col])
    return d


def add_time_features(df: pd.DataFrame, ts_col: str = "ts") -> pd.DataFrame:
    d = df.copy()
    ts = pd.to_datetime(d[ts_col])
    d["hour"] = ts.dt.hour
    d["weekday"] = ts.dt.day_of_week
    d["month"] = ts.dt.month
    return d


def nearest_ward(lat: float, lon: float, wards_static: pd.DataFrame) -> str:
    """Return the ward whose centroid is closest to (lat, lon)."""
    if "centroid_lat" in wards_static.columns and "centroid_lon" in wards_static.columns:
        clat = wards_static["centroid_lat"].to_numpy(float)
        clon = wards_static["centroid_lon"].to_numpy(float)
    else:
        # fall back: wards_static has lat/lon
        clat = wards_static.get("lat", wards_static.get("centroid_lat")).to_numpy(float)
        clon = wards_static.get("lon", wards_static.get("centroid_lon")).to_numpy(float)
    d = haversine_km(lat, lon, clat, clon)
    return str(wards_static.iloc[int(np.argmin(d))]["ward"])


def _attach_static(df: pd.DataFrame, wards_static: pd.DataFrame) -> pd.DataFrame:
    static_cols = [c for c in wards_static.columns if c != "geometry"]
    return df.merge(wards_static[static_cols], on="ward", how="left", suffixes=("", "_static"))


def build_feature_table(
    wards_static: pd.DataFrame,
    stations_hourly: pd.DataFrame | None = None,
    fires_features: pd.DataFrame | None = None,
    wind: pd.DataFrame | None = None,
    satellite: pd.DataFrame | None = None,
    festival_flags: dict | None = None,
    ward_hour_grid: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the feature table.

    If `stations_hourly` is given, rows are station-hours mapped to their nearest
    ward (training rows for Model A). Otherwise, if `ward_hour_grid` (ward, ts)
    is given, a full ward x hour grid is produced. Otherwise, static features only.
    """
    # Base
    if stations_hourly is not None and not stations_hourly.empty:
        st = _ensure_ts(stations_hourly)
        # map each station to nearest ward
        wards = wards_static.copy()
        def _nw(row):
            return nearest_ward(float(row["lat"]), float(row["lon"]), wards)
        st["ward"] = st.apply(_nw, axis=1)
        base = st.copy()
    elif ward_hour_grid is not None and not ward_hour_grid.empty:
        base = _ensure_ts(ward_hour_grid)
        if "ward" not in base.columns:
            raise ValueError("ward_hour_grid must contain 'ward'")
    else:
        base = wards_static[["ward"]].copy()

    # attach static ward features
    base = _attach_static(base, wards_static)

    # fires
    if fires_features is not None and not fires_features.empty:
        ff = _ensure_ts(fires_features)
        if "ts" in base.columns:
            base = base.merge(ff, on=["ward", "ts"], how="left")
        else:
            base = base.merge(ff, on="ward", how="left")

    # wind
    if wind is not None and not wind.empty:
        w = _ensure_ts(wind)
        if "ts" in base.columns and "ts" in w.columns:
            base = base.merge(w, on=["ward", "ts"], how="left")
        else:
            base = base.merge(w, on="ward", how="left")

    # satellite
    if satellite is not None and not satellite.empty:
        s = _ensure_ts(satellite)
        if "ts" in base.columns and "ts" in s.columns:
            base = base.merge(s, on=["ward", "ts"], how="left")
        else:
            base = base.merge(s, on="ward", how="left")

    # time features
    if "ts" in base.columns:
        base = add_time_features(base)

    # festival flag
    if "ts" in base.columns:
        if festival_flags:
            d = pd.to_datetime(base["ts"]).dt.date
            base["festival_flag"] = d.map(lambda x: festival_flags.get(x, 0)).astype(int)
        else:
            if "festival_flag" not in base.columns:
                base["festival_flag"] = 0

    return base.reset_index(drop=True)


def validate_feature_table(df: pd.DataFrame) -> None:
    """Lightweight schema check for the feature table."""
    required = ["ward"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"feature table missing columns: {missing}")
    if df["ward"].isna().any():
        raise ValueError("feature table has null ward ids")
    if df["ward"].duplicated().any() and "ts" not in df.columns:
        raise ValueError("feature table has duplicate ward ids")
    if "ts" in df.columns and df.duplicated(["ward", "ts"]).any():
        raise ValueError("feature table has duplicate (ward, ts) rows")


__all__ = [
    "TIME_FEATURES",
    "add_time_features",
    "build_feature_table",
    "nearest_ward",
    "validate_feature_table",
]
