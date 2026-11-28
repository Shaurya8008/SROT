"""Lightweight schema checks (swap for pandera later if you like)."""
import pandas as pd

SCHEMAS = {
    "stations_hourly": ["station_id", "ts", "lat", "lon", "pm25", "pm10", "no2", "o3", "co", "so2", "nh3", "quality_flag"],
    "ward_static": ["ward", "area_km2", "centroid_lat", "centroid_lon"],
    "fires": ["lat", "lon", "acq_ts", "frp"],
    "fire_features": ["ward", "ts", "upwind_fire_50km", "upwind_fire_100km", "upwind_fire_200km", "upwind_frp_sum_200km"],
}


def check_columns(df: pd.DataFrame, name: str) -> None:
    missing = [c for c in SCHEMAS[name] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")


def check_wards(gdf) -> None:
    if "ward" not in gdf.columns:
        raise ValueError("wards: missing 'ward' column")
    if gdf["ward"].isna().any():
        raise ValueError("wards: null ward ids")
    if not gdf["ward"].is_unique:
        raise ValueError("wards: duplicate ward ids")
    if gdf.geometry.isna().any() or (~gdf.geometry.is_valid).any():
        raise ValueError("wards: null or invalid geometries")
