"""Observed pollutant context without inferring an emission source."""

import numpy as np
import pandas as pd

from src.utils.geo import haversine_km


def nearest_fresh_pollutant(stations: pd.DataFrame, lat: float, lon: float) -> dict | None:
    """Return the nearest fresh station that reports a recognized AQI lead pollutant."""
    eligible = stations.loc[stations.status.eq("Fresh") & stations.predominant_pollutant.notna()].copy()
    eligible["lat"] = pd.to_numeric(eligible.lat, errors="coerce")
    eligible["lon"] = pd.to_numeric(eligible.lon, errors="coerce")
    eligible = eligible.dropna(subset=["lat", "lon"])
    if eligible.empty:
        return None
    distance = haversine_km(float(lat), float(lon), eligible.lat.to_numpy(), eligible.lon.to_numpy())
    index = int(np.argmin(distance))
    row = eligible.iloc[index]
    return {
        "station_name": str(row.station_name),
        "predominant_pollutant": str(row.predominant_pollutant),
        "aqi": float(row.aqi),
        "distance_km": float(distance[index]),
        "updated": row.updated,
    }
