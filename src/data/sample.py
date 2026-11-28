"""Sample Delhi data for offline development.

These helpers let the pipeline and dashboard run end-to-end without network access
or API keys. They are clearly synthetic and must never be presented as observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

try:
    import geopandas as gpd
except Exception:  # noqa: BLE001
    gpd = None  # type: ignore

DELHI_BBOX = {"west": 76.84, "south": 28.40, "east": 77.35, "north": 28.88}


def sample_wards(n: int = 12, seed: int = 7, bbox: dict | None = None):
    """Return a GeoDataFrame of synthetic ward polygons clipped to an ellipse."""
    bbox = bbox or DELHI_BBOX
    rng = np.random.default_rng(seed)
    west, south, east, north = bbox["west"], bbox["south"], bbox["east"], bbox["north"]
    dlat, dlon = (north - south) / n, (east - west) / n
    rows, geoms = [], []
    k = 0
    for i in range(n):
        for j in range(n):
            clat, clon = south + (i + 0.5) * dlat, west + (j + 0.5) * dlon
            u = (clat - (south + north) / 2) / ((north - south) / 2)
            v = (clon - (west + east) / 2) / ((east - west) / 2)
            if u * u + v * v > 1.0:
                continue
            k += 1
            wid = f"W{k:03d}"
            ring = [
                (west + j * dlon, south + i * dlat),
                (west + (j + 1) * dlon, south + i * dlat),
                (west + (j + 1) * dlon, south + (i + 1) * dlat),
                (west + j * dlon, south + (i + 1) * dlat),
                (west + j * dlon, south + i * dlat),
            ]
            geoms.append(Polygon(ring))
            rows.append({
                "ward": wid,
                "ward_name": f"Sample Ward {k}",
                "centroid_lat": clat,
                "centroid_lon": clon,
                "area_km2": 1.0,
                "road_density_km_per_km2": float(rng.uniform(4, 14)),
                "dist_industrial_km": float(rng.uniform(1, 12)),
                "n_construction": int(rng.integers(0, 6)),
            })
    df = pd.DataFrame(rows)
    df["lat"], df["lon"] = df["centroid_lat"], df["centroid_lon"]
    if gpd is None:
        return df
    return gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")


def sample_stations(wards, n: int = 14, seed: int = 7) -> pd.DataFrame:
    """Pick a subset of wards to act as CPCB-style monitoring stations."""
    rng = np.random.default_rng(seed)
    ids = np.asarray(wards["ward"], dtype=object)
    chosen = rng.choice(ids, size=min(n, len(ids)), replace=False)
    w = wards.set_index("ward").loc[list(chosen)].reset_index()
    return pd.DataFrame({
        "station_id": [f"S{i:02d}" for i in range(len(w))],
        "ward": w["ward"].to_numpy(),
        "lat": w["centroid_lat"].to_numpy(float),
        "lon": w["centroid_lon"].to_numpy(float),
    })


def sample_station_hourly(stations: pd.DataFrame, start: str, end: str, seed: int = 11) -> pd.DataFrame:
    """Synthetic hourly pollutant series for each station."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, end, freq="h")
    hours = ts.hour.to_numpy()
    frames = []
    for _, s in stations.iterrows():
        base = 80 + 60 * rng.random()
        diurnal = 25 * np.sin((hours - 8) / 24 * 2 * np.pi)
        noise = rng.normal(0, 8, len(ts))
        pm25 = np.clip(base + diurnal + noise, 5, None)
        o3_diurnal = 38 + 26 * np.sin((hours - 9) / 24 * 2 * np.pi)
        frames.append(pd.DataFrame({
            "station_id": s["station_id"],
            "ts": ts,
            "lat": s["lat"],
            "lon": s["lon"],
            "pm25": pm25,
            "pm10": pm25 * rng.uniform(1.5, 2.2),
            "no2": np.clip(pm25 * 0.45 + rng.normal(0, 5, len(ts)), 1, None),
            "o3": np.clip(o3_diurnal - 0.08 * pm25 + rng.normal(0, 4, len(ts)), 2, None),
            "co": np.clip(pm25 * 0.008 + rng.normal(0, 0.1, len(ts)), 0.1, None),
            "so2": np.clip(pm25 * 0.08 + rng.normal(0, 3, len(ts)), 1, None),
            "nh3": np.clip(pm25 * 0.22 + rng.normal(0, 4, len(ts)), 2, None),
        }))
    return pd.concat(frames, ignore_index=True)


def sample_fires(start: str, end: str, seed: int = 5, n: int = 40) -> pd.DataFrame:
    """A handful of synthetic stubble fires north-west of Delhi."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, end, freq="h")
    idx = rng.integers(0, len(ts), n)
    return pd.DataFrame({
        "lat": rng.uniform(29.0, 31.5, n),
        "lon": rng.uniform(74.5, 77.0, n),
        "acq_ts": ts.to_numpy()[idx],
        "frp": rng.uniform(2, 40, n),
    })


def ward_hour_grid(wards, start: str, end: str, freq: str = "h") -> pd.DataFrame:
    """Cartesian product of wards x timestamps -> columns ['ward', 'ts']."""
    ts = pd.date_range(start, end, freq=freq)
    ward_ids = np.asarray(wards["ward"], dtype=object)
    return pd.DataFrame(
        [(w, t) for w in ward_ids for t in ts],
        columns=["ward", "ts"],
    )


__all__ = [
    "DELHI_BBOX",
    "sample_fires",
    "sample_station_hourly",
    "sample_stations",
    "sample_wards",
    "ward_hour_grid",
]
