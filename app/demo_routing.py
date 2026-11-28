"""Map stations to MCD wards and route them to simulated zonal inboxes."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def routing_data():
    wards = pd.read_parquet(
        ROOT / "data/processed/ward_centroids.parquet",
        columns=["ward", "ward_name", "lat", "lon"],
    ).sort_values("ward", key=lambda x: x.astype(int)).reset_index(drop=True)
    if len(wards) != 250 or wards.ward.nunique() != 250:
        raise ValueError("Demo routing requires 250 unique ward centroids")
    zones = pd.read_csv(ROOT / "configs/ward_zones_2022.csv", dtype={"ward": str})
    if len(zones) != 250 or zones.ward.nunique() != 250 or zones.mcd_zone.nunique() != 12:
        raise ValueError("Ward-zone mapping must contain 250 unique wards in 12 zones")
    wards["ward"] = wards.ward.astype(str)
    wards = wards.merge(zones[["ward", "mcd_zone"]], on="ward", validate="1:1")
    if len(wards) != 250 or wards.mcd_zone.isna().any():
        raise ValueError("Every mapped ward must have one MCD zone")
    wards["demo_office"] = "Demo inbox · " + wards.mcd_zone
    features = json.loads((ROOT / "app/assets/wards.json").read_text())["features"]
    polygons = [(str(f["id"]), shape(f["geometry"])) for f in features]
    return wards, polygons


def route_location(lat, lon) -> dict:
    """Locate a station in a ward, then assign its mapped MCD zone demo inbox."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError) as exc:
        raise ValueError("Station coordinates are required for demo routing") from exc
    if not np.isfinite([lat, lon]).all() or not (28.0 <= lat <= 29.2 and 76.5 <= lon <= 77.7):
        raise ValueError("Station coordinates fall outside the Delhi demo area")
    wards, polygons = routing_data()
    point = Point(lon, lat)
    matches = [ward for ward, polygon in polygons if polygon.covers(point)]
    if matches:
        ward_id = min(matches, key=int)
        basis = "inside mapped ward"
    else:
        delta = np.square(wards.lat.to_numpy() - lat) + np.square(wards.lon.to_numpy() - lon)
        ward_id = str(wards.iloc[int(delta.argmin())].ward)
        basis = "nearest ward centroid; verify boundary"
    row = wards.loc[wards.ward.astype(str).eq(ward_id)].iloc[0]
    return {"ward": ward_id, "ward_name": row.ward_name,
            "mcd_zone": row.mcd_zone,
            "assigned_office": row.demo_office, "routing_basis": basis}
