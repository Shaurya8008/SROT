"""Phase 6: export experimental source proxies and heuristic PM2.5 bounds."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attribution.source_attribution import SourceAttributionModel
from src.models.baseline import hourly_idw
from src.models.pm25_field import PM25FieldModel
from src.utils.confidence import confidence_label
from src.utils.config import load_config, resolve
from src.utils.geo import haversine_km

DEFAULT_DATES = (
    "2025-10-20",  # Diwali
    "2025-10-21",  # Post-Diwali
    "2025-11-01",  # Atlas opening / early stubble
    "2025-11-05",  # Stubble peak
    "2025-11-15",  # Mid-November episode
    "2025-12-15",  # December winter
    "2026-01-15",  # January cold-wave / fog
    "2026-02-15",  # Late winter
)


def nearest_station_distances(wards: pd.DataFrame, stations: pd.DataFrame) -> pd.Series:
    """Return distance (km) from each ward centroid to the nearest qualifying station."""
    st_pts = stations[["station_id", "lat", "lon"]].drop_duplicates()
    w_pts = wards[["ward", "centroid_lat", "centroid_lon"]].drop_duplicates("ward")
    d = haversine_km(
        w_pts["centroid_lat"].to_numpy(float)[:, None],
        w_pts["centroid_lon"].to_numpy(float)[:, None],
        st_pts["lat"].to_numpy(float),
        st_pts["lon"].to_numpy(float),
    )
    nearest = pd.Series(d.min(axis=1), index=w_pts["ward"].astype(str))
    return wards["ward"].astype(str).map(nearest)


def heuristic_bounds(pm25: np.ndarray, nearest_km: np.ndarray, has_station: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uncalibrated distance-tiered band around the IDW PM2.5 estimate.

    Wards with a monitor or nearest monitor <= 2 km get +-10% (high confidence),
    2-5 km get +-15% (medium confidence, passes 1.35x gate),
    and > 5 km get +-25% (low confidence, gated to local verification).
    """
    frac = np.where(has_station | (nearest_km <= 2.0), 0.10, np.where(nearest_km <= 5.0, 0.15, 0.25))
    lo = np.maximum(pm25 * (1.0 - frac), 0.0)
    hi = pm25 * (1.0 + frac)
    return lo, hi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-days", action="store_true", help="Export all 151 days instead of episode dates.")
    args = parser.parse_args()

    config = load_config()
    processed = resolve(config["paths"]["processed"])

    grid = pd.read_parquet(processed / "features.parquet")
    fields = pd.read_parquet(processed / "pm25_field.parquet", columns=["ward", "ts", "pm25_idw"])
    stations_all = pd.read_parquet(processed / "stations_hourly.parquet")
    labels = pd.read_parquet(processed / "station_labels.parquet", columns=["station_id", "ward"])
    model_a = PM25FieldModel.load(processed / "model_a.joblib")

    qualifying_ids = set(labels["station_id"].unique())
    monitored_wards = set(labels["ward"].astype(str).unique())
    stations = stations_all[stations_all["station_id"].isin(qualifying_ids)].copy()

    grid = grid.merge(fields, on=["ward", "ts"], how="inner")
    if not args.all_days:
        keep_dates = {pd.Timestamp(d).date() for d in DEFAULT_DATES}
        grid = grid[pd.to_datetime(grid["ts"]).dt.date.isin(keep_dates)].copy()
        stations = stations[pd.to_datetime(stations["ts"]).dt.date.isin(keep_dates)].copy()

    if grid.empty:
        raise ValueError("No matching ward-hours found for Phase 6 export")

    points = grid[["ward", "ts", "centroid_lat", "centroid_lon"]].rename(
        columns={"centroid_lat": "lat", "centroid_lon": "lon"}
    )
    for col in ("pm10", "no2", "co", "so2"):
        if col in stations.columns:
            grid[col] = hourly_idw(stations, points, "ward", value_col=col)

    grid["pm25"] = grid["pm25_idw"]
    grid["has_station"] = grid["ward"].astype(str).isin(monitored_wards)
    nearest_km = nearest_station_distances(grid, stations).to_numpy(float)

    print(f"Attributing {len(grid):,} ward-hours across {grid['ward'].nunique()} wards...", flush=True)
    attr = SourceAttributionModel(pm25_model=model_a, shap_weight=0.6)
    shares = attr.attribute(grid)

    lo, hi = heuristic_bounds(
        shares["pm25"].to_numpy(float),
        nearest_km,
        grid["has_station"].to_numpy(bool),
    )
    shares["lo"] = np.round(lo, 1)
    shares["hi"] = np.round(hi, 1)
    shares["pm25"] = np.round(shares["pm25"], 1)
    shares["has_station"] = grid["has_station"].to_numpy(bool)
    shares["nearest_km"] = np.round(nearest_km, 2)
    shares["confidence"] = [confidence_label(l_val, h_val) for l_val, h_val in zip(shares["lo"], shares["hi"])]

    out_path = processed / "source_shares.parquet"
    with TemporaryDirectory(dir=processed) as tmp:
        staging = Path(tmp) / "source_shares.parquet"
        shares.to_parquet(staging, index=False)
        staging.replace(out_path)

    print(f"Wrote {len(shares):,} rows to {out_path}", flush=True)


if __name__ == "__main__":
    main()
