"""Audit held-out IDW error against distance to another reporting monitor."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.baseline import hourly_idw
from src.utils.geo import haversine_km

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/training_features.parquet"
REPORT = ROOT / "reports/pm25_distance_audit.json"
BINS = [0, 2, 5, 10, np.inf]
LABELS = ["0–2 km", "2–5 km", "5–10 km", ">10 km"]


def audit(rows: pd.DataFrame) -> dict:
    if rows.duplicated(["station_id", "ts"]).any():
        raise ValueError("Station-hour rows must be unique")
    rows = rows.loc[rows.pm25.notna(), ["station_id", "ts", "lat", "lon", "pm25"]].copy()
    prediction = hourly_idw(rows, rows, "station_id", exclude_self=True)
    sites = rows[["station_id", "lat", "lon"]].drop_duplicates().set_index("station_id")
    observations = rows.pivot(index="ts", columns="station_id", values="pm25").reindex(columns=sites.index)
    coords = sites[["lat", "lon"]].to_numpy(float)
    distance = haversine_km(coords[:, 0, None], coords[:, 1, None],
                            coords[:, 0], coords[:, 1])
    np.fill_diagonal(distance, np.inf)
    available = observations.notna().to_numpy()
    nearest = np.min(np.where(available[:, None, :], distance[None, :, :], np.inf), axis=2)
    time_idx = observations.index.get_indexer(rows.ts)
    site_idx = sites.index.get_indexer(rows.station_id)
    rows["predicted"] = prediction
    rows["nearest_km"] = nearest[time_idx, site_idx]
    rows = rows[np.isfinite(rows.predicted) & np.isfinite(rows.nearest_km)].copy()
    rows["absolute_error"] = (rows.predicted - rows.pm25).abs()
    rows["distance_band"] = pd.cut(rows.nearest_km, BINS, labels=LABELS,
                                    include_lowest=True, right=True)
    bands = {}
    for band, part in rows.groupby("distance_band", observed=True):
        bands[str(band)] = {
            "station_hours": len(part),
            "stations": int(part.station_id.nunique()),
            "mae_ug_m3": round(float(part.absolute_error.mean()), 2),
            "p90_absolute_error_ug_m3": round(float(part.absolute_error.quantile(0.9)), 2),
        }
    return {
        "method": "Same-hour inverse-distance weighting, target station excluded",
        "station_hours": len(rows),
        "stations": int(rows.station_id.nunique()),
        "pooled_mae_ug_m3": round(float(rows.absolute_error.mean()), 2),
        "distance_to_nearest_other_reporting_monitor": bands,
        "limitation": "These are station-site errors, not calibrated prediction intervals for unmonitored wards.",
    }


def main() -> None:
    result = audit(pd.read_parquet(TRAIN))
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
