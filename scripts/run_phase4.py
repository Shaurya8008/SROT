"""Phase 4: feature table -> data/processed/features.parquet"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src.features.fire_cone import FIRE_LOOKBACK_HOURS, upwind_fire_features
from src.features.table import build_feature_table, validate_feature_table
from src.utils.config import load_config, resolve

cfg = load_config()
proc = resolve(cfg["paths"]["processed"])
wards = pd.read_parquet(proc / "ward_static.parquet") if (proc / "ward_static.parquet").exists() else None
if wards is None:
    # fall back to centroids + minimal static
    wc = pd.read_parquet(proc / "ward_centroids.parquet")
    wards = wc.rename(columns={"lat": "centroid_lat", "lon": "centroid_lon"})
    wards["area_km2"] = 1.0

fires_path = proc / "fires.parquet"
wind_path = proc / "wind.parquet"
wind = pd.read_parquet(wind_path) if wind_path.exists() else None
fires_feat = None
if fires_path.exists() and wind is not None:
    fires = pd.read_parquet(fires_path)
    lookback = pd.Timedelta(hours=FIRE_LOOKBACK_HOURS)
    wind_times = pd.to_datetime(wind["ts"], utc=True)
    if {"coverage_start_utc", "coverage_end_utc"}.issubset(fires.attrs):
        first = pd.Timestamp(fires.attrs["coverage_start_utc"])
        end = pd.Timestamp(fires.attrs["coverage_end_utc"])
        covered = wind_times.between(first + lookback, end, inclusive="left")
    else:
        # Older samples lack requested-date metadata. Use the conservative observed span.
        fire_times = pd.to_datetime(fires["acq_ts"], utc=True)
        covered = wind_times.between(fire_times.min() + lookback, fire_times.max())
    if covered.any():
        wards_c = pd.read_parquet(proc / "ward_centroids.parquet")
        fires_feat = upwind_fire_features(wards_c, fires, wind.loc[covered])

# CPCB and the feature table use naive Delhi wall-clock timestamps for their join keys.
for frame in (wind, fires_feat):
    if frame is not None and frame["ts"].dt.tz is not None:
        frame["ts"] = frame["ts"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

ward_grid = wind[["ward", "ts"]] if wind is not None else None
sat = pd.read_parquet(proc / "satellite.parquet") if (proc / "satellite.parquet").exists() else None

features = build_feature_table(wards, fires_features=fires_feat, wind=wind, satellite=sat, ward_hour_grid=ward_grid)
validate_feature_table(features)

outputs = {"features.parquet": features}
labels_path = proc / "station_labels.parquet"
if labels_path.exists() and ward_grid is not None:
    labels = pd.read_parquet(labels_path)
    training = labels.merge(features, on=["ward", "ts"], how="left", validate="many_to_one", indicator=True)
    if training["_merge"].ne("both").any() or training.duplicated(["station_id", "ts"]).any():
        raise ValueError("Expected one ward-hour feature match per station-hour label")
    outputs["training_features.parquet"] = training.drop(columns="_merge")

with TemporaryDirectory(dir=proc) as tmp:
    for name, frame in outputs.items():
        frame.to_parquet(Path(tmp) / name, index=False)
    for name, frame in outputs.items():
        (Path(tmp) / name).replace(proc / name)
        print(f"Wrote {len(frame):,} rows to {proc / name}")
