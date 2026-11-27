"""Prepare winter CPCB observations and eligible PM2.5 training labels."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pipeline import load_station_data, load_ward_data
from src.utils.config import load_config, period_hours, resolve
from src.utils.validate import check_columns

MIN_COMPLETENESS = 0.60


def main() -> None:
    cfg = load_config()
    hours = period_hours(cfg["period"])
    cfg["period"] = {"start": str(hours[0]), "end": str(hours[-1])}
    stations = load_station_data(cfg, use_sample=False)
    check_columns(stations, "stations_hourly")

    if not resolve(cfg["wards"]["path"]).exists():
        raise FileNotFoundError("Real ward polygons are required to create station labels")
    wards = load_ward_data(cfg)
    locations = stations[["station_id", "lat", "lon"]].drop_duplicates()
    points = gpd.GeoDataFrame(locations, geometry=gpd.points_from_xy(locations.lon, locations.lat), crs=wards.crs)
    matches = gpd.sjoin(points, wards[["ward", "geometry"]], how="left", predicate="within")
    report = matches.set_index("station_id")[["ward"]].copy()
    if report.index.has_duplicates:
        raise ValueError("A station has multiple locations or matched more than one ward")
    report["completeness"] = stations.groupby("station_id")["pm25"].count() / len(hours)
    report["eligible_for_training"] = report["ward"].notna() & report["completeness"].ge(MIN_COMPLETENESS)

    eligible = report.loc[report["eligible_for_training"], ["ward"]]
    label_cols = ["station_id", "ts", "lat", "lon", "pm25", "quality_flag"]
    labels = stations.loc[stations["pm25"].notna(), label_cols].merge(
        eligible, left_on="station_id", right_index=True, validate="many_to_one"
    )
    if labels.empty:
        raise ValueError("No stations have enough PM2.5 coverage within the ward boundary")

    processed = resolve(cfg["paths"]["processed"])
    reports = resolve("reports")
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=processed) as tmp:
        staged = Path(tmp)
        stations.to_parquet(staged / "stations_hourly.parquet", index=False)
        labels.to_parquet(staged / "station_labels.parquet", index=False)
        report.sort_values("completeness").to_csv(staged / "station_completeness.csv")
        for name in ("stations_hourly.parquet", "station_labels.parquet"):
            (staged / name).replace(processed / name)
        (staged / "station_completeness.csv").replace(reports / "station_completeness.csv")

    print(f"Wrote {len(stations):,} observations from {len(report)} stations")
    print(f"Wrote {len(labels):,} training labels from {len(eligible)} stations")


if __name__ == "__main__":
    main()
