"""Build the lightweight, offline Streamlit winter atlas from Phase 5 outputs."""

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import set_precision

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    processed = ROOT / "data/processed"
    assets = ROOT / "app/assets"
    assets.mkdir(exist_ok=True)
    wards = (
        gpd.read_file(ROOT / "data/raw/wards/delhi_wards.geojson")
        .set_index("Ward_No")
        .sort_index()
    )
    ids = wards.index.astype(str)
    fields = pd.read_parquet(
        processed / "pm25_field.parquet", columns=["ward", "ts", "pm25_idw"]
    )
    if fields.duplicated(["ward", "ts"]).any():
        raise ValueError("Expected unique ward-hours")
    fields["date"] = fields.ts.dt.normalize()
    daily = fields.groupby(["date", "ward"]).pm25_idw
    counts = daily.count().unstack().reindex(columns=ids)
    if set(fields.ward) != set(ids) or not counts.eq(24).all().all():
        raise ValueError("Atlas requires complete local days for every mapped ward")
    means = daily.mean().unstack().loc[:, ids]
    means.to_csv(assets / "ward_daily.csv", float_format="%.1f", index_label="date")

    labels = pd.read_parquet(processed / "station_labels.parquet")
    station_days = labels.groupby(
        ["ward", "station_id", labels.ts.dt.normalize().rename("date")]
    ).pm25
    station_days.agg(mean="mean", hours="count").to_csv(
        processed / "station_daily.csv", float_format="%.1f"
    )

    # Preserve shared boundaries while simplifying the map in metres.
    metric = wards.to_crs(32643).geometry
    geometry = (
        metric.simplify_coverage(70)
        if metric.is_valid_coverage()
        else metric.simplify(45)
    )
    wards.geometry = gpd.GeoSeries(
        set_precision(geometry.to_crs(4326), 0.0001), index=wards.index, crs=4326
    )
    geo = json.loads(wards[["WardName", "geometry"]].to_json())
    for feature in geo["features"]:
        feature["properties"]["WardName"] = feature["properties"]["WardName"].title()
    (assets / "wards.json").write_text(json.dumps(geo, separators=(",", ":")) + "\n")
    print(f"Exported {len(means)} days and {len(wards)} wards")


if __name__ == "__main__":
    main()
