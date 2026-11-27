"""Fetch OSM layers with osmnx (needs internet). Cached to GeoPackage so you only download once."""
from pathlib import Path

import geopandas as gpd

LAYERS = {
    "roads": {"highway": ["motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "service"]},
    "industrial": {"landuse": "industrial"},
    "construction": {"landuse": "construction"},
    "landfill": {"landuse": "landfill"},
}
KEEP = {"roads": ["highway"], "industrial": ["landuse"], "construction": ["landuse"], "landfill": ["landuse"]}


def fetch_osm_layers(bbox: dict, cache_dir) -> dict:
    import osmnx as ox  # optional dependency: pip install -e ".[osm]"

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, tags in LAYERS.items():
        f = cache_dir / f"{name}.gpkg"
        if f.exists():
            out[name] = gpd.read_file(f)
            continue
        # osmnx >= 2: bbox is (west, south, east, north)
        gdf = ox.features_from_bbox(bbox=(bbox["west"], bbox["south"], bbox["east"], bbox["north"]), tags=tags)
        gdf = gdf.reset_index(drop=True)
        cols = [c for c in KEEP[name] if c in gdf.columns]
        gdf = gdf[cols + ["geometry"]]
        if name == "roads":
            gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString"])]
            gdf["highway"] = gdf["highway"].astype(str)
        gdf.to_file(f, driver="GPKG")
        out[name] = gdf
    return out
