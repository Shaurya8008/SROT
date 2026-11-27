"""Phase 1: static ward features from OSM layers (roads, industry, construction, landfill)."""
import geopandas as gpd
import numpy as np
import pandas as pd

ROAD_CLASSES = ["motorway", "primary", "secondary", "local"]


def road_class(h: str) -> str:
    h = str(h).lower()
    if "motorway" in h or "trunk" in h:
        return "motorway"
    if "primary" in h:
        return "primary"
    if "secondary" in h or "tertiary" in h:
        return "secondary"
    return "local"


def _empty(layer) -> bool:
    return layer is None or len(layer) == 0


def _nearest_km(points: gpd.GeoDataFrame, layer, metric_crs: str) -> pd.Series:
    if _empty(layer):
        return pd.Series(np.nan, index=points.index)
    lay = layer.to_crs(metric_crs)[["geometry"]]
    j = gpd.sjoin_nearest(points[["geometry"]], lay, distance_col="d")
    return j.groupby(level=0)["d"].min().reindex(points.index) / 1000.0


def compute_static(wards, roads=None, industrial=None, construction=None, landfill=None, metric_crs="EPSG:32643") -> pd.DataFrame:
    """Return one row per ward. Distances/lengths are computed in a metric CRS."""
    w = wards[["ward", "geometry"]].to_crs(metric_crs).reset_index(drop=True)
    out = pd.DataFrame({"ward": w["ward"], "area_km2": w.geometry.area / 1e6})
    cen = gpd.GeoSeries(w.geometry.centroid, crs=metric_crs)
    cen_ll = cen.to_crs("EPSG:4326")
    out["centroid_lat"], out["centroid_lon"] = cen_ll.y.values, cen_ll.x.values

    # road length by class (km) and density (km per km2)
    for c in ROAD_CLASSES:
        out[f"road_len_km_{c}"] = 0.0
    if not _empty(roads):
        r = roads.to_crs(metric_crs).copy()
        r["cls"] = r["highway"].map(road_class)
        inter = gpd.overlay(r[["cls", "geometry"]], w, how="intersection", keep_geom_type=True)
        inter["len_km"] = inter.geometry.length / 1000.0
        piv = inter.pivot_table(index="ward", columns="cls", values="len_km", aggfunc="sum").reindex(columns=ROAD_CLASSES).fillna(0.0)
        for c in ROAD_CLASSES:
            out[f"road_len_km_{c}"] = out["ward"].map(piv[c]).fillna(0.0)
    out["road_len_km_total"] = out[[f"road_len_km_{c}" for c in ROAD_CLASSES]].sum(axis=1)
    out["road_density_km_per_km2"] = out["road_len_km_total"] / out["area_km2"]

    pts = gpd.GeoDataFrame({"ward": w["ward"]}, geometry=cen.values, crs=metric_crs)
    out["dist_industrial_km"] = _nearest_km(pts, industrial, metric_crs).values
    out["dist_landfill_km"] = _nearest_km(pts, landfill, metric_crs).values

    out["n_construction"] = 0
    if not _empty(construction):
        c = construction.to_crs(metric_crs).copy()
        c["geometry"] = c.geometry.representative_point()
        j = gpd.sjoin(c[["geometry"]], w, predicate="within")
        out["n_construction"] = out["ward"].map(j.groupby("ward").size()).fillna(0).astype(int)
    return out
