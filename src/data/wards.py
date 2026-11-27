import geopandas as gpd

from src.utils.validate import check_wards


def load_wards(path, id_col, name_col=None, storage_crs="EPSG:4326", metric_crs="EPSG:32643"):
    """Load ward boundaries and standardise to columns: ward, ward_name, geometry (+ centroid lat/lon)."""
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs(storage_crs)
    if id_col not in gdf.columns:
        raise KeyError(f"id_col '{id_col}' not in {list(gdf.columns)}. Fix wards.id_col in configs/config.yaml")
    cols = [id_col] + ([name_col] if name_col and name_col in gdf.columns else [])
    out = gdf[cols + ["geometry"]].rename(columns={id_col: "ward", **({name_col: "ward_name"} if name_col in cols else {})})
    out["ward"] = out["ward"].astype(str).str.strip()
    out["geometry"] = out.geometry.make_valid()
    out = out.to_crs(storage_crs)
    cen = out.to_crs(metric_crs).geometry.centroid
    cen = gpd.GeoSeries(cen, crs=metric_crs).to_crs(storage_crs)
    out["lat"], out["lon"] = cen.y.values, cen.x.values
    check_wards(out)
    return out.reset_index(drop=True)
