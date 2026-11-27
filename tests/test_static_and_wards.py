import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from src.data.wards import load_wards
from src.features.static import compute_static, road_class


def make_wards():
    return gpd.GeoDataFrame({"ward": ["1", "2"], "geometry": [box(77.0, 28.6, 77.1, 28.7), box(77.1, 28.6, 77.2, 28.7)]}, crs="EPSG:4326")


def test_road_class():
    assert road_class("motorway_link") == "motorway" and road_class("residential") == "local" and road_class("tertiary") == "secondary"


def test_compute_static_values():
    wards = make_wards()
    roads = gpd.GeoDataFrame({"highway": ["primary"], "geometry": [LineString([(77.0, 28.65), (77.1, 28.65)])]}, crs="EPSG:4326")
    ind = gpd.GeoDataFrame({"geometry": [box(77.30, 28.6, 77.31, 28.7)]}, crs="EPSG:4326")
    cons = gpd.GeoDataFrame({"geometry": [Point(77.05, 28.65), Point(77.06, 28.66)]}, crs="EPSG:4326")
    s = compute_static(wards, roads, ind, cons, None).set_index("ward")
    assert 9.0 < s.loc["1", "road_len_km_primary"] < 10.5          # ~9.8 km
    assert s.loc["2", "road_len_km_total"] < 0.001   # road ends on the boundary; ignore float sliver
    assert s.loc["1", "n_construction"] == 2 and s.loc["2", "n_construction"] == 0
    assert s.loc["1", "dist_industrial_km"] > s.loc["2", "dist_industrial_km"] > 10
    assert s["dist_landfill_km"].isna().all()                       # no landfill layer
    assert not s[["area_km2", "centroid_lat", "centroid_lon"]].isna().any().any()
    assert 100 < s.loc["1", "area_km2"] < 120


def test_load_wards_and_validation(tmp_path):
    p = tmp_path / "w.geojson"
    make_wards().rename(columns={"ward": "Ward_No"}).assign(Ward_Name=["a", "b"]).to_file(p, driver="GeoJSON")
    w = load_wards(p, "Ward_No", "Ward_Name")
    assert list(w["ward"]) == ["1", "2"] and {"lat", "lon", "ward_name"} <= set(w.columns)
    with pytest.raises(KeyError):
        load_wards(p, "wrong_col")
    dup = make_wards(); dup["ward"] = ["1", "1"]
    dup.to_file(tmp_path / "d.geojson", driver="GeoJSON")
    with pytest.raises(ValueError):
        load_wards(tmp_path / "d.geojson", "ward")
