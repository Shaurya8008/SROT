
from src.data.pipeline import build_grid, load_fire_data, load_station_data, run_ingest
from src.data.sample import sample_stations, sample_wards, ward_hour_grid
from src.utils.config import load_config


def test_sample_wards_and_stations():
    wards = sample_wards()
    assert len(wards) > 0
    assert {"ward", "centroid_lat", "centroid_lon"} <= set(wards.columns)
    stations = sample_stations(wards, n=5)
    assert len(stations) == 5
    assert {"station_id", "lat", "lon"} <= set(stations.columns)


def test_ward_hour_grid():
    wards = sample_wards()
    grid = ward_hour_grid(wards, "2025-11-01", "2025-11-01 05:00")
    assert len(grid) == len(wards) * 6
    assert list(grid.columns) == ["ward", "ts"]


def test_sample_ingest():
    cfg = load_config()
    cfg = {**cfg, "period": {"start": "2025-11-01", "end": "2025-11-01 05:00"}}
    stations = load_station_data(cfg, use_sample=True)
    assert {"station_id", "ts", "pm25"} <= set(stations.columns)
    fires = load_fire_data(cfg, use_sample=True)
    assert {"lat", "lon", "acq_ts", "frp"} <= set(fires.columns)
    grid = build_grid(cfg)
    assert len(grid) > 0
    out = run_ingest(cfg, use_sample=True)
    assert set(out) == {"wards", "stations", "fires", "grid"}
