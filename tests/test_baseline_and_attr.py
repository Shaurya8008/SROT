import numpy as np
import pandas as pd

from src.attribution.model_b import SOURCES, blend_shares, fingerprint_shares
from src.models.baseline import hourly_idw, idw_predict


def test_hourly_idw_excludes_target_and_observations_from_other_hours():
    first, second = pd.Timestamp("2025-11-01 12:00"), pd.Timestamp("2025-11-01 13:00")
    stations = pd.DataFrame({
        "station_id": ["a", "b", "a", "c"], "ts": [first, first, second, second],
        "lat": [28.6] * 4, "lon": [77.2, 77.3, 77.2, 77.1], "pm25": [200.0, 40.0, 300.0, 80.0],
    })
    targets = stations.loc[stations.station_id.eq("a")]
    np.testing.assert_allclose(hourly_idw(stations, targets, "station_id", exclude_self=True), [40.0, 80.0])
    np.testing.assert_allclose(hourly_idw(stations, targets, "station_id"), targets["pm25"])


def test_idw_exact_station():
    st = pd.DataFrame({"lat": [28.6], "lon": [77.2], "pm25": [100.0]})
    tp = pd.DataFrame({"lat": [28.6], "lon": [77.2]})
    assert abs(idw_predict(st, tp)[0] - 100.0) < 1e-6


def test_idw_between():
    st = pd.DataFrame({"lat": [28.0, 29.0], "lon": [77.0, 77.0], "pm25": [0.0, 100.0]})
    tp = pd.DataFrame({"lat": [28.5], "lon": [77.0]})
    v = idw_predict(st, tp)[0]
    assert 0 < v < 100


def test_fingerprint_sums_to_one():
    row = pd.Series({"no2": 60, "co": 1.0, "hour": 9, "pm10": 200, "pm25": 100,
                     "upwind_fire_200km": 2, "so2": 25})
    sh = fingerprint_shares(row)
    assert abs(sum(sh.values()) - 1.0) < 1e-9
    assert set(sh) == set(SOURCES)


def test_blend_sums_to_one():
    a = {s: 0.2 for s in SOURCES}
    b = {s: 0.2 for s in SOURCES}
    out = blend_shares(a, b)
    assert abs(sum(out.values()) - 1.0) < 1e-9
