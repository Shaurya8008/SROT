import pandas as pd

from src.features.fire_cone import upwind_fire_features
from src.utils.geo import angdiff, bearing_deg, haversine_km, wind_from_deg

WARDS = pd.DataFrame({"ward": ["A"], "lat": [28.6], "lon": [77.2]})
TS = "2025-11-05 12:00"


def fire(lat, lon, ts="2025-11-05 06:00", frp=10.0):
    return pd.DataFrame({"lat": [lat], "lon": [lon], "acq_ts": [pd.Timestamp(ts)], "frp": [frp]})


def wind(u, v):
    return pd.DataFrame({"ward": ["A"], "ts": [pd.Timestamp(TS)], "u10": [u], "v10": [v]})


def test_haversine_one_degree_lat():
    assert abs(haversine_km(28, 77, 29, 77) - 111.2) < 0.5


def test_bearing_cardinals():
    assert abs(bearing_deg(28, 77, 29, 77) - 0) < 0.5
    assert abs(bearing_deg(28, 77, 28, 78) - 90) < 0.5
    assert angdiff(350, 10) == 20


def test_wind_from_direction():
    assert abs(wind_from_deg(0, -5) - 0) < 1e-6     # blowing toward south = coming from north
    assert abs(wind_from_deg(-5, 0) - 90) < 1e-6    # blowing toward west = coming from east
    assert abs(wind_from_deg(0, 5) - 180) < 1e-6


def test_fire_upwind_counted_in_right_radius():
    f = fire(29.6, 77.2)  # ~111 km due north
    r = upwind_fire_features(WARDS, f, wind(0, -5)).iloc[0]   # wind from north
    assert r["upwind_fire_50km"] == 0 and r["upwind_fire_100km"] == 0
    assert r["upwind_fire_200km"] == 1 and r["upwind_frp_sum_200km"] == 10.0


def test_fire_downwind_not_counted():
    r = upwind_fire_features(WARDS, fire(29.6, 77.2), wind(0, 5)).iloc[0]  # wind from south
    assert r["upwind_fire_200km"] == 0


def test_fire_outside_cone_not_counted():
    r = upwind_fire_features(WARDS, fire(28.6, 78.2), wind(0, -5)).iloc[0]  # fire due east, wind from north
    assert r["upwind_fire_200km"] == 0


def test_old_fire_outside_window():
    r = upwind_fire_features(WARDS, fire(29.6, 77.2, ts="2025-11-04 06:00"), wind(0, -5)).iloc[0]  # 30 h earlier
    assert r["upwind_fire_200km"] == 0


def test_fire_cutoff_uses_the_utc_instant_of_local_wind():
    local_wind = wind(0, -5)
    local_wind["ts"] = local_wind["ts"].dt.tz_localize("Asia/Kolkata")
    detections = pd.concat([
        fire(29.6, 77.2, ts="2025-11-05 06:00"),
        fire(29.6, 77.2, ts="2025-11-05 07:00"),
    ], ignore_index=True)
    result = upwind_fire_features(WARDS, detections, local_wind).iloc[0]
    assert result["ts"] == local_wind.loc[0, "ts"]
    assert result["upwind_fire_200km"] == 1


def test_calm_wind_gives_zero():
    r = upwind_fire_features(WARDS, fire(29.0, 77.2), wind(0.1, -0.1)).iloc[0]
    assert r["upwind_fire_200km"] == 0


def test_no_fires_returns_zeros():
    empty = pd.DataFrame({"lat": [], "lon": [], "acq_ts": pd.to_datetime([]), "frp": []})
    r = upwind_fire_features(WARDS, empty, wind(0, -5)).iloc[0]
    assert r["upwind_fire_200km"] == 0
