"""Small geodesy helpers (vectorised, numpy)."""
import numpy as np

R_EARTH_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial bearing from point 1 to point 2, degrees clockwise from north (0-360)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def angdiff(a, b):
    """Smallest absolute angle between two bearings, degrees (0-180)."""
    return np.abs((a - b + 180) % 360 - 180)


def wind_from_deg(u, v):
    """Meteorological direction the wind blows FROM, from ERA5-style u (east) and v (north) components."""
    return (np.degrees(np.arctan2(-np.asarray(u, float), -np.asarray(v, float))) + 360) % 360
