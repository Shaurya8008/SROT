"""Phase 5: baselines for PM2.5 field estimation.

Baseline 1: inverse-distance weighting (IDW) of stations.
Baseline 2: kriging / Gaussian process (optional, requires scikit-learn).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.geo import haversine_km


def idw_predict(
    station_df: pd.DataFrame,
    target_points: pd.DataFrame,
    value_col: str = "pm25",
    power: float = 2.0,
    k: int | None = None,
) -> np.ndarray:
    """IDW prediction of `value_col` at target_points (lat, lon) from stations.

    station_df: columns lat, lon, value_col (and optionally ts to filter).
    target_points: columns lat, lon.
    """
    s_lat = station_df["lat"].to_numpy(float)
    s_lon = station_df["lon"].to_numpy(float)
    s_val = station_df[value_col].to_numpy(float)
    t_lat = target_points["lat"].to_numpy(float)
    t_lon = target_points["lon"].to_numpy(float)

    out = np.empty(len(target_points), dtype=float)
    for i in range(len(target_points)):
        d = haversine_km(t_lat[i], t_lon[i], s_lat, s_lon)
        if np.any(d == 0):
            out[i] = s_val[np.argmin(d)]
            continue
        w = 1.0 / (d ** power)
        if k is not None and k < len(w):
            idx = np.argsort(d)[:k]
            w = np.zeros_like(w)
            w[idx] = 1.0 / (d[idx] ** power)
        out[i] = np.sum(w * s_val) / np.sum(w)
    return out


def inverse_square_weights(distance: np.ndarray, eligible=True) -> np.ndarray:
    """Unnormalized IDW weights for positive distances in kilometres."""
    return np.divide(1, distance**2, out=np.zeros_like(distance), where=(distance > 0) & eligible)


def hourly_idw(
    stations: pd.DataFrame,
    targets: pd.DataFrame,
    point_col: str,
    *,
    value_col: str = "pm25",
    exclude_self: bool = False,
) -> np.ndarray:
    """Interpolate same-hour ``value_col`` using inverse-square distance and available stations.

    With exclude_self, point_col must identify the target station. Holdout folds must
    also remove their held-out stations from the supplied observations.
    """
    coords = ["lat", "lon"]
    station_points = stations[["station_id", *coords]].drop_duplicates().set_index("station_id")
    target_points = targets[[point_col, *coords]].drop_duplicates().set_index(point_col)
    if station_points.index.has_duplicates or target_points.index.has_duplicates:
        raise ValueError("Each station and prediction point must have one set of coordinates")

    observed = stations.pivot(index="ts", columns="station_id", values=value_col)
    observed = observed.reindex(index=pd.Index(targets["ts"].unique()), columns=station_points.index)
    values = observed.to_numpy(dtype=float)
    available = np.isfinite(values).astype(float)
    values = np.where(available, values, 0.0)

    distance = haversine_km(target_points.lat.to_numpy()[:, None], target_points.lon.to_numpy()[:, None],
                            station_points.lat.to_numpy(), station_points.lon.to_numpy())
    eligible = np.ones_like(distance, dtype=bool)
    if exclude_self:
        eligible &= target_points.index.to_numpy()[:, None] != station_points.index.to_numpy()
    weights = inverse_square_weights(distance, eligible)
    numerator, denominator = values @ weights.T, available @ weights.T

    coincident = (distance == 0) & eligible
    if coincident.any():
        exact = coincident.astype(float)
        exact_count = available @ exact.T
        numerator = np.where(exact_count > 0, values @ exact.T, numerator)
        denominator = np.where(exact_count > 0, exact_count, denominator)
    predictions = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return predictions[observed.index.get_indexer(targets["ts"]), target_points.index.get_indexer(targets[point_col])]


def gaussian_process_predict(
    station_df: pd.DataFrame,
    target_points: pd.DataFrame,
    value_col: str = "pm25",
):
    """Optional GP/kriging baseline. Returns None if scikit-learn unavailable."""
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    except Exception:  # noqa: BLE001
        return None
    X = station_df[["lat", "lon"]].to_numpy(float)
    y = station_df[value_col].to_numpy(float)
    gp = GaussianProcessRegressor(kernel=ConstantKernel() * RBF(), normalize_y=True)
    gp.fit(X, y)
    return gp.predict(target_points[["lat", "lon"]].to_numpy(float))


__all__ = ["gaussian_process_predict", "hourly_idw", "idw_predict"]
