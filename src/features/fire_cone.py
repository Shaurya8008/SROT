"""Phase 3: upwind fire features.

For each (ward, hour): count FIRMS fire detections that (a) fall inside a cone pointing INTO the wind
(bearing from ward to fire within +/- half_angle of the direction the wind comes FROM), (b) are within
50/100/200 km, and (c) were acquired in the previous `window_h` hours. Also sums FRP (fire radiative power).

Limits: this is a crude transport proxy (no back-trajectories, no mixing). Wind speed below `calm_ms`
gives zero (direction is undefined). Use wind at the ward from ERA5 (u10, v10).
"""
import numpy as np
import pandas as pd

from src.utils.geo import angdiff, bearing_deg, haversine_km, wind_from_deg

RADII = (50, 100, 200)
FIRE_LOOKBACK_HOURS = 24


def upwind_fire_features(wards: pd.DataFrame, fires: pd.DataFrame, wind: pd.DataFrame,
                         half_angle: float = 30.0, window_h: int = FIRE_LOOKBACK_HOURS, calm_ms: float = 0.5,
                         radii=RADII) -> pd.DataFrame:
    """Compare fire and wind instants in UTC, preserving the wind's timestamp in the output."""
    wards = wards[["ward", "lat", "lon"]]
    fires = fires.copy()
    fires["acq_ts"] = pd.to_datetime(fires["acq_ts"], utc=True)
    wind = wind.copy()
    wind["ts"] = pd.to_datetime(wind["ts"])
    cols = [f"upwind_fire_{r}km" for r in radii] + ["upwind_frp_sum_200km"]
    out = []
    for ts, g in wind.groupby("ts"):
        g = g.merge(wards, on="ward", how="inner")
        cutoff = pd.to_datetime(ts, utc=True)
        f = fires[(fires["acq_ts"] > cutoff - pd.Timedelta(hours=window_h)) & (fires["acq_ts"] <= cutoff)]
        res = pd.DataFrame({"ward": g["ward"].values, "ts": ts})
        if f.empty or g.empty:
            for c in cols:
                res[c] = 0.0
            out.append(res)
            continue
        glat, glon = g["lat"].to_numpy()[:, None], g["lon"].to_numpy()[:, None]
        flat, flon = f["lat"].to_numpy()[None, :], f["lon"].to_numpy()[None, :]
        dist = haversine_km(glat, glon, flat, flon)
        brg = bearing_deg(glat, glon, flat, flon)
        wf = wind_from_deg(g["u10"].to_numpy(), g["v10"].to_numpy())[:, None]
        speed = np.hypot(g["u10"].to_numpy(), g["v10"].to_numpy())[:, None]
        inside = (angdiff(brg, wf) <= half_angle) & (speed >= calm_ms)
        for r in radii:
            res[f"upwind_fire_{r}km"] = ((dist <= r) & inside).sum(axis=1)
        res["upwind_frp_sum_200km"] = ((dist <= 200) & inside).astype(float) @ f["frp"].fillna(0).to_numpy(float)
        out.append(res)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["ward", "ts"] + cols)
