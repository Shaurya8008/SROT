"""Phase 3 (tail): ERA5 single-levels downloader + normalisation.

Needs a Copernicus CDS account and the licence accepted for the
'reanalysis-era5-single-levels' dataset. Credentials via ~/.cdsapirc or
CDS_API_KEY / CDS_API_URL env vars.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = ["10m_u_component_of_wind", "10m_v_component_of_wind",
              "boundary_layer_height", "2m_temperature",
              "2m_relative_humidity", "surface_pressure", "total_precipitation"]

OUT_VARS = {"u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind",
            "blh": "boundary_layer_height", "t2m": "2m_temperature",
            "d2m": "2m_dewpoint_temperature",
            "rh": "2m_relative_humidity", "sp": "surface_pressure", "tp": "total_precipitation"}


def _cds_client():
    try:
        import cdsapi  # type: ignore
    except Exception as e:
        raise RuntimeError("cdsapi not installed. pip install cdsapi") from e
    key = os.environ.get("CDS_API_KEY")
    url = os.environ.get("CDS_API_URL", "https://cds.climate.copernicus.eu/api")
    if key:
        return cdsapi.Client(url=url, key=key)
    return cdsapi.Client()  # falls back to ~/.cdsapirc


def download_era5(bbox: dict, start: str, end: str, out_path: str | Path,
                 variables: list[str] | None = None) -> Path:
    """Download ERA5 single levels for bbox+period to a NetCDF file. Returns path."""
    client = _cds_client()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = {
        "product_type": "reanalysis",
        "variable": variables or VARIABLES,
        "year": sorted({d[:4] for d in pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")}),
        "month": sorted({d[5:7] for d in pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")}),
        "day": sorted({d[8:10] for d in pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")}),
        "time": [f"{h:02d}:00" for h in range(0, 24, 1)],
        "area": [bbox["north"], bbox["west"], bbox["south"], bbox["east"]],
        "format": "netcdf",
    }
    client.retrieve("reanalysis-era5-single-levels", req, str(out_path))
    return out_path


def normalise_era5(nc_path: str | Path, wards: pd.DataFrame, *,
                   times: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Convert an ERA5 NetCDF to a ward x hour DataFrame (nearest grid point).

    Wards must have ward, lat, and lon columns. By default ts uses the native UTC grid.
    Pass timezone-aware times to interpolate instantaneous variables at those instants.
    """
    try:
        import xarray as xr  # type: ignore
    except Exception as e:
        raise RuntimeError("xarray not installed. pip install xarray netCDF4") from e

    if times is not None and times.tz is None:
        raise ValueError("ERA5 interpolation requires timezone-aware target times")

    with xr.open_dataset(nc_path) as ds:
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        time_name = "time" if "time" in ds.coords else "valid_time"
        fields = {short: short if short in ds.data_vars else long for short, long in OUT_VARS.items()}
        # Precipitation is accumulated over a timestep, so use it only on the native grid.
        fields = {short: source for short, source in fields.items()
                  if source in ds.data_vars and (times is None or short != "tp")}
        if not fields:
            raise ValueError(f"No recognised weather variables in {nc_path}")

        points = xr.Dataset(coords={"ward": wards["ward"].to_numpy()})
        points["lat"] = ("ward", wards["lat"].to_numpy())
        points["lon"] = ("ward", wards["lon"].to_numpy())
        selected = ds[list(fields.values())].sel(
            {lat_name: points["lat"], lon_name: points["lon"]}, method="nearest"
        ).rename({source: short for short, source in fields.items() if source != short})
        if times is not None:
            utc = times.tz_convert("UTC").tz_localize(None)
            selected = selected.interp({time_name: utc})
        df = selected.to_dataframe(dim_order=["ward", time_name]).reset_index()

    if times is not None:
        df[time_name] = pd.to_datetime(df[time_name], utc=True).dt.tz_convert(times.tz)
    df = df.rename(columns={time_name: "ts"})[["ward", "ts", *fields]]
    if "rh" not in df.columns and {"t2m", "d2m"}.issubset(df.columns):
        temp_c = df["t2m"] - 273.15
        dewpoint_c = df["d2m"] - 273.15
        # Magnus approximation for the ratio of actual to saturated vapour pressure.
        exponent = 17.625 * (dewpoint_c / (243.04 + dewpoint_c) - temp_c / (243.04 + temp_c))
        df["rh"] = (100 * np.exp(exponent)).clip(0, 100)
    return df


def wind_from_era5(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure u10/v10 present and add wind speed (for convenience)."""
    out = df.copy()
    if "u10" in out.columns and "v10" in out.columns:
        out["wind_speed"] = (out["u10"] ** 2 + out["v10"] ** 2) ** 0.5
    return out


__all__ = ["OUT_VARS", "VARIABLES", "download_era5", "normalise_era5", "wind_from_era5"]
