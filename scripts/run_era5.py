"""Build processed/wind.parquet from a local ERA5 NetCDF export."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.era5 import normalise_era5, wind_from_era5
from src.utils.config import load_config, period_hours, resolve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("netcdf", type=Path, nargs="?", help="path to the downloaded ERA5 NetCDF")
    args = parser.parse_args()

    cfg = load_config()
    source = args.netcdf or resolve(cfg["paths"]["raw"]) / "era5" / "delhi_era5_winter.nc"
    processed = resolve(cfg["paths"]["processed"])
    wards = pd.read_parquet(processed / "ward_centroids.parquet", columns=["ward", "lat", "lon"])
    if wards.empty or wards["ward"].duplicated().any() or wards.isna().any().any():
        raise ValueError("Expected one centroid with coordinates per ward")

    times = period_hours(cfg["period"]).tz_localize("Asia/Kolkata")
    weather = wind_from_era5(normalise_era5(source, wards, times=times))
    required = ["u10", "v10", "blh", "t2m", "d2m", "rh", "wind_speed"]
    missing = set(required).difference(weather.columns)
    if missing:
        raise ValueError(f"ERA5 file is missing variables: {', '.join(sorted(missing))}")
    if weather.empty or len(weather) != len(wards) * len(times) or not np.isfinite(weather[required]).all().all():
        raise ValueError("ERA5 does not cover every ward and hour in the configured period")
    weather["ventilation_coefficient"] = weather["blh"] * weather["wind_speed"]

    output = processed / "wind.parquet"
    with TemporaryDirectory(dir=processed) as tmp:
        staged = Path(tmp) / output.name
        weather.to_parquet(staged, index=False)
        staged.replace(output)
    print(f"Wrote {len(weather):,} ward-hours to {output}")


if __name__ == "__main__":
    main()
