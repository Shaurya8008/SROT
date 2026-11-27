# SROT project history and Model A benchmark

SROT began as a synthetic Streamlit demo for exploring air quality in Delhi. The demo presents
hourly PM2.5, five source proxies, and ward-level action cards. The work since then has built and
evaluated a historical PM2.5 pipeline for the 250 Municipal Corporation of Delhi wards.

## From demo to winter data

1. **Station data and quality checks.** The local CPCB archive contains 37 stations across
   2019–2026. The winter run used October 1, 2025 through February 28, 2026 in IST. After hourly
   cleaning it contained 131,880 observations, with PM2.5 present in 96.3% of stored rows and a
   median of 35 reporting stations per hour. The station registry has 59 entries, including 22
   supported by the Delhi AQI portal alone. [CPCB archive](https://www.kaggle.com/datasets/yug201/delhi-air-quality-cpcb-hourly-2010-2026)
2. **Ward boundaries.** The 2022 MCD KML was converted to WGS 84 GeoJSON. The processing removed an
   unnamed feature with ID 0 and repaired four geometries. It validated the 250 ward IDs and used
   point-in-polygon to link CPCB stations to their wards. The GeoJSON uses `Ward_No` and `WardName`.
   [MCD ward KML](https://staging.opencity.in/ca/dataset/delhi-wards-information/resource/21fff296-b1f4-4dbc-bbd1-189cf572717a)
   · [Official delimitation](https://sec.delhi.gov.in/sec/delimitation-order-2022)
3. **Static features.** A January 2026 Geofabrik extract supplied OpenStreetMap roads, construction,
   industrial areas, and landfills. The pipeline calculated road density, construction counts, and
   distances to the nearest mapped industrial area and landfill. The source footprint covers 99.99%
   of ward area and roughly 85% of the wider Delhi–NCR query box. [OpenStreetMap contributors via Geofabrik](https://download.geofabrik.de/asia/india/northern-zone/)
4. **Weather.** The ERA5 time-series file contains 3,648 hourly UTC timestamps on a 4 × 4 grid.
   Each ward uses the nearest grid point, with interpolation to the top of the hour in IST. Five
   raw variables provide wind components, temperature, dew point, and boundary layer height. The
   pipeline derives wind speed, relative humidity, and ventilation. [Copernicus ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries)
5. **Fire features.** The NASA FIRMS S-NPP VIIRS standard-processing archive returned 19,291
   nominal- or high-confidence detections in the configured region. The query includes the 24-hour
   buffer needed for the first modeled hour. The pipeline measures upwind detections and fire
   radiative power for each ward-hour. [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/)
6. **Feature tables.** The inference table contains 906,000 rows for 250 wards and 3,624 hours.
   The training table contains 113,018 labeled station-hours from 32 stations in 30 wards. Two
   stations were excluded for PM2.5 completeness below 60%, and three were outside MCD boundaries.
   The training table keeps observations from individual stations even when they share a ward.

## Model A evaluation

Both methods predicted the same 113,018 observations across 32 leave-one-station-out folds. IDW
used inverse-square distance and same-hour PM2.5 observations from other eligible stations.
LightGBM combined the IDW estimate with weather, fire, calendar, and ward features to predict a
correction to IDW. Each fold excluded the held-out station from the training data and every IDW
calculation. A training row's IDW estimate also excluded its own station.

| Method | Pooled RMSE (µg/m³) | Pooled MAE (µg/m³) |
|---|---:|---:|
| Inverse-distance weighting | **61.22** | **38.67** |
| LightGBM residual model | 67.89 | 44.32 |

IDW performed better overall. LightGBM had lower RMSE at 11 of the 32 held-out stations. This
evaluation measures retrospective spatial estimation for one winter with same-hour observations
from the remaining stations. LightGBM's p10 and p90 quantile estimates are experimental and their
held-out coverage has yet to be calibrated.

The training run exported both estimates for 906,000 ward-hours, a fitted local model, and
aggregate and station-level benchmark reports. Run `make phase5` after preparing the data and
feature tables to regenerate these outputs. Source-share validation, real-data action cards, and
the real-data dashboard are subsequent milestones.
