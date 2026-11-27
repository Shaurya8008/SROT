# SROT project brief · From station readings to a Delhi ward atlas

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
feature tables to regenerate these outputs. The app publishes daily summaries of the historical field. Source-share validation and real-data action cards are subsequent milestones.

## What a reader can see today

The **ward atlas** opens on Anand Vihar on 1 November 2025. Its modeled daily PM2.5 was **206.0 µg/m³**. Selecting another date or ward updates the map, rank and previous-day change. A reader can compare two wards, or compare one ward against the median across all 250. Each ward receives equal weight in that median. The map colours span the range on the selected date, so use the trend chart to compare concentrations across dates.

The desktop and mobile views read small, published summaries. The exporter averages 24 hourly IDW estimates per ward and rounds the result to one decimal place. With the locally generated station summaries, the app can also overlay a measured daily mean in any of the 30 wards with a qualifying station. It shows the valid-hour count for each selected-day station mean. A monitor represents its own location, and monitors also contribute to the mapped estimate. Agreement in this view is descriptive. The independent performance comparison is the held-out-station benchmark.

The **station benchmark** explains MAE and RMSE and shows the pooled scores. The local research dashboard also exposes every station’s scores. An MAE of 38.67 means the IDW estimate missed the observed hourly concentration by 38.67 µg/m³ on average when the direction of error is ignored. RMSE squares the misses, averages them, and takes a square root. Large misses therefore have more influence. For two misses of 10 and 30 µg/m³ the MAE is 20 and the RMSE is 22.36. Neither metric estimates the error of an individual ward-day.

The **source scenarios** retain the original illustrative grid, three presets, hourly source mix, and example actions. The experimental Model B components can group model contributions and combine them with pollutant fingerprint rules. A real winter source-share export, evaluation of the five proxies, and calibration of uncertainty remain open.

## Deliverables and evidence

| Artifact | What it establishes |
|---|---|
| `stations_hourly.parquet` and `station_labels.parquet` | Cleaned historical observations and the subset usable for spatial validation |
| `ward_static.parquet`, `wind.parquet`, `fires.parquet` | Prepared land-use, meteorological and fire inputs |
| `features.parquet` and `training_features.parquet` | Full ward-hour grid and station-hour labels retain distinct row identities |
| `model_a.joblib` and `pm25_field.parquet` | Fitted local model, IDW and corrected hourly estimates, experimental quantile bounds |
| `reports/model_a_summary.json` and `reports/model_a_folds.csv` | Published pooled errors and local per-station error scores |
| `app/assets/` | Published daily display data and simplified 2022 MCD boundaries, rebuilt with `python scripts/export_atlas.py` |

Research Parquet files and the trained model are local outputs under `data/processed/`. The initial November sample and portal AQI snapshot also live there. The October–February coverage counts refer to the full Phase 2–5 tables.

## Can SROT predict AQI?

**Yes, as a separate forecasting experiment.** The first experiment would predict a monitored station’s published Indian AQI 24 hours after the issue time in IST. Predicting the published station value supplies a target with a clear timestamp and location. The map currently estimates hourly PM2.5 at ward centroids. India’s overall AQI uses the highest eligible pollutant sub-index and requires at least three pollutants, including PM2.5 or PM10. An hourly PM2.5 concentration on its own cannot establish overall AQI. [CPCB National Air Quality Index methodology](https://cpcb.nic.in/displaypdf.php?id=bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvRklOQUwtUkVQT1JUX0FRSV8ucGRm)

The local portal file contains a single snapshot, with 39 non-null AQI values. The multi-year CPCB concentration archive can supply historical predictors. For the target, backfill timestamped portal station AQI and audit its coverage. A fallback is to reconstruct station AQI from sufficient measured pollutants under CPCB averaging, completeness and breakpoint rules, then reconcile it with overlapping portal observations. Retain timestamps and validity flags for both.

Train first on recent AQI, lagged pollutants, rolling summaries ending at issue time and calendar effects. Add weather only when archived forecasts with a known issue time are available. Observed future weather from ERA5 would give an operational forecast information it could never have at issue time. Score persistence first by carrying the latest available AQI forward 24 hours. A second baseline can use the median for the same station and local hour over the preceding week.

Evaluate in forward-moving date blocks with a gap sufficient to keep training targets out of the test window. Keep a final time block untouched. Report MAE in AQI points, category accuracy, errors on severe episodes and coverage after missing readings. Compare errors on identical station-hours. Publish the forecast with issue time, target time and measured out-of-sample error only after it improves on persistence consistently enough to justify using it. Ward-level forecasting would require an additional spatial validation study.

## Live concentration feed and source checks

Today uses the Delhi government portal for reported station AQI and freshness. The endpoint used by the dashboard provides AQI and lead pollutant. The live ward field needs timestamped hourly PM2.5 concentrations and coordinates.

The CPCB public portal and the data.gov.in resource describe concentration data. During the November 27 check, the data.gov.in API timed out, so the freshness and averaging window of its returned records could not be verified. OpenAQ Explorer lists PM2.5 at CPCB locations including Anand Vihar, Bawana and DTU. Its documented hourly API requires an API key. Samples for those three locations and November 25–27 were unavailable at the documented OpenAQ public archive paths when checked. [CPCB concentration portal](https://www.airquality.cpcb.gov.in/AQI/) · [data.gov.in resource](https://data.gov.in/resource/real-time-air-quality-index-various-locations) · [OpenAQ hourly measurements](https://docs.openaq.org/api/operations/sensor_hourly_measurements_get_v3_sensors__sensors_id__hours_get)

The authenticated OpenAQ API now supplies completed one-hour CPCB PM2.5 averages. The local pull validates the averaging period, units and provider coverage, deduplicates monitors, and runs IDW against the same hour at all 250 ward centroids. Today shows the selected hour and, for each ward, the distance to the nearest reporting monitor and count within 5 km. A local refresh command writes the snapshot, and the view labels old data. Today also lists fresh Very Poor and Severe stations for review. The first ward-alert and directional smoke backtests are recorded in the [action-plan validation report](DAILY_ACTION_VALIDATION.md). [Run and refresh the snapshot](../README.md#build-a-recent-ward-pm25-snapshot)

An exploratory winter audit found higher measured PM2.5 alongside strong upwind fire signals and a smaller weekday rush-hour NO₂ difference. The audit also identified missing pollutant inputs on the ward feature grid. [Source signal audit](SOURCE_SIGNAL_AUDIT.md)

## Next steps in order

1. **Validate the source signals.** Audit the feature names, units and availability used by each fingerprint and model group. Check the residual model’s dependence on IDW before interpreting SHAP groups as source proxies. Define expected responses for Diwali, stubble-peak and rush-hour windows before checking the outputs.
2. **Export and test Model B.** Generate `source_shares.parquet` with a unique ward and timestamp, five non-negative shares summing to one, total PM2.5 and source uncertainty. Report event, ablation and literature comparisons, including failed checks. The present dataset lacks direct chemical source labels.
3. **Quantify uncertainty and gate actions.** Measure held-out interval coverage and interval widths by station and distance to a monitor. Validate action thresholds and show low confidence when the evidence is weak. Regional holdouts and a second winter would test generalization beyond the current benchmark.
4. **Run the 24-hour station AQI pilot in parallel once labels exist.** Record label coverage, freeze time splits, backtest persistence, then train a candidate and compare on the same forecast targets. Show forecast AQI in a separate view only after measured performance is available.
5. **Release and operate.** Complete Streamlit Community Cloud sign-in and verify a public deployment of the archive. For operational data or forecasts, add scheduled ingestion, freshness timestamps, coverage monitoring, and a last-good snapshot. The historical atlas can run independently of this work.

Optional later additions include Sentinel-5P for a supplementary validation signal and OpenAQ as a second ingestion source. Neither is required to explore the current archive.
