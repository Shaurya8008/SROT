# SROT · Delhi air atlas

SROT is Team Techteaser’s ward-level air pollution research project. Its Streamlit atlas covers **250 Delhi municipal wards** for **151 days, from 1 October 2025 to 28 February 2026**. Pick a date and a ward to see its estimated daily PM2.5, compare it with another ward, and trace the whole winter. A local research run can also overlay CPCB station readings.

[Project brief, methods, results and next steps](docs/PROGRESS.md) · [Measurement limitations](docs/LIMITATIONS.md) · [Original product plan](docs/PRD.md)

## Run the dashboard

From the repository root, with Python 3.13 installed, run:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r app/requirements.txt
python -m streamlit run app/main.py
```

Open the local address printed by Streamlit. The ward estimates, map and validation benchmark ship with the app. Exploring them requires no API keys or external basemap. Streamlit Community Cloud can run the same entry point using branch `main`, file `app/main.py`, and Python 3.13.

## Explore the dashboard

| View | What you can do | What the numbers represent |
|---|---|---|
| **Today** | Check the latest Delhi government AQI, review hotspots and see when a monitor last reported | Reported station and city AQI from the Delhi portal, the leading pollutants, and priority cards with a suggested team and follow-up. Live readings require an internet connection. |
| **Ward atlas** | Select a date, search or select a ward on the map, compare winter trends and export a CSV | Mean of 24 hourly IDW estimates at each ward centroid, in µg/m³. Optional local monitor lines average the available observed hours at each station. |
| **Station benchmark** | Switch between MAE and RMSE, read the pooled results and explore individual stations in a local research run | Errors against actual hourly PM2.5 readings. Both methods use identical held-out rows. |
| **Source scenarios** | Explore an ordinary winter day, a stubble-peak week or Diwali night by hour | Five simulated source contributions on an illustrative grid. Observational source attribution is still under development. |

## Build a recent ward PM2.5 snapshot

Add an OpenAQ API key as `OPENAQ_API_KEY` in the local `.env`, and prepare the `ward_centroids.parquet` output with Phase 1. With the full Python environment installed, run `python scripts/run_live_pm25.py`. Refresh Today to see the local snapshot. The script downloads recent hourly CPCB measurements via OpenAQ and selects the newest eligible hour within three hours that has at least 75% of the best recent monitor count. It shows the hour and nearby monitor coverage alongside IDW estimates. Run it again to update the PM2.5 snapshot. The separate AQI panel fetches portal updates independently.

To audit nearby NCR coverage in the same hour, add `--include-ncr`. The original study-box monitors supply the displayed IDW estimates. The coverage comparison measures the effect of extra monitors from a box extended by 0.25 degrees on each side. See [the action-plan validation report](docs/DAILY_ACTION_VALIDATION.md) for the 27 November comparison and the historical alert backtest.

## What the winter benchmark found

Each of 32 monitors was held out in turn. The two methods predicted its PM2.5 using the remaining stations. Each reading contributes once to the pooled result across **113,018 station-hours**.

| Method | MAE (µg/m³) | RMSE (µg/m³) |
|---|---:|---:|
| Inverse-distance weighting (IDW) | **38.67** | **61.22** |
| IDW with a LightGBM correction | 44.32 | 67.89 |

The archive displays IDW because it had the lower overall error. The benchmark tests reconstruction of the same historical hour. A forecast of tomorrow’s AQI needs a separate target and evaluation. [Aggregate results](reports/model_a_summary.json)

## Reproduce the research pipeline

Install the full environment with `python -m pip install -r requirements.txt`. The included dashboard summaries are sufficient to run the app. To rebuild them from the underlying inputs:

1. Configure `configs/config.yaml`. Copy `.env.example` to `.env` and supply the NASA FIRMS key for the fire download.
2. Run `python scripts/prepare_cpcb.py --years 2019-2026` to populate `data/raw/cpcb/<year>/site_*.csv`. The station names and coordinates are in `configs/stations_meta.csv`.
3. Place the 2022 MCD boundaries at `data/raw/wards/delhi_wards.geojson` and the winter ERA5 NetCDF at `data/raw/era5/delhi_era5_winter.nc`. The local weather import requires no CDS credentials. To reproduce the original static features, supply the January 2026 OSM snapshot used in the study. The online Phase 1 fallback can return newer features.
4. Run the stages in order from the repository root:

```sh
make phase1     # ward geometry and OpenStreetMap features
make phase2     # station QA, spatial join and training labels
make phase3     # buffered winter FIRMS history
make era5       # ward-hour meteorology in IST
make phase4     # station training rows and full ward feature grid
make phase5     # station benchmark, model fit and hourly ward estimates
python scripts/export_atlas.py
```

The exporter writes daily modeled ward estimates and simplified boundaries to `app/assets/`. For the local overlay, it writes daily station means and valid-hour counts to `data/processed/station_daily.csv`. Raw downloads, hourly research tables, station-level validation scores, the fitted model and credentials stay local. Run `make test` and `make lint` to check the code.

## Repository guide

| Location | Contents |
|---|---|
| `app/`, `.streamlit/` | Interactive atlas, display data and theme |
| `src/data/`, `src/features/` | Station, ward, land-use, fire and weather processing |
| `src/models/`, `reports/` | Spatial estimation, cross-validation and benchmark results |
| `src/attribution/`, `src/action/` | Source-proxy and confidence-gated action components |
| `scripts/`, `configs/`, `tests/` | Rebuild commands, study settings and checks |
| `docs/` | Project brief, design, limitations and original milestones |

## What comes next

The next research release needs validated ward-hour source proxies and calibrated uncertainty. A parallel AQI pilot can start at monitored stations once historical AQI labels have been assembled. The project brief gives the proposed 24-hour experiment, its baseline and the conditions for showing it in the app. [Read the roadmap](docs/PROGRESS.md#next-steps-in-order)
