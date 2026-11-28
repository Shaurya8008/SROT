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
| **Alerts** | Deliver fresh station AQI review alerts to the separate municipal prototype | Reported station AQI, reading time, review status and evidence check. Source and responsible enforcement team remain unconfirmed. |
| **Ward atlas** | Select a date, search or select a ward on the map, compare winter trends and export a CSV | Mean of 24 hourly IDW estimates at each ward centroid, in µg/m³. Optional local monitor lines average the available observed hours at each station. |
| **Station benchmark** | Switch between MAE and RMSE, read the pooled results and explore individual stations in a local research run | Errors against actual hourly PM2.5 readings. Both methods use identical held-out rows. |
| **Source scenarios** | Explore an ordinary winter day, a stubble-peak week or Diwali night by hour | Five simulated source contributions on an illustrative grid. Observational source attribution is still under development. |

## Build a recent ward PM2.5 snapshot

Add an OpenAQ API key as `OPENAQ_API_KEY` in the local `.env`, and prepare the `ward_centroids.parquet` output with Phase 1. With the full Python environment installed, run `python scripts/run_live_pm25.py`. Refresh Today to see the local snapshot. The script downloads recent hourly CPCB measurements via OpenAQ and selects the newest eligible hour within three hours that has at least 75% of the best recent monitor count. It shows the hour and nearby monitor coverage alongside IDW estimates. Run it again to update the PM2.5 snapshot. The separate AQI panel fetches portal updates independently.

To audit nearby NCR coverage in the same hour, add `--include-ncr`. The original study-box monitors supply the displayed IDW estimates. The coverage comparison measures the effect of extra monitors from a box extended by 0.25 degrees on each side. See [the action-plan validation report](docs/DAILY_ACTION_VALIDATION.md) for the 27 November comparison and the historical alert backtest.

For a local hourly refresh process, run `make live-pm25-schedule` with the same key and prepared centroids. It writes `data/processed/live_pm25_status.json` after each check. Failed checks retain the last successful snapshot and Today labels its original observation time; the scheduler does not install an operating-system service or run when your computer is off.

## What the winter benchmark found

Each of 32 monitors was held out in turn. The two methods predicted its PM2.5 using the remaining stations. Each reading contributes once to the pooled result across **113,018 station-hours**.

| Method | MAE (µg/m³) | RMSE (µg/m³) |
|---|---:|---:|
| Inverse-distance weighting (IDW) | **38.67** | **61.22** |
| IDW with a LightGBM correction | 38.62 | 61.18 |

The archive displays IDW because the current correction improves MAE by only 0.05 µg/m³ and RMSE by 0.04 µg/m³. The benchmark tests reconstruction of the same historical hour. A forecast of tomorrow’s AQI needs a separate target and evaluation. [Aggregate results](reports/model_a_summary.json) · [Distance and confidence audit](docs/PM25_CONFIDENCE_AUDIT.md)

## Demonstrate alert delivery and municipal action

Open three terminals from the repository root with the full environment installed:

```sh
make municipal-receiver   # receives alerts at 127.0.0.1:8765
make municipal-desk       # separate desk at 127.0.0.1:8502
make municipal-supervisor # read-only overdue queue at 127.0.0.1:8503
make municipal-field      # simulated field inbox at 127.0.0.1:8504
make municipal-publisher  # polls fresh Delhi station AQI every five minutes
```

The publisher sends fresh station AQI review alerts to the receiver. The zone desk records acknowledgement and a dispatch instruction. The simulated field team accepts its zone's assignment and submits a finding; the zone desk then reviews that finding and resolves the case, or closes a case without dispatch with a reason. Local SQLite keeps the action history. The **Alerts** view in the main dashboard can also deliver current alerts manually. This is a loopback prototype, not a connection to an MCD, DPCC or CAQM account. Dispatch does not notify a real field team. Hourly ward PM2.5 estimates do not generate AQI-category alerts. The experimental source-share export is withheld when it fails the plausibility check.

The first receiver start creates `data/processed/municipal_zone_tokens.json` and `data/processed/municipal_field_tokens.json`, each with one local demo token per zone, plus `data/processed/municipal_supervisor_token`. A zone reviewer can acknowledge, dispatch, dismiss and resolve only its own zone's alerts. A field token sees only dispatched assignments for its zone and can accept or submit a finding; it cannot close the case. The supervisor token can read overdue cases across zones but cannot act; the publisher token can only deliver alerts. Keep the credential files private. These are demo credentials, not named staff accounts. An actual deployment still needs institutional identity, HTTPS, an approved endpoint, an agreed response workflow and delivery acknowledgements.

The publisher retries transient delivery or receipt failures up to three times using stable alert IDs. It writes a private `data/processed/publisher_status.json` containing the last check, fresh-station count and delivery result. If no station has a fresh reading, it suppresses publication and marks the feed failed. The desk warns when the publisher last failed or has not delivered for 15 minutes. Same-day cases still unacknowledged 30 minutes after first receipt receive one audit event and appear in the simulated supervisor queue. No person or external escalation endpoint is notified.

Run `make municipal-pilot` with the receiver running to exercise a clearly synthetic alert from ward 1 through receipt, zone acknowledgement, dispatch, field acceptance, finding and zone resolution. The script records the lifecycle in `data/processed/municipal_pilot.json`; the desk shows it under **Completed end-to-end pilot**. The synthetic recheck readings and subsecond automated timings demonstrate software flow only, not staff response or pollution improvement.

Run `make municipal-tabletop` for one synthetic alert in each of the 12 zone inboxes. It verifies zone and field-role isolation, six full local action sequences and six reasoned dismissals, then writes `data/processed/tabletop_report.json`. This is an automated software test. Use the [human tabletop checklist](docs/TABLETOP_REVIEW.md) for a structured review session; neither is a trial with municipal staff.

To try the field screen interactively, run `make municipal-field-demo` once with the receiver running. It places one clearly labeled pending simulation in each zone's field inbox. Open `http://127.0.0.1:8504`, choose the same zone's token from `data/processed/municipal_field_tokens.json`, accept the assignment and submit a mock finding. Return to the zone desk to review and resolve it. The displayed coordinates locate a monitor or synthetic ward centroid, not an emitting source.

For routing, `configs/ward_zones_2022.csv` maps all 250 wards to the 12 zones in the [MCD ward-zone map](https://mcdonline.nic.in/portal/downloadFile/mcd_map_full_zone_image_cd_23030712390030.pdf). Each station alert is assigned to its containing ward where possible, then to that ward's zone; a nearest-centroid fallback is labeled for boundary review. The destination is still a simulated zonal inbox. No real MCD office account or address is used. See the [build-to-pilot checklist](docs/BUILD_TO_PILOT.md) for the remaining engineering and validation gates.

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

The next research release needs validated ward-hour source evidence and calibrated uncertainty. The [Model B diagnostic](docs/MODEL_B_DIAGNOSTIC.md) explains why its proxy percentages remain withheld. The [24-hour AQI pilot](docs/AQI_FORECAST_PILOT.md) now has historical daily-noon labels and a forward test: its first candidate loses to persistence overall, so no forecast is shown in Today. The project brief gives the remaining acceptance conditions. [Read the roadmap](docs/PROGRESS.md#next-steps-in-order)

IITM's [AIRWISE](https://ews.tropmet.res.in/) already publishes Delhi-wide model source estimates. SROT links to that official context while focusing its own demo on ward evidence, routing and review history. The citywide AIRWISE split is not copied into ward source percentages.
