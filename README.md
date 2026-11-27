# SROT — Ward-level Air Pollution Source Attribution

SROT is a Delhi air-quality research prototype built by Team **Techteaser**. It produces a
historical winter PM2.5 field for 250 MCD wards and compares LightGBM against station interpolation.
The Streamlit demo explores five source proxies and displays ward-level **“Aaj ka Action”** cards.
See the [project history and measured results](docs/PROGRESS.md).

---

## What it does

The winter pipeline combines CPCB observations, ERA5 weather, NASA FIRMS detections, and OSM
features. Model A writes hourly IDW and LightGBM PM2.5 estimates for every ward. The repository
also includes source-share and action-rule components for the five source groups, and a synthetic
dashboard demo. Real-data source-share export and dashboard integration are pending.

On 32 held-out-station folds, IDW recorded a pooled RMSE of **61.22 µg/m³** versus **67.89 µg/m³**
for the LightGBM residual model. IDW is the stronger benchmark for this winter run.

---

## Architecture

```
 CPCB / OpenAQ ─┐
 NASA FIRMS     ─┤
 ERA5 (wind/met)─┼─►  src/data  ─►  src/features  ─►  src/models (A)  ─►  src/attribution (B)
 OSM + wards    ─┘     ingest       feature table      PM2.5 field          source shares
                                                                              │
                                              src/action (Aaj ka Action) ◄────┤
                                                                              ▼
                                                                    app/ (Streamlit)
```

The data and model stages write separate Parquet tables for inference and training. The diagram
includes the planned real-data serving path.

---

## Project structure

```
srot/
├── data/                  # raw / interim / processed data (gitignored)
├── notebooks/             # exploration
├── src/
│   ├── data/              # ingestion & fusion (CPCB, FIRMS, ERA5, OSM)
│   ├── features/          # feature engineering (ward × hour table)
│   ├── models/            # Model A — PM2.5 field (LightGBM)
│   ├── attribution/       # Model B — source-share logic (SHAP + rules)
│   ├── action/            # “Aaj ka Action” card generation
│   └── utils/             # shared helpers (geo, config, validation)
├── app/                   # Streamlit dashboard
├── configs/               # config.yaml, actions.yaml
├── requirements.txt
└── README.md
```

> The earlier `src/srot/` scaffold has been migrated into the structure above and removed.

---

## Quickstart

```bash
# 1. environment (Python 3.13 used for validation)
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. configuration
cp .env.example .env               # add API keys (see below)

# 3. CPCB station data (2019-2026 Kaggle export -> data/raw/cpcb/<year>/)
python scripts/prepare_cpcb.py --years 2019-2026

# 4. run the ingestion step (offline sample mode works with no data)
python scripts/run_ingest.py --sample --days 1

# 5. run the dashboard (synthetic fallback works offline)
streamlit run app/main.py
```

---

## Configuration

- **`configs/config.yaml`** — city bbox, date range, CRS, paths, ward file, seeds.
- **`configs/actions.yaml`** — dominant-source → action text, share threshold, confidence gate.
- **`.env`** — secrets only (never committed):

| Variable | Purpose |
|---|---|
| `FIRMS_MAP_KEY` | NASA FIRMS active-fire API (free) |
| `OPENAQ_API_KEY` | OpenAQ v3 (optional; CPCB CSV path also supported) |
| `CDS_API_KEY` / `CDS_API_URL` | Copernicus CDS / ERA5 (or `~/.cdsapirc`) |

---

## Data you must provide

1. **Ward boundaries** — MCD ward map (GeoJSON/shapefile) at
   `data/raw/wards/delhi_wards.geojson`; set `wards.id_col` in `configs/config.yaml`.
   Until it exists the pipeline falls back to synthetic ward polygons (with a warning).
2. **CPCB station CSVs** — easiest path is the public Kaggle export
   [`yug201/delhi-air-quality-cpcb-hourly-2010-2026`](https://www.kaggle.com/datasets/yug201/delhi-air-quality-cpcb-hourly-2010-2026):
   `python scripts/prepare_cpcb.py --years 2019-2026` downloads it via `kagglehub`
   and hardlinks `data/raw/cpcb/<year>/site_*.csv`. Station coordinates live in
   `configs/stations_meta.csv` (`station_id, station_name, lat, lon`).
   Flat CPCB portal exports (`data/raw/cpcb/<station_id>.csv`) also work.
   Current coverage: 37 stations × hourly 2019-2026 (year folders outside the
   configured period are skipped, so a 7-day run loads in ~1 s).
3. **Keys** — NASA FIRMS (fires), Copernicus CDS (ERA5), optionally OpenAQ.

### Run the winter pipeline

Prepare the CPCB CSVs as above, add the 2022 MCD ward GeoJSON, and place the winter ERA5 NetCDF at
`data/raw/era5/delhi_era5_winter.nc`. The [project write-up](docs/PROGRESS.md) records the dataset
versions and time window. The weather conversion uses the local file without a CDS key.

```bash
make phase1    # OSM static features and ward centroids
make phase2    # winter CPCB observations and training labels
make phase3    # FIRMS data for the winter and its lookback buffer
make era5      # weather for the Delhi hour grid
make phase4    # separate ward-hour and station-hour features
make phase5    # held-out benchmark, model fit, and ward-hour PM2.5 output
```

The default winter runs from October 1, 2025 through February 28, 2026 in IST. Generated datasets,
trained model files, and local credentials are kept in the workspace. The repository contains the
pipeline, tests, and aggregate benchmark results.

### Live AQI (Delhi government portal)

`src/data/delhi_aqi.py` reads the public **keyless** JSON API at
`aqi.delhi.gov.in` (`/api/v1/aqi-analytics/public/live-aqi-at?at=<ISO-IST>`).
It returns AQI, category, predominant pollutant, wind speed/direction and
coordinates for **59 stations**, and works for historical hours too
(verified back to Nov 2025). `scripts/sync_station_meta.py` merges portal-only
stations into `configs/stations_meta.csv` as `daqi_*` ids, so every portal
station maps onto a stable id.

```bash
python scripts/run_ingest.py --start 2025-11-01 --days 7 --live-aqi --at 2025-11-01T12:00
# -> data/processed/aqi.parquet
```

> The `INDIA_AQI_API_KEY` in `.env` is not used by this endpoint (it needs no key).
> `data.gov.in` rejects it (`Key not authorised`); tell us the provider/docs URL
> and it can be wired in as another source.

---

## Status

| Area | State |
|---|---|
| Repo scaffold, config, requirements | ✅ done |
| Sample data + ward × hour grid | ✅ done (offline) |
| Ingestion — wards, CPCB, FIRMS, fire-cone | ✅ logic implemented & unit-tested |
| Ingestion — CPCB Kaggle 2019-2026 + live Delhi AQI | ✅ verified live |
| Ingestion — ERA5 | ✅ verified for the full historical winter |
| Ingestion — OpenAQ | Optional and disabled for the winter run |
| Feature tables | ✅ 906,000 ward-hours and 113,018 station-hours |
| Model A — LightGBM + IDW | ✅ trained and compared on held-out stations |
| Model B — SHAP groups + fingerprint rules + blend | ✅ scaffolded |
| Action engine + confidence gate | ✅ scaffolded |
| Dashboard | ✅ synthetic demo working |
| Validation | ✅ Model A benchmark complete, source attribution validation pending |

Run the tests:

```bash
pytest -q
ruff check src tests scripts app
```

---

## Honesty & limitations

- SROT is an **estimate with ranges**, not proof of a source or a violation.
- Model B is **attribution of model behaviour to feature groups** (TreeSHAP + ratio rules), not
  chemical mass balance.
- Sparse sensors, satellite cloud gaps, coarse ERA5 resolution and FIRMS detection limits all add
  uncertainty. The current LightGBM quantile ranges have yet to be calibrated.
- Validation is indirect: spatially blocked CV for PM2.5, literature comparison and
  pre-registered event tests for sources. Event tests show plausibility, not correctness.
- Action recommendations are **suggestions** for officer judgement, not enforcement orders.

Full discussion: `docs/LIMITATIONS.md`.

---

## Team

**Techteaser** — built for a 30-hour hackathon. Delhi first; transfer to a sparse-data city is a
stretch goal.
