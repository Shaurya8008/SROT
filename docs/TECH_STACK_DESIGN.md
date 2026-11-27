# Tech Stack and Design: SROT

Team **Techteaser**. Companion to `PRD.md` (what/when) and `LIMITATIONS.md` (what not to claim). Verify package versions and API terms before relying on them.

## 1. Architecture

```
 INGEST                      FEATURES                  MODELS                          SERVE
 CPCB / OpenAQ  ─┐                                      ┌────────────────────┐
 NASA FIRMS      ─┤                                     │ Model A: PM2.5     │
 Sentinel-5P     ─┼─► raw/ ─► clean ─► ward x hour ────►│ (LightGBM / GNN)   │─┐
 ERA5 (met)      ─┤          parquet    feature table   └────────────────────┘ │   ┌──────────────┐
 OSM + ward GIS  ─┘                                      ┌────────────────────┐ ├─► │ Uncertainty  │─► parquet ─► Streamlit dashboard
                                                         │ Model B: sources   │─┘   │ (ensemble)   │             (+ optional FastAPI)
                                                         │ SHAP groups +      │     └──────────────┘
                                                         │ fingerprint rules  │
                                                         └────────────────────┘
```
Principle: every stage reads and writes **parquet files with a fixed schema**. The dashboard only knows the final `source_shares.parquet`, so synthetic demo data and real output are interchangeable.

## 2. Stack
| Layer | Choice | Why / notes |
|---|---|---|
| Language | Python 3.11 | Ecosystem |
| Data | pandas, pyarrow (parquet), DuckDB (optional SQL on parquet) | Fast, no server |
| Geo | geopandas, shapely, pyproj, osmnx, rasterio, xarray + netCDF4/cfgrib | Wards, OSM, ERA5 |
| Satellite | Copernicus Data Space or Google Earth Engine (Sentinel-5P) | Pick one; both need an account |
| Weather | CDS API (ERA5) | Needs a CDS account and key |
| Fires | NASA FIRMS API (VIIRS) | Needs a free MAP_KEY |
| Ground data | CPCB CAAQMS downloads, OpenAQ API | OpenAQ needs an API key; check licensing |
| ML | LightGBM, scikit-learn, SHAP | Tabular strength, TreeSHAP is fast |
| Optional deep | PyTorch + PyTorch Geometric (GNN) | Only if time permits |
| Uncertainty | LightGBM quantile objectives or seed/bootstrap ensembles | Simple, explainable |
| Validation | scikit-learn GroupKFold (by station/region), custom spatial blocks | Avoid spatial leakage |
| Schema checks | pandera | Fail fast on bad joins |
| Dashboard | Streamlit + Plotly (`choropleth_map`) | Fast to build, deployable |
| API (optional) | FastAPI | Only if a separate frontend is needed |
| Tests / quality | pytest, ruff, black, pre-commit | |
| Orchestration | Makefile (hackathon); Prefect/cron later | Keep it simple |
| CI | GitHub Actions (lint, tests, scheduled data pull) | Free tier |
| Deploy | Streamlit Community Cloud / Hugging Face Spaces / small VM | Ship cached data with it |

## 3. Data model (key tables)
**`ward_static.parquet`**: `ward, geometry, area_km2, centroid_lat, centroid_lon, road_len_{motorway,primary,secondary,local}, dist_industrial_km, n_construction, dist_landfill_km`

**`stations_hourly.parquet`**: `station_id, ts, lat, lon, pm25, pm10, no2, co, so2, quality_flag`

**`features.parquet`** (key `ward, ts`): static columns + `wind_speed, wind_dir, blh, temp, rh, precip, no2_col, co_col, valid_fraction, upwind_fire_{50,100,200}km, upwind_frp_sum, hour, weekday, month, festival_flag, nearest_station_pm25_lag1`

**`pm25_pred.parquet`**: `ward, ts, pm25, lo, hi, has_station`

**`source_shares.parquet`** (dashboard contract): `ward, ts, traffic, dust, burning, industry, regional, pm25, lo, hi, dominant, confidence`

## 4. Modelling design

### Model A: PM2.5 field
- Target: station PM2.5 (hourly). Features: ward + station-neighbourhood context (see features table).
- Estimator: LightGBM (baselines: IDW, GP/kriging). Optional GNN where nodes are wards and stations and edges are distance and wind-aligned.
- **Validation:** spatially blocked CV (leave-one-station-out, leave-one-region-out). Report vs baselines.
- Output includes quantile or ensemble range.

### Model B: source attribution (proxy method)
1. Group features per source (traffic, dust, burning, industry, regional).
2. TreeSHAP on Model A, sum |SHAP| per group, rescale to the predicted excess above a regional background.
3. Cross-check with fingerprint rules (NO2/CO, PM10/PM2.5, fire proximity and timing).
4. Blend with fixed documented weights; ranges come from the ensemble spread across seeds and the two methods.
5. Constraint: shares sum to 1 per ward-hour.

This is an **attribution of model behaviour to feature groups**, not a chemical mass balance. UI and slides must say "estimate".

### Action engine
Rule table: `dominant source + share threshold + confidence gate -> action text`. Wide range means show "low confidence".

## 5. Dashboard design
- **Layout:** left ward map (choropleth by PM2.5, stations as white dots, selected ward highlighted), right doughnut of source shares + range + action card, bottom area chart of the source mix over 24 h.
- **Controls:** scenario preset (Normal / Stubble-peak / Diwali), hour slider, ward select (click or dropdown).
- **Theme:** dark navy `#0B1020`, cyan `#22D3EE`, amber `#FF7A1A`. Source colours: Traffic `#22D3EE`, Dust `#F5B700`, Burning `#FF5A36`, Industry `#A78BFA`, Regional smoke `#94A3B8`.
- **Honesty UI:** always show the range; label synthetic data banner while data is synthetic.
- Working reference: `srot_demo/` (Streamlit, synthetic).

## 6. Repo, config and reproducibility
- `configs/config.yaml` holds bbox, dates, paths, seeds. No secrets in git; keys in `.env` (documented in `.env.example`).
- Raw pulls are cached with a timestamp; every report records data window, code commit and seed.
- `make data`, `make features`, `make train`, `make attribute`, `make validate`, `make app`.

## 7. Performance and reliability
- Ward x hour for ~200+ wards over a season is small; parquet + pandas is enough.
- Cache last good outputs; the dashboard must run offline for the pitch.
- Handle missing satellite days via `valid_fraction` and fallbacks, never silent fills.

## 8. Security, licensing, ethics
- Respect each source's terms and attribution (CPCB, OpenAQ, NASA FIRMS, Copernicus, ERA5, OSM ODbL).
- No personal data is used. Do not publish ward-level "blame" claims without the range and a limitations note (see LIMITATIONS.md).

## 9. Testing strategy
| Area | Test |
|---|---|
| Geometry | no null wards, CRS consistent |
| Fire cone | synthetic fire toward/away from wind |
| Schema | pandera on every parquet |
| Model | blocked CV beats baseline; shares sum to 1 |
| Dashboard | Streamlit AppTest smoke test per scenario |
