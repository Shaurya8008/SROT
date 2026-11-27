# PRD: SROT (Ward-level Air Pollution Source Attribution)

Team: **Techteaser**. Read `TECH_STACK_DESIGN.md` for architecture and `LIMITATIONS.md` for what we must not overclaim.
This file is written to be fed to an AI IDE (Cursor / Claude Code / Copilot). Work phase by phase; do not skip acceptance checks.

---

## 1. One-liner
AQI tells you *how bad* the air is. SROT tells you *why* (traffic, dust, burning, industry, regional smoke) **per ward, per hour**, with uncertainty, and suggests the action for today.

## 2. Problem
- City actions (sprinkling, construction bans, traffic curbs) are applied city-wide without knowing the dominant source.
- Existing apps show a number only. Published source-apportionment studies are city-level, seasonal and retrospective.
- Gap: ward-level, near-real-time, uncertainty-aware attribution.

## 3. Users
| User | Need |
|---|---|
| Municipal / pollution-control officers (e.g. MCD, DPCC, CAQM) | Which ward needs which action today |
| Researchers / hackathon judges | Reproducible method, honest validation |
| Citizens (secondary) | Understand why air is bad locally |

## 4. Goals and non-goals
**Goals (hackathon scope, Delhi only)**
1. Ward x hour PM2.5 estimate, including wards with no sensor.
2. Source-share estimate for 5 sources with a range.
3. Dashboard: ward map, source doughnut, time slider, "Aaj ka action" card.
4. Honest validation: spatial hold-out, literature match, event test.

**Non-goals**
- Legally defensible source apportionment (needs chemical speciation; see LIMITATIONS.md).
- Forecasting beyond 24 h.
- Other cities at launch (Dehradun is a transfer demo only).

## 5. Success metrics
| Metric | Target |
|---|---|
| Spatial hold-out PM2.5 error (blocked CV) | Beat inverse-distance-weighting baseline |
| City-level source shares | Fall within the range of published Delhi studies (verify exact numbers when citing) |
| Event test | Diwali night and a stubble-peak week raise Burning / Regional smoke as expected |
| Demo | End-to-end run in under 90 s, no network failure (cached data fallback) |

## 6. Features
| ID | Feature | Priority |
|---|---|---|
| F1 | Data ingestion for CPCB/OpenAQ, FIRMS, Sentinel-5P, ERA5, OSM | P0 |
| F2 | Ward x hour feature table | P0 |
| F3 | Model A: PM2.5 per ward | P0 |
| F4 | Model B: source shares + uncertainty | P0 |
| F5 | Dashboard (Streamlit) | P0 |
| F6 | Action rules engine | P1 |
| F7 | Validation report (auto-generated) | P1 |
| F8 | Transfer demo for a sparse-data city | P2 |

---

## 7. Build plan: start to end

Repo layout to create first:
```
srot/
  data/{raw,interim,processed}/      # gitignored except small samples
  src/srot/{ingest,features,models,attribution,eval,app}/
  notebooks/
  configs/config.yaml
  tests/
  docs/                              # these three files
  demo/                              # srot_demo (synthetic fallback)
  Makefile  pyproject.toml  README.md
```

### Phase 0: Setup (Hour 0-2)
1. Create repo, Python 3.11 env, `pyproject.toml`, pre-commit (ruff, black).
2. Register for keys: NASA FIRMS MAP_KEY, Copernicus CDS (ERA5), Copernicus Data Space or Google Earth Engine (Sentinel-5P), OpenAQ API key.
3. `configs/config.yaml`: city bbox, date range, ward shapefile path, pollutant list, random seed.
- **Done when:** `make setup` works on a clean machine and `pytest` runs (even with zero tests).

### Phase 1: Ward geometry and static layers (Hour 2-5)
1. Get Delhi ward boundaries (MCD ward map, GeoJSON/shapefile). Verify the ward count against the source you use.
2. Pull OSM layers with `osmnx`: roads (by class), industrial landuse, construction sites, landfills, brick kilns if tagged.
3. Per ward compute: road length density by class, distance to nearest industrial zone, construction count, landfill distance, area, centroid.
- **Output:** `data/processed/ward_static.parquet`.
- **Done when:** no null ward, geometry CRS consistent (EPSG:4326 for storage, EPSG:32643 for distance math).

### Phase 2: Ground-truth PM2.5 and pollutants (Hour 5-9)
1. Download CPCB CAAQMS / OpenAQ hourly PM2.5, PM10, NO2, CO, SO2 (and met if available) for Delhi stations for the chosen period (at least one winter season).
2. Clean: drop negatives, flag flat-lines and spikes, hourly aggregate, keep a `quality_flag`.
3. Save `data/processed/stations_hourly.parquet` (`station_id, ts, lat, lon, pm25, pm10, no2, co, so2, flag`).
- **Done when:** a plot of station coverage per hour exists and gaps are documented.

### Phase 3: Fires, satellite, weather (Hour 9-14)
1. **FIRMS:** fetch VIIRS active fires for a bbox covering Punjab, Haryana, UP, Delhi. Keep `lat, lon, acq_datetime, frp, confidence`.
2. **Sentinel-5P:** NO2 and CO tropospheric columns, regridded to ward x day (note cloud gaps; keep `valid_fraction`).
3. **ERA5:** u10, v10, boundary layer height, temperature, relative humidity, surface pressure, total precipitation (hourly).
4. Derive per ward-hour: wind speed and direction, `blh`, `upwind_fire_count_{50,100,200}km` and `upwind_frp_sum` (fires inside a 60-degree cone against the wind within each radius, optionally a 24-48 h lag).
- **Done when:** a unit test confirms `upwind_*` is zero when wind blows away from a fixture fire and positive when toward it.

### Phase 4: Feature table (Hour 14-18)
1. Join static + stations + fire + sat + met into `features.parquet` keyed by `(ward, ts)`.
2. Add time features: hour, weekday, month, festival flags (Diwali window, etc.), lagged PM2.5 from nearest stations.
3. Add pollutant ratios where measured: NO2/CO, PM2.5/PM10.
4. Freeze a schema (pandera) and write `docs/DATA_DICTIONARY.md`.
- **Done when:** schema validation passes and row count equals wards x hours.

### Phase 5: Baselines and Model A (Hour 18-26)
1. **Baseline 1:** inverse-distance weighting of stations. **Baseline 2:** kriging or a Gaussian process on lat/lon.
2. **Model A:** LightGBM predicting PM2.5 at station-hours from ward features + nearest-station signals. Optional upgrade: GNN over the station-ward graph.
3. **Validation:** **spatially blocked CV** (leave-one-station-out and leave-one-region-out). Plain random splits leak spatial autocorrelation. Report RMSE, MAE, R2 vs baselines.
4. Quantile / ensemble outputs for `lo` and `hi`.
5. Predict all wards x hours to `pm25_pred.parquet`.
- **Done when:** Model A beats IDW on blocked CV and the report is saved to `reports/model_a.md`.

### Phase 6: Model B, source attribution (Hour 26-36)
Be explicit that this is **proxy attribution**, not receptor-model apportionment.
1. **Define source feature groups:**
   - Traffic: road density, NO2/CO, rush-hour profile
   - Dust: construction, unpaved/bare area, PM10/PM2.5 ratio, wind speed, dryness
   - Burning: local fire count, CO, evening/night profile, FRP
   - Industry: distance to industrial zones, SO2, wind-from-industry
   - Regional smoke: upwind fire cone counts and FRP at 100-200 km with lag
2. **Method A (SHAP groups):** TreeSHAP on Model A, sum absolute contributions per group, rescale to the predicted PM2.5 excess over a regional background.
3. **Method B (fingerprint rules):** sanity-check with ratio rules (e.g. high NO2/CO with rush hour implies traffic; high PM10/PM2.5 implies dust).
4. **Blend** the two with fixed, documented weights, or choose the one that better matches literature; do not tune on the test events.
5. **Uncertainty:** bootstrap or ensemble over seeds and the two methods to get a range per source.
6. Output `source_shares.parquet` (`ward, ts, traffic, dust, burning, industry, regional, lo, hi, dominant`).
- **Done when:** shares sum to 100% (within rounding) and an ablation shows each group affects the output in the expected direction.

### Phase 7: Validation (Hour 36-42)
1. **Blocked-CV report** (Phase 5).
2. **Literature check:** compare city-mean shares with published Delhi studies (e.g. IIT Kanpur, TERI-ARAI). Look the exact figures up and cite them; do not hard-code numbers from memory.
3. **Event test:** Diwali night should raise Burning; a stubble-peak week should raise Regional smoke; rush hours should raise Traffic. Pre-register these expectations before looking at results.
4. Save `reports/validation.md` with plots. Fill the numbers into slide 7 of the deck.

### Phase 8: Action engine (Hour 42-44)
1. `actions.yaml`: map dominant source (and share threshold) to recommended action text (see `demo/engine.py` ACTIONS).
2. Add a confidence gate: if the range is wide, say "low confidence" instead of an action.

### Phase 9: Dashboard (Hour 44-52)
1. Start from `demo/` (Streamlit). Swap `make_wards()` and `simulate()` for the real parquet readers keeping the same columns (see `demo/README.md`).
2. Features: ward choropleth, click-to-select, doughnut, range, time slider, action card, scenario presets for Diwali and stubble weeks.
3. Cache the last good data so the demo survives network loss.

### Phase 10: Transfer demo (optional, Hour 52-56)
Re-run the pipeline for a sparse-data city (e.g. Dehradun), report the wider ranges honestly.

### Phase 11: Pitch and release (Hour 56-60)
1. Fill slide 5 (screenshots or live), slide 7 (real numbers).
2. Record a backup screen recording of the demo.
3. README with a one-command run and a "known limitations" section linking `LIMITATIONS.md`.

---

## 8. Acceptance checklist (go/no-go before pitching)
- [ ] Blocked-CV beats baseline and is reported honestly
- [ ] Source shares sum to 100% and carry ranges
- [ ] Event tests pre-registered and reported (including any that failed)
- [ ] Dashboard works offline from cached data
- [ ] Demo data is labelled SYNTHETIC wherever it is still synthetic
- [ ] Limitations slide kept in the deck

## 9. Risks (summary; details in LIMITATIONS.md)
| Risk | Mitigation |
|---|---|
| Sparse stations | Blocked CV, wider ranges where no sensor |
| No source ground truth | Frame as estimates, literature + event tests |
| API quotas / downtime | Cache raw pulls, ship a sample dataset |
| Overclaiming | Wording rules in LIMITATIONS.md |

## 10. Prompts to paste into the IDE (examples)
- "Implement Phase 1 in `src/srot/features/static.py`. Read `configs/config.yaml`, output `ward_static.parquet`, add pytest checks for null wards and CRS."
- "Implement `upwind_fire_features(ward_centroids, fires, wind)` returning counts and FRP sums for 50/100/200 km radii inside a 60-degree upwind cone. Include tests with a synthetic fire."
- "Add spatially blocked cross-validation (leave-one-station-out) to `src/srot/eval/cv.py`, compare against IDW, and write `reports/model_a.md`."
- "Replace `simulate()` in `demo/engine.py` with a reader of `source_shares.parquet`, keeping the output columns unchanged."
