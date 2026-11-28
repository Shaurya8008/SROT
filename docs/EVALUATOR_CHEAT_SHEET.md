# SROT evaluation cheat sheet

## 25-second pitch

SROT is a Delhi air-quality decision-support prototype. Today shows what government monitors are reporting and prioritizes fresh high-AQI stations for verification. The ward map estimates PM2.5 between monitors and shows the distance to the nearest reporting monitor. We tested those estimates by hiding real stations. High errors and insufficient source evidence are surfaced explicitly, so the app asks for a local check before using a sparse-area estimate.

## Demo in one minute

1. Open the [station alert publisher](http://127.0.0.1:8501/?view=%F0%9F%9A%A8+Alerts), then the [separate municipal desk](http://127.0.0.1:8502). The desk receives fresh station AQI alerts through the local receiver and records reviewer name, acknowledgement, dispatch, resolution note and history. This is a local prototype, not a government integration.
2. Open [Today and the Action plan](http://127.0.0.1:8501/?view=Today#action-plan-of-the-day). Use the current readings on the screen. The top three cards, when available, show the station, AQI, last reading time, lead pollutant and what to verify.
3. In Today, scroll to **Recent ward PM2.5 estimates**. Pick Chhawala or another low-coverage ward. Show the snapshot hour, PM2.5 unit, nearest monitor distance and count of reporting monitors within 5 km.
4. Open **Ward atlas** for the historical dataset. Search for Anand Vihar, pick a date, compare it with another ward or the median, and show the CSV option.
5. Open **Station benchmark**. Show the same held-out test rows for IDW and LightGBM, then switch MAE to RMSE. **Source scenarios** illustrates possible source behaviour using simulated inputs.
6. If the portal is delayed or has no fresh Very Poor or Severe station, explain the status message. Use the saved ward snapshot with its visible hour or continue in the historical atlas. The 27 November 2026 17:00 IST demo check recorded IGI Airport T3 at 336, CRRI Mathura Road at 308, and DTU at 306. Those values are a timestamped example.

## Terms in plain language

| Term | How to explain it |
|---|---|
| PM, PM2.5, PM10 | PM means particulate matter. PM2.5 and PM10 describe airborne particles with aerodynamic diameter up to about 2.5 and 10 micrometres, respectively. |
| µm and µg/m³ | µm is a unit of length used for particle size. µg/m³ is mass of a pollutant per cubic metre of air, used for concentration. |
| AQI | Air Quality Index. India’s station AQI uses the highest available pollutant sub-index, subject to data sufficiency. It is a score on a scale up to 500. |
| Lead pollutant | Pollutant that drives the station's AQI. PM10 can be the lead pollutant while its emission source remains unclear. |
| AQI categories | Good 0–50, Satisfactory 51–100, Moderate 101–200, Poor 201–300, Very Poor 301–400, Severe 401–500. [Delhi AQI methodology](https://aqi.delhi.gov.in/about) |
| NO₂, CO, SO₂ | Nitrogen dioxide, carbon monoxide and sulphur dioxide. Each can have multiple emission sources. They provide context when interpreted with other evidence. |
| CPCB, DPCC, MCD, NCR | Central Pollution Control Board, Delhi Pollution Control Committee, Municipal Corporation of Delhi, and National Capital Region. |
| CAQM, GRAP | Commission for Air Quality Management and Graded Response Action Plan. CAQM issues official GRAP orders. SROT suggests verification steps. |
| Station, ward, centroid | A station is one monitor location. A ward is an administrative area. Its centroid is a representative modelling point for this project. |
| IDW | Inverse-distance weighting. At the same hour, we give closer reporting stations more influence. At twice the distance a station gets one-quarter the weight under inverse-square weighting. |
| LightGBM and residual | A gradient-boosted tree model. We trained it to predict the measured PM2.5 minus the IDW estimate, then added that correction to IDW. |
| MAE and RMSE | MAE is the average size of a miss. RMSE squares the errors before averaging and taking a square root, giving bigger misses more weight. Here both are in µg/m³. |
| Held-out test and data leakage | Hide a station for the whole evaluation, then predict its readings from the others. Leakage occurs if hidden readings slip into training or interpolation. |
| Wind, upwind, downwind | Upwind is where the air comes from. Downwind is where it moves. We use the opposite direction as a comparison to test whether a fire signal is specific to upwind transport. |
| ERA5, boundary-layer height, ventilation | ERA5 is a historical weather reanalysis. Boundary-layer height describes the depth of the near-surface mixing layer. The ventilation coefficient here is wind speed times boundary-layer height. |
| NASA FIRMS, VIIRS, FRP | Fire Information for Resource Management System, Visible Infrared Imaging Radiometer Suite, and Fire Radiative Power. Satellites detect heat anomalies. FRP estimates radiative power in megawatts. |
| OpenAQ, OSM | OpenAQ provides station measurements through an API. OpenStreetMap provides mapped roads, land use and other features. |
| Source proxy, SHAP | A proxy is indirect evidence. SHAP describes how features contributed to a model output. A source share requires independent validation. |
| Fresh, stale, low coverage | The Today review uses valid portal station readings from today in IST, at most two hours old. The ward map labels older snapshots. Low coverage means zero eligible reporting monitors within 5 km of the ward centroid in that hour. |
| Nowcast, forecast, backtest | A nowcast estimates a present or recent time from current inputs. A forecast predicts a future time. A backtest replays historical data and compares with observations. |
| False alert, missed alert | False alert means the estimate crossed the test cutoff and the observation did not. Missed alert means the observation crossed it and the estimate did not. |
| API, Parquet, Streamlit | API is a structured way to request data. Parquet is the columnar storage format for model inputs and outputs. Streamlit serves the dashboard. |

## Questions the evaluator may ask

**What problem are you solving?** A single city AQI compresses differences between locations. SROT shows measured station variation, estimates PM2.5 between them, and tells the operator where evidence is strong enough to verify a hotspot.

**Data is already available. What does SROT add?** The Delhi portal publishes station AQI and the lead pollutant. SROT turns fresh station readings into a review queue, delivers them to a separate local desk, and records what a reviewer did. It also shows ward estimates with monitor coverage and held-out error. A PM2.5 or PM10 lead pollutant does not reveal whether traffic, dust, burning, industry or transported smoke caused it. DPCC publishes source-apportionment studies, but this prototype has no validated live ward-hour source composition.

**Have municipal officers received these alerts?** No. The receiver and desk here run on local loopback. The end-to-end HTTP delivery and action-history path is tested. An official integration needs a municipal endpoint and authorized user access.

**Why 250 wards and only 32 benchmark stations?** We have boundaries for 250 MCD wards. The historical CPCB input had 37 stations. After quality and ward-location filters, 32 stations in 30 wards entered the test. The 59 entries in the live portal are a different roster.

**How much data?** The study spans 1 October 2025 to 28 February 2026. It has 906,000 ward-hour feature rows and 113,018 observed station-hour test rows. A ward-hour is one ward at one hour.

**What is measured and what is estimated?** The Today station AQI comes from the portal. The recent ward PM2.5 map interpolates same-hour OpenAQ/CPCB concentrations. The historical atlas averages each ward's 24 hourly estimates. The source scenarios use simulated values.

**Can you convert AQI straight to ward PM2.5?** The recent ward model uses PM2.5 concentrations in µg/m³. AQI can be set by different pollutants and uses prescribed averaging and breakpoints. The two values have different units and roles.

**How do you detect a hotspot?** Today selects fresh, reporting stations whose published AQI is 301 or higher. It ranks by AQI and shows three cards. A hotspot card prioritizes cross-checking the measurement and nearby monitors. The criteria for a research daily PM2.5 alert are evaluated separately.

**What if the live feed stops or 3 stations are missing?** A station can temporarily have no valid reported AQI. The app displays the source timestamp and reporting status, excludes those stations from current review cards, and labels a previously fetched station snapshot. The map separately gives its PM2.5 snapshot hour and local coverage.

**How do you estimate a ward without a sensor?** Use the same-hour readings of surrounding monitors and inverse-square distance at the ward centroid. A ward can contain different streets and exposure levels. We show the input distances to explain the estimate's coverage.

**What did Model A score?** On identical 113,018 held-out hourly readings, IDW MAE was 38.67 and RMSE was 61.22. The current LightGBM residual run scored MAE 38.62 and RMSE 61.18. Units are µg/m³. The gain is only 0.05 MAE and 0.04 RMSE, so the map retains IDW as its transparent baseline. These figures come from `reports/model_a_summary.json`; recheck them after retraining.

**Is 38.67 a score out of 100?** It is a concentration error, not a percentage. Absolute errors do not cancel. It is material near a threshold. The separate complete-day MAE of original IDW was 29.53 µg/m³ at held-out station locations.

**Did you tune IDW?** Yes. We tuned neighbor count and distance weight inside each station holdout. Overall hourly MAE went from 38.67 to 38.25, but where the nearest reporting monitor was over 5 km away it went from 40.79 to 42.09. We kept the original map model.

**Would an estimate alone give the right action?** The winter backtest at a research threshold of 150 µg/m³ daily mean missed 230 of 2,102 high days and falsely flagged 323 of 1,960 below-threshold days when local monitors within 5 km were held out. This is why the action plan starts with fresh station evidence and asks for local verification in sparse wards.

**What about NCR stations?** In one like-for-like Nov 27 hour, 12 extra monitors beyond the original search box reduced nearest-monitor distance for zero wards. The number of ward centroids without a reporting monitor within 5 km stayed 17. This is a one-hour coverage result.

**Can you say today's spike is traffic, dust or stubble burning?** The app marks source unconfirmed. A lead pollutant or a nearby fire can motivate an investigation. A source claim needs independent local evidence and a test that distinguishes the proposed source from alternatives. The experimental Phase 6 export fails a basic plausibility check: all 48,000 ward-hours have Regional smoke as the largest proxy. Its percentages and field actions are withheld in the app.

**What did the smoke test show?** Early winter analysis associated strong upwind fire signals with about 31 µg/m³ higher measured PM2.5 after matching on several factors. The later directional check had too few comparable groups to confirm the result. No validated smoke percentage is shown.

**Why not show modelled action for each ward?** Ward estimates and attribution have separate uncertainties. The benchmark showed material false and missed alerts, and source proxies have not been validated. The current product helps prioritize verification.

**Is this a next-day forecast?** The current system reports station observations and interpolates recent or historical PM2.5. For a 24-hour AQI forecast, collect historical AQI targets and benchmark a candidate against persistence using later, unseen dates.

**What about privacy or credentials?** Readings are environmental monitor data. The API key stays in the local environment. Published project data includes aggregate benchmark results and derived archive layers.

**What's novel and what's next?** The contribution is one workflow combining local ward context, direct station evidence, spatial validation and explicit uncertainty for action. Next, improve sparse coverage with calibrated local measurements, validate independent source signals, and automate the concentration refresh.

## Numbers to remember

**250 wards | 151 winter days | 32 test stations | 113,018 hourly checks | IDW MAE 38.67 | IDW RMSE 61.22 | sparse test 230 missed and 323 false alerts.**

[Project brief](PROGRESS.md) · [IDW evaluation](IDW_EVALUATION.md) · [Daily action validation](DAILY_ACTION_VALIDATION.md)
