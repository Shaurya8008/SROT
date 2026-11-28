# Daily action plan and validation

The **Today** action plan prioritizes fresh, provisional station AQI from the Delhi Department of Environment portal. It ranks station AQI of 301 or higher, displays the top three with their measurement timestamp and lead pollutant, and suggests cross-checking nearby monitors. Old readings, non-reporting monitors and records with unverifiable timestamps are excluded. The lead pollutant alone cannot establish an emission source. [Delhi AQI methodology](https://aqi.delhi.gov.in/about)

The **What’s driving AQI?** card counts the lead pollutant reported by each fresh station with a recognized pollutant. The station count shows how widespread each lead pollutant is across the fresh reports. It gives no source contribution percentages. The card lists what to verify first and a mitigation to consider if field checks confirm the candidate source. For example, PM10 leads to checking active construction, uncovered material and road dust. Dust controls are suggested only if dust is independently observed. [Delhi AQI methodology](https://aqi.delhi.gov.in/about) · [CAQM road dust measures](https://caqm.nic.in/WriteReadData/LINKS/ecbea251-bd28-4bf2-8431-4b8405a6c225.pdf)

## Response workflow adapted from Shanghai

Shanghai’s 2024 heavy-air-pollution emergency plan connects monitoring, alerts, coordination across city and district teams, response, and review after an episode. SROT adopts the sequence for Delhi hotspot cards. Each card gives the timestamped station evidence, an initial check, a conditional mitigation, the suggested team and a follow-up on the next reading. The team field is a review suggestion. Delhi–NCR emergency orders come from CAQM. The app’s AQI 301 cutoff selects stations for review under the Indian AQI categories. [Shanghai emergency response plan](https://www.shanghai.gov.cn/gwk/search/content/1c8313a77dc14be49b7480db1fc9c1a6) · [CAQM orders](https://caqm.nic.in/landingpage/pages/home)

## NCR coverage check

For 27 November 2026, 14:00–15:00 IST, OpenAQ returned 38 eligible CPCB monitors in the original study box and 12 more in a box expanded by 0.25 degrees on each side. All 122 sensor requests completed. The added monitors reduced nearest-monitor distance for **0 of 250 ward centroids**. The count of ward centroids without a reporting monitor within 5 km stayed **17**. This compares coverage in one hour. The displayed PM2.5 field retains the original study-box inputs pending an accuracy benchmark with outside monitors over more hours.

Run `python scripts/run_live_pm25.py --include-ncr` with a local OpenAQ API key and the prepared ward centroids. The script compares both monitor sets in the same selected hour and refreshes the local snapshot within API quotas. [OpenAQ hourly data](https://docs.openaq.org/api/operations/sensor_hourly_measurements_get_v3_sensors__sensors_id__hours_get)

The ward detail compares a selected estimate with the median across the mapped wards in the same hour. It lists the three highest-weight monitor observations and the remaining combined inverse-distance weighting. Monitor weights explain how the estimate was calculated. Local OpenStreetMap layers give sites for follow-up. Measuring particle composition or attributing the mass to emission sources requires separate evidence.

The selected ward now also shows the nearest fresh portal station's reported AQI lead pollutant, its distance and reading time. If it is within 5 km, the card presents a pollutant-specific verification step and a conditional response. A farther station is labeled as regional context. This is station-level pollutant evidence, not a measured ward source share. The [Model B diagnostic](MODEL_B_DIAGNOSTIC.md) explains why source percentages and source-specific dispatch remain withheld.

## Would an estimate trigger the right daily review?

The backtest uses the exploratory cutoff of **150 µg/m³** for 24-hour mean PM2.5. This cutoff is for this evaluation. The live review cards use station AQI categories. Each test station is held out for the entire October 2025–February 2026 window. The sparse-area simulation also holds out all monitors within 5 km of the test station. Both methods are scored on the same 4,062 complete 24-hour station-days at 32 monitors.

| Test | MAE (µg/m³) | Missed of 2,102 observed-high days | False alerts among 1,960 below-cutoff days |
|---|---:|---:|---:|
| Station only held out | 29.53 | 258 (12.3%) | 352 (18.0%) |
| Station and neighbours within 5 km held out | 28.53 | 230 (10.9%) | 323 (16.5%) |

Removing nearby monitors slightly improved these pooled metrics in this winter simulation. The result does not tell us which unmonitored wards would improve. The sparse simulation still misses roughly one in nine high days and marks about one in six below-cutoff days as high. Today uses measured station AQI for review cards and asks for local verification when the selected ward lacks a reporting monitor within 5 km.

## Can the source be identified today?

For the historical test, the fire-power cutoff was selected using October–November. The December–February comparison used a 200 km cone aligned with the recorded ERA5 wind and a control cone pointing 180° away, each against hours with no fire detections in either cone. The match required the same station, hour, month and ventilation bin, with at least three observations in both groups. There were 254 eligible upwind-only and 28 downwind-only observations, but zero matched groups in both comparisons. An additional October calibration and November–February check found one matched upwind group and four downwind groups. It did not reproduce the expected directional signal. The earlier pooled historical association remains exploratory. [Exploratory source checks](SOURCE_SIGNAL_AUDIT.md)

For the 27 November 17:00 IST portal snapshot, four fresh stations reported AQI at or above 301. None supplied both station wind fields. In the configured regional search box over the preceding 24 hours, NASA FIRMS returned 98 screened NOAA-21 detections, 121 NOAA-20 detections and zero S-NPP detections. These are per-satellite detection records and can overlap. They cannot tie smoke to an individual Delhi hotspot. The app marks sources unconfirmed. [NASA FIRMS Area API](https://firms.modaps.eosdis.nasa.gov/api/area/)

Run `python scripts/validate_daily_actions.py` after preparing the winter labels, feature and meteorology tables. Aggregate results are written to `data/processed/daily_action_validation.json` and shown in the local Today view. A separate pollution episode with matched winds and independent smoke evidence is needed for the next directional test.
