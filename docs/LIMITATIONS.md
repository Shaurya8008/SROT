# Limitations: SROT

Team **Techteaser**. Keep this file in the repo and keep slide 8 in the pitch. Judges trust honesty; the points below are also the questions we should expect.

## 1. What SROT is, and is not
- **Is:** a data-driven *estimate* of which source groups drive PM2.5 in each ward and hour, with ranges.
- **Is not:** a legal or regulatory source apportionment. Those use chemical speciation (receptor models such as PMF/CMB) or emission-inventory + chemical transport modelling. We have neither at ward level.

## 2. Data limitations
| Issue | Effect | What we do |
|---|---|---|
| Few CPCB/OpenAQ stations vs hundreds of wards | Most wards have no sensor; values are inferred | Blocked CV, wider ranges where no sensor |
| Sensor quality (drift, spikes, flat-lines, gaps) | Noisy targets | Quality flags, filtering, documented gaps |
| Sentinel-5P cloud cover and coarse pixels | Missing days, columns are not surface concentrations | Track `valid_fraction`, use as a weak feature only |
| ERA5 resolution is coarse relative to wards | Local wind and boundary layer are smoothed | Treat wind-based features as regional signals |
| FIRMS satellite overpass timing and detection limits | Small or short fires missed; fire count is not emission | Use FRP and lags; state uncertainty |
| OSM completeness varies | Roads, industry, construction may be missing or stale | Report coverage; do not claim precision |
| Ward boundaries change (delimitation) | Joins to older data can mismatch | Pin one boundary version |

## 3. Modelling limitations
1. **No source ground truth.** We cannot measure the true share per ward-hour, so we cannot score Model B directly. Validation is indirect (literature match and event tests).
2. **SHAP is not causal apportionment.** Feature-group contributions explain the *model*, not the atmosphere. Correlated features (traffic and time of day, fires and season) blur attribution.
3. **Secondary aerosols** (formed in the air from gases) do not belong to a single local source and are hard to assign. They will be absorbed into other groups or the regional background.
4. **Transport is simplified.** An upwind cone is a crude proxy for back-trajectories; real dispersion depends on mixing, chemistry and terrain.
5. **Spatial extrapolation.** Performance at sensor-less wards can be worse than blocked CV suggests if those wards differ systematically (e.g. peripheral areas).
6. **Spatial leakage risk.** Random train/test splits overstate accuracy; always use blocked CV, and report it.
7. **Temporal scope.** Trained on one season or a few seasons; summer, monsoon, or a new emission regime may not generalise.
8. **Event tests are weak evidence.** Passing a Diwali or stubble check shows plausibility, not correctness. Pre-register expectations and report failures.
9. **Uncertainty ranges are approximate.** Ensemble spread underestimates true error when the model is systematically wrong.
10. **Transfer to other cities (e.g. Dehradun).** Fewer stations and different terrain mean wider ranges and possible failure; present it as a feasibility test.

## 4. Product and operational limitations
- API dependencies (keys, quotas, downtime, licence terms) can break live updates; the demo must run from cached data.
- Data latency: CPCB, satellite and reanalysis products arrive with delays, so "near-real-time" means hours, not seconds.
- Action recommendations are rule-based suggestions and need officer judgement; they are not enforcement orders.
- A municipality pilot needs data-sharing agreements and calibration with local sensors, which we have not done.

## 5. Ethical and communication risks
- **Misattribution and blame.** Showing "burning" or "industry" for a ward can be read as accusing a community, farmers or a business. Always show the range and never present ward labels as proof of violation.
- **False precision.** Do not show single-number shares without a range. Do not quote exact figures to the decimal.
- **Equity.** Sensor-poor areas are often under-served; wider ranges there are a feature of honesty, but we should say so rather than hide them.

## 6. Current dashboard scope

The ward atlas displays daily historical IDW estimates on real MCD boundaries. The station overlay reports observed means and their valid-hour counts. The benchmark evaluates same-hour spatial estimates at held-out monitors. Daily ward-level uncertainty and future AQI forecast skill still need evaluation. The source scenarios use an illustrative grid and simulated contributions. Their action examples have no evidentiary weight for a real ward.

## 7. Wording rules for the pitch
| Say | Avoid |
|---|---|
| "Estimates with ranges" | "Exact source of pollution" |
| "Attribution proxy, validated against literature and events" | "Proven apportionment" |
| "Works where there is no sensor, with wider uncertainty" | "Accurate everywhere" |
| "Pilot-ready after sensor calibration" | "Production-ready" |

## 8. Likely judge questions
1. *How do you validate without ground truth?* Blocked CV for PM2.5, literature comparison and pre-registered event tests for sources; we state the limit.
2. *Why trust SHAP shares?* We treat them as a proxy cross-checked by pollutant-ratio rules, and we show ranges.
3. *What if wards have no sensors?* Wider ranges and a low-confidence gate on actions.
4. *Can it generalise?* Delhi first; Dehradun is a transfer test with honest uncertainty.
5. *What would make it production-grade?* Speciation data or an emission-inventory model, local low-cost sensor calibration and municipal data agreements.
