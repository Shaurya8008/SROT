# 24-hour AQI forecast pilot

This is a research backtest, not a live forecast. The portal was sampled at 12:00 IST on
each day from 1 October 2025 through 28 February 2026. A station value is a valid label
only if it was reporting, its AQI was in 0–500 and its reading timestamp matched the
requested hour. The local file contains 8,909 station-day rows across 151 days and 59
station identifiers; 5,798 rows passed those checks.

At issue time, the simple forecast carries each valid station AQI forward exactly 24
hours. The candidate uses only current AQI, the previous day's AQI when available,
recent change, day of year and station identity. It uses no future ERA5 observations.
Targets before 1 January trained the first model. January targets were validation.
The final model used targets before 1 February and was scored on February targets.
Both methods were scored on the same station-day pairs in each block.
The portal was queried retrospectively, so revisions to archived values are not yet
audited against values captured live at the original issue time.

| Period | Pairs | Persistence MAE | Candidate MAE | Persistence category accuracy | Candidate category accuracy |
|---|---:|---:|---:|---:|---:|
| January validation | 1,155 | 45.14 | 51.66 | 55.06% | 52.90% |
| February test | 1,048 | 44.64 | 52.29 | 63.45% | 50.19% |

MAE is in Indian AQI points. For February's 147 observed Very Poor or Severe station-days,
the candidate's MAE was 47.20 versus persistence's 65.54. That narrower subset does not
cancel its worse overall error and category accuracy. The candidate is **not approved for
live display or municipal alerting**.

The next experiment needs more recent seasons and issue-time predictors, then a fixed
forward test with missing-data and severe-episode analysis. A forecast should appear in
Today only after it consistently improves on persistence on the predeclared primary
metrics. [Machine-readable baseline](../reports/aqi_24h_baseline.json) ·
[candidate report](../reports/aqi_24h_candidate.json).
