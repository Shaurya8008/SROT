# Winter source signal checks

The audit uses 113,018 observed PM2.5 station-hours from 32 monitors in the October 2025–February 2026 winter. It joins the existing pollutant measurements on station ID and local hour. It compares observations at the same station, calendar month, local hour and ventilation quintile. Each matched group needs at least three observations on each side. The pooled mean weights each group by the smaller of its two samples.

| Historical comparison | Matched groups | Exposed hours | Reference hours | Measured difference | Groups with a positive difference |
|---|---:|---:|---:|---:|---:|
| Strong upwind fire radiative power within 200 km versus zero, measured PM2.5 | 343 | 1,856 | 1,334 | +30.73 µg/m³ | 74.1% |
| Weekday versus weekend rush hours, measured NO₂ | 1,617 | 12,841 | 6,734 | +2.47 µg/m³ | 60.3% |

The fire comparison uses the upper quarter of positive values for exposure, starting at 40.26 MW of summed fire radiative power in the upwind feature, and zero for reference. The traffic comparison uses local hours 07–10 and 17–21. It uses the day of the week as a proxy for traffic activity. These are exploratory associations from one winter. Weather and other emissions can still differ within matched groups. Fire detections do not identify which fuel burned. NO₂ can reflect several combustion sources.

## Inputs available for the next model

After joining the observed station records, valid coverage is 99.2% for PM10, 99.2% for NO₂, 98.7% for CO and 83.1% for SO₂. The full ward feature grid lacks all four concentration columns. Model B's industry, dust, traffic and local burning groups therefore have incomplete pollutant evidence at ward level. The regional smoke group has its configured inputs. Its overlapping fire features also appear in the burning group, so the two scores cannot be read as independent evidence.

For the next test, build same-hour pollutant features from nearby reporting monitors, excluding held-out stations on each fold. Carry per-pollutant coverage and missingness through the calculation. Check fire signals against a downwind or unrelated-date comparison, test traffic against direct activity data where available, and use independent indicators for dust and industry. Estimate alert misses and false positives on held-out geographic groups before using the proxies to suggest an action.

Run `python scripts/audit_source_signals.py` after preparing the winter station and feature tables. The aggregate output is written locally to `data/processed/source_signal_audit.json`.
