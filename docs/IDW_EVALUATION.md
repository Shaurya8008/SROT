# Winter PM2.5 interpolation follow-up

The current atlas uses inverse-square distance weighting across all eligible monitors reporting in the same hour. We tested whether fewer nearby monitors and different distance weights would reduce the error when estimating a location without a monitor.

## Evaluation

Each outer fold held out one station entirely. The other stations were used to choose a setting by pooled hourly MAE in inner station holdouts. Each inner prediction also excluded its own station. We tested powers 1, 1.5, 2, 2.5 and 3 with all reporting monitors or the nearest 3, 5 or 8 reporting monitors. The outer held-out readings compared the original IDW with this tuning procedure on identical hours across 32 stations in the October 2025–February 2026 study window.

Daily scores at the held-out location use all 24 matched IST hours when available. A separate sensitivity check uses days with at least 16 observed hours and averages both series over the same available hours. The 24-hour test mirrors the app's averaging step and measures error at monitor locations.

| Evaluation subset | Count | Original MAE | Tuned MAE | Original RMSE | Tuned RMSE |
|---|---:|---:|---:|---:|---:|
| All hours | 113,018 | 38.67 | 38.25 | 61.22 | 60.51 |
| Complete 24-hour days | 4,062 | 29.53 | 29.13 | 42.89 | 42.25 |
| Matched days with at least 16 hours | 4,727 | 30.32 | 29.93 | 44.08 | 43.47 |
| Highest observed hours (315 µg/m³ or higher) | 11,348 | 86.27 | 81.35 | 114.87 | 108.22 |
| Nearest reporting monitor within 5 km | 84,901 | 37.97 | 36.98 | 60.90 | 59.36 |
| Nearest reporting monitor more than 5 km away | 28,117 | 40.79 | 42.09 | 62.19 | 63.85 |

Errors are in µg/m³. Tuning chose eight monitors and power 1 in 30 of the 32 outer folds. It lowered hourly MAE at 19 stations. Daily MAE improved by 0.40 µg/m³. During the highest observed hours, the original method underestimated by an average of 73.42 µg/m³ and the tuned method by 66.28 µg/m³.

## Dashboard decision and next tests

Keep the existing IDW across the historical map. The pooled gains are small and the tuned procedure performed worse for locations farther from a reporting monitor, a key part of the atlas use case.

1. Evaluate a distance-aware method on held-out geographic clusters and a separate winter. Track pooled and sparse-area MAE, peak underestimation and daily error. Treat 5 km as a diagnostic cutoff from this run and choose any operational cutoff on training data.
2. Add daily alert evaluation against observed station days. Choose the operational trigger with the intended users before validation, then report missed alerts and false alarms. Use held-out residuals to estimate how error varies with station coverage.
3. Wire the current Delhi AQI station feed into the Today view with update time and reporting status. A live ward PM2.5 field also needs current station concentrations. Source-specific action cards depend on the validation of the source proxies, and a 24-hour AQI forecast remains a separate experiment.

## Reproduce locally

Run `python scripts/evaluate_idw.py` from the project root after generating `station_labels.parquet`. The aggregate report, per-station errors and paired hourly and daily predictions are written under `data/processed/idw_evaluation/`.
