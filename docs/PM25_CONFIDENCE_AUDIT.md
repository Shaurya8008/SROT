# PM2.5 coverage and confidence audit

The same-hour IDW estimate was tested against 113,018 station-hour PM2.5 readings
from 32 stations across the 2025–26 winter. For each target reading, its station
was excluded from interpolation. The nearest-distance measure uses another station
that was actually reporting in that hour. The pooled MAE was 38.67 µg/m³, matching
the existing spatial benchmark.

| Nearest other reporting monitor | Station-hours | MAE (µg/m³) | 90th percentile absolute error (µg/m³) |
|---|---:|---:|---:|
| 0–2 km | 34,773 | 44.84 | 103.28 |
| 2–5 km | 50,128 | 33.20 | 75.87 |
| 5–10 km | 28,083 | 40.78 | 94.97 |
| Over 10 km | 34 | 48.56 | 123.48 |

Error does not rise monotonically with distance: the closest bin was worse than
the 2–5 km bin. Distance alone therefore cannot be converted into a calibrated
confidence interval. The over-10 km bin has only 34 observations. Today shows
monitor distance and asks for local verification where coverage is sparse; it
does not display a numeric error range for a current ward estimate.

Next: assess error by station, season, pollution level and geographic holdout;
then calibrate interval coverage and width on a separate block. A second winter
would give stronger evidence. [Machine-readable audit](../reports/pm25_distance_audit.json).
