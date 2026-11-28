"""Score a 24-hour station AQI persistence forecast on held-out winter days."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data/processed/aqi_labels_daily.parquet"
REPORT = ROOT / "reports/aqi_24h_baseline.json"


def category(values):
    return np.searchsorted([50, 100, 200, 300, 400], values, side="left")


def evaluate(labels: pd.DataFrame, test_start: str = "2026-02-01") -> dict:
    rows = labels.loc[labels.valid_label & labels.station_id.notna(),
                      ["station_id", "issue_ts", "aqi"]].copy()
    rows = rows.sort_values(["station_id", "issue_ts"])
    rows["target_ts"] = rows.issue_ts + pd.Timedelta(days=1)
    target = rows[["station_id", "issue_ts", "aqi"]].rename(
        columns={"issue_ts": "target_ts", "aqi": "observed_aqi"}
    )
    pairs = rows.merge(target, on=["station_id", "target_ts"], how="inner", validate="1:1")
    test = pairs[pairs.target_ts >= pd.Timestamp(test_start)].copy()
    if test.empty:
        raise ValueError("No held-out daily forecast targets")
    error = test.aqi - test.observed_aqi
    severe = test.observed_aqi.ge(301)
    days = test.target_ts.dt.date.nunique()
    return {
        "forecast": "At 12:00 IST, carry each valid station AQI forward exactly 24 hours",
        "test_start_utc": test_start,
        "test_station_days": len(test),
        "test_days": int(days),
        "stations": int(test.station_id.nunique()),
        "mae_aqi_points": round(float(error.abs().mean()), 2),
        "category_accuracy": round(float((category(test.aqi) == category(test.observed_aqi)).mean()), 4),
        "severe_observed_days": int(severe.sum()),
        "severe_mae_aqi_points": round(float(error[severe].abs().mean()), 2) if severe.any() else None,
    }


def main() -> None:
    if not LABELS.is_file():
        raise SystemExit("Backfill AQI labels before evaluating the baseline")
    report = evaluate(pd.read_parquet(LABELS))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
