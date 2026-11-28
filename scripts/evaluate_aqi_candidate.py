"""Leakage-free daily-noon 24-hour AQI candidate against persistence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts.evaluate_aqi_baseline import LABELS, category

REPORT = Path(__file__).resolve().parents[1] / "reports/aqi_24h_candidate.json"


def make_pairs(labels: pd.DataFrame) -> pd.DataFrame:
    rows = labels.loc[labels.valid_label & labels.station_id.notna(),
                      ["station_id", "issue_ts", "aqi"]].copy()
    rows = rows.sort_values(["station_id", "issue_ts"])
    day = pd.Timedelta(days=1)
    prior = rows[["station_id", "issue_ts", "aqi"]].rename(
        columns={"issue_ts": "prior_ts", "aqi": "prior_aqi"})
    rows["prior_ts"] = rows.issue_ts - day
    rows = rows.merge(prior, on=["station_id", "prior_ts"], how="left", validate="1:1")
    rows["target_ts"] = rows.issue_ts + day
    target = rows[["station_id", "issue_ts", "aqi"]].rename(
        columns={"issue_ts": "target_ts", "aqi": "observed_aqi"})
    return rows.merge(target, on=["station_id", "target_ts"], how="inner", validate="1:1")


def features(pairs: pd.DataFrame) -> pd.DataFrame:
    day = pairs.issue_ts.dt.day_of_year
    values = pd.DataFrame({
        "current_aqi": pairs.aqi.to_numpy(),
        "prior_aqi": pairs.prior_aqi.fillna(pairs.aqi).to_numpy(),
        "recent_change": (pairs.aqi - pairs.prior_aqi).fillna(0).to_numpy(),
        "season_sin": np.sin(2 * np.pi * day / 365),
        "season_cos": np.cos(2 * np.pi * day / 365),
    }, index=pairs.index)
    stations = pd.get_dummies(pairs.station_id, prefix="station", dtype=int)
    return values.join(stations)


def score(rows: pd.DataFrame, prediction: np.ndarray) -> dict:
    truth = rows.observed_aqi.to_numpy()
    baseline = rows.aqi.to_numpy()
    severe = truth >= 301
    return {
        "station_days": len(rows),
        "stations": int(rows.station_id.nunique()),
        "baseline_mae": round(float(np.mean(np.abs(baseline - truth))), 2),
        "candidate_mae": round(float(np.mean(np.abs(prediction - truth))), 2),
        "baseline_category_accuracy": round(float(np.mean(category(baseline) == category(truth))), 4),
        "candidate_category_accuracy": round(float(np.mean(category(prediction) == category(truth))), 4),
        "severe_days": int(severe.sum()),
        "baseline_severe_mae": round(float(np.mean(np.abs(baseline[severe] - truth[severe]))), 2) if severe.any() else None,
        "candidate_severe_mae": round(float(np.mean(np.abs(prediction[severe] - truth[severe]))), 2) if severe.any() else None,
    }


def evaluate(labels: pd.DataFrame) -> dict:
    pairs = make_pairs(labels)
    train = pairs.target_ts.lt(pd.Timestamp("2026-01-01"))
    validation = pairs.target_ts.between(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01"), inclusive="left")
    test = pairs.target_ts.ge(pd.Timestamp("2026-02-01"))
    if not train.any() or not validation.any() or not test.any():
        raise ValueError("Need train, January validation and February test targets")
    X = features(pairs)
    model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                                          l2_regularization=10, random_state=42)
    model.fit(X.loc[train], pairs.loc[train, "observed_aqi"])
    validation_prediction = np.clip(model.predict(X.loc[validation]), 0, 500)
    # Freeze the configuration before looking at the final February block.
    model.fit(X.loc[train | validation], pairs.loc[train | validation, "observed_aqi"])
    test_prediction = np.clip(model.predict(X.loc[test]), 0, 500)
    return {
        "issue_time_ist": "12:00",
        "horizon_hours": 24,
        "train_target_end_exclusive_utc": "2026-01-01",
        "validation_target_end_exclusive_utc": "2026-02-01",
        "features": ["current AQI", "previous-day AQI when available", "recent change", "day of year", "station identity"],
        "validation": score(pairs.loc[validation], validation_prediction),
        "test": score(pairs.loc[test], test_prediction),
    }


def main() -> None:
    result = evaluate(pd.read_parquet(LABELS))
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
