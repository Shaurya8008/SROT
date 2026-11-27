"""Evaluate IDW settings with nested station holdouts and matched IST daily means."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_phase5 import scores
from src.utils.config import load_config, resolve
from src.utils.geo import haversine_km

POWERS = (1.0, 1.5, 2.0, 2.5, 3.0)
NEIGHBOURS = (None, 3, 5, 8)
SETTINGS = [(power, k) for power in POWERS for k in NEIGHBOURS]
BASELINE = SETTINGS.index((2.0, None))


def estimate(readings, distances):
    """Predict all candidate settings and return distance to the nearest reporting monitor."""
    order = np.argsort(distances, kind="stable")
    distance = distances[order]
    values = readings[:, order]
    present = np.isfinite(values)
    count = np.cumsum(present, axis=1)
    if (count[:, -1] == 0).any():
        raise ValueError("A scored hour needs at least one remaining reporting monitor")
    zero = present & (distance == 0)
    zero_count = zero.sum(axis=1)
    values = np.where(present, values, 0.0)
    exact = np.divide(
        (zero * values).sum(axis=1),
        zero_count,
        out=np.zeros(len(values)),
        where=zero_count > 0,
    )
    nearest = distance[present.argmax(axis=1)]
    # Reporting monitors are ordered by distance. Missing monitors never consume a k slot.
    cutoffs = [np.full(len(values), len(distance) - 1)]
    cutoffs.extend(
        np.minimum((count < k).sum(axis=1), len(distance) - 1) for k in NEIGHBOURS[1:]
    )
    idx = np.arange(len(values))[:, None], np.stack(cutoffs, axis=1)
    predictions = []
    for power in POWERS:
        weights = np.divide(
            1, distance**power, out=np.zeros_like(distance), where=distance > 0
        )
        numerator = np.cumsum(values * weights, axis=1)[idx]
        denominator = np.cumsum(present * weights, axis=1)[idx]
        predicted = np.divide(
            numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
        )
        predictions.append(np.where(zero_count[:, None] > 0, exact[:, None], predicted))
    return np.concatenate(predictions, axis=1), nearest


def evaluate(labels):
    points = (
        labels[["station_id", "lat", "lon"]].drop_duplicates().set_index("station_id")
    )
    if not points.index.is_unique or len(points) < 3:
        raise ValueError("Expected at least three monitors with fixed coordinates")
    observed = labels.pivot(index="ts", columns="station_id", values="pm25").reindex(
        columns=points.index
    )
    values = observed.to_numpy(float)
    lat, lon = points.lat.to_numpy(), points.lon.to_numpy()
    distances = haversine_km(lat[:, None], lon[:, None], lat, lon)
    stations = np.arange(len(points))
    results, chosen = [], Counter()
    for outer in stations:
        loss = np.zeros(len(SETTINGS))
        for inner in stations[stations != outer]:
            hours = np.isfinite(values[:, inner])
            reference = (stations != outer) & (stations != inner)
            predicted, _ = estimate(
                values[hours][:, reference], distances[inner, reference]
            )
            loss += np.abs(predicted - values[hours, inner, None]).sum(axis=0)
        # Selection uses MAE and prefers the existing setting in the event of an exact tie.
        selected = BASELINE if loss[BASELINE] == loss.min() else int(loss.argmin())
        chosen[SETTINGS[selected]] += 1
        hours = np.isfinite(values[:, outer])
        reference = stations != outer
        predicted, nearest = estimate(
            values[hours][:, reference], distances[outer, reference]
        )
        results.append(
            pd.DataFrame(
                {
                    "station_id": points.index[outer],
                    "ts": observed.index[hours],
                    "observed": values[hours, outer],
                    "baseline": predicted[:, BASELINE],
                    "tuned": predicted[:, selected],
                    "nearest_km": nearest,
                    "power": SETTINGS[selected][0],
                    "k": SETTINGS[selected][1],
                }
            )
        )
    return pd.concat(results, ignore_index=True), chosen


def compare(rows):
    actual = rows["observed"]
    return {
        "n": len(rows),
        **{
            method: {
                **scores(actual, rows[method]),
                "bias": float((rows[method] - actual).mean()),
            }
            for method in ("baseline", "tuned")
        },
    }


def main():
    processed = resolve(load_config()["paths"]["processed"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=processed / "idw_evaluation")
    args = parser.parse_args()
    labels = pd.read_parquet(processed / "station_labels.parquet")
    rows, settings = evaluate(labels)
    daily = (
        rows.groupby(["station_id", rows.ts.dt.normalize().rename("date")])
        .agg(
            observed=("observed", "mean"),
            baseline=("baseline", "mean"),
            tuned=("tuned", "mean"),
            hours=("observed", "size"),
        )
        .reset_index()
    )
    station_scores = []
    for station, group in rows.groupby("station_id"):
        comparison = compare(group)
        metrics = {
            f"{method}_{metric}": value
            for method in ("baseline", "tuned")
            for metric, value in comparison[method].items()
        }
        station_scores.append(
            {
                "station_id": station,
                "n": len(group),
                "power": group.power.iloc[0],
                "k": group.k.iloc[0],
                **metrics,
            }
        )
    station_report = pd.DataFrame(station_scores)
    high = float(rows.observed.quantile(0.9))
    report = {
        "n_stations": rows.station_id.nunique(),
        "hourly": compare(rows),
        "daily_complete_24h": compare(daily[daily.hours.eq(24)]),
        "daily_matched_at_least_16h": compare(daily[daily.hours.ge(16)]),
        "hourly_high_pm25_top_decile": {
            "lower_bound_ug_m3": high,
            **compare(rows[rows.observed.ge(high)]),
        },
        "hourly_nearest_reporting_monitor_le_5km": compare(rows[rows.nearest_km.le(5)]),
        "hourly_nearest_reporting_monitor_gt_5km": compare(rows[rows.nearest_km.gt(5)]),
        "stations_with_lower_tuned_mae": int(
            (station_report.tuned_mae < station_report.baseline_mae).sum()
        ),
        "selected_settings": [
            {"power": p, "k": k, "folds": n} for (p, k), n in settings.items()
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    rows.to_parquet(args.output / "hourly_predictions.parquet", index=False)
    daily.to_parquet(args.output / "station_days.parquet", index=False)
    station_report.to_csv(args.output / "stations.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
