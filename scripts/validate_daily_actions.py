"""Backtest a research PM2.5 cutoff and the directional regional-smoke hypothesis."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_source_signals import InsufficientMatchedData, matched_difference
from src.features.fire_cone import upwind_fire_features
from src.models.baseline import hourly_idw
from src.utils.config import load_config, resolve
from src.utils.geo import haversine_km

# The example cutoff used in the earlier project discussion. This is a research test.
DAILY_CUTOFF = 150.0
SPARSE_RADIUS_KM = 5.0
SMOKE_TEST_START = pd.Timestamp("2025-12-01")


def alert_scores(rows):
    actual = rows.observed.ge(DAILY_CUTOFF)
    estimated = rows.estimated.ge(DAILY_CUTOFF)
    return {
        "station_days": len(rows),
        "mae_ug_m3": float((rows.observed - rows.estimated).abs().mean()),
        "observed_high": int(actual.sum()),
        "correct_alerts": int((actual & estimated).sum()),
        "missed_alerts": int((actual & ~estimated).sum()),
        "false_alerts": int((~actual & estimated).sum()),
        "correct_below_cutoff": int((~actual & ~estimated).sum()),
    }


def daily_alerts(rows):
    monitors = (
        rows[["station_id", "lat", "lon"]].drop_duplicates().set_index("station_id")
    )
    distances = haversine_km(
        monitors.lat.to_numpy()[:, None],
        monitors.lon.to_numpy()[:, None],
        monitors.lat.to_numpy(),
        monitors.lon.to_numpy(),
    )
    results = {}
    for radius in (0.0, SPARSE_RADIUS_KM):
        estimates = []
        for index, station in enumerate(monitors.index):
            # Holding out the target and neighbours throughout the winter simulates a local gap.
            allowed = (
                monitors.index[distances[index] > radius]
                if radius
                else monitors.index.drop(station)
            )
            references = rows[rows.station_id.isin(allowed)]
            target = rows[rows.station_id.eq(station)].copy()
            target["estimated"] = hourly_idw(references, target, "station_id")
            estimates.append(target[["station_id", "ts", "pm25", "estimated"]])
        hours = pd.concat(estimates, ignore_index=True)
        daily = hours.groupby(
            ["station_id", hours.ts.dt.normalize().rename("date")]
        ).agg(
            observed=("pm25", "mean"),
            estimated=("estimated", "mean"),
            observed_hours=("pm25", "count"),
            estimated_hours=("estimated", "count"),
        )
        results[radius] = daily[
            daily.observed_hours.eq(24) & daily.estimated_hours.eq(24)
        ]
    local, sparse = results.values()
    common = local.index.intersection(sparse.index)
    if common.empty:
        raise ValueError("No paired 24-hour station-days")
    return {
        "cutoff_ug_m3": DAILY_CUTOFF,
        "monitors": len(monitors),
        "all_valid_outside_5km_holdout": alert_scores(sparse.loc[common]),
        "station_only_holdout": alert_scores(local.loc[common]),
    }


def smoke_comparison(data, cutoff):
    up, down = data.upwind_frp_sum_200km, data.downwind_frp
    baseline = up.eq(0) & down.eq(0)
    comparison = {}
    for name, exposed in (
        ("upwind_only", up.ge(cutoff) & down.eq(0)),
        ("downwind_only_control", down.ge(cutoff) & up.eq(0)),
    ):
        entry = {
            "eligible_exposed_hours": int(exposed.sum()),
            "eligible_no_fire_hours": int(baseline.sum()),
        }
        try:
            entry.update(matched_difference(data, exposed, baseline, "pm25"))
        except InsufficientMatchedData:
            entry.update({"matched_strata": 0, "weighted_difference_ug_m3": None})
        comparison[name] = entry
    return comparison


def directional_smoke(processed):
    columns = [
        "station_id",
        "ward",
        "ts",
        "pm25",
        "upwind_frp_sum_200km",
        "hour",
        "ventilation_coefficient",
    ]
    historical = pd.read_parquet(
        processed / "training_features.parquet", columns=columns
    )
    early_start = SMOKE_TEST_START - pd.DateOffset(months=1)
    rows = historical[historical.ts.ge(early_start)].copy()
    rows["calendar_month"] = rows.ts.dt.to_period("M")
    rows["ventilation_bin"] = pd.qcut(
        rows.ventilation_coefficient, q=5, duplicates="drop"
    )
    ward_ids = rows.ward.unique()
    centroids = pd.read_parquet(processed / "ward_centroids.parquet")
    wind = pd.read_parquet(
        processed / "wind.parquet", columns=["ward", "ts", "u10", "v10"]
    )
    wind = wind[
        wind.ward.isin(ward_ids) & wind.ts.dt.tz_localize(None).ge(early_start)
    ].copy()
    wind[["u10", "v10"]] *= -1
    fires = pd.read_parquet(processed / "fires.parquet")
    downwind = upwind_fire_features(centroids, fires, wind, radii=())
    downwind["ts"] = downwind.ts.dt.tz_localize(None)
    downwind = downwind.rename(columns={"upwind_frp_sum_200km": "downwind_frp"})
    data = rows.merge(downwind, on=["ward", "ts"], validate="many_to_one", how="left")
    if data.downwind_frp.isna().any():
        raise ValueError("Downwind control missing for held-out dates")
    reports = {}
    for name, split in (
        ("december_february_primary", SMOKE_TEST_START),
        ("november_february_sensitivity", early_start),
    ):
        calibration = historical.loc[historical.ts.lt(split), "upwind_frp_sum_200km"]
        cutoff = float(calibration[calibration.gt(0)].quantile(0.75))
        reports[name] = {
            "test_start_ist": str(split.date()),
            "cutoff_from_earlier_months_mw": cutoff,
            **smoke_comparison(data[data.ts.ge(split)], cutoff),
        }
    return reports


def main():
    processed = resolve(load_config()["paths"]["processed"])
    rows = pd.read_parquet(processed / "station_labels.parquet")
    report = {
        "daily_alerts": daily_alerts(rows),
        "regional_smoke": directional_smoke(processed),
    }
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (processed / "daily_action_validation.json").write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
