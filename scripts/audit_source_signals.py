"""Explore historical source signals against measured station outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.attribution.model_b import SOURCE_FEATURE_GROUPS
from src.utils.config import load_config, resolve

POLLUTANTS = ["pm10", "no2", "co", "so2"]
STRATUM = ["station_id", "calendar_month", "hour", "ventilation_bin"]


class InsufficientMatchedData(ValueError):
    """The exposure and reference groups do not overlap enough to compare."""


def matched_difference(rows, exposed, reference, outcome):
    """Compare group means within comparable station, month, hour and ventilation bins."""
    selected = (exposed | reference) & rows[outcome].notna()
    samples = rows.loc[selected, [*STRATUM, outcome]].assign(exposed=exposed[selected])
    stats = samples.groupby([*STRATUM, "exposed"], observed=True)[outcome].agg(
        ["mean", "count"]
    )
    if stats.index.get_level_values("exposed").nunique() < 2:
        raise InsufficientMatchedData(
            f"Missing exposure or reference observations for {outcome}"
        )
    left = stats.xs(False, level="exposed").add_prefix("ref_")
    right = stats.xs(True, level="exposed").add_prefix("exp_")
    paired = left.join(right, how="inner")
    paired = paired[paired.ref_count.ge(3) & paired.exp_count.ge(3)]
    if paired.empty:
        raise InsufficientMatchedData(
            f"No matched strata with enough observations for {outcome}"
        )
    # Give equal influence to the two sides within each stratum; weight by comparable sample size.
    weights = paired[["exp_count", "ref_count"]].min(axis=1)
    differences = paired.exp_mean - paired.ref_mean
    return {
        "matched_strata": len(paired),
        "stations": paired.index.get_level_values("station_id").nunique(),
        "reference_hours": int(paired.ref_count.sum()),
        "exposed_hours": int(paired.exp_count.sum()),
        "weighted_difference_ug_m3": float(np.average(differences, weights=weights)),
        "fraction_strata_with_positive_difference": float(differences.gt(0).mean()),
    }


def main():
    processed = resolve(load_config()["paths"]["processed"])
    keys = ["station_id", "ts"]
    observations = pd.read_parquet(
        processed / "stations_hourly.parquet", columns=[*keys, *POLLUTANTS]
    )
    training = pd.read_parquet(processed / "training_features.parquet")
    rows = training.merge(observations, on=keys, how="left", validate="1:1")
    rows["calendar_month"] = rows.ts.dt.to_period("M")
    rows["ventilation_bin"] = pd.qcut(
        rows.ventilation_coefficient, q=5, duplicates="drop"
    )
    fires = rows.upwind_frp_sum_200km
    high_frp = float(fires[fires.gt(0)].quantile(0.75))
    rush = rows.hour.between(7, 10) | rows.hour.between(17, 21)
    weekday = rows.ts.dt.day_of_week.lt(5)
    ward_columns = set(pd.read_parquet(processed / "features.parquet").columns)
    summary = {
        "station_hours": len(rows),
        "pollutant_coverage": {
            name: float(rows[name].notna().mean()) for name in POLLUTANTS
        },
        "group_inputs_missing_from_ward_table": {
            source: sorted(set(inputs) - ward_columns)
            for source, inputs in SOURCE_FEATURE_GROUPS.items()
        },
        "regional_smoke_check": {
            "comparison": "Upper quarter of positive upwind fire radiative power versus zero, measured PM2.5",
            "minimum_exposed_frp": high_frp,
            **matched_difference(rows, fires.ge(high_frp), fires.eq(0), "pm25"),
        },
        "traffic_check": {
            "comparison": "Weekday versus weekend rush hours, measured NO2",
            **matched_difference(rows, rush & weekday, rush & ~weekday, "no2"),
        },
    }
    output = processed / "source_signal_audit.json"
    output.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
