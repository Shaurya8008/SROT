"""Audit structural source-proxy coverage and predeclared episode responses."""

import json
from pathlib import Path

import pandas as pd

from src.attribution.model_b import SOURCE_FEATURE_GROUPS, SOURCES
from src.models.pm25_field import PM25FieldModel

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "data/processed/model_a.joblib"
SHARES = ROOT / "data/processed/source_shares.parquet"
REPORT = ROOT / "reports/model_b_diagnostic.json"


def diagnose(features: list[str], shares: pd.DataFrame) -> dict:
    if shares.duplicated(["ward", "ts"]).any():
        raise ValueError("Source file has duplicate ward-hours")
    sources = shares[SOURCES]
    sums = sources.sum(axis=1)
    groups = {
        source: {
            "model_features": sorted(set(features) & set(configured)),
            "configured_but_missing": sorted(set(configured) - set(features)),
        }
        for source, configured in SOURCE_FEATURE_GROUPS.items()
    }
    by_day = shares.assign(day=shares.ts.dt.strftime("%Y-%m-%d")).groupby("day")[SOURCES].mean()
    diwali_burning = None
    if {"2025-10-20", "2025-12-15"} <= set(by_day.index):
        diwali_burning = round(float(by_day.loc["2025-10-20", "Burning"]
                                     - by_day.loc["2025-12-15", "Burning"]), 4)
    rush = shares.ts.dt.hour.isin([7, 8, 9, 17, 18, 19, 20])
    midday = shares.ts.dt.hour.isin([12, 13, 14, 15])
    rush_traffic = round(float(shares.loc[rush, "Traffic"].mean()
                               - shares.loc[midday, "Traffic"].mean()), 4)
    dominant = shares.dominant.value_counts().to_dict()
    structural_pass = all(groups[s]["model_features"] for s in SOURCES)
    response_pass = bool(diwali_burning is not None and diwali_burning > 0 and rush_traffic > 0)
    return {
        "ward_hours": len(shares),
        "dominant_counts": dominant,
        "mean_proxy_shares": {s: round(float(sources[s].mean()), 4) for s in SOURCES},
        "share_sum_within_1pct": bool(sums.between(0.99, 1.01).all()),
        "source_group_model_feature_coverage": groups,
        "unassigned_model_features": sorted(set(features) - set().union(*map(set, SOURCE_FEATURE_GROUPS.values()))),
        "episode_checks": {
            "diwali_burning_minus_december_reference": diwali_burning,
            "rush_traffic_minus_midday": rush_traffic,
            "note": "These contrasts are confounded and are only sanity checks, not source ground truth.",
        },
        "structural_pass": structural_pass,
        "response_pass": response_pass,
        "independent_source_validation": False,
        "approved_for_display": False,
    }


def main() -> None:
    model = PM25FieldModel.load(MODEL)
    shares = pd.read_parquet(SHARES)
    result = diagnose(model.feature_cols, shares)
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
