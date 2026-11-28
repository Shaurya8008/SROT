"""Source output cannot pass its structural gate with missing emission groups."""

import pandas as pd

from scripts.diagnose_source_model import diagnose


def test_missing_traffic_and_industry_features_fail_gate():
    shares = pd.DataFrame({
        "ward": ["1"],
        "ts": pd.to_datetime(["2025-10-20T18:00:00"]),
        "Traffic": [0.1], "Dust": [0.1], "Burning": [0.1],
        "Industry": [0.1], "Regional smoke": [0.6],
        "dominant": ["Regional smoke"],
    })
    report = diagnose(["upwind_fire_200km", "wind_speed", "pm25_idw"], shares)
    assert report["share_sum_within_1pct"]
    assert not report["structural_pass"]
    assert not report["approved_for_display"]
    assert report["source_group_model_feature_coverage"]["Traffic"]["model_features"] == []
