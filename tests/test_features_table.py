import pandas as pd

from src.features.table import (
    add_time_features,
    build_feature_table,
    validate_feature_table,
)


def test_add_time_features():
    df = pd.DataFrame({"ts": pd.to_datetime(["2025-11-05 09:00", "2025-11-05 20:00"]), "ward": ["A", "A"]})
    out = add_time_features(df)
    assert list(out["hour"]) == [9, 20]
    assert "weekday" in out.columns and "month" in out.columns


def test_build_feature_table_static_only():
    ws = pd.DataFrame({"ward": ["A", "B"], "area_km2": [1.0, 2.0]})
    out = build_feature_table(ws)
    assert len(out) == 2
    assert "ward" in out.columns


def test_validate_feature_table():
    df = pd.DataFrame({"ward": ["A", "B"]})
    validate_feature_table(df)  # no raise
    bad = pd.DataFrame({"ward": ["A", "A"]})
    try:
        validate_feature_table(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
