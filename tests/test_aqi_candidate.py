"""Candidate features are limited to values known at the issue hour."""

import pandas as pd

from scripts.evaluate_aqi_candidate import features, make_pairs


def test_candidate_pairs_use_prior_day_and_next_day_only():
    labels = pd.DataFrame({
        "station_id": ["A", "A", "A", "A"],
        "issue_ts": pd.to_datetime([
            "2026-01-01T06:30:00", "2026-01-02T06:30:00",
            "2026-01-03T06:30:00", "2026-01-05T06:30:00",
        ]),
        "aqi": [100, 140, 180, 300],
        "valid_label": [True] * 4,
    })
    pairs = make_pairs(labels)
    assert len(pairs) == 2
    second = pairs.loc[pairs.issue_ts.eq(pd.Timestamp("2026-01-02T06:30:00"))].iloc[0]
    assert second.prior_aqi == 100
    assert second.observed_aqi == 180
    assert features(pairs).loc[second.name, "current_aqi"] == 140
