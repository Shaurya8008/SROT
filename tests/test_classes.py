import numpy as np
import pandas as pd

from src.action.action_card import ActionCardGenerator
from src.attribution.source_attribution import SourceAttributionModel
from src.models.pm25_field import PM25FieldModel


def _features(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "ward": [f"W{i % 6:03d}" for i in range(n)],
        "ts": pd.date_range("2025-11-01", periods=n, freq="h"),
        "hour": [i % 24 for i in range(n)],
        "weekday": [i % 7 for i in range(n)],
        "month": 11,
        "festival_flag": 0,
        "road_len_km_total": rng.uniform(10, 80, n),
        "road_density_km_per_km2": rng.uniform(4, 14, n),
        "dist_industrial_km": rng.uniform(1, 12, n),
        "n_construction": rng.integers(0, 6, n),
        "upwind_fire_50km": rng.integers(0, 3, n),
        "upwind_fire_100km": rng.integers(0, 5, n),
        "upwind_fire_200km": rng.integers(0, 8, n),
        "upwind_frp_sum_200km": rng.uniform(0, 50, n),
        "no2": rng.uniform(10, 80, n),
        "co": rng.uniform(0.2, 2.0, n),
        "pm10": rng.uniform(100, 300, n),
        "so2": rng.uniform(2, 30, n),
        "has_station": [i % 3 == 0 for i in range(n)],
        "pm25": rng.uniform(40, 250, n),
    })


def test_pm25_field_model_fit_predict():
    df = _features()
    model = PM25FieldModel().fit(df)
    pred = model.predict(df.head(5))
    band = model.predict_interval(df.head(5))
    assert len(pred) == 5
    assert list(band.columns) == ["pm25", "lo", "hi"]
    assert (band["lo"] <= band["pm25"]).all() and (band["pm25"] <= band["hi"]).all()


def test_source_attribution_without_model():
    df = _features(10)
    out = SourceAttributionModel().attribute(df)
    src = ["Traffic", "Dust", "Burning", "Industry", "Regional smoke"]
    assert {"ward", "pm25", "lo", "hi", "dominant", "confidence"} <= set(out.columns)
    assert np.allclose(out[src].sum(axis=1), 1.0)
    assert out["dominant"].isin(src).all()


def test_source_attribution_with_model():
    df = _features()
    model = PM25FieldModel().fit(df)
    out = SourceAttributionModel(pm25_model=model).attribute(df.head(5))
    src = ["Traffic", "Dust", "Burning", "Industry", "Regional smoke"]
    assert len(out) == 5 and np.allclose(out[src].sum(axis=1), 1.0)


def test_action_card_generator():
    gen = ActionCardGenerator()
    card = gen.generate({"ward": "W001", "dominant": "Dust", "Dust": 0.6,
                         "lo": 95, "hi": 105, "pm25": 100})
    assert card["dominant"] == "Dust" and card["confidence"] == "high"
    assert "Dust" in card["action"]

    low = gen.generate({"ward": "W002", "dominant": "Traffic", "Traffic": 0.6,
                        "lo": 60, "hi": 140, "pm25": 100})
    assert low["confidence"] == "low" and "Low confidence" in low["action"]


def test_action_card_table():
    df = pd.DataFrame([
        {"ward": "A", "dominant": "Dust", "Dust": 0.6, "lo": 95, "hi": 105, "pm25": 100},
        {"ward": "B", "dominant": "Industry", "Industry": 0.5, "lo": 90, "hi": 110, "pm25": 100},
    ])
    table = ActionCardGenerator().generate_table(df)
    assert len(table) == 2 and "action" in table.columns
