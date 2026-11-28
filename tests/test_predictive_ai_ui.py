"""Streamlit AppTest tests for Phase 9 PREDICTIVE AIR INTELLIGENCE view (250 wards + 37 stations)."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def _make_fake_detail_payload(*, ward: str | None = None, location: str = "Anand Vihar") -> dict:
    payload = {
        "location": location,
        "station_id": "site_301",
        "station_name": "Anand Vihar",
        "lat": 28.646,
        "lon": 77.316,
        "issue_timestamp": "2026-09-30T23:00:00",
        "generated_at_utc": "2026-11-28T06:30:00+00:00",
        "model_versions": {"bilstm": "BiLSTM-v1.0.0", "lightgbm": "LightGBM-v1.0.0"},
        "data_quality": {
            "status": "ok",
            "data_source": "local_processed_archive",
            "window_hours_available": 48,
            "window_hours_required": 48,
        },
        "recent_history": [
            {"ts": f"2026-09-30T{h:02d}:00:00", "pm25": 50.0 + h, "pm10": 140.0 + h, "no2": 25.0, "o3": 15.0}
            for h in range(24)
        ],
        "forecasts": [
            {
                "forecast_horizon_hours": h,
                "target_timestamp": f"2026-10-01T{h:02d}:00:00" if h <= 6 else "2026-10-02T00:00:00",
                "model_name": "BiLSTM-v1.0.0" if h <= 6 else "LightGBM-v1.0.0",
                "model_family": "BiLSTM" if h <= 6 else "LightGBM",
                "predicted_concentrations": {"pm25": 55.0, "pm10": 150.0, "no2": 28.0, "o3": 12.0},
                "predicted_aqi": 130 + h,
                "aqi_category": "Moderate",
                "dominant_pollutant": "PM10",
                "aqi_completeness_status": "complete_rolling_forecast" if h <= 6 else "partial_point_estimate",
                "prediction_interval": None
                if h <= 6
                else {
                    "concentrations": {
                        "pm25": {"lo": 30.0, "hi": 80.0},
                        "pm10": {"lo": 90.0, "hi": 210.0},
                        "no2": {"lo": 15.0, "hi": 40.0},
                        "o3": {"lo": 5.0, "hi": 20.0},
                    },
                    "aqi": {"lo": 90, "hi": 180},
                },
            }
            for h in (1, 2, 3, 4, 5, 6, 24, 48, 72)
        ],
    }
    payload["horizons"] = {
        f"{h}h": next(r for r in payload["forecasts"] if r["forecast_horizon_hours"] == h)
        for h in (6, 24, 48, 72)
    }
    if ward is not None:
        payload["ward"] = ward
        payload["ward_name"] = "ANAND VIHAR"
        payload["mcd_zone"] = "Shahdara South"
        payload["nearest_station_name"] = "Anand Vihar"
        payload["nearest_km"] = 0.4
        payload["monitors_within_5km"] = 3
        payload["top_contributing_stations"] = [
            {"station_id": "site_301", "station_name": "Anand Vihar", "distance_km": 0.4, "weight": 0.85},
            {"station_id": "site_302", "station_name": "Patparganj", "distance_km": 2.1, "weight": 0.15},
        ]
    return payload


def _make_fake_250_ward_grid() -> dict:
    wards = []
    for idx in range(1, 251):
        base_aqi = 120 + (idx % 90)
        wards.append(
            {
                "ward": str(idx),
                "ward_name": f"WARD {idx}",
                "mcd_zone": "Central Zone" if idx % 2 == 0 else "South Zone",
                "lat": 28.60 + (idx % 10) * 0.01,
                "lon": 77.20 + (idx % 10) * 0.01,
                "nearest_station_name": "Anand Vihar",
                "nearest_km": 1.8,
                "monitors_within_5km": 2,
                "top_contributing_stations": [
                    {"station_id": "site_301", "station_name": "Anand Vihar", "distance_km": 1.8, "weight": 0.7}
                ],
                "6h": {
                    "pm25": 55.0,
                    "pm10": 150.0,
                    "no2": 28.0,
                    "o3": 12.0,
                    "aqi": base_aqi,
                    "aqi_category": "Moderate",
                    "dominant_pollutant": "PM10",
                    "aqi_completeness_status": "complete_rolling_forecast",
                },
                "24h": {
                    "pm25": 60.0,
                    "pm10": 160.0,
                    "no2": 30.0,
                    "o3": 14.0,
                    "aqi": base_aqi + 10,
                    "aqi_category": "Moderate",
                    "dominant_pollutant": "PM10",
                    "aqi_completeness_status": "partial_point_estimate",
                },
                "48h": {
                    "pm25": 65.0,
                    "pm10": 170.0,
                    "no2": 32.0,
                    "o3": 15.0,
                    "aqi": base_aqi + 20,
                    "aqi_category": "Moderate",
                    "dominant_pollutant": "PM10",
                    "aqi_completeness_status": "partial_point_estimate",
                },
                "72h": {
                    "pm25": 70.0,
                    "pm10": 180.0,
                    "no2": 34.0,
                    "o3": 16.0,
                    "aqi": base_aqi + 30,
                    "aqi_category": "Moderate",
                    "dominant_pollutant": "PM10",
                    "aqi_completeness_status": "partial_point_estimate",
                },
            }
        )
    return {
        "ward_count": 250,
        "station_count": 37,
        "issue_timestamp": "2026-09-30T23:00:00",
        "generated_at_utc": "2026-11-28T06:30:00+00:00",
        "model_versions": {"bilstm": "BiLSTM-v1.0.0", "lightgbm": "LightGBM-v1.0.0"},
        "data_quality": {"status": "ok", "data_source": "local_processed_archive"},
        "wards": wards,
    }


def test_predictive_ai_view_renders_250_wards_stations_and_error_states(monkeypatch):
    from app import predictive_ai

    # 1. Untrained state must degrade gracefully with clear warning
    monkeypatch.setattr(predictive_ai, "_models_ready", lambda *_args, **_kwargs: False)
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=20).run()
    app.segmented_control[0].set_value("Predictive Air Intelligence").run()
    assert not app.exception
    assert any("not trained yet" in w.value for w in app.warning)

    # 2. Trained state defaults to All 250 Delhi Wards (Spatial IDW)
    fake_grid = _make_fake_250_ward_grid()
    monkeypatch.setattr(predictive_ai, "_models_ready", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(predictive_ai, "_cached_250_ward_grid", lambda _prefer_live: fake_grid)
    monkeypatch.setattr(
        predictive_ai,
        "list_available_wards",
        lambda: [
            {"ward": w["ward"], "ward_name": w["ward_name"], "mcd_zone": w["mcd_zone"], "lat": w["lat"], "lon": w["lon"]}
            for w in fake_grid["wards"]
        ],
    )
    monkeypatch.setattr(
        predictive_ai,
        "build_ward_detail_from_grid",
        lambda _grid, ward: _make_fake_detail_payload(ward=str(ward), location=f"Ward {ward}"),
    )
    monkeypatch.setattr(
        predictive_ai,
        "list_available_stations",
        lambda: [
            {
                "station_id": "site_301",
                "station_name": "Anand Vihar",
                "lat": 28.646,
                "lon": 77.316,
                "has_cpcb_history": True,
            }
        ],
    )
    monkeypatch.setattr(
        predictive_ai,
        "build_all_forecasts_payload",
        lambda **_kwargs: _make_fake_detail_payload(location="Anand Vihar"),
    )
    monkeypatch.setattr(
        predictive_ai,
        "build_model_performance_payload",
        lambda *_args, **_kwargs: {
            "status": "ok",
            "models": {
                "bilstm": {
                    "test": {
                        "by_horizon": {
                            "6h": {
                                "overall": {"n": 100, "mae": 22.8, "rmse": 42.7, "r2": 0.62},
                                "persistence_overall": {"mae": 26.8, "rmse": 51.0},
                            }
                        },
                        "by_pollutant": {
                            "pm25": {
                                "model": {"mae": 19.1, "rmse": 26.7, "r2": 0.15},
                                "persistence": {"mae": 20.4, "rmse": 31.2},
                            }
                        },
                    }
                },
                "lightgbm": {
                    "test": {
                        "by_horizon": {
                            "24h": {
                                "overall": {"n": 100, "mae": 23.1, "rmse": 43.5, "r2": 0.61},
                                "persistence_overall": {"mae": 25.4, "rmse": 51.3},
                            }
                        },
                        "by_pollutant": {
                            "pm25": {
                                "model": {"mae": 20.8, "rmse": 29.3, "r2": -0.02},
                                "persistence": {"mae": 22.5, "rmse": 33.8},
                            }
                        },
                    }
                },
            },
        },
    )

    app2 = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=20).run()
    app2.segmented_control[0].set_value("Predictive Air Intelligence").run()
    assert not app2.exception
    html_text = "\n".join(el.body for el in app2.get("html"))
    assert app2.radio[0].value == "All 250 Delhi Wards (Spatial IDW)"
    assert "PREDICTIVE AIR INTELLIGENCE" in html_text
    assert "250 Delhi MCD wards" in html_text
    assert "Next 6 hours" in html_text
    assert "Next 24 hours" in html_text
    assert "Next 48 hours" in html_text
    assert "Next 72 hours" in html_text
    assert "CPCB Health Advisory" in html_text
    assert len(app2.dataframe) >= 4
    assert len(app2.get("plotly_chart")) == 5

    # Switch to Individual CPCB Station (37 Monitors) mode
    app2.radio[0].set_value("Individual CPCB Station (37 Monitors)").run()
    assert not app2.exception
    station_html = "\n".join(el.body for el in app2.get("html"))
    assert "Next 6 hours" in station_html
    assert len(app2.get("plotly_chart")) == 5

    # 3. Error state renders cleanly without raising
    def _boom(_prefer_live):
        raise ValueError("No observations found")

    monkeypatch.setattr(predictive_ai, "_cached_250_ward_grid", _boom)
    app3 = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=20).run()
    app3.segmented_control[0].set_value("Predictive Air Intelligence").run()
    assert not app3.exception
    assert any("No observations found" in e.value for e in app3.error)
