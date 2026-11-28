"""Shared forecast service layer for HTTP API endpoints and Streamlit UI."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from src.models.hybrid_predictor import (
    DEFAULT_FORECAST_DIR,
    DEFAULT_REPORTS_DIR,
    HybridForecastResult,
    HybridPredictor,
    get_hybrid_predictor,
    load_model_performance,
)
from src.models.ward_forecaster import (
    build_ward_detail_from_grid,
    load_ward_registry,
    predict_all_250_wards,
    resolve_ward,
)
from src.utils.config import load_config, resolve

logger = logging.getLogger(__name__)


def _format_horizon_record(
    result: HybridForecastResult,
    row: dict[str, Any],
) -> dict[str, Any]:
    """Format one forecast horizon record to match the public API contract."""
    return {
        "location": result.location,
        "station_id": result.station_id,
        "station_name": result.station_name,
        "lat": result.lat,
        "lon": result.lon,
        "issue_timestamp": row["issue_ts"],
        "target_timestamp": row["target_ts"],
        "generated_at_utc": result.generated_at_utc,
        "forecast_horizon_hours": int(row["horizon_hours"]),
        "model_name": row["model"],
        "model_family": row["model_family"],
        "predicted_concentrations": row["concentrations"],
        "averaged_concentrations": row.get("averaged_concentrations"),
        "predicted_aqi": row.get("aqi"),
        "aqi_category": row.get("aqi_category"),
        "dominant_pollutant": row.get("dominant_pollutant"),
        "sub_indices": row.get("sub_indices"),
        "is_forecast": row.get("is_forecast", True),
        "is_official_daily_aqi": row.get("is_official_daily_aqi", False),
        "aqi_completeness_status": row.get("aqi_completeness_status"),
        "aqi_methodology": row.get("aqi_methodology"),
        "aqi_qualification_note": row.get("aqi_qualification_note"),
        "health_advisory": row.get("health_advisory"),
        "prediction_interval": {
            "concentrations": row.get("intervals"),
            "aqi": row.get("aqi_interval"),
        }
        if row.get("intervals") is not None or row.get("aqi_interval") is not None
        else None,
        "data_quality": {
            **result.data_quality,
            "data_source": result.data_source,
        },
    }


def list_available_stations(meta_csv: str | Path | None = None) -> list[dict[str, Any]]:
    """Return known stations from ``configs/stations_meta.csv`` (CPCB stations first)."""
    cfg = load_config()
    path = Path(meta_csv) if meta_csv else resolve(cfg["stations"]["meta_csv"])
    if not path.is_file():
        return []
    df = pd.read_csv(path)
    df["is_cpcb"] = df["station_id"].astype(str).str.startswith("site_")
    df = df.sort_values(["is_cpcb", "station_name"], ascending=[False, True])
    return [
        {
            "station_id": str(r.station_id),
            "station_name": str(r.station_name),
            "lat": float(r.lat),
            "lon": float(r.lon),
            "has_cpcb_history": bool(r.is_cpcb),
        }
        for r in df.itertuples(index=False)
    ]


def list_available_wards() -> list[dict[str, Any]]:
    """Return all 250 Delhi MCD wards with coordinates and MCD zone."""
    df = load_ward_registry()
    return [
        {
            "ward": str(r.ward),
            "ward_name": str(r.ward_name),
            "mcd_zone": str(getattr(r, "mcd_zone", "") or ""),
            "lat": float(r.lat),
            "lon": float(r.lon),
        }
        for r in df.itertuples(index=False)
    ]


def build_all_wards_forecast_payload(
    *,
    prefer_live: bool = True,
    predictor: HybridPredictor | None = None,
) -> dict[str, Any]:
    """Generate spatial forecasts for all 250 MCD wards across 1-6h BiLSTM & 24-72h LightGBM."""
    hp = predictor or get_hybrid_predictor(DEFAULT_FORECAST_DIR)
    return predict_all_250_wards(hp, prefer_live=prefer_live)


def build_ward_forecast_payload(
    ward: str | None = None,
    *,
    ward_name: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    prefer_live: bool = True,
    predictor: HybridPredictor | None = None,
) -> dict[str, Any]:
    """Generate full 1-6h + 24/48/72h forecast payload for one of the 250 MCD wards."""
    hp = predictor or get_hybrid_predictor(DEFAULT_FORECAST_DIR)
    wards_df = load_ward_registry()
    resolved = resolve_ward(wards_df, ward=ward, ward_name=ward_name, lat=lat, lon=lon)
    grid = predict_all_250_wards(hp, prefer_live=prefer_live)
    return build_ward_detail_from_grid(grid, resolved["ward"])


def build_horizon_forecast_payload(
    horizon_hours: int,
    *,
    ward: str | None = None,
    ward_name: str | None = None,
    station_id: str | None = None,
    location: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    prefer_live: bool = True,
    predictor: HybridPredictor | None = None,
) -> dict[str, Any]:
    """Generate structured API payload for one forecast horizon (6, 24, 48, or 72)."""
    if ward is not None or ward_name is not None:
        all_ward = build_ward_forecast_payload(
            ward=ward,
            ward_name=ward_name,
            lat=lat,
            lon=lon,
            prefer_live=prefer_live,
            predictor=predictor,
        )
        target = next((r for r in all_ward["forecasts"] if r["forecast_horizon_hours"] == int(horizon_hours)), None)
        if target is None:
            raise ValueError(f"Unsupported forecast horizon: {horizon_hours}h")
        if int(horizon_hours) == 6:
            target["hourly_trajectory_1_to_6h"] = [
                r for r in all_ward["forecasts"] if r["forecast_horizon_hours"] <= 6
            ]
        return target

    hp = predictor or get_hybrid_predictor(DEFAULT_FORECAST_DIR)
    result = hp.predict(
        station_id=station_id,
        location=location,
        lat=lat,
        lon=lon,
        prefer_live=prefer_live,
    )
    target = result.for_horizon(horizon_hours)
    if target is None:
        raise ValueError(f"Unsupported forecast horizon: {horizon_hours}h")

    payload = _format_horizon_record(result, target)
    if int(horizon_hours) == 6:
        payload["hourly_trajectory_1_to_6h"] = [
            _format_horizon_record(result, row)
            for row in result.forecasts
            if int(row["horizon_hours"]) <= 6
        ]
    return payload


def build_all_forecasts_payload(
    *,
    ward: str | None = None,
    ward_name: str | None = None,
    station_id: str | None = None,
    location: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    prefer_live: bool = True,
    predictor: HybridPredictor | None = None,
) -> dict[str, Any]:
    """Generate structured API payload covering 1-6h BiLSTM and 24/48/72h LightGBM."""
    if ward is not None or ward_name is not None:
        return build_ward_forecast_payload(
            ward=ward,
            ward_name=ward_name,
            lat=lat,
            lon=lon,
            prefer_live=prefer_live,
            predictor=predictor,
        )

    hp = predictor or get_hybrid_predictor(DEFAULT_FORECAST_DIR)
    result = hp.predict(
        station_id=station_id,
        location=location,
        lat=lat,
        lon=lon,
        prefer_live=prefer_live,
    )
    formatted = [_format_horizon_record(result, row) for row in result.forecasts]
    summary_horizons = {
        f"{h}h": next((item for item in formatted if item["forecast_horizon_hours"] == h), None)
        for h in (6, 24, 48, 72)
    }
    return {
        "location": result.location,
        "station_id": result.station_id,
        "station_name": result.station_name,
        "lat": result.lat,
        "lon": result.lon,
        "issue_timestamp": result.issue_ts,
        "generated_at_utc": result.generated_at_utc,
        "model_versions": result.model_versions,
        "data_quality": {
            **result.data_quality,
            "data_source": result.data_source,
        },
        "horizons": summary_horizons,
        "forecasts": formatted,
        "recent_history": result.recent_history,
    }


def build_model_performance_payload(
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Return genuine persisted evaluation metrics for BiLSTM and LightGBM."""
    perf = load_model_performance(reports_dir)
    if not perf:
        raise FileNotFoundError("Model evaluation reports not found; train BiLSTM and LightGBM first")
    return {
        "status": "ok",
        "models": perf,
    }


__all__ = [
    "build_all_forecasts_payload",
    "build_all_wards_forecast_payload",
    "build_horizon_forecast_payload",
    "build_model_performance_payload",
    "build_ward_forecast_payload",
    "list_available_stations",
    "list_available_wards",
]
