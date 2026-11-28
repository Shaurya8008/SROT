"""Hybrid forecasting engine combining 1-6h PyTorch BiLSTM and 24-72h LightGBM.

Loads serialized BiLSTM and LightGBM model bundles once, applies training-identical
preprocessing to the latest station observations + meteorology, runs direct
(non-recursive) multi-horizon predictions for PM2.5, PM10, NO2, and O3, and
enriches forecast rows with CPCB AQI estimates when ``aqi_calculator`` is available.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import dotenv_values

from src.data.delhi_aqi import IST, match_station_name, normalise_name
from src.data.weather import (
    fetch_openaq_recent_history,
    fetch_openmeteo_recent_and_forecast,
)
from src.features.forecast_features import (
    PRIMARY_DRIVERS,
    add_temporal_and_lag_features,
    prepare_station_hourly,
)
from src.models.bilstm.predict import (
    BiLSTMBundle,
    load_bilstm_bundle,
    predict_bilstm_station,
)
from src.models.lgbm.predict import (
    LightGBMBundle,
    load_lgbm_bundle,
    predict_lgbm_station,
)
from src.utils.config import load_config, resolve
from src.utils.geo import haversine_km

logger = logging.getLogger(__name__)

DEFAULT_FORECAST_DIR = "data/processed/forecast"
DEFAULT_REPORTS_DIR = "reports"


@dataclass
class HybridForecastResult:
    """Structured output returned by :class:`HybridPredictor`."""

    station_id: str
    station_name: str
    location: str
    lat: float | None
    lon: float | None
    issue_ts: str
    generated_at_utc: str
    data_source: str
    data_quality: dict[str, Any]
    model_versions: dict[str, str]
    forecasts: list[dict[str, Any]]
    recent_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "station_id": self.station_id,
            "station_name": self.station_name,
            "location": self.location,
            "lat": self.lat,
            "lon": self.lon,
            "issue_ts": self.issue_ts,
            "generated_at_utc": self.generated_at_utc,
            "data_source": self.data_source,
            "data_quality": self.data_quality,
            "model_versions": self.model_versions,
            "forecasts": self.forecasts,
            "recent_history": self.recent_history,
        }

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.forecasts)

    def for_horizon(self, horizon_hours: int) -> dict[str, Any] | None:
        return next((row for row in self.forecasts if int(row["horizon_hours"]) == int(horizon_hours)), None)


def _load_station_registry(meta_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(meta_csv)
    df["station_id"] = df["station_id"].astype(str)
    df["station_name"] = df["station_name"].astype(str)
    return df


def resolve_station(
    meta_df: pd.DataFrame,
    *,
    station_id: str | None = None,
    location: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
) -> dict[str, Any]:
    """Resolve a monitoring station by ID, location/name, or coordinates."""
    if station_id:
        match = meta_df[meta_df["station_id"] == str(station_id)]
        if not match.empty:
            row = match.iloc[0]
            return {
                "station_id": str(row["station_id"]),
                "station_name": str(row["station_name"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
            }
        # Allow predicting for a station present in observations even if absent from meta_csv
        return {
            "station_id": str(station_id),
            "station_name": str(location or station_id),
            "lat": float(lat) if lat is not None else None,
            "lon": float(lon) if lon is not None else None,
        }

    if location:
        lookup = {normalise_name(n): sid for sid, n in zip(meta_df["station_id"], meta_df["station_name"])}
        matched_sid = match_station_name(location, lookup)
        if matched_sid is None:
            norm_q = normalise_name(location)
            contains = meta_df[meta_df["station_name"].map(lambda n: norm_q in normalise_name(n))]
            if not contains.empty:
                matched_sid = str(contains.iloc[0]["station_id"])
        if matched_sid is not None:
            row = meta_df[meta_df["station_id"] == matched_sid].iloc[0]
            return {
                "station_id": str(row["station_id"]),
                "station_name": str(row["station_name"]),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
            }

    if lat is not None and lon is not None:
        dists = haversine_km(float(lat), float(lon), meta_df["lat"].to_numpy(float), meta_df["lon"].to_numpy(float))
        idx = int(np.argmin(dists))
        row = meta_df.iloc[idx]
        return {
            "station_id": str(row["station_id"]),
            "station_name": str(row["station_name"]),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
        }

    # Default to Anand Vihar (site_301) if present, else first CPCB station
    default_row = meta_df[meta_df["station_id"] == "site_301"]
    row = default_row.iloc[0] if not default_row.empty else meta_df.iloc[0]
    return {
        "station_id": str(row["station_id"]),
        "station_name": str(row["station_name"]),
        "lat": float(row["lat"]),
        "lon": float(row["lon"]),
    }


def _enrich_with_aqi(
    forecast_rows: list[dict[str, Any]],
    history_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Call ``src.models.aqi_calculator`` when available to add CPCB AQI estimates."""
    try:
        from src.models.aqi_calculator import estimate_forecast_aqi_rows
    except ImportError:
        return forecast_rows
    return estimate_forecast_aqi_rows(forecast_rows, history_df)


class HybridPredictor:
    """Unified inference engine combining 1-6h BiLSTM and 24-72h LightGBM models."""

    def __init__(
        self,
        bilstm_bundle: BiLSTMBundle,
        lgbm_bundle: LightGBMBundle,
        *,
        meta_csv: str | Path | None = None,
        config: dict[str, Any] | None = None,
        forecast_dir: str | Path | None = None,
    ) -> None:
        self.bilstm = bilstm_bundle
        self.lgbm = lgbm_bundle
        self.config = config or load_config()
        self.forecast_dir = Path(forecast_dir) if forecast_dir else resolve(DEFAULT_FORECAST_DIR)
        meta_path = Path(meta_csv) if meta_csv else resolve(self.config["stations"]["meta_csv"])
        self.station_meta = _load_station_registry(meta_path) if meta_path.is_file() else pd.DataFrame(
            columns=["station_id", "station_name", "lat", "lon"]
        )

    @classmethod
    def from_artifacts(
        cls,
        forecast_dir: str | Path = DEFAULT_FORECAST_DIR,
        *,
        meta_csv: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ) -> HybridPredictor:
        """Load pre-trained BiLSTM and LightGBM model bundles from disk."""
        fdir = resolve(forecast_dir)
        bilstm_dir = fdir / "bilstm"
        lgbm_dir = fdir / "lgbm"
        bilstm_bundle = load_bilstm_bundle(bilstm_dir)
        lgbm_bundle = load_lgbm_bundle(lgbm_dir)
        return cls(
            bilstm_bundle,
            lgbm_bundle,
            meta_csv=meta_csv,
            config=config,
            forecast_dir=fdir,
        )

    def load_latest_observations(
        self,
        station_id: str,
        *,
        hours: int = 72,
        prefer_live: bool = True,
        as_of: pd.Timestamp | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
        """Retrieve latest hourly observations + meteorology for a station.

        Tries live OpenAQ v3 + Open-Meteo when ``prefer_live=True`` and ``OPENAQ_API_KEY``
        is set; falls back cleanly to local cached hourly parquet if offline or sparse.
        """
        env_key = os.environ.get("OPENAQ_API_KEY") or dotenv_values(resolve(".env")).get("OPENAQ_API_KEY")
        if prefer_live and env_key and not self.station_meta.empty:
            try:
                live_obs = fetch_openaq_recent_history(
                    env_key,
                    resolve(self.config["stations"]["meta_csv"]),
                    self.config["bbox"],
                    hours=hours,
                    station_ids=[station_id],
                    as_of=as_of,
                )
                if len(live_obs) >= 12 and live_obs[list(PRIMARY_DRIVERS)].notna().sum().sum() > 0:
                    weather_df = None
                    try:
                        weather_df = fetch_openmeteo_recent_and_forecast(past_days=4, forecast_days=4)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Open-Meteo live weather fallback: %s", exc)
                    return live_obs, weather_df, "openaq_live"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Live OpenAQ retrieval failed for %s (%s); falling back to local archive", station_id, exc)

        feat_parquet = self.forecast_dir / "features_hourly.parquet"
        if feat_parquet.is_file():
            archive = pd.read_parquet(feat_parquet)
            st_rows = archive[archive["station_id"].astype(str) == str(station_id)].sort_values("ts")
            if as_of is not None:
                cutoff = pd.Timestamp(as_of).tz_localize(None) if pd.Timestamp(as_of).tzinfo else pd.Timestamp(as_of)
                st_rows = st_rows[pd.to_datetime(st_rows["ts"]) <= cutoff]
            if not st_rows.empty:
                tail = st_rows.tail(max(hours, 72)).reset_index(drop=True)
                return tail, None, "local_processed_archive"

        raise FileNotFoundError(
            f"No recent live or local historical observations available for station '{station_id}'"
        )

    def predict(
        self,
        *,
        station_id: str | None = None,
        location: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        observations_df: pd.DataFrame | None = None,
        weather_df: pd.DataFrame | None = None,
        as_of: pd.Timestamp | None = None,
        prefer_live: bool = True,
        stale_after_hours: int = 3,
        history_hours: int = 48,
    ) -> HybridForecastResult:
        """Run end-to-end hybrid prediction (1-6h BiLSTM + 24/48/72h LightGBM)."""
        resolved = resolve_station(
            self.station_meta,
            station_id=station_id,
            location=location,
            lat=lat,
            lon=lon,
        )
        sid = resolved["station_id"]

        if observations_df is not None:
            raw_obs = observations_df.copy()
            data_source = "caller_observations"
        else:
            raw_obs, fetched_weather, data_source = self.load_latest_observations(
                sid, hours=max(72, history_hours + 24), prefer_live=prefer_live, as_of=as_of
            )
            if weather_df is None:
                weather_df = fetched_weather

        # Apply identical training-time preprocessing (when raw observations are passed or fetched)
        if data_source == "local_processed_archive" and weather_df is None and "hour_sin" in raw_obs.columns:
            feat_df = raw_obs.copy()
            raw_targets_df = raw_obs[["station_id", "ts", *PRIMARY_DRIVERS]].copy()
        else:
            st_only = raw_obs[raw_obs["station_id"].astype(str) == sid].copy()
            if st_only.empty:
                raise ValueError(f"No observations found for station '{sid}'")
            inputs_df, raw_targets_df = prepare_station_hourly(st_only, weather_df, max_ffill_hours=3)
            feat_df = add_temporal_and_lag_features(inputs_df)

        # Effective reference timestamp for staleness check
        effective_as_of = as_of
        if effective_as_of is None and data_source == "openaq_live":
            effective_as_of = pd.Timestamp.now(tz=IST).tz_localize(None)

        bilstm_df, quality_b = predict_bilstm_station(
            self.bilstm, feat_df, sid, as_of=effective_as_of, stale_after_hours=stale_after_hours
        )
        lgbm_df, quality_l = predict_lgbm_station(
            self.lgbm, feat_df, sid, as_of=effective_as_of, stale_after_hours=stale_after_hours
        )

        # Combine 1-6h BiLSTM + 24/48/72h LightGBM into unified forecast records
        combined_rows: list[dict[str, Any]] = []
        for row in bilstm_df.to_dict("records"):
            combined_rows.append({
                "station_id": sid,
                "issue_ts": pd.Timestamp(row["issue_ts"]).isoformat(),
                "horizon_hours": int(row["horizon_hours"]),
                "target_ts": pd.Timestamp(row["target_ts"]).isoformat(),
                "model": row["model"],
                "model_family": "BiLSTM",
                "concentrations": {pol: float(row[pol]) for pol in PRIMARY_DRIVERS},
                "intervals": None,
            })
        for row in lgbm_df.to_dict("records"):
            intervals = (
                {
                    pol: {
                        "lo": float(row[f"{pol}_lo"]),
                        "hi": float(row[f"{pol}_hi"]),
                    }
                    for pol in PRIMARY_DRIVERS
                }
                if f"{PRIMARY_DRIVERS[0]}_lo" in row
                else None
            )
            combined_rows.append({
                "station_id": sid,
                "issue_ts": pd.Timestamp(row["issue_ts"]).isoformat(),
                "horizon_hours": int(row["horizon_hours"]),
                "target_ts": pd.Timestamp(row["target_ts"]).isoformat(),
                "model": row["model"],
                "model_family": "LightGBM",
                "concentrations": {pol: float(row[pol]) for pol in PRIMARY_DRIVERS},
                "intervals": intervals,
            })

        issue_ts_val = pd.Timestamp(quality_b["issue_ts"])
        st_hist = raw_targets_df[
            (raw_targets_df["station_id"].astype(str) == sid)
            & (pd.to_datetime(raw_targets_df["ts"]) <= issue_ts_val)
        ].sort_values("ts").tail(history_hours)

        combined_rows = _enrich_with_aqi(combined_rows, st_hist)

        history_records: list[dict[str, Any]] = []
        for rec in st_hist.itertuples(index=False):
            history_records.append({
                "ts": pd.Timestamp(rec.ts).isoformat(),
                **{
                    pol: (round(float(getattr(rec, pol)), 2) if pd.notna(getattr(rec, pol)) else None)
                    for pol in PRIMARY_DRIVERS
                },
            })

        status = "ok"
        if quality_b["is_stale"] or not quality_b["window_complete"] or quality_b["missing_primary_at_issue"]:
            status = "degraded"

        quality_summary = {
            "status": status,
            "is_stale": bool(quality_b["is_stale"]),
            "lag_from_as_of_hours": quality_b["lag_from_as_of_hours"],
            "window_hours_available": quality_b["window_hours_available"],
            "window_hours_required": quality_b["window_hours_required"],
            "window_complete": bool(quality_b["window_complete"]),
            "missing_primary_at_issue": quality_b["missing_primary_at_issue"],
            "lgbm_feature_match": quality_l["issue_ts"] == quality_b["issue_ts"],
        }

        return HybridForecastResult(
            station_id=sid,
            station_name=resolved["station_name"],
            location=str(location or resolved["station_name"]),
            lat=resolved["lat"],
            lon=resolved["lon"],
            issue_ts=issue_ts_val.isoformat(),
            generated_at_utc=datetime.now(UTC).isoformat(),
            data_source=data_source,
            data_quality=quality_summary,
            model_versions={
                "bilstm": f"BiLSTM-v{self.bilstm.version}",
                "lightgbm": f"LightGBM-v{self.lgbm.version}",
            },
            forecasts=combined_rows,
            recent_history=history_records,
        )


@lru_cache(maxsize=2)
def get_hybrid_predictor(forecast_dir: str = DEFAULT_FORECAST_DIR) -> HybridPredictor:
    """Cached singleton loader so models are loaded once and never trained on requests."""
    return HybridPredictor.from_artifacts(forecast_dir)


def load_model_performance(reports_dir: str | Path = DEFAULT_REPORTS_DIR) -> dict[str, Any]:
    """Read persisted evaluation reports for BiLSTM (1-6h) and LightGBM (24-72h)."""
    rdir = resolve(reports_dir)
    out: dict[str, Any] = {}
    for name, fname in (("bilstm", "bilstm_evaluation.json"), ("lightgbm", "lgbm_evaluation.json")):
        path = rdir / fname
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            out[name] = {
                "model": data.get("model"),
                "horizons_hours": data.get("horizons_hours"),
                "metadata": data.get("metadata"),
                "validation": data.get("validation"),
                "test": data.get("test"),
            }
    return out


__all__ = [
    "DEFAULT_FORECAST_DIR",
    "DEFAULT_REPORTS_DIR",
    "HybridForecastResult",
    "HybridPredictor",
    "get_hybrid_predictor",
    "load_model_performance",
    "resolve_station",
]
