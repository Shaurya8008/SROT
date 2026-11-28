"""Spatial 250-ward forecasting combining BiLSTM (1-6h) and LightGBM (24-72h) via IDW."""
from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import dotenv_values
from shapely.geometry import shape

from src.data.delhi_aqi import IST, normalise_name
from src.data.weather import (
    fetch_openaq_recent_history,
    fetch_openmeteo_recent_and_forecast,
)
from src.features.forecast_features import (
    BILSTM_HORIZONS,
    LGBM_HORIZONS,
    PRIMARY_DRIVERS,
    add_temporal_and_lag_features,
    prepare_station_hourly,
)
from src.models.aqi_calculator import (
    aqi_category_and_advisory,
    calculate_aqi_from_concentrations,
    estimate_forecast_aqi_rows,
)
from src.models.baseline import inverse_square_weights
from src.models.bilstm.predict import predict_bilstm_batch
from src.models.hybrid_predictor import HybridPredictor
from src.models.lgbm.predict import predict_lgbm_batch
from src.utils.config import resolve
from src.utils.geo import haversine_km

logger = logging.getLogger(__name__)


def load_ward_registry(
    *,
    centroids_parquet: str | Path | None = None,
    wards_json: str | Path | None = None,
    zones_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Load all 250 Delhi MCD wards with coordinates and zone names."""
    cpath = Path(centroids_parquet) if centroids_parquet else resolve("data/processed/ward_centroids.parquet")
    zpath = Path(zones_csv) if zones_csv else resolve("configs/ward_zones_2022.csv")
    jpath = Path(wards_json) if wards_json else resolve("app/assets/wards.json")

    if cpath.is_file():
        df = pd.read_parquet(cpath)
        df["ward"] = df["ward"].astype(str)
        if "mcd_zone" not in df.columns and zpath.is_file():
            zones = pd.read_csv(zpath, dtype={"ward": str})[["ward", "mcd_zone"]]
            df = df.merge(zones, on="ward", how="left")
        return df.sort_values("ward", key=lambda s: s.astype(int)).reset_index(drop=True)

    if not jpath.is_file():
        raise FileNotFoundError(f"Neither {cpath} nor {jpath} exists to load 250 wards")

    geo = json.loads(jpath.read_text(encoding="utf-8"))
    zones_map: dict[str, tuple[str, str]] = {}
    if zpath.is_file():
        zdf = pd.read_csv(zpath, dtype={"ward": str})
        zones_map = {
            str(r.ward): (str(r.ward_name), str(r.mcd_zone))
            for r in zdf.itertuples(index=False)
        }

    rows = []
    for feat in geo["features"]:
        wid = str(feat["id"])
        geom = shape(feat["geometry"])
        cen = geom.centroid
        wname, mzone = zones_map.get(wid, (str(feat["properties"].get("WardName", wid)), ""))
        rows.append({
            "ward": wid,
            "ward_name": wname,
            "mcd_zone": mzone,
            "lat": float(cen.y),
            "lon": float(cen.x),
        })
    return pd.DataFrame(rows).sort_values("ward", key=lambda s: s.astype(int)).reset_index(drop=True)


def resolve_ward(
    wards_df: pd.DataFrame,
    *,
    ward: str | None = None,
    ward_name: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
) -> dict[str, Any]:
    """Resolve one of the 250 MCD wards by ID, name, or nearest coordinates."""
    if ward is not None and str(ward).strip():
        wid_clean = str(int(str(ward).strip())) if str(ward).strip().isdigit() else str(ward).strip()
        match = wards_df[wards_df["ward"].astype(str) == wid_clean]
        if match.empty:
            raise ValueError(f"Unknown ward '{ward}' (expected 1-250)")
        row = match.iloc[0]
        return {
            "ward": str(row["ward"]),
            "ward_name": str(row["ward_name"]),
            "mcd_zone": str(row.get("mcd_zone") or ""),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
        }

    if ward_name is not None and str(ward_name).strip():
        q = normalise_name(ward_name)
        exact = wards_df[wards_df["ward_name"].map(normalise_name) == q]
        if exact.empty:
            exact = wards_df[wards_df["ward_name"].map(lambda n: q in normalise_name(n))]
        if exact.empty:
            raise ValueError(f"Unknown ward name '{ward_name}'")
        row = exact.iloc[0]
        return {
            "ward": str(row["ward"]),
            "ward_name": str(row["ward_name"]),
            "mcd_zone": str(row.get("mcd_zone") or ""),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
        }

    if lat is not None and lon is not None:
        dists = haversine_km(float(lat), float(lon), wards_df["lat"].to_numpy(float), wards_df["lon"].to_numpy(float))
        row = wards_df.iloc[int(np.argmin(dists))]
        return {
            "ward": str(row["ward"]),
            "ward_name": str(row["ward_name"]),
            "mcd_zone": str(row.get("mcd_zone") or ""),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
        }

    # Default to Ward 206 (Anand Vihar) if present, else Ward 1
    default_match = wards_df[wards_df["ward"].astype(str) == "206"]
    row = default_match.iloc[0] if not default_match.empty else wards_df.iloc[0]
    return {
        "ward": str(row["ward"]),
        "ward_name": str(row["ward_name"]),
        "mcd_zone": str(row.get("mcd_zone") or ""),
        "lat": float(row["lat"]),
        "lon": float(row["lon"]),
    }


def _load_multi_station_observations(
    predictor: HybridPredictor,
    *,
    hours: int = 72,
    prefer_live: bool = True,
    as_of: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """Load latest observations across all active CPCB stations (live OpenAQ or local archive)."""
    env_key = os.environ.get("OPENAQ_API_KEY") or dotenv_values(resolve(".env")).get("OPENAQ_API_KEY")
    if prefer_live and env_key and not predictor.station_meta.empty:
        try:
            cpcb_ids = [
                str(s) for s in predictor.station_meta["station_id"]
                if str(s).startswith("site_")
            ]
            live_obs = fetch_openaq_recent_history(
                env_key,
                resolve(predictor.config["stations"]["meta_csv"]),
                predictor.config["bbox"],
                hours=hours,
                station_ids=cpcb_ids or None,
                as_of=as_of,
            )
            if not live_obs.empty and live_obs["station_id"].nunique() >= 5:
                weather_df = None
                try:
                    weather_df = fetch_openmeteo_recent_and_forecast(past_days=4, forecast_days=4)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Open-Meteo live weather fallback: %s", exc)
                return live_obs, weather_df, "openaq_live"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Live multi-station OpenAQ pull failed (%s); using local archive", exc)

    feat_parquet = predictor.forecast_dir / "features_hourly.parquet"
    if not feat_parquet.is_file():
        raise FileNotFoundError(f"Missing local forecast archive at {feat_parquet}")

    archive = pd.read_parquet(feat_parquet)
    archive["ts"] = pd.to_datetime(archive["ts"])
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).tz_localize(None) if pd.Timestamp(as_of).tzinfo else pd.Timestamp(as_of)
        archive = archive[archive["ts"] <= cutoff]
    if archive.empty:
        raise ValueError("No station observations available in local archive")

    max_ts = archive["ts"].max()
    window_start = max_ts - pd.Timedelta(hours=max(hours, 72) - 1)
    recent = archive[archive["ts"] >= window_start].sort_values(["station_id", "ts"]).reset_index(drop=True)
    return recent, None, "local_processed_archive"


def _batch_predict_stations(
    predictor: HybridPredictor,
    feat_df: pd.DataFrame,
    raw_targets_df: pd.DataFrame,
    *,
    as_of: pd.Timestamp | None = None,
    stale_after_hours: int = 3,
    history_hours: int = 48,
) -> dict[str, Any]:
    """Run one batched BiLSTM pass and one batched LightGBM pass across all stations."""
    feat_df = feat_df.copy()
    feat_df["ts"] = pd.to_datetime(feat_df["ts"])
    feat_df["station_id"] = feat_df["station_id"].astype(str)

    # Align to the latest common station hour (with good active monitor coverage)
    counts_by_ts = feat_df.groupby("ts")["station_id"].nunique()
    peak = int(counts_by_ts.max())
    eligible_ts = counts_by_ts[counts_by_ts >= max(1, int(0.75 * peak))].index
    common_issue_ts = pd.Timestamp(eligible_ts.max()) if len(eligible_ts) else pd.Timestamp(feat_df["ts"].max())

    if as_of is not None:
        cutoff = pd.Timestamp(as_of).tz_localize(None) if pd.Timestamp(as_of).tzinfo else pd.Timestamp(as_of)
        common_issue_ts = min(common_issue_ts, cutoff)

    meta_lookup = (
        predictor.station_meta.set_index("station_id")["station_name"].to_dict()
        if not predictor.station_meta.empty
        else {}
    )

    seq_list: list[np.ndarray] = []
    tab_by_h: dict[int, list[pd.DataFrame]] = {int(h): [] for h in LGBM_HORIZONS}
    station_rows: list[dict[str, Any]] = []

    for sid, g in feat_df[feat_df["ts"] <= common_issue_ts].groupby("station_id", sort=True):
        if g.empty:
            continue
        lat = float(g["lat"].dropna().iloc[-1]) if "lat" in g.columns and g["lat"].notna().any() else np.nan
        lon = float(g["lon"].dropna().iloc[-1]) if "lon" in g.columns and g["lon"].notna().any() else np.nan
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue
        X_seq, X_tab_h, quality = predictor.bilstm.preprocessor.build_inference_inputs(
            g, sid, as_of=common_issue_ts, stale_after_hours=stale_after_hours
        )
        # Only include stations reporting close to common_issue_ts
        st_issue = pd.Timestamp(quality["issue_ts"])
        if (common_issue_ts - st_issue) > pd.Timedelta(hours=3):
            continue
        seq_list.append(X_seq[0])
        for h in LGBM_HORIZONS:
            tab_by_h[int(h)].append(X_tab_h[int(h)])
        station_rows.append({
            "station_id": sid,
            "station_name": str(meta_lookup.get(sid, sid)),
            "lat": lat,
            "lon": lon,
            "issue_ts": st_issue,
            "lag_from_as_of_hours": quality["lag_from_as_of_hours"],
            "is_stale": quality["is_stale"],
            "window_complete": quality["window_complete"],
            "window_hours_available": quality["window_hours_available"],
        })

    if not station_rows:
        raise ValueError("No eligible monitoring stations had observations at the selected hour")

    stations_df = pd.DataFrame(station_rows)
    X_seq_batch = np.stack(seq_list, axis=0)
    bilstm_preds = predict_bilstm_batch(predictor.bilstm, X_seq_batch)  # (S, 6, 4)

    lgbm_preds: dict[int, np.ndarray] = {}
    lgbm_lo: dict[int, np.ndarray | None] = {}
    lgbm_hi: dict[int, np.ndarray | None] = {}
    for h in LGBM_HORIZONS:
        X_h_batch = pd.concat(tab_by_h[int(h)], ignore_index=True)
        p, lo, hi = predict_lgbm_batch(predictor.lgbm, X_h_batch, int(h))
        lgbm_preds[int(h)] = p
        lgbm_lo[int(h)] = lo
        lgbm_hi[int(h)] = hi

    # Build trailing history tensor (S, H_hist, 4) aligned to common_issue_ts
    hist_times = pd.date_range(
        common_issue_ts - pd.Timedelta(hours=history_hours - 1), common_issue_ts, freq="1h"
    )
    raw_sub = raw_targets_df.copy()
    raw_sub["ts"] = pd.to_datetime(raw_sub["ts"])
    raw_sub["station_id"] = raw_sub["station_id"].astype(str)

    s_ids = list(stations_df["station_id"])
    hist_tensor = np.full((len(s_ids), len(hist_times), len(PRIMARY_DRIVERS)), np.nan, dtype=float)
    for ci, pol in enumerate(PRIMARY_DRIVERS):
        piv = raw_sub.pivot_table(index="ts", columns="station_id", values=pol, aggfunc="mean")
        piv = piv.reindex(index=hist_times, columns=s_ids)
        hist_tensor[:, :, ci] = piv.to_numpy(dtype=float).T

    return {
        "common_issue_ts": common_issue_ts,
        "stations": stations_df,
        "bilstm_preds": bilstm_preds,
        "lgbm_preds": lgbm_preds,
        "lgbm_lo": lgbm_lo,
        "lgbm_hi": lgbm_hi,
        "hist_times": hist_times,
        "hist_tensor": hist_tensor,
    }


def _compute_ward_idw_weights(wards_df: pd.DataFrame, stations_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    distances = haversine_km(
        wards_df["lat"].to_numpy(float)[:, None],
        wards_df["lon"].to_numpy(float)[:, None],
        stations_df["lat"].to_numpy(float)[None, :],
        stations_df["lon"].to_numpy(float)[None, :],
    )
    weights = inverse_square_weights(distances)
    coincident = distances == 0
    if coincident.any():
        weights = np.where(coincident.any(axis=1, keepdims=True), coincident.astype(float), weights)
    row_sums = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums > 0)
    return weights, distances


def _weighted_nan_history(weights_1d: np.ndarray, hist_tensor: np.ndarray) -> np.ndarray:
    """Interpolate trailing station history ``(S, T, 4)`` to one ward ``(T, 4)`` ignoring NaNs."""
    valid = np.isfinite(hist_tensor)  # (S, T, 4)
    w_exp = weights_1d[:, None, None] * valid
    num = np.where(valid, hist_tensor, 0.0) * w_exp
    den = w_exp.sum(axis=0)
    return np.divide(num.sum(axis=0), den, out=np.full(hist_tensor.shape[1:], np.nan), where=den > 0)


def predict_all_250_wards(
    predictor: HybridPredictor,
    *,
    observations_df: pd.DataFrame | None = None,
    weather_df: pd.DataFrame | None = None,
    as_of: pd.Timestamp | None = None,
    prefer_live: bool = True,
    stale_after_hours: int = 3,
    history_hours: int = 48,
) -> dict[str, Any]:
    """Generate BiLSTM (1-6h) + LightGBM (24/48/72h) forecasts across all 250 MCD wards."""
    wards_df = load_ward_registry()

    if observations_df is not None:
        raw_obs = observations_df.copy()
        data_source = "caller_observations"
    else:
        raw_obs, fetched_weather, data_source = _load_multi_station_observations(
            predictor, hours=max(72, history_hours + 24), prefer_live=prefer_live, as_of=as_of
        )
        if weather_df is None:
            weather_df = fetched_weather

    if data_source == "local_processed_archive" and weather_df is None and "hour_sin" in raw_obs.columns:
        feat_df = raw_obs.copy()
        raw_targets_df = raw_obs[["station_id", "ts", *PRIMARY_DRIVERS]].copy()
    else:
        inputs_df, raw_targets_df = prepare_station_hourly(raw_obs, weather_df, max_ffill_hours=3)
        feat_df = add_temporal_and_lag_features(inputs_df)

    effective_as_of = as_of
    if effective_as_of is None and data_source == "openaq_live":
        effective_as_of = pd.Timestamp.now(tz=IST).tz_localize(None)

    batch = _batch_predict_stations(
        predictor,
        feat_df,
        raw_targets_df,
        as_of=effective_as_of,
        stale_after_hours=stale_after_hours,
        history_hours=history_hours,
    )
    stations_df = batch["stations"]
    issue_ts = batch["common_issue_ts"]
    weights, distances = _compute_ward_idw_weights(wards_df, stations_df)

    # Vectorized spatial interpolation across all 250 wards simultaneously:
    # BiLSTM: (250, S) @ (S, 6*4) -> (250, 6, 4)
    n_wards = len(wards_df)
    bilstm_ward = (weights @ batch["bilstm_preds"].reshape(len(stations_df), -1)).reshape(n_wards, len(BILSTM_HORIZONS), len(PRIMARY_DRIVERS))
    bilstm_ward = np.maximum(bilstm_ward, 0.0)

    lgbm_ward: dict[int, np.ndarray] = {}
    lgbm_ward_lo: dict[int, np.ndarray | None] = {}
    lgbm_ward_hi: dict[int, np.ndarray | None] = {}
    for h in LGBM_HORIZONS:
        hi_int = int(h)
        lgbm_ward[hi_int] = np.maximum(weights @ batch["lgbm_preds"][hi_int], 0.0)
        lo_s, hi_s = batch["lgbm_lo"][hi_int], batch["lgbm_hi"][hi_int]
        lgbm_ward_lo[hi_int] = np.maximum(weights @ lo_s, 0.0) if lo_s is not None else None
        lgbm_ward_hi[hi_int] = np.maximum(weights @ hi_s, 0.0) if hi_s is not None else None

    # Build fast summary across all 250 wards for key horizons (6h, 24h, 48h, 72h)
    # 6h uses trailing 24h/8h averaged concentrations per ward when history is available.
    ward_rows: list[dict[str, Any]] = []
    hist_times = batch["hist_times"]
    hist_tensor = batch["hist_tensor"]

    for wi, wrow in enumerate(wards_df.itertuples(index=False)):
        d_row = distances[wi]
        w_row = weights[wi]
        nearest_idx = int(np.argmin(d_row))
        nearest_km = round(float(d_row[nearest_idx]), 2)
        within_5km = int((d_row <= 5.0).sum())
        top_order = np.argsort(-w_row, kind="stable")[:3]
        top_inputs = [
            {
                "station_id": str(stations_df.iloc[si]["station_id"]),
                "station_name": str(stations_df.iloc[si]["station_name"]),
                "distance_km": round(float(d_row[si]), 2),
                "weight": round(float(w_row[si]), 4),
            }
            for si in top_order
            if w_row[si] > 0
        ]

        # Build ward trailing history (T, 4) for 6h rolling NAQI
        w_hist = _weighted_nan_history(w_row, hist_tensor)
        # Trailing 23h/7h + 1h..6h BiLSTM concentrations -> exact 6h rolling average
        concs_6h = {pol: round(float(bilstm_ward[wi, -1, ci]), 2) for ci, pol in enumerate(PRIMARY_DRIVERS)}
        avg_6h: dict[str, float | None] = {}
        valid_6h: dict[str, int] = {}
        for ci, pol in enumerate(PRIMARY_DRIVERS):
            win = 8 if pol == "o3" else 24
            hist_needed = max(0, win - len(BILSTM_HORIZONS))
            hist_slice = w_hist[-hist_needed:, ci] if hist_needed > 0 else np.empty(0)
            fut_slice = bilstm_ward[wi, :, ci]
            combined_vals = np.concatenate([hist_slice[np.isfinite(hist_slice)], fut_slice[np.isfinite(fut_slice)]])
            valid_6h[pol] = len(combined_vals)
            avg_6h[pol] = float(np.mean(combined_vals)) if len(combined_vals) else concs_6h[pol]

        aqi_6h = calculate_aqi_from_concentrations(
            avg_6h, is_averaged_windows=True, is_forecast=True, valid_hour_counts=valid_6h
        )
        entry: dict[str, Any] = {
            "ward": str(wrow.ward),
            "ward_name": str(wrow.ward_name),
            "mcd_zone": str(getattr(wrow, "mcd_zone", "") or ""),
            "lat": float(wrow.lat),
            "lon": float(wrow.lon),
            "nearest_station_name": str(stations_df.iloc[nearest_idx]["station_name"]),
            "nearest_km": nearest_km,
            "monitors_within_5km": within_5km,
            "top_contributing_stations": top_inputs,
            "6h": {
                **concs_6h,
                "aqi": aqi_6h.aqi,
                "aqi_category": aqi_6h.category,
                "dominant_pollutant": aqi_6h.dominant_pollutant,
                "aqi_completeness_status": aqi_6h.completeness_status,
            },
        }
        for h in LGBM_HORIZONS:
            hi_int = int(h)
            c_h = {pol: round(float(lgbm_ward[hi_int][wi, ci]), 2) for ci, pol in enumerate(PRIMARY_DRIVERS)}
            aqi_h = calculate_aqi_from_concentrations(c_h, is_averaged_windows=False, is_forecast=True)
            entry[f"{hi_int}h"] = {
                **c_h,
                "aqi": aqi_h.aqi,
                "aqi_category": aqi_h.category,
                "dominant_pollutant": aqi_h.dominant_pollutant,
                "aqi_completeness_status": aqi_h.completeness_status,
            }
        ward_rows.append(entry)

    return {
        "issue_timestamp": issue_ts.isoformat(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "data_source": data_source,
        "station_count": len(stations_df),
        "ward_count": len(ward_rows),
        "model_versions": {
            "bilstm": f"BiLSTM-v{predictor.bilstm.version}",
            "lightgbm": f"LightGBM-v{predictor.lgbm.version}",
        },
        "wards_df": wards_df,
        "stations_df": stations_df,
        "weights": weights,
        "distances": distances,
        "bilstm_ward": bilstm_ward,
        "lgbm_ward": lgbm_ward,
        "lgbm_ward_lo": lgbm_ward_lo,
        "lgbm_ward_hi": lgbm_ward_hi,
        "hist_times": hist_times,
        "hist_tensor": hist_tensor,
        "wards": ward_rows,
    }


def build_ward_detail_from_grid(grid: dict[str, Any], ward: str) -> dict[str, Any]:
    """Extract full 1-6h + 24/48/72h forecast & 48h history for one of the 250 wards."""
    wards_df = grid["wards_df"]
    idx_matches = wards_df.index[wards_df["ward"].astype(str) == str(ward)].tolist()
    if not idx_matches:
        raise ValueError(f"Ward '{ward}' not found in 250-ward grid")
    wi = idx_matches[0]
    summary = grid["wards"][wi]
    issue_ts = pd.Timestamp(grid["issue_timestamp"])

    w_row = grid["weights"][wi]
    w_hist = _weighted_nan_history(w_row, grid["hist_tensor"])
    hist_df = pd.DataFrame({"ts": grid["hist_times"]})
    for ci, pol in enumerate(PRIMARY_DRIVERS):
        hist_df[pol] = w_hist[:, ci]

    forecast_rows: list[dict[str, Any]] = []
    for hi, h in enumerate(BILSTM_HORIZONS):
        forecast_rows.append({
            "ward": summary["ward"],
            "issue_ts": issue_ts.isoformat(),
            "horizon_hours": int(h),
            "target_ts": (issue_ts + pd.Timedelta(hours=int(h))).isoformat(),
            "model": grid["model_versions"]["bilstm"],
            "model_family": "BiLSTM",
            "concentrations": {
                pol: round(float(grid["bilstm_ward"][wi, hi, ci]), 3)
                for ci, pol in enumerate(PRIMARY_DRIVERS)
            },
            "intervals": None,
        })

    for h in LGBM_HORIZONS:
        hi_int = int(h)
        lo_m = grid["lgbm_ward_lo"][hi_int]
        hi_m = grid["lgbm_ward_hi"][hi_int]
        intervals = (
            {
                pol: {
                    "lo": round(float(lo_m[wi, ci]), 3),
                    "hi": round(float(hi_m[wi, ci]), 3),
                }
                for ci, pol in enumerate(PRIMARY_DRIVERS)
            }
            if lo_m is not None and hi_m is not None
            else None
        )
        forecast_rows.append({
            "ward": summary["ward"],
            "issue_ts": issue_ts.isoformat(),
            "horizon_hours": hi_int,
            "target_ts": (issue_ts + pd.Timedelta(hours=hi_int)).isoformat(),
            "model": grid["model_versions"]["lightgbm"],
            "model_family": "LightGBM",
            "concentrations": {
                pol: round(float(grid["lgbm_ward"][hi_int][wi, ci]), 3)
                for ci, pol in enumerate(PRIMARY_DRIVERS)
            },
            "intervals": intervals,
        })

    enriched = estimate_forecast_aqi_rows(forecast_rows, hist_df)

    recent_history = [
        {
            "ts": pd.Timestamp(rec.ts).isoformat(),
            **{
                pol: (round(float(getattr(rec, pol)), 2) if pd.notna(getattr(rec, pol)) else None)
                for pol in PRIMARY_DRIVERS
            },
        }
        for rec in hist_df.itertuples(index=False)
    ]

    # Check if station observations are stale or missing
    lag_h = 0.0
    if grid["data_source"] == "openaq_live":
        now_ist = pd.Timestamp.now(tz=IST).tz_localize(None)
        lag_h = round(max(0.0, (now_ist - issue_ts).total_seconds() / 3600.0), 2)

    formatted_forecasts = []
    for row in enriched:
        formatted_forecasts.append({
            "location": f"Ward {int(summary['ward']):03d} · {summary['ward_name']}",
            "ward": summary["ward"],
            "ward_name": summary["ward_name"],
            "mcd_zone": summary["mcd_zone"],
            "station_id": None,
            "station_name": f"IDW ({grid['station_count']} stations · nearest {summary['nearest_station_name']} {summary['nearest_km']} km)",
            "lat": summary["lat"],
            "lon": summary["lon"],
            "issue_timestamp": row["issue_ts"],
            "target_timestamp": row["target_ts"],
            "generated_at_utc": grid["generated_at_utc"],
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
                "status": "degraded" if summary["monitors_within_5km"] == 0 or lag_h > 3 else "ok",
                "is_stale": lag_h > 3,
                "lag_from_as_of_hours": lag_h,
                "window_hours_available": len(hist_df),
                "window_hours_required": 48,
                "window_complete": len(hist_df) >= 48,
                "data_source": grid["data_source"],
                "spatial_method": "inverse_distance_weighting",
                "nearest_station_km": summary["nearest_km"],
                "monitors_within_5km": summary["monitors_within_5km"],
            },
        })

    horizons = {
        f"{h}h": next((item for item in formatted_forecasts if item["forecast_horizon_hours"] == h), None)
        for h in (6, 24, 48, 72)
    }

    peak_aqi = max((r.get("predicted_aqi") or 0) for r in formatted_forecasts) if formatted_forecasts else None
    _, advisory = aqi_category_and_advisory(peak_aqi)

    return {
        "location": f"Ward {int(summary['ward']):03d} · {summary['ward_name']}",
        "ward": summary["ward"],
        "ward_name": summary["ward_name"],
        "mcd_zone": summary["mcd_zone"],
        "lat": summary["lat"],
        "lon": summary["lon"],
        "nearest_station_name": summary["nearest_station_name"],
        "nearest_km": summary["nearest_km"],
        "monitors_within_5km": summary["monitors_within_5km"],
        "top_contributing_stations": summary["top_contributing_stations"],
        "issue_timestamp": issue_ts.isoformat(),
        "generated_at_utc": grid["generated_at_utc"],
        "model_versions": grid["model_versions"],
        "data_quality": formatted_forecasts[0]["data_quality"] if formatted_forecasts else {},
        "horizons": horizons,
        "forecasts": formatted_forecasts,
        "recent_history": recent_history,
        "peak_advisory": advisory,
    }


__all__ = [
    "build_ward_detail_from_grid",
    "load_ward_registry",
    "predict_all_250_wards",
    "resolve_ward",
]
