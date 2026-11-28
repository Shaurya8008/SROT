"""Inference utilities for the 12-model LightGBM 24h/48h/72h forecaster."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.forecast_features import PRIMARY_DRIVERS, ForecastPreprocessor
from src.models.lgbm.train import _prepare_matrix


@dataclass
class LightGBMBundle:
    """Loaded 12-regressor LightGBM suite, optional quantile models, and preprocessor."""

    models: dict[str, Any]
    quantile_models: dict[str, dict[str, Any]]
    preprocessor: ForecastPreprocessor
    horizons: tuple[int, ...]
    pollutants: tuple[str, ...]
    feature_names: list[str]
    version: str = "1.0.0"


def load_lgbm_bundle(model_dir: str | Path, preprocessor_dir: str | Path | None = None) -> LightGBMBundle:
    mdir = Path(model_dir)
    cfg_path = mdir / "model_config.json"
    models_path = mdir / "lgbm_models.joblib"
    if not cfg_path.is_file() or not models_path.is_file():
        raise FileNotFoundError(f"LightGBM artifacts not found in {mdir}")

    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    models = joblib.load(models_path)
    q_path = mdir / "lgbm_quantiles.joblib"
    quantile_models = joblib.load(q_path) if q_path.is_file() else {}

    pdir = Path(preprocessor_dir) if preprocessor_dir is not None else mdir
    prep = ForecastPreprocessor.load(pdir)
    return LightGBMBundle(
        models=models,
        quantile_models=quantile_models,
        preprocessor=prep,
        horizons=tuple(int(h) for h in meta["horizons"]),
        pollutants=tuple(meta["pollutants"]),
        feature_names=list(meta["feature_names"]),
        version=str(meta.get("version", "1.0.0")),
    )


def predict_lgbm_batch(
    bundle: LightGBMBundle,
    X: pd.DataFrame,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Predict non-negative concentrations ``(N, 4)`` and optional ``(lo, hi)`` bounds."""
    X_aligned = _prepare_matrix(X.reindex(columns=bundle.feature_names))
    n = len(X_aligned)
    c = len(bundle.pollutants)
    preds = np.zeros((n, c), dtype=np.float32)
    has_q = bool(bundle.quantile_models)
    lo_arr = np.zeros((n, c), dtype=np.float32) if has_q else None
    hi_arr = np.zeros((n, c), dtype=np.float32) if has_q else None

    for ci, pol in enumerate(bundle.pollutants):
        key = f"{int(horizon)}h_{pol}"
        reg = bundle.models[key]
        p = np.maximum(np.asarray(reg.predict(X_aligned), dtype=np.float32), 0.0)
        preds[:, ci] = p
        if has_q and key in bundle.quantile_models and lo_arr is not None and hi_arr is not None:
            q_lo = np.maximum(np.asarray(bundle.quantile_models[key]["lo"].predict(X_aligned), dtype=np.float32), 0.0)
            q_hi = np.maximum(np.asarray(bundle.quantile_models[key]["hi"].predict(X_aligned), dtype=np.float32), 0.0)
            lo_arr[:, ci] = np.minimum(q_lo, p)
            hi_arr[:, ci] = np.maximum(q_hi, p)

    return preds, lo_arr, hi_arr


def predict_lgbm_station(
    bundle: LightGBMBundle,
    recent_feat_df: pd.DataFrame,
    station_id: str,
    *,
    as_of: pd.Timestamp | None = None,
    stale_after_hours: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict 24h, 48h, and 72h raw concentrations for one station."""
    _, X_tab_by_h, quality = bundle.preprocessor.build_inference_inputs(
        recent_feat_df,
        station_id,
        as_of=as_of,
        stale_after_hours=stale_after_hours,
    )
    issue_ts = pd.Timestamp(quality["issue_ts"])

    rows: list[dict[str, Any]] = []
    for h in bundle.horizons:
        preds, lo_arr, hi_arr = predict_lgbm_batch(bundle, X_tab_by_h[int(h)], int(h))
        row: dict[str, Any] = {
            "station_id": str(station_id),
            "issue_ts": issue_ts,
            "horizon_hours": int(h),
            "target_ts": issue_ts + pd.Timedelta(hours=int(h)),
            "model": f"LightGBM-v{bundle.version}",
        }
        for ci, pol in enumerate(PRIMARY_DRIVERS):
            row[pol] = round(float(preds[0, ci]), 3)
            if lo_arr is not None and hi_arr is not None:
                row[f"{pol}_lo"] = round(float(lo_arr[0, ci]), 3)
                row[f"{pol}_hi"] = round(float(hi_arr[0, ci]), 3)
        rows.append(row)

    return pd.DataFrame(rows), quality


__all__ = [
    "LightGBMBundle",
    "load_lgbm_bundle",
    "predict_lgbm_batch",
    "predict_lgbm_station",
]
