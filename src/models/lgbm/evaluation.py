"""Evaluation helpers for the 24h/48h/72h LightGBM regressors."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.forecast_features import LGBM_HORIZONS, PRIMARY_DRIVERS
from src.models.bilstm.evaluation import (
    compute_regression_metrics,
    evaluate_multihorizon_predictions,
    evaluate_rolling_origin,
)


def extract_lgbm_baselines(
    feat_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute causal Persistence (t0) and Seasonal-Naive (t0 - 24h) baselines for one horizon."""
    base = feat_df[["station_id", "ts", *pollutants]].copy()
    base["ts"] = pd.to_datetime(base["ts"])
    base["station_id"] = base["station_id"].astype(str)
    lookup = base.set_index(["station_id", "ts"])

    sids = meta_df["station_id"].astype(str)
    issue_ts = pd.to_datetime(meta_df["issue_ts"])
    pers_keys = list(zip(sids, issue_ts))
    seas_keys = list(zip(sids, issue_ts - pd.Timedelta(hours=24)))

    pers = lookup.reindex(pers_keys)[list(pollutants)].to_numpy(dtype=float)
    seas = lookup.reindex(seas_keys)[list(pollutants)].to_numpy(dtype=float)
    return pers, seas


def evaluate_lgbm_predictions(
    feat_df: pd.DataFrame,
    datasets_by_h: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    preds_by_h: dict[int, np.ndarray],
    *,
    horizons: tuple[int, ...] = LGBM_HORIZONS,
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
) -> dict[str, Any]:
    """Evaluate LightGBM predictions per horizon and pollutant against baselines."""
    by_horizon: dict[str, dict] = {}
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_pers: list[np.ndarray] = []
    all_seas: list[np.ndarray] = []

    for h in horizons:
        _, y_df, meta_df = datasets_by_h[int(h)]
        y_true = y_df[list(pollutants)].to_numpy(dtype=float)
        y_pred = np.asarray(preds_by_h[int(h)], dtype=float)
        y_pers, y_seas = extract_lgbm_baselines(feat_df, meta_df, pollutants=pollutants)

        all_true.append(y_true)
        all_pred.append(y_pred)
        all_pers.append(y_pers)
        all_seas.append(y_seas)

        h_eval = evaluate_multihorizon_predictions(
            y_true[:, None, :],
            y_pred[:, None, :],
            horizons=(int(h),),
            pollutants=pollutants,
            y_persistence=y_pers[:, None, :],
            y_seasonal_naive=y_seas[:, None, :],
        )
        by_horizon[f"{int(h)}h"] = h_eval["by_horizon"][f"{int(h)}h"]

    cat_true = np.concatenate(all_true, axis=0)
    cat_pred = np.concatenate(all_pred, axis=0)
    cat_pers = np.concatenate(all_pers, axis=0)
    cat_seas = np.concatenate(all_seas, axis=0)

    by_pollutant: dict[str, dict] = {}
    for ci, pol in enumerate(pollutants):
        by_pollutant[pol] = {
            "model": compute_regression_metrics(cat_true[:, ci], cat_pred[:, ci]),
            "persistence": compute_regression_metrics(cat_true[:, ci], cat_pers[:, ci]),
            "seasonal_naive": compute_regression_metrics(cat_true[:, ci], cat_seas[:, ci]),
        }

    return {
        "overall": compute_regression_metrics(cat_true, cat_pred),
        "persistence_overall": compute_regression_metrics(cat_true, cat_pers),
        "seasonal_naive_overall": compute_regression_metrics(cat_true, cat_seas),
        "by_horizon": by_horizon,
        "by_pollutant": by_pollutant,
    }


def evaluate_lgbm_rolling_origin(
    datasets_by_h: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    preds_by_h: dict[int, np.ndarray],
    *,
    horizon: int = 24,
    n_splits: int = 3,
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
) -> list[dict]:
    """Chronological rolling-origin evaluation for a given LightGBM horizon."""
    _, y_df, meta_df = datasets_by_h[int(horizon)]
    y_true = y_df[list(pollutants)].to_numpy(dtype=float)[:, None, :]
    y_pred = np.asarray(preds_by_h[int(horizon)], dtype=float)[:, None, :]
    return evaluate_rolling_origin(
        meta_df,
        y_true,
        y_pred,
        n_splits=n_splits,
        pollutants=pollutants,
        horizons=(int(horizon),),
    )


def build_lgbm_sample_actual_vs_predicted(
    datasets_by_h: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    preds_by_h: dict[int, np.ndarray],
    *,
    horizons: tuple[int, ...] = LGBM_HORIZONS,
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
    max_rows_per_horizon: int = 60,
) -> list[dict]:
    """Sample actual vs predicted concentration rows across 24h/48h/72h."""
    rows: list[dict] = []
    for h in horizons:
        _, y_df, meta_df = datasets_by_h[int(h)]
        y_true = y_df[list(pollutants)].to_numpy(dtype=float)
        y_pred = np.asarray(preds_by_h[int(h)], dtype=float)
        if len(meta_df) == 0:
            continue
        step = max(1, len(meta_df) // max_rows_per_horizon)
        for i in range(0, len(meta_df), step):
            m = meta_df.iloc[i]
            entry: dict[str, Any] = {
                "station_id": str(m["station_id"]),
                "issue_ts": str(m["issue_ts"]),
                "horizon_hours": int(h),
                "target_ts": str(m["target_ts"]),
            }
            has_any = False
            for ci, pol in enumerate(pollutants):
                yt, yp = float(y_true[i, ci]), float(y_pred[i, ci])
                if np.isfinite(yt):
                    has_any = True
                entry[f"actual_{pol}"] = round(yt, 2) if np.isfinite(yt) else None
                entry[f"pred_{pol}"] = round(yp, 2) if np.isfinite(yp) else None
            if has_any:
                rows.append(entry)
    return rows


__all__ = [
    "build_lgbm_sample_actual_vs_predicted",
    "evaluate_lgbm_predictions",
    "evaluate_lgbm_rolling_origin",
    "extract_lgbm_baselines",
]
