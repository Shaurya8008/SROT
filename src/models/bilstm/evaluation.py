"""Evaluation metrics, baselines, and rolling-origin backtesting for AQI forecasts."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.features.forecast_features import PRIMARY_DRIVERS


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    mape_min_true: float = 5.0,
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, R^2, and guarded MAPE over finite pairs."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(yt) & np.isfinite(yp)
    n = int(valid.sum())
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "mape": None, "mape_n": 0}

    yt_v = yt[valid]
    yp_v = yp[valid]
    err = yp_v - yt_v
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt_v - np.mean(yt_v)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None

    pos = np.abs(yt_v) >= mape_min_true
    mape_n = int(pos.sum())
    mape = float(np.mean(np.abs(err[pos]) / np.abs(yt_v[pos])) * 100.0) if mape_n > 0 else None
    return {
        "n": n,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4) if r2 is not None else None,
        "mape": round(mape, 2) if mape is not None else None,
        "mape_n": mape_n,
    }


def evaluate_multihorizon_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
    y_persistence: np.ndarray | None = None,
    y_seasonal_naive: np.ndarray | None = None,
) -> dict:
    """Evaluate ``(N, H, C)`` predictions overall, by horizon, and by pollutant."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")
    _, H, C = y_true.shape
    if len(horizons) != H or len(pollutants) != C:
        raise ValueError("horizons and pollutants lengths must match y_true dimensions")

    by_horizon: dict[str, dict] = {}
    for hi, h in enumerate(horizons):
        h_report: dict[str, dict] = {"overall": compute_regression_metrics(y_true[:, hi, :], y_pred[:, hi, :])}
        for ci, pol in enumerate(pollutants):
            entry = {"model": compute_regression_metrics(y_true[:, hi, ci], y_pred[:, hi, ci])}
            if y_persistence is not None:
                entry["persistence"] = compute_regression_metrics(y_true[:, hi, ci], y_persistence[:, hi, ci])
            if y_seasonal_naive is not None:
                entry["seasonal_naive"] = compute_regression_metrics(y_true[:, hi, ci], y_seasonal_naive[:, hi, ci])
            h_report[pol] = entry
        if y_persistence is not None:
            h_report["persistence_overall"] = compute_regression_metrics(y_true[:, hi, :], y_persistence[:, hi, :])
        if y_seasonal_naive is not None:
            h_report["seasonal_naive_overall"] = compute_regression_metrics(y_true[:, hi, :], y_seasonal_naive[:, hi, :])
        by_horizon[f"{h}h"] = h_report

    by_pollutant: dict[str, dict] = {}
    for ci, pol in enumerate(pollutants):
        entry = {"model": compute_regression_metrics(y_true[:, :, ci], y_pred[:, :, ci])}
        if y_persistence is not None:
            entry["persistence"] = compute_regression_metrics(y_true[:, :, ci], y_persistence[:, :, ci])
        if y_seasonal_naive is not None:
            entry["seasonal_naive"] = compute_regression_metrics(y_true[:, :, ci], y_seasonal_naive[:, :, ci])
        by_pollutant[pol] = entry

    return {
        "overall": compute_regression_metrics(y_true, y_pred),
        "persistence_overall": compute_regression_metrics(y_true, y_persistence) if y_persistence is not None else None,
        "seasonal_naive_overall": compute_regression_metrics(y_true, y_seasonal_naive) if y_seasonal_naive is not None else None,
        "by_horizon": by_horizon,
        "by_pollutant": by_pollutant,
    }


def extract_baselines_for_windows(
    feat_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal Persistence (at t0) and Seasonal-Naive (t0 + h - 24h) baselines.

    Returns ``(persistence, seasonal_naive)`` each of shape ``(len(meta_df), len(horizons), len(pollutants))``.
    """
    base = feat_df[["station_id", "ts", *pollutants]].copy()
    base["ts"] = pd.to_datetime(base["ts"])
    base["station_id"] = base["station_id"].astype(str)
    lookup = base.set_index(["station_id", "ts"])

    issue_keys = list(zip(meta_df["station_id"].astype(str), pd.to_datetime(meta_df["issue_ts"])))
    t0_vals = lookup.reindex(issue_keys)[list(pollutants)].to_numpy(dtype=float)

    N = len(meta_df)
    H = len(horizons)
    C = len(pollutants)
    persistence = np.repeat(t0_vals[:, None, :], H, axis=1)
    seasonal_naive = np.full((N, H, C), np.nan, dtype=float)

    issue_ts = pd.to_datetime(meta_df["issue_ts"])
    sids = meta_df["station_id"].astype(str)
    for hi, h in enumerate(horizons):
        lag_ts = issue_ts + pd.Timedelta(hours=int(h) - 24)
        keys = list(zip(sids, lag_ts))
        seasonal_naive[:, hi, :] = lookup.reindex(keys)[list(pollutants)].to_numpy(dtype=float)

    return persistence, seasonal_naive


def rolling_origin_splits(
    timestamps: pd.Series | np.ndarray,
    *,
    n_splits: int = 3,
    eval_hours: int = 24 * 14,
    min_train_hours: int = 24 * 30,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Generate chronological expanding-window ``(cutoff_ts, eval_end_ts)`` origins."""
    ts = np.sort(pd.to_datetime(timestamps).unique())
    if len(ts) < min_train_hours + eval_hours:
        raise ValueError("Not enough timestamps for rolling-origin evaluation")
    total_eval = n_splits * eval_hours
    start_idx = max(min_train_hours, len(ts) - total_eval)
    splits: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for k in range(n_splits):
        origin_idx = start_idx + k * eval_hours
        end_idx = min(len(ts) - 1, origin_idx + eval_hours)
        if origin_idx >= len(ts) - 1:
            break
        splits.append((pd.Timestamp(ts[origin_idx]), pd.Timestamp(ts[end_idx])))
    return splits


def build_actual_vs_predicted_sample(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
    max_rows: int = 200,
) -> list[dict]:
    """Build a compact JSON-serializable sample of actual vs predicted concentrations."""
    if len(meta_df) == 0:
        return []
    step = max(1, len(meta_df) // max_rows)
    rows: list[dict] = []
    last_hi = len(horizons) - 1
    h = horizons[last_hi]
    for i in range(0, len(meta_df), step):
        row_meta = meta_df.iloc[i]
        entry: dict = {
            "station_id": str(row_meta["station_id"]),
            "issue_ts": str(row_meta["issue_ts"]),
            "horizon_hours": int(h),
            "target_ts": str(pd.Timestamp(row_meta["issue_ts"]) + pd.Timedelta(hours=int(h))),
        }
        has_any = False
        for ci, pol in enumerate(pollutants):
            yt = float(y_true[i, last_hi, ci])
            yp = float(y_pred[i, last_hi, ci])
            if np.isfinite(yt):
                has_any = True
            entry[f"actual_{pol}"] = round(yt, 2) if np.isfinite(yt) else None
            entry[f"pred_{pol}"] = round(yp, 2) if np.isfinite(yp) else None
        if has_any:
            rows.append(entry)
        if len(rows) >= max_rows:
            break
    return rows


def evaluate_rolling_origin(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    origins: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
    n_splits: int = 3,
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    score_fn: Callable[[np.ndarray, np.ndarray], dict] = compute_regression_metrics,
) -> list[dict]:
    """Score predictions across contiguous chronological rolling-origin windows."""
    if len(meta_df) == 0:
        return []
    issue_ts = pd.to_datetime(meta_df["issue_ts"])
    if origins is None:
        unique_ts = np.sort(issue_ts.unique())
        chunk = max(1, len(unique_ts) // n_splits)
        origins = []
        for k in range(n_splits):
            s = pd.Timestamp(unique_ts[k * chunk])
            e = pd.Timestamp(unique_ts[min(len(unique_ts) - 1, (k + 1) * chunk - 1)])
            origins.append((s, e))

    results: list[dict] = []
    for idx, (start_ts, end_ts) in enumerate(origins, start=1):
        sel = ((issue_ts >= start_ts) & (issue_ts <= end_ts)).to_numpy()
        if not sel.any():
            continue
        per_pol = {
            pol: score_fn(y_true[sel, -1, ci], y_pred[sel, -1, ci])
            for ci, pol in enumerate(pollutants)
        }
        results.append({
            "fold": idx,
            "start_ts": str(start_ts),
            "end_ts": str(end_ts),
            "n_windows": int(sel.sum()),
            "horizon_hours": int(horizons[-1]),
            "overall": score_fn(y_true[sel], y_pred[sel]),
            "by_pollutant": per_pol,
        })
    return results


__all__ = [
    "build_actual_vs_predicted_sample",
    "compute_regression_metrics",
    "evaluate_multihorizon_predictions",
    "evaluate_rolling_origin",
    "extract_baselines_for_windows",
    "rolling_origin_splits",
]
