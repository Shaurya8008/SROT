"""Phase 5/7: spatially blocked cross-validation.

Plain random splits leak spatial autocorrelation. We provide leave-one-station-out
and leave-one-region-out splits keyed by a grouping column (station_id or region).
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def leave_one_group_out(df: pd.DataFrame, group_col: str) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, object]]:
    """Yield (train, test, group_value) for each unique value of group_col."""
    for g in df[group_col].dropna().unique():
        test = df[df[group_col] == g]
        train = df[df[group_col] != g]
        yield train, test, g


def blocked_cv_scores(
    df: pd.DataFrame,
    group_col: str,
    fit_fn,
    predict_fn,
    target_col: str = "pm25",
    metric_fn=None,
) -> pd.DataFrame:
    """Run blocked CV and return per-fold metrics.

    fit_fn(train_df) -> model
    predict_fn(model, test_df) -> array of predictions
    metric_fn(y_true, y_pred) -> dict of metrics (default: rmse, mae)
    """
    if metric_fn is None:
        def metric_fn(yt, yp):
            err = np.asarray(yp, float) - np.asarray(yt, float)
            return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err)))}

    rows = []
    for train, test, g in leave_one_group_out(df, group_col):
        if len(train) == 0 or len(test) == 0:
            continue
        model = fit_fn(train)
        pred = predict_fn(model, test)
        m = metric_fn(test[target_col].to_numpy(), pred)
        m["group"] = g
        m["n_test"] = len(test)
        rows.append(m)
    return pd.DataFrame(rows)


def summarize_cv(folds: pd.DataFrame) -> dict:
    out = {}
    for col in folds.columns:
        if col in ("group",):
            continue
        if pd.api.types.is_numeric_dtype(folds[col]):
            out[f"{col}_mean"] = float(folds[col].mean())
            out[f"{col}_std"] = float(folds[col].std(ddof=0))
    return out


__all__ = ["blocked_cv_scores", "leave_one_group_out", "summarize_cv"]
