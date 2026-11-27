"""Phase 5: Model A — PM2.5 per ward (LightGBM), with blocked CV + quantile ranges.

LightGBM is an optional dependency (pip install -e ".[ml]"). If unavailable, the
module still imports and exposes a clear error when training is attempted.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb  # type: ignore
    _HAS_LGB = True
except Exception:  # noqa: BLE001  # pragma: no cover - environment dependent
    lgb = None
    _HAS_LGB = False

DEFAULT_FEATURES = [
    "hour", "weekday", "month", "festival_flag",
    "road_len_km_total", "road_density_km_per_km2",
    "dist_industrial_km", "n_construction",
    "upwind_fire_50km", "upwind_fire_100km", "upwind_fire_200km", "upwind_frp_sum_200km",
]


def _available_features(df: pd.DataFrame, requested: list[str]) -> list[str]:
    return [c for c in requested if c in df.columns]


def train_model_a(
    train_df: pd.DataFrame,
    target_col: str = "pm25",
    feature_cols: list[str] | None = None,
    params: dict | None = None,
    seed: int = 42,
) -> Any:
    if not _HAS_LGB:
        raise RuntimeError("lightgbm is not installed. pip install -e '.[ml]'")
    feats = _available_features(train_df, feature_cols or DEFAULT_FEATURES)
    if not feats:
        raise ValueError("no usable feature columns found")
    X = train_df[feats].fillna(0.0)
    y = train_df[target_col].astype(float)
    base_params = {"objective": "regression", "metric": "rmse", "learning_rate": 0.05,
                       "num_leaves": 31, "min_data_in_leaf": 20, "seed": seed, "verbose": -1}
    if params:
        base_params.update(params)
    dtrain = lgb.Dataset(X, label=y)
    model = lgb.train(base_params, dtrain, num_boost_round=300)
    model.feature_names_ = feats
    return model


def predict_model_a(model: Any, df: pd.DataFrame) -> np.ndarray:
    feats = getattr(model, "feature_names_", None) or _available_features(df, DEFAULT_FEATURES)
    X = df[feats].fillna(0.0) if all(c in df.columns for c in feats) else df.reindex(columns=feats).fillna(0.0)
    return np.asarray(model.predict(X), dtype=float)


def train_quantile_model_a(
    train_df: pd.DataFrame,
    alpha: float,
    target_col: str = "pm25",
    feature_cols: list[str] | None = None,
    seed: int = 42,
    params: dict | None = None,
) -> Any:
    """Train a quantile (lo/hi) model for the given alpha."""
    if not _HAS_LGB:
        raise RuntimeError("lightgbm is not installed. pip install -e '.[ml]'")
    feats = _available_features(train_df, feature_cols or DEFAULT_FEATURES)
    X = train_df[feats].fillna(0.0)
    y = train_df[target_col].astype(float)
    quantile_params = {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 20,
                       "seed": seed, "verbose": -1, **(params or {})}
    quantile_params.update(objective="quantile", alpha=alpha, metric="quantile")
    dtrain = lgb.Dataset(X, label=y)
    model = lgb.train(quantile_params, dtrain, num_boost_round=300)
    model.feature_names_ = feats
    return model


__all__ = ["DEFAULT_FEATURES", "_HAS_LGB", "predict_model_a", "train_model_a", "train_quantile_model_a"]
