"""Training pipeline for the 12 LightGBM regressors (4 pollutants x 24h/48h/72h)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.forecast_features import (
    LGBM_HORIZONS,
    PRIMARY_DRIVERS,
    ForecastPreprocessor,
)
from src.models.lgbm.evaluation import (
    build_lgbm_sample_actual_vs_predicted,
    evaluate_lgbm_predictions,
    evaluate_lgbm_rolling_origin,
)


@dataclass
class LightGBMTrainConfig:
    """Hyperparameters for the 12-model LightGBM multi-horizon suite."""

    horizons: tuple[int, ...] = LGBM_HORIZONS
    pollutants: tuple[str, ...] = PRIMARY_DRIVERS
    n_estimators: int = 800
    learning_rate: float = 0.04
    num_leaves: int = 31
    max_depth: int = 6
    min_child_samples: int = 60
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 5.0
    reg_alpha: float = 1.0
    early_stopping_rounds: int = 40
    train_quantiles: bool = True
    quantile_estimators: int = 300
    quantiles: tuple[float, float] = (0.1, 0.9)
    n_jobs: int = -1
    seed: int = 42
    version: str = "1.0.0"


def _prepare_matrix(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    if "station_idx" in out.columns:
        s = pd.to_numeric(out["station_idx"], errors="coerce")
        out["station_idx"] = s.where(s >= 0, np.nan).astype("category")
    for col in out.columns:
        if col != "station_idx":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    return out


def _feature_importance_top(model: lgb.LGBMRegressor, feature_names: list[str], top_k: int = 15) -> list[dict[str, Any]]:
    gain = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=float)
    split = np.asarray(model.booster_.feature_importance(importance_type="split"), dtype=int)
    total_gain = float(gain.sum()) or 1.0
    order = np.argsort(-gain)[:top_k]
    return [
        {
            "feature": feature_names[idx],
            "gain": round(float(gain[idx]), 2),
            "gain_share": round(float(gain[idx] / total_gain), 4),
            "splits": int(split[idx]),
        }
        for idx in order
    ]


def train_single_lgbm_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cfg: LightGBMTrainConfig,
    *,
    objective: str = "regression",
    alpha: float | None = None,
    n_estimators: int | None = None,
) -> lgb.LGBMRegressor:
    """Train one LightGBM regressor with validation early stopping."""
    tr_mask = np.isfinite(y_train.to_numpy(dtype=float))
    va_mask = np.isfinite(y_val.to_numpy(dtype=float))
    if not tr_mask.any() or not va_mask.any():
        raise ValueError("Need finite training and validation targets for LightGBM regressor")

    Xt = _prepare_matrix(X_train.loc[tr_mask])
    yt = y_train.loc[tr_mask].to_numpy(dtype=np.float32)
    Xv = _prepare_matrix(X_val.loc[va_mask])
    yv = y_val.loc[va_mask].to_numpy(dtype=np.float32)

    params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": n_estimators or cfg.n_estimators,
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "max_depth": cfg.max_depth,
        "min_child_samples": cfg.min_child_samples,
        "subsample": cfg.subsample,
        "subsample_freq": 1,
        "colsample_bytree": cfg.colsample_bytree,
        "reg_lambda": cfg.reg_lambda,
        "reg_alpha": cfg.reg_alpha,
        "n_jobs": cfg.n_jobs,
        "random_state": cfg.seed,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }
    if objective == "quantile" and alpha is not None:
        params["alpha"] = float(alpha)
        params["metric"] = "quantile"
    else:
        params["metric"] = "mae"

    model = lgb.LGBMRegressor(**params)
    model.fit(
        Xt,
        yt,
        eval_X=Xv,
        eval_y=yv,
        callbacks=[lgb.early_stopping(stopping_rounds=cfg.early_stopping_rounds, verbose=False)],
    )
    return model


def train_lgbm_suite(
    feat_df: pd.DataFrame,
    raw_targets_df: pd.DataFrame,
    preprocessor: ForecastPreprocessor,
    *,
    val_start: str | pd.Timestamp,
    test_start: str | pd.Timestamp,
    output_dir: str | Path,
    report_path: str | Path | None = None,
    config: LightGBMTrainConfig | None = None,
) -> dict[str, Any]:
    """Train 12 independent LightGBM regressors (4 pollutants x 24h/48h/72h) and evaluate."""
    cfg = config or LightGBMTrainConfig()
    val_ts = pd.Timestamp(val_start)
    test_ts = pd.Timestamp(test_start)

    ts_series = pd.to_datetime(feat_df["ts"])
    train_feat = feat_df[ts_series < val_ts].copy()
    val_feat = feat_df[(ts_series >= val_ts) & (ts_series < test_ts)].copy()
    test_feat = feat_df[ts_series >= test_ts].copy()

    train_ds = preprocessor.build_lgbm_datasets(
        train_feat, raw_targets_df, horizons=cfg.horizons, allowed_target_end=val_ts
    )
    val_ds = preprocessor.build_lgbm_datasets(
        val_feat, raw_targets_df, horizons=cfg.horizons, allowed_issue_start=val_ts, allowed_target_end=test_ts
    )
    test_ds = preprocessor.build_lgbm_datasets(
        test_feat, raw_targets_df, horizons=cfg.horizons, allowed_issue_start=test_ts
    )

    models: dict[str, lgb.LGBMRegressor] = {}
    quantile_models: dict[str, dict[str, lgb.LGBMRegressor]] = {}
    importance_report: dict[str, list[dict[str, Any]]] = {}
    best_iterations: dict[str, int] = {}

    val_preds_by_h: dict[int, np.ndarray] = {}
    test_preds_by_h: dict[int, np.ndarray] = {}

    feature_names: list[str] = []
    t0 = time.monotonic()

    for h in cfg.horizons:
        X_tr, y_tr, _ = train_ds[int(h)]
        X_va, y_va, _ = val_ds[int(h)]
        X_te, _, _ = test_ds[int(h)]
        if not feature_names:
            feature_names = list(X_tr.columns)

        X_va_prep = _prepare_matrix(X_va)
        X_te_prep = _prepare_matrix(X_te) if len(X_te) else None
        va_mat = np.zeros((len(X_va), len(cfg.pollutants)), dtype=np.float32)
        te_mat = np.zeros((len(X_te), len(cfg.pollutants)), dtype=np.float32)

        for ci, pol in enumerate(cfg.pollutants):
            key = f"{int(h)}h_{pol}"
            reg = train_single_lgbm_regressor(X_tr, y_tr[pol], X_va, y_va[pol], cfg)
            models[key] = reg
            best_iterations[key] = int(getattr(reg, "best_iteration_", None) or cfg.n_estimators)
            importance_report[key] = _feature_importance_top(reg, feature_names, top_k=15)

            va_mat[:, ci] = np.maximum(reg.predict(X_va_prep), 0.0)
            if X_te_prep is not None:
                te_mat[:, ci] = np.maximum(reg.predict(X_te_prep), 0.0)

            if cfg.train_quantiles:
                lo_q, hi_q = cfg.quantiles
                q_lo = train_single_lgbm_regressor(
                    X_tr, y_tr[pol], X_va, y_va[pol], cfg,
                    objective="quantile", alpha=lo_q, n_estimators=cfg.quantile_estimators,
                )
                q_hi = train_single_lgbm_regressor(
                    X_tr, y_tr[pol], X_va, y_va[pol], cfg,
                    objective="quantile", alpha=hi_q, n_estimators=cfg.quantile_estimators,
                )
                quantile_models[key] = {"lo": q_lo, "hi": q_hi}

            print(
                f"LightGBM trained {key}: train={len(X_tr):,}, val={len(X_va):,}, best_iter={best_iterations[key]}",
                flush=True,
            )

        val_preds_by_h[int(h)] = va_mat
        test_preds_by_h[int(h)] = te_mat

    elapsed_s = round(time.monotonic() - t0, 2)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preprocessor.save(out_dir)
    joblib.dump(models, out_dir / "lgbm_models.joblib")
    if quantile_models:
        joblib.dump(quantile_models, out_dir / "lgbm_quantiles.joblib")

    meta_payload = {
        "model_name": "LightGBMMultiHorizonSuite",
        "version": cfg.version,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "horizons": [int(h) for h in cfg.horizons],
        "pollutants": list(cfg.pollutants),
        "n_models": len(models),
        "has_quantile_intervals": bool(quantile_models),
        "quantiles": list(cfg.quantiles) if quantile_models else None,
        "feature_names": feature_names,
        "best_iterations": best_iterations,
        "training_seconds": elapsed_s,
        "training_config": asdict(cfg),
        "val_start": str(val_ts),
        "test_start": str(test_ts),
    }
    (out_dir / "model_config.json").write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "feature_importance.json").write_text(json.dumps(importance_report, indent=2) + "\n", encoding="utf-8")

    val_eval = evaluate_lgbm_predictions(feat_df, val_ds, val_preds_by_h, horizons=cfg.horizons, pollutants=cfg.pollutants)
    has_test = all(len(test_ds[int(h)][0]) > 0 for h in cfg.horizons)
    test_eval = (
        evaluate_lgbm_predictions(feat_df, test_ds, test_preds_by_h, horizons=cfg.horizons, pollutants=cfg.pollutants)
        if has_test
        else {}
    )
    rolling_24 = evaluate_lgbm_rolling_origin(test_ds, test_preds_by_h, horizon=24, n_splits=3, pollutants=cfg.pollutants) if has_test else []
    rolling_72 = evaluate_lgbm_rolling_origin(test_ds, test_preds_by_h, horizon=72, n_splits=3, pollutants=cfg.pollutants) if has_test and 72 in test_ds else []
    sample_rows = build_lgbm_sample_actual_vs_predicted(test_ds, test_preds_by_h, horizons=cfg.horizons, pollutants=cfg.pollutants) if has_test else []

    report = {
        "model": f"LightGBM-v{cfg.version}",
        "horizons_hours": [int(h) for h in cfg.horizons],
        "primary_targets": list(cfg.pollutants),
        "metadata": meta_payload,
        "validation": val_eval,
        "test": test_eval,
        "test_rolling_origin_24h": rolling_24,
        "test_rolling_origin_72h": rolling_72,
        "feature_importance_top15": importance_report,
        "test_sample_actual_vs_predicted": sample_rows,
    }
    if report_path is not None:
        rpath = Path(report_path)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


__all__ = [
    "LightGBMTrainConfig",
    "train_lgbm_suite",
    "train_single_lgbm_regressor",
]
