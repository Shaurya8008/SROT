"""Inference utilities for the PyTorch BiLSTM 1-6h concentration forecaster."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.features.forecast_features import PRIMARY_DRIVERS, ForecastPreprocessor
from src.models.bilstm.model import BiLSTMConfig, BiLSTMForecasterNet


@dataclass
class BiLSTMBundle:
    """Loaded BiLSTM model, configuration, and matching preprocessor."""

    model: BiLSTMForecasterNet
    config: BiLSTMConfig
    preprocessor: ForecastPreprocessor
    version: str = "1.0.0"


def load_bilstm_bundle(model_dir: str | Path, preprocessor_dir: str | Path | None = None) -> BiLSTMBundle:
    """Load saved BiLSTM weights, architecture config, and preprocessor."""
    mdir = Path(model_dir)
    cfg_path = mdir / "model_config.json"
    weights_path = mdir / "weights.pt"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"BiLSTM artifacts not found in {mdir}")

    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = BiLSTMConfig.from_dict(meta["architecture"])
    net = BiLSTMForecasterNet(
        input_size=cfg.input_size,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        horizon=cfg.horizon,
        num_targets=cfg.num_targets,
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()

    pdir = Path(preprocessor_dir) if preprocessor_dir is not None else mdir
    if not (pdir / "preprocessor.joblib").is_file():
        raise FileNotFoundError(f"Preprocessor artifact not found in {pdir}")
    prep = ForecastPreprocessor.load(pdir)
    return BiLSTMBundle(model=net, config=cfg, preprocessor=prep, version=str(meta.get("version", "1.0.0")))


def predict_bilstm_batch(
    bundle: BiLSTMBundle,
    X_seq: np.ndarray,
    *,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predict non-negative concentrations of shape ``(N, 6, 4)`` in original units."""
    if len(X_seq) == 0:
        return np.empty((0, bundle.config.horizon, bundle.config.num_targets), dtype=np.float32)

    bundle.model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_seq), batch_size):
            batch_x = torch.from_numpy(np.ascontiguousarray(X_seq[start : start + batch_size], dtype=np.float32))
            scaled_pred = bundle.model(batch_x).cpu().numpy()
            raw_pred = bundle.preprocessor.inverse_scale_targets(scaled_pred, clip_non_negative=True)
            preds.append(raw_pred)
    return np.concatenate(preds, axis=0)


def predict_bilstm_station(
    bundle: BiLSTMBundle,
    recent_feat_df: pd.DataFrame,
    station_id: str,
    *,
    as_of: pd.Timestamp | None = None,
    stale_after_hours: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Predict 1-6h raw concentrations of PM2.5, PM10, NO2, and O3 for one station."""
    X_seq, _, quality = bundle.preprocessor.build_inference_inputs(
        recent_feat_df,
        station_id,
        as_of=as_of,
        stale_after_hours=stale_after_hours,
    )
    preds = predict_bilstm_batch(bundle, X_seq)[0]  # (6, 4)
    issue_ts = pd.Timestamp(quality["issue_ts"])

    rows = []
    for hi, h in enumerate(bundle.preprocessor.bilstm_horizons):
        row = {
            "station_id": str(station_id),
            "issue_ts": issue_ts,
            "horizon_hours": int(h),
            "target_ts": issue_ts + pd.Timedelta(hours=int(h)),
            "model": f"BiLSTM-v{bundle.version}",
        }
        for ci, pol in enumerate(PRIMARY_DRIVERS):
            row[pol] = round(float(max(preds[hi, ci], 0.0)), 3)
        rows.append(row)

    return pd.DataFrame(rows), quality


__all__ = [
    "BiLSTMBundle",
    "load_bilstm_bundle",
    "predict_bilstm_batch",
    "predict_bilstm_station",
]
