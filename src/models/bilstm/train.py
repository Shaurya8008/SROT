"""Training pipeline for the 1-6 hour Bidirectional LSTM forecaster."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.features.forecast_features import (
    BILSTM_HORIZONS,
    DEFAULT_LOOKBACK_HOURS,
    PRIMARY_DRIVERS,
    ForecastPreprocessor,
)
from src.models.bilstm.evaluation import (
    build_actual_vs_predicted_sample,
    evaluate_multihorizon_predictions,
    evaluate_rolling_origin,
    extract_baselines_for_windows,
)
from src.models.bilstm.model import BiLSTMConfig, BiLSTMForecasterNet

logger = logging.getLogger(__name__)


@dataclass
class BiLSTMTrainConfig:
    """Hyperparameters and training schedule for BiLSTM."""

    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-5
    batch_size: int = 1024
    max_epochs: int = 15
    patience: int = 4
    loss_type: str = "huber"  # "huber" or "mse"
    huber_delta: float = 1.0
    grad_clip: float = 1.0
    train_stride: int = 1
    seed: int = 42
    version: str = "1.0.0"


class StationWindowDataset(Dataset):
    """Memory-efficient sliding-window dataset backed by per-station arrays."""

    def __init__(
        self,
        feat_df: pd.DataFrame,
        raw_targets_df: pd.DataFrame,
        preprocessor: ForecastPreprocessor,
        *,
        allowed_issue_start: pd.Timestamp | None = None,
        allowed_target_end: pd.Timestamp | None = None,
        min_valid_targets: int = 1,
        stride: int = 1,
    ) -> None:
        self.lookback = preprocessor.lookback_hours
        self.horizon = max(preprocessor.bilstm_horizons)
        self.preprocessor = preprocessor

        merged = feat_df.merge(
            raw_targets_df[["station_id", "ts", *preprocessor.target_cols]],
            on=["station_id", "ts"],
            how="left",
            suffixes=("", "_tgt"),
        ).sort_values(["station_id", "ts"]).reset_index(drop=True)

        tgt_cols = [f"{c}_tgt" if f"{c}_tgt" in merged.columns else c for c in preprocessor.target_cols]
        X_all = preprocessor.transform_sequence_matrix(merged)
        y_raw_all = merged[tgt_cols].to_numpy(dtype=np.float32)

        self.station_x: list[np.ndarray] = []
        self.station_y_scaled: list[np.ndarray] = []
        self.station_y_raw: list[np.ndarray] = []
        self.station_mask: list[np.ndarray] = []
        self.indices: list[tuple[int, int]] = []
        meta_rows: list[dict[str, Any]] = []

        L, H = self.lookback, self.horizon
        for st_idx, (sid, g) in enumerate(merged.groupby("station_id", sort=True)):
            idx = g.index.to_numpy()
            x_st = X_all[idx]
            y_raw_st = y_raw_all[idx]
            mask_st = np.isfinite(y_raw_st)
            y_clean = np.where(mask_st, y_raw_st, 0.0)
            y_scaled_st = preprocessor.scale_targets(y_clean)

            self.station_x.append(np.ascontiguousarray(x_st, dtype=np.float32))
            self.station_y_scaled.append(np.ascontiguousarray(y_scaled_st, dtype=np.float32))
            self.station_y_raw.append(np.ascontiguousarray(y_raw_st, dtype=np.float32))
            self.station_mask.append(np.ascontiguousarray(mask_st, dtype=bool))

            if len(idx) < L + H:
                continue

            ts_arr = pd.to_datetime(g["ts"]).to_numpy()
            diffs = np.diff(ts_arr).astype("timedelta64[h]").astype(int)
            lat_val = float(g["lat"].iloc[0]) if "lat" in g.columns and pd.notna(g["lat"].iloc[0]) else np.nan
            lon_val = float(g["lon"].iloc[0]) if "lon" in g.columns and pd.notna(g["lon"].iloc[0]) else np.nan

            for end_pos in range(L - 1, len(idx) - H, max(1, int(stride))):
                start_pos = end_pos - L + 1
                fut_end = end_pos + H
                if not np.all(diffs[start_pos:fut_end] == 1):
                    continue
                issue_ts = pd.Timestamp(ts_arr[end_pos])
                target_end_ts = pd.Timestamp(ts_arr[fut_end])
                if allowed_issue_start is not None and issue_ts < pd.Timestamp(allowed_issue_start):
                    continue
                if allowed_target_end is not None and target_end_ts >= pd.Timestamp(allowed_target_end):
                    continue
                win_mask = mask_st[end_pos + 1 : end_pos + 1 + H]
                if int(win_mask.sum()) < min_valid_targets:
                    continue
                self.indices.append((st_idx, end_pos))
                meta_rows.append({
                    "station_id": str(sid),
                    "issue_ts": issue_ts,
                    "lat": lat_val,
                    "lon": lon_val,
                })

        self.meta = pd.DataFrame(meta_rows)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        st_idx, end_pos = self.indices[item]
        start_pos = end_pos - self.lookback + 1
        x = self.station_x[st_idx][start_pos : end_pos + 1]
        y = self.station_y_scaled[st_idx][end_pos + 1 : end_pos + 1 + self.horizon]
        m = self.station_mask[st_idx][end_pos + 1 : end_pos + 1 + self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)

    def all_raw_targets(self) -> np.ndarray:
        if not self.indices:
            return np.empty((0, self.horizon, len(self.preprocessor.target_cols)), dtype=np.float32)
        return np.stack([
            self.station_y_raw[st_idx][end_pos + 1 : end_pos + 1 + self.horizon]
            for st_idx, end_pos in self.indices
        ])


def _masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
    raw_loss = criterion(pred, target)
    mask_f = mask.to(raw_loss.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (raw_loss * mask_f).sum() / denom


def _predict_dataset(
    net: BiLSTMForecasterNet,
    dataset: StationWindowDataset,
    preprocessor: ForecastPreprocessor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if len(dataset) == 0:
        return np.empty((0, preprocessor.bilstm_horizons[-1], len(preprocessor.target_cols)), dtype=np.float32)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    net.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for bx, _, _ in loader:
            out = net(bx.to(device)).cpu().numpy()
            preds.append(preprocessor.inverse_scale_targets(out, clip_non_negative=True))
    return np.concatenate(preds, axis=0)


def train_bilstm(
    feat_df: pd.DataFrame,
    raw_targets_df: pd.DataFrame,
    preprocessor: ForecastPreprocessor,
    *,
    val_start: str | pd.Timestamp,
    test_start: str | pd.Timestamp,
    output_dir: str | Path,
    report_path: str | Path | None = None,
    config: BiLSTMTrainConfig | None = None,
) -> dict[str, Any]:
    """Train, early-stop, serialize, and evaluate the 1-6h PyTorch BiLSTM model."""
    cfg = config or BiLSTMTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ts = pd.Timestamp(val_start)
    test_ts = pd.Timestamp(test_start)
    L = preprocessor.lookback_hours
    pad = pd.Timedelta(hours=L + 2)

    # Slice inputs with lookback buffer so val/test windows can look back 48h without seeing future labels.
    ts_series = pd.to_datetime(feat_df["ts"])
    train_feat = feat_df[ts_series < val_ts].copy()
    val_feat = feat_df[(ts_series >= val_ts - pad) & (ts_series < test_ts)].copy()
    test_feat = feat_df[ts_series >= test_ts - pad].copy()

    train_ds = StationWindowDataset(
        train_feat,
        raw_targets_df,
        preprocessor,
        allowed_target_end=val_ts,
        min_valid_targets=1,
        stride=cfg.train_stride,
    )
    val_ds = StationWindowDataset(
        val_feat,
        raw_targets_df,
        preprocessor,
        allowed_issue_start=val_ts,
        allowed_target_end=test_ts,
        min_valid_targets=1,
    )
    test_ds = StationWindowDataset(
        test_feat,
        raw_targets_df,
        preprocessor,
        allowed_issue_start=test_ts,
        min_valid_targets=1,
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(f"Insufficient BiLSTM windows: train={len(train_ds)}, val={len(val_ds)}")

    arch = BiLSTMConfig(
        input_size=len(preprocessor.seq_feature_cols),
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        horizon=len(preprocessor.bilstm_horizons),
        num_targets=len(preprocessor.target_cols),
        lookback_hours=L,
    )
    net = BiLSTMForecasterNet(
        input_size=arch.input_size,
        hidden_size=arch.hidden_size,
        num_layers=arch.num_layers,
        dropout=arch.dropout,
        horizon=arch.horizon,
        num_targets=arch.num_targets,
    ).to(device)

    criterion = (
        nn.HuberLoss(delta=cfg.huber_delta, reduction="none")
        if cfg.loss_type == "huber"
        else nn.MSELoss(reduction="none")
    )
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    t0 = time.monotonic()
    for epoch in range(1, cfg.max_epochs + 1):
        net.train()
        train_loss_sum = 0.0
        train_batches = 0
        for bx, by, bm in train_loader:
            bx, by, bm = bx.to(device), by.to(device), bm.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = net(bx)
            loss = _masked_loss(pred, by, bm, criterion)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimizer.step()
            train_loss_sum += float(loss.item())
            train_batches += 1

        net.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for bx, by, bm in val_loader:
                bx, by, bm = bx.to(device), by.to(device), bm.to(device)
                val_loss_sum += float(_masked_loss(net(bx), by, bm, criterion).item())
                val_batches += 1

        train_loss = train_loss_sum / max(1, train_batches)
        val_loss = val_loss_sum / max(1, val_batches)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5), "lr": lr})
        print(f"BiLSTM epoch {epoch:02d}/{cfg.max_epochs}: train_loss={train_loss:.5f}, val_loss={val_loss:.5f}, lr={lr:.6f}", flush=True)

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_loss={best_val:.5f})", flush=True)
                break

    elapsed_s = round(time.monotonic() - t0, 2)
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    # Save weights, architecture config, training log, and matching preprocessor
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), out_dir / "weights.pt")
    preprocessor.save(out_dir)

    meta_payload = {
        "model_name": "BiLSTMForecasterNet",
        "version": cfg.version,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 5),
        "training_seconds": elapsed_s,
        "architecture": arch.to_dict(),
        "training_config": asdict(cfg),
        "val_start": str(val_ts),
        "test_start": str(test_ts),
    }
    (out_dir / "model_config.json").write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    # Evaluation on validation and held-out chronological test sets
    val_pred = _predict_dataset(net, val_ds, preprocessor, cfg.batch_size, device)
    val_true = val_ds.all_raw_targets()
    val_pers, val_seas = extract_baselines_for_windows(
        feat_df, val_ds.meta, horizons=BILSTM_HORIZONS, pollutants=PRIMARY_DRIVERS
    )
    val_eval = evaluate_multihorizon_predictions(
        val_true, val_pred, horizons=BILSTM_HORIZONS, pollutants=PRIMARY_DRIVERS,
        y_persistence=val_pers, y_seasonal_naive=val_seas,
    )

    test_eval: dict[str, Any] = {}
    rolling_eval: list[dict] = []
    sample_rows: list[dict] = []
    if len(test_ds) > 0:
        test_pred = _predict_dataset(net, test_ds, preprocessor, cfg.batch_size, device)
        test_true = test_ds.all_raw_targets()
        test_pers, test_seas = extract_baselines_for_windows(
            feat_df, test_ds.meta, horizons=BILSTM_HORIZONS, pollutants=PRIMARY_DRIVERS
        )
        test_eval = evaluate_multihorizon_predictions(
            test_true, test_pred, horizons=BILSTM_HORIZONS, pollutants=PRIMARY_DRIVERS,
            y_persistence=test_pers, y_seasonal_naive=test_seas,
        )
        rolling_eval = evaluate_rolling_origin(test_ds.meta, test_true, test_pred, n_splits=3)
        sample_rows = build_actual_vs_predicted_sample(test_ds.meta, test_true, test_pred)

    report = {
        "model": f"BiLSTM-v{cfg.version}",
        "horizons_hours": list(BILSTM_HORIZONS),
        "primary_targets": list(PRIMARY_DRIVERS),
        "lookback_hours": DEFAULT_LOOKBACK_HOURS,
        "metadata": meta_payload,
        "validation": val_eval,
        "test": test_eval,
        "test_rolling_origin_6h": rolling_eval,
        "test_sample_actual_vs_predicted": sample_rows,
    }
    if report_path is not None:
        rpath = Path(report_path)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


__all__ = ["BiLSTMTrainConfig", "StationWindowDataset", "train_bilstm"]
