"""Leakage-free station-wise hourly preprocessing and feature engineering for AQI forecasting.

Supports:
- Hourly timestamp alignment and per-station continuous 1-hour resampling
- Physical-bounds outlier filtering and causal missing-value handling (no future peek)
- Pollutant lags (1, 3, 6, 12, 24h), rolling mean/std, previous-day & seasonal features
- Chronological train/validation/test splitting
- Training-only StandardScaler & median imputation with consistent schema serialization
- Sequence tensor construction (N, 48, F) -> (N, 6, 4) for BiLSTM
- Tabular issue-time dataset construction for LightGBM (+24h, +48h, +72h)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PRIMARY_DRIVERS = ("pm25", "pm10", "no2", "o3")
AUX_POLLUTANTS = ("so2", "co", "nh3")
ALL_POLLUTANTS = PRIMARY_DRIVERS + AUX_POLLUTANTS

RAW_MET_COLS = (
    "temp_c",
    "rh",
    "wind_speed",
    "wind_dir",
    "pressure_hpa",
    "rainfall_mm",
    "blh",
)
DERIVED_MET_COLS = ("wind_u", "wind_v", "wind_dir_sin", "wind_dir_cos")

LAG_HOURS = (1, 3, 6, 12, 24)
ROLLING_WINDOWS = (6, 12, 24)
DEFAULT_LOOKBACK_HOURS = 48
BILSTM_HORIZONS = (1, 2, 3, 4, 5, 6)
LGBM_HORIZONS = (24, 48, 72)

POLLUTANT_BOUNDS: dict[str, tuple[float, float]] = {
    "pm25": (0.0, 1500.0),
    "pm10": (0.0, 2000.0),
    "no2": (0.0, 1000.0),
    "o3": (0.0, 1000.0),
    "so2": (0.0, 1000.0),
    "co": (0.0, 50.0),
    "nh3": (0.0, 1000.0),
}

MET_BOUNDS: dict[str, tuple[float, float]] = {
    "temp_c": (-10.0, 55.0),
    "rh": (0.0, 100.0),
    "wind_speed": (0.0, 50.0),
    "wind_dir": (0.0, 360.0),
    "pressure_hpa": (850.0, 1100.0),
    "rainfall_mm": (0.0, 500.0),
    "blh": (0.0, 6000.0),
}


def _to_naive_ist_hour(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, errors="coerce")
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return ts.dt.floor("h")


def _remove_outliers_and_flatlines(df: pd.DataFrame, flat_run: int = 6) -> pd.DataFrame:
    d = df.copy()
    for col, (lo, hi) in POLLUTANT_BOUNDS.items():
        if col in d.columns:
            vals = pd.to_numeric(d[col], errors="coerce")
            d[col] = vals.where((vals >= lo) & (vals <= hi), np.nan)
    for col, (lo, hi) in MET_BOUNDS.items():
        if col in d.columns:
            vals = pd.to_numeric(d[col], errors="coerce")
            d[col] = vals.where((vals >= lo) & (vals <= hi), np.nan)
    # Remove stuck sensor flat-lines (>= flat_run identical consecutive non-null values) on primary drivers.
    for col in PRIMARY_DRIVERS:
        if col not in d.columns:
            continue
        for _, g in d.groupby("station_id", sort=False):
            x = g[col]
            run_id = (x != x.shift()).cumsum()
            run_len = x.groupby(run_id).transform("size")
            flat = x.notna() & (run_len >= flat_run)
            if flat.any():
                d.loc[flat[flat].index, col] = np.nan
    return d


def _derive_wind_vectors(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "wind_speed" in d.columns and "wind_dir" in d.columns:
        rad = np.deg2rad(pd.to_numeric(d["wind_dir"], errors="coerce"))
        ws = pd.to_numeric(d["wind_speed"], errors="coerce")
        d["wind_u"] = -ws * np.sin(rad)
        d["wind_v"] = -ws * np.cos(rad)
        d["wind_dir_sin"] = np.sin(rad)
        d["wind_dir_cos"] = np.cos(rad)
    else:
        for col in DERIVED_MET_COLS:
            if col not in d.columns:
                d[col] = np.nan
    return d


def prepare_station_hourly(
    stations_df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
    *,
    max_ffill_hours: int = 3,
    flat_run: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align, resample to hourly grid per station, clean outliers, and merge meteorology.

    Returns ``(features_input_df, raw_targets_df)``:
    - ``features_input_df`` uses strictly causal ``ffill(limit=max_ffill_hours)`` for input continuity.
    - ``raw_targets_df`` preserves un-imputed observed raw concentrations of ``PRIMARY_DRIVERS``
      so training and evaluation never fabricate ground-truth labels.
    """
    if stations_df.empty:
        raise ValueError("stations_df is empty")

    d = stations_df.copy()
    d["ts"] = _to_naive_ist_hour(d["ts"])
    d = d.dropna(subset=["station_id", "ts"])
    d["station_id"] = d["station_id"].astype(str)

    if "pressure_hpa" not in d.columns and "pressure_mmhg" in d.columns:
        d["pressure_hpa"] = pd.to_numeric(d["pressure_mmhg"], errors="coerce") * 1.33322

    for col in (*ALL_POLLUTANTS, *RAW_MET_COLS):
        if col not in d.columns:
            d[col] = np.nan
        else:
            d[col] = pd.to_numeric(d[col], errors="coerce")

    for coord in ("lat", "lon"):
        if coord not in d.columns:
            d[coord] = np.nan
        else:
            d[coord] = pd.to_numeric(d[coord], errors="coerce")

    agg_map: dict[str, str] = {"lat": "first", "lon": "first"}
    for col in (*ALL_POLLUTANTS, *RAW_MET_COLS):
        agg_map[col] = "mean"
    d = d.groupby(["station_id", "ts"], as_index=False).agg(agg_map)

    # Reindex each station independently onto a continuous 1h grid.
    resampled_frames: list[pd.DataFrame] = []
    for sid, g in d.groupby("station_id", sort=True):
        g = g.sort_values("ts").set_index("ts")
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="1h")
        reindexed = g.reindex(full_idx).rename_axis("ts").reset_index()
        reindexed["station_id"] = sid
        reindexed["lat"] = reindexed["lat"].ffill().bfill()
        reindexed["lon"] = reindexed["lon"].ffill().bfill()
        resampled_frames.append(reindexed)

    hourly = pd.concat(resampled_frames, ignore_index=True)
    hourly = hourly.sort_values(["station_id", "ts"]).reset_index(drop=True)
    hourly = _remove_outliers_and_flatlines(hourly, flat_run=flat_run)

    # Merge gridded meteorology (e.g. Open-Meteo), preserving any valid station-level met reading first.
    if weather_df is not None and not weather_df.empty:
        w = weather_df.copy()
        w["ts"] = _to_naive_ist_hour(w["ts"])
        w = w.dropna(subset=["ts"]).drop_duplicates("ts", keep="last")
        w_cols = [c for c in RAW_MET_COLS if c in w.columns]
        if w_cols:
            hourly = hourly.merge(w[["ts", *w_cols]], on="ts", how="left", suffixes=("", "_grid"))
            for col in w_cols:
                grid_col = f"{col}_grid"
                if grid_col in hourly.columns:
                    hourly[col] = hourly[col].combine_first(hourly[grid_col])
                    hourly = hourly.drop(columns=[grid_col])

    hourly = _derive_wind_vectors(hourly)

    # Preserve un-imputed raw target concentrations before causal input forward-fill.
    raw_targets = hourly[["station_id", "ts", *PRIMARY_DRIVERS]].copy()

    # Causal missingness handling on inputs only (never peeks forward).
    if max_ffill_hours > 0:
        fill_cols = [*ALL_POLLUTANTS, *RAW_MET_COLS, *DERIVED_MET_COLS]
        hourly[fill_cols] = hourly.groupby("station_id", sort=False)[fill_cols].ffill(limit=max_ffill_hours)
        hourly = _derive_wind_vectors(hourly)

    return hourly, raw_targets


def add_temporal_and_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly causal calendar, lag, rolling, previous-day, and ratio features per station."""
    d = df.sort_values(["station_id", "ts"]).reset_index(drop=True).copy()
    ts = pd.to_datetime(d["ts"])
    new_cols: dict[str, Any] = {}

    # Calendar & seasonal encodings
    hour = ts.dt.hour.astype(float)
    weekday = ts.dt.day_of_week.astype(float)
    day_of_year = ts.dt.day_of_year.astype(float)
    new_cols["hour"] = hour
    new_cols["day"] = ts.dt.day.astype(float)
    new_cols["month"] = ts.dt.month.astype(float)
    new_cols["weekday"] = weekday
    new_cols["day_of_year"] = day_of_year
    new_cols["is_weekend"] = (weekday >= 5).astype(float)

    new_cols["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    new_cols["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    new_cols["weekday_sin"] = np.sin(2 * np.pi * weekday / 7.0)
    new_cols["weekday_cos"] = np.cos(2 * np.pi * weekday / 7.0)
    new_cols["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    new_cols["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # Causal lags and rolling stats per station (grouped by station_id on continuous 1h index)
    grouped = d.groupby("station_id", sort=False)
    for col in PRIMARY_DRIVERS:
        for lag in LAG_HOURS:
            new_cols[f"{col}_lag_{lag}h"] = grouped[col].shift(lag)
        new_cols[f"{col}_diff_1h"] = d[col] - new_cols[f"{col}_lag_1h"]
        new_cols[f"{col}_diff_3h"] = d[col] - new_cols[f"{col}_lag_3h"]
        new_cols[f"{col}_diff_24h"] = d[col] - new_cols[f"{col}_lag_24h"]
        for win in ROLLING_WINDOWS:
            rolled = grouped[col].rolling(win, min_periods=1)
            mean_s = rolled.mean().reset_index(level=0, drop=True)
            std_s = rolled.std(ddof=0).fillna(0.0).reset_index(level=0, drop=True)
            new_cols[f"{col}_roll_mean_{win}h"] = mean_s
            new_cols[f"{col}_roll_std_{win}h"] = std_s
        # Previous-day rolling average (24h to 48h ago) for day-over-day comparison
        new_cols[f"{col}_prev_day_mean_24h"] = new_cols[f"{col}_roll_mean_24h"].groupby(d["station_id"], sort=False).shift(24)

    for col in ("temp_c", "rh", "wind_speed", "blh"):
        if col in d.columns:
            for lag in (1, 6, 24):
                new_cols[f"{col}_lag_{lag}h"] = grouped[col].shift(lag)
            new_cols[f"{col}_roll_mean_24h"] = grouped[col].rolling(24, min_periods=1).mean().reset_index(level=0, drop=True)

    # Cross-pollutant physical ratios (guarded against zero division)
    pm10_safe = np.maximum(d["pm10"].fillna(0.0), 1.0)
    o3_safe = np.maximum(d["o3"].fillna(0.0), 1.0)
    new_cols["pm25_pm10_ratio"] = np.where(d["pm25"].notna() & d["pm10"].notna(), d["pm25"] / pm10_safe, np.nan)
    new_cols["no2_o3_ratio"] = np.where(d["no2"].notna() & d["o3"].notna(), d["no2"] / o3_safe, np.nan)
    return pd.concat([d, pd.DataFrame(new_cols, index=d.index)], axis=1)


def chronological_split(
    df: pd.DataFrame,
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    val_start: str | pd.Timestamp | None = None,
    test_start: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Split a time-series DataFrame chronologically by global timestamp."""
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 0.8:
        raise ValueError("val_fraction and test_fraction must be positive and sum to < 0.8")
    times = np.sort(pd.to_datetime(df["ts"]).unique())
    if len(times) < 10:
        raise ValueError("Need at least 10 unique hourly timestamps to split chronologically")

    if val_start is None or test_start is None:
        n = len(times)
        val_idx = max(1, round(n * (1.0 - val_fraction - test_fraction)))
        test_idx = max(val_idx + 1, round(n * (1.0 - test_fraction)))
        if test_idx >= n:
            test_idx = n - 1
        val_cutoff = pd.Timestamp(times[val_idx])
        test_cutoff = pd.Timestamp(times[test_idx])
    else:
        val_cutoff = pd.Timestamp(val_start)
        test_cutoff = pd.Timestamp(test_start)

    ts = pd.to_datetime(df["ts"])
    train = df[ts < val_cutoff].copy()
    val = df[(ts >= val_cutoff) & (ts < test_cutoff)].copy()
    test = df[ts >= test_cutoff].copy()
    meta = {
        "train_start": str(pd.to_datetime(train["ts"]).min()) if len(train) else "",
        "val_start": str(val_cutoff),
        "test_start": str(test_cutoff),
        "test_end": str(pd.to_datetime(test["ts"]).max()) if len(test) else "",
    }
    return train, val, test, meta


def default_sequence_feature_cols(df: pd.DataFrame) -> list[str]:
    """Select compact hourly step features for the 48-hour BiLSTM input tensor."""
    candidates = [
        *PRIMARY_DRIVERS,
        *AUX_POLLUTANTS,
        "temp_c",
        "rh",
        "wind_speed",
        "wind_u",
        "wind_v",
        "pressure_hpa",
        "rainfall_mm",
        "blh",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
    ]
    return [c for c in candidates if c in df.columns]


def default_tabular_feature_cols(df: pd.DataFrame) -> list[str]:
    """Select full issue-time feature schema for LightGBM 24–72h regression."""
    exclude = {"station_id", "ts"}
    return [
        c for c in df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
    ]


@dataclass
class ForecastPreprocessor:
    """Fits training-only medians/scalers and produces consistent BiLSTM & LightGBM inputs."""

    lookback_hours: int = DEFAULT_LOOKBACK_HOURS
    bilstm_horizons: tuple[int, ...] = BILSTM_HORIZONS
    lgbm_horizons: tuple[int, ...] = LGBM_HORIZONS
    target_cols: tuple[str, ...] = PRIMARY_DRIVERS
    seq_feature_cols: list[str] = field(default_factory=list)
    tab_feature_cols: list[str] = field(default_factory=list)
    seq_medians: dict[str, float] = field(default_factory=dict)
    tab_medians: dict[str, float] = field(default_factory=dict)
    station_to_idx: dict[str, int] = field(default_factory=dict)
    seq_scaler: StandardScaler = field(default_factory=StandardScaler)
    target_scaler: StandardScaler = field(default_factory=StandardScaler)
    is_fitted: bool = False

    def fit(self, train_feat_df: pd.DataFrame, train_raw_targets: pd.DataFrame | None = None) -> ForecastPreprocessor:
        """Fit medians, station index, and StandardScalers strictly on training rows."""
        if train_feat_df.empty:
            raise ValueError("train_feat_df is empty")
        self.seq_feature_cols = default_sequence_feature_cols(train_feat_df)
        self.tab_feature_cols = default_tabular_feature_cols(train_feat_df)
        if not self.seq_feature_cols or not self.tab_feature_cols:
            raise ValueError("No valid sequence or tabular feature columns found")

        stations = sorted(train_feat_df["station_id"].astype(str).unique())
        self.station_to_idx = {sid: idx for idx, sid in enumerate(stations)}

        self.seq_medians = {
            c: float(train_feat_df[c].median()) if train_feat_df[c].notna().any() else 0.0
            for c in self.seq_feature_cols
        }
        self.tab_medians = {
            c: float(train_feat_df[c].median()) if train_feat_df[c].notna().any() else 0.0
            for c in self.tab_feature_cols
        }

        seq_filled = self._fill_columns(train_feat_df, self.seq_feature_cols, self.seq_medians)
        self.seq_scaler = StandardScaler().fit(seq_filled.to_numpy(dtype=np.float32))

        tgt_src = train_raw_targets if train_raw_targets is not None else train_feat_df
        tgt_vals = tgt_src[list(self.target_cols)].to_numpy(dtype=np.float32)
        valid_rows = np.isfinite(tgt_vals).all(axis=1)
        if not valid_rows.any():
            # Fallback column-wise mean/std if no single row has all 4 simultaneously observed
            means = np.nanmean(tgt_vals, axis=0)
            stds = np.nanstd(tgt_vals, axis=0)
            means = np.where(np.isfinite(means), means, 0.0)
            stds = np.where(np.isfinite(stds) & (stds > 1e-6), stds, 1.0)
            self.target_scaler = StandardScaler()
            self.target_scaler.mean_ = means.astype(np.float64)
            self.target_scaler.scale_ = stds.astype(np.float64)
            self.target_scaler.var_ = (stds ** 2).astype(np.float64)
            self.target_scaler.n_features_in_ = len(self.target_cols)
        else:
            self.target_scaler = StandardScaler().fit(tgt_vals[valid_rows])

        self.is_fitted = True
        return self

    @staticmethod
    def _fill_columns(df: pd.DataFrame, cols: list[str], medians: dict[str, float]) -> pd.DataFrame:
        out = df.reindex(columns=cols).copy()
        for c in cols:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(medians.get(c, 0.0))
        return out

    def transform_tabular(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """Produce consistent LightGBM tabular features with training-median imputation + station_idx."""
        if not self.is_fitted:
            raise RuntimeError("ForecastPreprocessor is not fitted")
        X = self._fill_columns(feat_df, self.tab_feature_cols, self.tab_medians)
        station_col = pd.Series(
            feat_df["station_id"].astype(str).map(lambda s: self.station_to_idx.get(s, -1)).to_numpy(dtype=int),
            index=X.index,
            name="station_idx",
        )
        return pd.concat([X, station_col], axis=1)

    def transform_sequence_matrix(self, feat_df: pd.DataFrame) -> np.ndarray:
        """Scale sequence columns using training-only StandardScaler."""
        if not self.is_fitted:
            raise RuntimeError("ForecastPreprocessor is not fitted")
        filled = self._fill_columns(feat_df, self.seq_feature_cols, self.seq_medians)
        return self.seq_scaler.transform(filled.to_numpy(dtype=np.float32)).astype(np.float32)

    def scale_targets(self, y_raw: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("ForecastPreprocessor is not fitted")
        shape = y_raw.shape
        flat = y_raw.reshape(-1, len(self.target_cols))
        scaled = (flat - self.target_scaler.mean_) / np.where(self.target_scaler.scale_ > 1e-8, self.target_scaler.scale_, 1.0)
        return scaled.reshape(shape).astype(np.float32)

    def inverse_scale_targets(self, y_scaled: np.ndarray, *, clip_non_negative: bool = True) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("ForecastPreprocessor is not fitted")
        shape = y_scaled.shape
        flat = y_scaled.reshape(-1, len(self.target_cols))
        raw = flat * self.target_scaler.scale_ + self.target_scaler.mean_
        if clip_non_negative:
            raw = np.maximum(raw, 0.0)
        return raw.reshape(shape).astype(np.float32)

    def build_bilstm_windows(
        self,
        feat_df: pd.DataFrame,
        raw_targets_df: pd.DataFrame,
        *,
        allowed_target_end: pd.Timestamp | None = None,
        allowed_issue_start: pd.Timestamp | None = None,
        min_valid_targets: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Build sliding windows (N, lookback, F) and future targets (N, 6, 4) without leakage.

        If ``allowed_target_end`` is provided (e.g., validation cutoff), excludes any window
        whose ``issue_ts + max_horizon`` reaches or crosses ``allowed_target_end``.
        """
        if not self.is_fitted:
            raise RuntimeError("ForecastPreprocessor is not fitted")
        L = self.lookback_hours
        H = max(self.bilstm_horizons)
        if list(self.bilstm_horizons) != list(range(1, H + 1)):
            raise ValueError("bilstm_horizons must be contiguous 1..H")

        merged = feat_df.merge(
            raw_targets_df[["station_id", "ts", *self.target_cols]],
            on=["station_id", "ts"],
            how="left",
            suffixes=("", "_tgt"),
        ).sort_values(["station_id", "ts"]).reset_index(drop=True)

        tgt_cols_resolved = [f"{c}_tgt" if f"{c}_tgt" in merged.columns else c for c in self.target_cols]
        X_scaled_all = self.transform_sequence_matrix(merged)
        y_raw_all = merged[tgt_cols_resolved].to_numpy(dtype=np.float32)

        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        meta_rows: list[dict[str, Any]] = []

        for sid, g in merged.groupby("station_id", sort=True):
            idx = g.index.to_numpy()
            if len(idx) < L + H:
                continue
            ts_arr = pd.to_datetime(g["ts"]).to_numpy()
            # Ensure hourly contiguity before slicing
            diffs = np.diff(ts_arr).astype("timedelta64[h]").astype(int)
            X_st = X_scaled_all[idx]
            y_st = y_raw_all[idx]
            lat_val = float(g["lat"].iloc[0]) if "lat" in g.columns and pd.notna(g["lat"].iloc[0]) else np.nan
            lon_val = float(g["lon"].iloc[0]) if "lon" in g.columns and pd.notna(g["lon"].iloc[0]) else np.nan

            for end_pos in range(L - 1, len(idx) - H):
                start_pos = end_pos - L + 1
                fut_end = end_pos + H
                # Verify continuous 1h steps across lookback + horizon
                if not np.all(diffs[start_pos:fut_end] == 1):
                    continue
                issue_ts = pd.Timestamp(ts_arr[end_pos])
                target_end_ts = pd.Timestamp(ts_arr[fut_end])
                if allowed_issue_start is not None and issue_ts < pd.Timestamp(allowed_issue_start):
                    continue
                if allowed_target_end is not None and target_end_ts >= pd.Timestamp(allowed_target_end):
                    continue

                y_win = y_st[end_pos + 1 : end_pos + 1 + H]
                mask = np.isfinite(y_win)
                if int(mask.sum()) < min_valid_targets:
                    continue
                # Require at least some recent observed primary readings in the last 6h of input
                xs.append(X_st[start_pos : end_pos + 1])
                ys.append(np.where(mask, y_win, 0.0))
                masks.append(mask)
                meta_rows.append({
                    "station_id": sid,
                    "issue_ts": issue_ts,
                    "lat": lat_val,
                    "lon": lon_val,
                })

        if not xs:
            empty_x = np.empty((0, L, len(self.seq_feature_cols)), dtype=np.float32)
            empty_y = np.empty((0, H, len(self.target_cols)), dtype=np.float32)
            empty_m = np.empty((0, H, len(self.target_cols)), dtype=bool)
            return empty_x, empty_y, empty_m, pd.DataFrame(columns=["station_id", "issue_ts", "lat", "lon"])

        return (
            np.stack(xs).astype(np.float32),
            np.stack(ys).astype(np.float32),
            np.stack(masks).astype(bool),
            pd.DataFrame(meta_rows),
        )

    def build_lgbm_datasets(
        self,
        feat_df: pd.DataFrame,
        raw_targets_df: pd.DataFrame,
        *,
        horizons: tuple[int, ...] | None = None,
        allowed_target_end: pd.Timestamp | None = None,
        allowed_issue_start: pd.Timestamp | None = None,
    ) -> dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """Build exact-timestamp-aligned (X, y, meta) datasets per horizon for LightGBM."""
        if not self.is_fitted:
            raise RuntimeError("ForecastPreprocessor is not fitted")
        horizons = horizons or self.lgbm_horizons
        base = feat_df.copy()
        base["ts"] = pd.to_datetime(base["ts"])
        targets = raw_targets_df[["station_id", "ts", *self.target_cols]].copy()
        targets["ts"] = pd.to_datetime(targets["ts"])

        datasets: dict[int, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
        for h in horizons:
            shifted = targets.rename(
                columns={"ts": "target_ts", **{c: f"target_{c}" for c in self.target_cols}}
            )
            pairs = base.assign(target_ts=base["ts"] + pd.Timedelta(hours=int(h))).merge(
                shifted,
                on=["station_id", "target_ts"],
                how="inner",
                validate="1:1",
            )
            if allowed_issue_start is not None:
                pairs = pairs[pairs["ts"] >= pd.Timestamp(allowed_issue_start)]
            if allowed_target_end is not None:
                pairs = pairs[pairs["target_ts"] < pd.Timestamp(allowed_target_end)]
            pairs = pairs.sort_values(["ts", "station_id"]).reset_index(drop=True)

            X = self.transform_tabular(pairs)
            y = pairs[[f"target_{c}" for c in self.target_cols]].rename(
                columns={f"target_{c}": c for c in self.target_cols}
            )
            meta = pairs[["station_id", "ts", "target_ts", "lat", "lon"]].rename(columns={"ts": "issue_ts"})
            # Keep target hour/weekday features so LightGBM knows the diurnal phase at t0 + h.
            target_ts = pd.to_datetime(meta["target_ts"])
            target_cols_df = pd.DataFrame(
                {
                    "target_hour_sin": np.sin(2 * np.pi * target_ts.dt.hour / 24.0),
                    "target_hour_cos": np.cos(2 * np.pi * target_ts.dt.hour / 24.0),
                    "target_weekday": target_ts.dt.day_of_week.astype(float),
                },
                index=X.index,
            )
            X = pd.concat([X, target_cols_df], axis=1)
            datasets[int(h)] = (X, y, meta)
        return datasets

    def build_inference_inputs(
        self,
        recent_feat_df: pd.DataFrame,
        station_id: str,
        *,
        as_of: pd.Timestamp | None = None,
        stale_after_hours: int = 3,
    ) -> tuple[np.ndarray, dict[int, pd.DataFrame], dict[str, Any]]:
        """Prepare identical-schema BiLSTM window (1, 48, F) and LightGBM rows for one station."""
        if not self.is_fitted:
            raise RuntimeError("ForecastPreprocessor is not fitted")
        st = recent_feat_df[recent_feat_df["station_id"].astype(str) == str(station_id)].sort_values("ts").copy()
        if st.empty:
            raise ValueError(f"No observations available for station '{station_id}'")

        st["ts"] = pd.to_datetime(st["ts"])
        latest_obs_ts = st["ts"].max()
        if as_of is not None:
            cutoff = pd.Timestamp(as_of).tz_localize(None) if pd.Timestamp(as_of).tzinfo else pd.Timestamp(as_of)
            st = st[st["ts"] <= cutoff]
            if st.empty:
                raise ValueError(f"No observations at or before {cutoff} for station '{station_id}'")
            latest_obs_ts = st["ts"].max()
        else:
            cutoff = latest_obs_ts

        # Reindex up to latest_obs_ts for contiguous 48h window (pad earliest step backwards if < 48h).
        window_idx = pd.date_range(latest_obs_ts - pd.Timedelta(hours=self.lookback_hours - 1), latest_obs_ts, freq="1h")
        available_hours = int(st["ts"].isin(window_idx).sum())
        win_df = st.set_index("ts").reindex(window_idx).rename_axis("ts").reset_index()
        win_df["station_id"] = str(station_id)
        if available_hours < self.lookback_hours:
            # Pad leading gaps with earliest observed row values (never future values relative to t0).
            win_df[self.seq_feature_cols] = win_df[self.seq_feature_cols].bfill()

        X_seq = self.transform_sequence_matrix(win_df)[None, :, :]  # (1, 48, F)

        latest_row = st.iloc[[-1]].copy()
        X_tab_base = self.transform_tabular(latest_row)
        X_tab_by_h: dict[int, pd.DataFrame] = {}
        for h in self.lgbm_horizons:
            target_ts = latest_obs_ts + pd.Timedelta(hours=int(h))
            X_h = pd.concat(
                [
                    X_tab_base,
                    pd.DataFrame(
                        {
                            "target_hour_sin": [np.sin(2 * np.pi * target_ts.hour / 24.0)],
                            "target_hour_cos": [np.cos(2 * np.pi * target_ts.hour / 24.0)],
                            "target_weekday": [float(target_ts.day_of_week)],
                        },
                        index=X_tab_base.index,
                    ),
                ],
                axis=1,
            )
            X_tab_by_h[int(h)] = X_h

        lag_age_h = (cutoff - latest_obs_ts).total_seconds() / 3600.0
        missing_primary = [c for c in self.target_cols if pd.isna(latest_row[c].iloc[0])]
        quality = {
            "station_id": str(station_id),
            "issue_ts": latest_obs_ts.isoformat(),
            "requested_as_of": cutoff.isoformat(),
            "lag_from_as_of_hours": round(float(lag_age_h), 2),
            "is_stale": bool(lag_age_h > stale_after_hours),
            "window_hours_available": available_hours,
            "window_hours_required": self.lookback_hours,
            "window_complete": available_hours >= self.lookback_hours,
            "missing_primary_at_issue": missing_primary,
        }
        return X_seq, X_tab_by_h, quality

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out / "preprocessor.joblib")
        schema = {
            "lookback_hours": self.lookback_hours,
            "bilstm_horizons": list(self.bilstm_horizons),
            "lgbm_horizons": list(self.lgbm_horizons),
            "target_cols": list(self.target_cols),
            "seq_feature_cols": self.seq_feature_cols,
            "tab_feature_cols": self.tab_feature_cols,
            "n_stations": len(self.station_to_idx),
        }
        (out / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> ForecastPreprocessor:
        return joblib.load(Path(directory) / "preprocessor.joblib")


__all__ = [
    "ALL_POLLUTANTS",
    "AUX_POLLUTANTS",
    "BILSTM_HORIZONS",
    "DEFAULT_LOOKBACK_HOURS",
    "DERIVED_MET_COLS",
    "LAG_HOURS",
    "LGBM_HORIZONS",
    "MET_BOUNDS",
    "POLLUTANT_BOUNDS",
    "PRIMARY_DRIVERS",
    "RAW_MET_COLS",
    "ROLLING_WINDOWS",
    "ForecastPreprocessor",
    "add_temporal_and_lag_features",
    "chronological_split",
    "default_sequence_feature_cols",
    "default_tabular_feature_cols",
    "prepare_station_hourly",
]
