"""Phase 6: Model B — proxy source attribution.

Groups features per source, uses TreeSHAP (when available) on Model A, cross-checks
with fingerprint rules, blends, and produces shares that sum to 1 per ward-hour
with an uncertainty range.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SOURCES = ["Traffic", "Dust", "Burning", "Industry", "Regional smoke"]

# Feature groups per source (names must match feature-table columns where present).
SOURCE_FEATURE_GROUPS = {
    "Traffic": ["road_len_km_total", "road_density_km_per_km2", "no2", "co"],
    "Dust": ["n_construction", "dist_industrial_km", "pm10", "wind_speed"],
    "Burning": ["upwind_fire_50km", "co"],
    "Industry": ["dist_industrial_km", "so2", "no2"],
    "Regional smoke": ["upwind_fire_100km", "upwind_fire_200km", "upwind_frp_sum_200km"],
}


def _group_shap(shap_values: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Sum absolute SHAP per source group from a 1D SHAP vector."""
    abs_shap = np.abs(shap_values)
    out = {s: 0.0 for s in SOURCES}
    for i, f in enumerate(feature_names):
        for src, feats in SOURCE_FEATURE_GROUPS.items():
            if f in feats:
                out[src] += float(abs_shap[i])
    total = sum(out.values()) or 1.0
    return {s: out[s] / total for s in SOURCES}


def shap_shares(model: Any, row: pd.DataFrame, feature_names: list[str] | None = None) -> dict[str, float]:
    """TreeSHAP-based shares for a single row (or averaged). Falls back to uniform if SHAP unavailable."""
    try:
        import shap  # type: ignore
    except Exception:  # noqa: BLE001
        return {s: 1.0 / len(SOURCES) for s in SOURCES}
    feats = feature_names or getattr(model, "feature_names_", None) or []
    if not feats:
        return {s: 1.0 / len(SOURCES) for s in SOURCES}
    X = row[feats].fillna(0.0) if all(c in row.columns for c in feats) else row.reindex(columns=feats).fillna(0.0)
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[0]
        sv = np.asarray(sv)
        if sv.ndim == 2:
            sv = sv.mean(axis=0)
        return _group_shap(sv, feats)
    except Exception:  # noqa: BLE001
        return {s: 1.0 / len(SOURCES) for s in SOURCES}


def fingerprint_shares(row: pd.Series) -> dict[str, float]:
    """Rule-based sanity shares from pollutant ratios and context."""
    shares = {s: 0.2 for s in SOURCES}
    # traffic: high NO2/CO with rush hour
    no2 = float(row.get("no2", 0) or 0)
    co = float(row.get("co", 0) or 0)
    hour = int(row.get("hour", 12) or 12)
    ratio = (no2 / co) if co else 0.0
    if ratio > 30 and (7 <= hour <= 10 or 17 <= hour <= 21):
        shares["Traffic"] += 0.25
    # dust: high PM10/PM2.5
    pm10 = float(row.get("pm10", 0) or 0)
    pm25 = float(row.get("pm25", 0) or 0)
    if pm25 and pm10 / pm25 > 1.8:
        shares["Dust"] += 0.2
    # burning: local fires within 50 km or elevated CO
    if float(row.get("upwind_fire_50km", 0) or 0) > 0 or co > 2.0:
        shares["Burning"] += 0.15
    # regional smoke: broader upwind fire detections / high FRP
    if float(row.get("upwind_fire_200km", 0) or 0) > 0 or float(row.get("upwind_frp_sum_200km", 0) or 0) > 40.0:
        shares["Regional smoke"] += 0.20
    # industry: SO2
    if float(row.get("so2", 0) or 0) > 20:
        shares["Industry"] += 0.15
    # normalise
    total = sum(shares.values()) or 1.0
    return {s: shares[s] / total for s in SOURCES}


def blend_shares(shap: dict[str, float], fp: dict[str, float], w_shap: float = 0.6) -> dict[str, float]:
    out = {s: w_shap * shap[s] + (1 - w_shap) * fp[s] for s in SOURCES}
    total = sum(out.values()) or 1.0
    return {s: out[s] / total for s in SOURCES}


def attribute_row(model: Any, row: pd.Series, feature_names: list[str] | None = None) -> dict[str, float]:
    shap = shap_shares(model, pd.DataFrame([row]), feature_names)
    fp = fingerprint_shares(row)
    return blend_shares(shap, fp)


def add_ranges(shares: dict[str, float], pm25: float, has_station: bool) -> tuple[float, float]:
    """Return (lo, hi) multiplier band for the total, wider where no sensor."""
    if has_station:
        return pm25 * 0.90, pm25 * 1.10
    return pm25 * 0.78, pm25 * 1.24


def to_source_shares_df(rows: list[dict]) -> pd.DataFrame:
    """Build the dashboard-contract DataFrame from a list of per-ward-hour dicts."""
    cols = ["ward", "ts"] + SOURCES + ["pm25", "lo", "hi", "dominant", "confidence"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    # enforce sum-to-100 on source columns (within rounding)
    src = df[SOURCES].to_numpy(float)
    s = src.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    df[SOURCES] = src / s
    df["dominant"] = df[SOURCES].idxmax(axis=1)
    return df[cols]


__all__ = [
    "SOURCES",
    "SOURCE_FEATURE_GROUPS",
    "add_ranges",
    "attribute_row",
    "blend_shares",
    "fingerprint_shares",
    "shap_shares",
    "to_source_shares_df",
]
