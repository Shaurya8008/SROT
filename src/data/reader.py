"""Phase 9: read real pipeline output (source_shares.parquet) for the dashboard.

Keeps the same columns the synthetic demo uses so app.py can switch seamlessly.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SOURCE_COLS = ["Traffic", "Dust", "Burning", "Industry", "Regional smoke"]


def load_source_shares(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"source shares not found: {p}")
    df = pd.read_parquet(p)
    # normalise column names to the demo contract
    if "PM2.5" not in df.columns and "pm25" in df.columns:
        df = df.rename(columns={"pm25": "PM2.5"})
    if "has_station" not in df.columns:
        df["has_station"] = False
    return df


def simulate_real(wards, hour: int, scenario: str = "Normal winter day",
                  path: str | Path = "data/processed/source_shares.parquet") -> pd.DataFrame:
    """Read a single hour from the real output, mirroring simulate()'s contract."""
    df = load_source_shares(path)
    ts = pd.to_datetime(df["ts"]) if "ts" in df.columns else None
    if ts is not None:
        df = df[ts.dt.hour == int(hour)].copy()
    # keep only wards present in the wards frame
    if "ward" in df.columns and "ward" in wards.columns if hasattr(wards, "columns") else False:
        df = df[df["ward"].isin(set(wards["ward"]))]
    # attach lat/lon/has_station from wards if missing
    if "lat" not in df.columns and hasattr(wards, "columns") and "lat" in wards.columns:
        meta = wards[["ward", "lat", "lon", "has_station"]] if "has_station" in wards.columns else wards[["ward", "lat", "lon"]]
        df = df.merge(meta, on="ward", how="left", suffixes=("", "_w"))
        for c in ("lat", "lon", "has_station"):
            if c + "_w" in df.columns:
                df[c] = df[c].fillna(df[c + "_w"])
                df = df.drop(columns=[c + "_w"])
    if "dominant" not in df.columns and all(c in df.columns for c in SOURCE_COLS):
        df["dominant"] = df[SOURCE_COLS].idxmax(axis=1)
    if "lo" not in df.columns or "hi" not in df.columns:
        base = df["PM2.5"] if "PM2.5" in df.columns else df.get("pm25")
        df["has_station"].fillna(False).astype(bool) if "has_station" in df.columns else False
        df["lo"] = base * (0.90 if False else 1.0)  # placeholder; real ranges come from parquet
    return df.reset_index(drop=True)


__all__ = ["SOURCE_COLS", "load_source_shares", "simulate_real"]
