"""Core ingestion pipeline: stations, fires, wards, and the ward x hour grid.

The pipeline has two modes:
- ``use_sample=True``: fully offline synthetic data (good for the demo and tests).
- ``use_sample=False``: real CPCB/OpenAQ + FIRMS data from ``configs/config.yaml``.

Every function returns plain pandas DataFrames with the project's fixed schemas.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.sample import (
    sample_fires,
    sample_station_hourly,
    sample_stations,
    sample_wards,
    ward_hour_grid,
)
from src.utils.config import resolve


def load_station_data(cfg: dict, use_sample: bool = True) -> pd.DataFrame:
    """Load hourly station pollutants.

    Returns columns: station_id, ts, lat, lon, pm25, pm10, no2, co, so2.
    """
    period = cfg["period"]
    if use_sample:
        wards = sample_wards(seed=cfg.get("seed", 7))
        stations = sample_stations(wards)
        return sample_station_hourly(stations, period["start"], period["end"])

    from src.data.stations import clean_stations, fetch_openaq, load_cpcb_dir

    scfg = cfg["stations"]
    frames: list[pd.DataFrame] = []
    cpcb = resolve(scfg["cpcb_dir"])
    meta = resolve(scfg["meta_csv"])
    if any(cpcb.rglob("*.csv")) and meta.exists():
        frames.append(load_cpcb_dir(cpcb, meta, start=period["start"], end=period["end"]))
    if scfg.get("use_openaq") and os.environ.get("OPENAQ_API_KEY"):
        frames.append(fetch_openaq(os.environ["OPENAQ_API_KEY"], cfg["bbox"], period["start"], period["end"]))
    if not frames:
        raise FileNotFoundError(
            "No station data found. Add CPCB CSVs + stations_meta.csv under data/raw/cpcb, "
            "enable OpenAQ, or use use_sample=True."
        )
    out = clean_stations(pd.concat(frames, ignore_index=True))
    if "quality_flag" not in out.columns:
        out["quality_flag"] = "ok"
    return out


def load_fire_data(cfg: dict, use_sample: bool = True) -> pd.DataFrame:
    """Load FIRMS active fires. Returns columns: lat, lon, acq_ts, frp, confidence."""
    period = cfg["period"]
    if use_sample:
        return sample_fires(period["start"], period["end"], seed=cfg.get("seed", 7))

    from src.data.firms import fetch_firms

    key = os.environ.get("FIRMS_MAP_KEY")
    if not key:
        raise RuntimeError("FIRMS_MAP_KEY is not set. Add it to .env or use use_sample=True.")
    return fetch_firms(key, cfg["fires"]["source"], cfg["fires"]["bbox"], period["start"], period["end"])


def load_ward_data(cfg: dict):
    """Load real ward boundaries when configured, else synthetic wards."""
    wcfg = cfg["wards"]
    path = resolve(wcfg["path"])
    if path.exists():
        from src.data.wards import load_wards

        return load_wards(path, wcfg["id_col"], wcfg.get("name_col"),
                          cfg["crs"]["storage"], cfg["crs"]["metric"])
    return sample_wards(seed=cfg.get("seed", 7))


def load_live_aqi(cfg: dict, at: str | None = None) -> pd.DataFrame:
    """Live/historical AQI snapshot from the Delhi government portal (keyless)."""
    from src.data.delhi_aqi import fetch_aqi_frame

    meta = resolve(cfg["stations"]["meta_csv"])
    return fetch_aqi_frame(at, meta if meta.exists() else None)


def build_grid(cfg: dict, wards=None) -> pd.DataFrame:
    """Build the ward x hour grid for the configured period."""
    wards = load_ward_data(cfg) if wards is None else wards
    period = cfg["period"]
    return ward_hour_grid(wards, period["start"], period["end"])


def run_ingest(cfg: dict, use_sample: bool = True, include_live_aqi: bool = False,
               at: str | None = None) -> dict[str, Any]:
    """Run the full ingestion step and return a dict of DataFrames."""
    if not use_sample and not resolve(cfg["wards"]["path"]).exists():
        print(f"WARNING: {cfg['wards']['path']} missing -> using synthetic ward polygons")
    wards = load_ward_data(cfg)
    stations = load_station_data(cfg, use_sample=use_sample)
    fires = load_fire_data(cfg, use_sample=use_sample)
    grid = build_grid(cfg, wards)
    out = {"wards": wards, "stations": stations, "fires": fires, "grid": grid}
    if include_live_aqi:
        out["aqi"] = load_live_aqi(cfg, at=at)
    return out


def save_ingest(outputs: dict[str, Any], processed_dir: str | Path) -> None:
    """Persist ingestion outputs to parquet (wards are written without geometry)."""
    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in outputs.items():
        if name == "wards" and hasattr(df, "geometry"):
            df.drop(columns="geometry").to_parquet(out / "wards.parquet", index=False)
        elif isinstance(df, pd.DataFrame):
            df.to_parquet(out / f"{name}.parquet", index=False)


__all__ = ["build_grid", "load_fire_data", "load_live_aqi", "load_station_data", "load_ward_data", "run_ingest", "save_ingest"]
