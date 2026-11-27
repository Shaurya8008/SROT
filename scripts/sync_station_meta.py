"""Add Delhi AQI portal stations that are missing from ``configs/stations_meta.csv``.

The portal reports 59 stations; the CPCB Kaggle export has 37. Syncing gives the
dashboard a full live map and stable ids (``daqi_<slug>``) for portal-only sites.

Usage
-----
    python scripts/sync_station_meta.py
    python scripts/sync_station_meta.py --at 2025-11-01T12:00 --dry-run
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data.delhi_aqi import (
    attach_site_ids,
    fetch_live_aqi,
    match_station_name,
    normalise_live_aqi,
    normalise_name,
)
from src.utils.config import load_config, resolve


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync Delhi AQI portal stations into stations_meta.csv")
    ap.add_argument("--at", default=None, help="snapshot instant (default: now)")
    ap.add_argument("--dry-run", action="store_true", help="print additions without writing")
    args = ap.parse_args()

    cfg = load_config()
    meta_path = resolve(cfg["stations"]["meta_csv"])
    meta = pd.read_csv(meta_path)

    df = attach_site_ids(normalise_live_aqi(fetch_live_aqi(args.at)), meta_path)
    lookup = {normalise_name(n): sid for sid, n in zip(meta["station_id"], meta["station_name"])}
    sid_norm = {sid: norm for norm, sid in lookup.items()}
    portal_norm = set(df["station_name"].map(normalise_name))

    def is_missing(row: pd.Series) -> bool:
        key = normalise_name(row["station_name"])
        if key in lookup:
            return False
        sid = match_station_name(row["station_name"], lookup)
        if sid is None:
            return True
        # Prefix match: if the full-name station is also reported by the portal,
        # this row is a different station (e.g. "Burari" vs "Burari Crossing").
        return sid_norm.get(sid) in portal_norm

    missing = df[df.apply(is_missing, axis=1)].drop_duplicates("station_name")

    rows = []
    for _, s in missing.iterrows():
        sid = f"daqi_{slug(s['station_name'])}"
        rows.append({"station_id": sid, "station_name": s["station_name"],
                     "lat": s["lat"], "lon": s["lon"]})
    if not rows:
        print("stations_meta.csv is already up to date")
        return

    print(f"adding {len(rows)} portal station(s):")
    for r in rows:
        print(f"  {r['station_id']:32s} {r['station_name']}")
    if args.dry_run:
        return

    out = pd.concat([meta, pd.DataFrame(rows)], ignore_index=True).drop_duplicates("station_id")
    out.to_csv(meta_path, index=False)
    print(f"wrote {len(out)} stations -> {meta_path}")


if __name__ == "__main__":
    main()
