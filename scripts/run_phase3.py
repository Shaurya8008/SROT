"""Fetch the FIRMS archive and record the requested UTC coverage in fires.parquet."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.firms import fetch_firms
from src.features.fire_cone import FIRE_LOOKBACK_HOURS
from src.utils.config import load_config, period_hours, resolve
from src.utils.validate import check_columns

cfg = load_config()
key = os.environ.get("FIRMS_MAP_KEY") or sys.exit("Set FIRMS_MAP_KEY in .env (free key from NASA FIRMS).")
hours = period_hours(cfg["period"]).tz_localize("Asia/Kolkata").tz_convert("UTC")
first = (hours[0] - pd.Timedelta(hours=FIRE_LOOKBACK_HOURS)).normalize()
last = hours[-1].normalize()
source = cfg["fires"]["source"]
print(f"Fetching {source} detections from {first.date()} to {last.date()} UTC", flush=True)
fires = fetch_firms(key, source, cfg["fires"]["bbox"], str(first.date()), str(last.date()))
check_columns(fires, "fires")
coverage_end = last + pd.Timedelta(days=1)
timestamps = pd.to_datetime(fires["acq_ts"], utc=True)
if not timestamps.between(first, coverage_end, inclusive="left").all():
    raise ValueError("FIRMS returned detections outside the requested archive window")
fires.attrs.update(source=source, coverage_start_utc=first.isoformat(), coverage_end_utc=coverage_end.isoformat())
out = resolve(cfg["paths"]["processed"]) / "fires.parquet"
with TemporaryDirectory(dir=out.parent) as tmp:
    staged = Path(tmp) / out.name
    fires.to_parquet(staged, index=False)
    staged.replace(out)
print("wrote", out, "| detections:", len(fires))
