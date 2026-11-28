"""Phase 2: station PM2.5 / pollutants -> data/processed/stations_hourly.parquet

Sources: (a) CPCB portal CSV downloads (one file per station; you download them manually),
         (b) OpenAQ v3 API (needs OPENAQ_API_KEY; the endpoint code below is UNTESTED, verify against docs.openaq.org).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

POLLUTANTS = ["pm25", "pm10", "no2", "o3", "co", "so2", "nh3"]
MET_COLS = ["temp_c", "rh", "wind_speed", "wind_dir", "pressure_mmhg", "rainfall_mm"]
OUT_COLS = ["station_id", "ts", "lat", "lon"] + POLLUTANTS + ["quality_flag"]
POLLUTANT_MAX = {
    "pm25": 1500.0,
    "pm10": 2000.0,
    "no2": 1000.0,
    "o3": 1000.0,
    "co": 50.0,
    "so2": 1000.0,
    "nh3": 1000.0,
}

_SITE_ID = re.compile(r"(site_\d+)")
_NON_DATA_FILES = ("stations_meta", "station_coverage", "_download_log")


def station_id_from_path(path: str | Path) -> str:
    """Derive a station id from a CPCB filename.

    Handles both the flat portal exports (``site_117.csv``) and the Kaggle
    ``site_117_ITO_Delhi_CPCB_1Hr.csv`` naming, falling back to the stem.
    """
    stem = Path(path).stem
    m = _SITE_ID.search(stem)
    return m.group(1) if m else stem


def _std_col(name: str):
    n = str(name).lower().strip()
    if n.startswith(("pm2.5", "pm25")):
        return "pm25"
    if n.startswith("pm10"):
        return "pm10"
    if re.match(r"^no2(\s|\(|$)", n):
        return "no2"
    if n.startswith(("ozone", "o3")):
        return "o3"
    if n.startswith("so2"):
        return "so2"
    if n.startswith("nh3"):
        return "nh3"
    if re.match(r"^co(\s|\(|$)", n):
        return "co"  # CPCB reports CO in mg/m3; other pollutants in ug/m3. Do not mix units silently.
    return None


def _std_met_col(name: str):
    n = str(name).lower().strip()
    if re.match(r"^at(\s|\(|$)", n) or n.startswith(("temp", "ambient temp")):
        return "temp_c"
    if re.match(r"^rh(\s|\(|$)", n) or n.startswith("relative humidity"):
        return "rh"
    if re.match(r"^ws(\s|\(|$)", n) or n.startswith("wind speed"):
        return "wind_speed"
    if re.match(r"^wd(\s|\(|$)", n) or n.startswith("wind dir"):
        return "wind_dir"
    if re.match(r"^bp(\s|\(|$)", n) or n.startswith(("pressure", "barometric")):
        return "pressure_mmhg"
    if re.match(r"^(rf|tot-rf)(\s|\(|$)", n) or n.startswith(("rain", "precip")):
        return "rainfall_mm"
    return None


def _parse_ts(values) -> pd.Series:
    """Parse CPCB timestamps: ISO first, then day-first for portal exports.

    ``format="mixed", dayfirst=True`` mis-reads ISO dates (``2025-11-01`` becomes
    11 Jan), so ISO is attempted first and only the failures fall back.
    """
    s = pd.Series(values).astype("string")
    out = pd.to_datetime(s, errors="coerce", format="ISO8601")
    bad = out.isna() & s.notna()
    if bad.any():
        out.loc[bad] = pd.to_datetime(s[bad], errors="coerce", format="mixed", dayfirst=True)
    return out


def load_cpcb_csv(
    path,
    station_id: str | None = None,
    lat=None,
    lon=None,
    *,
    include_met: bool = False,
) -> pd.DataFrame:
    """Read one CPCB-style CSV. Expects a time column ('From Date' / 'Timestamp' / 'Date') and pollutant columns."""
    raw = pd.read_csv(path)
    tcol = next((c for c in raw.columns if str(c).lower().strip() in ("from date", "timestamp", "datetime", "date")), None)
    if tcol is None:
        raise ValueError(f"{path}: no time column found in {list(raw.columns)}")
    df = pd.DataFrame({"ts": _parse_ts(raw[tcol])})
    for c in raw.columns:
        s = _std_col(c)
        if s and s not in df.columns:
            df[s] = pd.to_numeric(raw[c], errors="coerce")
        elif include_met:
            m = _std_met_col(c)
            if m and m not in df.columns:
                df[m] = pd.to_numeric(raw[c], errors="coerce")
    for p in POLLUTANTS:
        if p not in df.columns:
            df[p] = np.nan
    if include_met:
        for m in MET_COLS:
            if m not in df.columns:
                df[m] = np.nan
        if "pressure_mmhg" in df.columns and "pressure_hpa" not in df.columns:
            df["pressure_hpa"] = df["pressure_mmhg"] * 1.33322
    df["station_id"] = station_id or Path(path).stem
    df["lat"], df["lon"] = lat, lon
    return df.dropna(subset=["ts"])


def _year_parts(path: Path) -> list[int]:
    return [int(p) for p in path.parts if len(p) == 4 and p.isdigit()]


def load_cpcb_dir(
    cpcb_dir,
    meta_csv,
    start: str | None = None,
    end: str | None = None,
    *,
    include_met: bool = False,
) -> pd.DataFrame:
    """Load every CPCB CSV under ``cpcb_dir`` (flat or ``<year>/`` subfolders).

    ``start``/``end`` trim the loaded rows and skip year folders outside the
    period, which matters for the 2010-2026 Kaggle export. Station metadata
    (lat/lon) comes from ``meta_csv``.
    """
    meta = pd.read_csv(meta_csv).set_index("station_id")
    root = Path(cpcb_dir)
    files = [
        f for f in sorted(root.rglob("*.csv"))
        if not f.name.lower().startswith(_NON_DATA_FILES)
    ]
    start_ts = pd.Timestamp(start) if start else None
    end_ts = pd.Timestamp(end) if end else None

    frames, skipped = [], 0
    for f in files:
        sid = station_id_from_path(f)
        if sid not in meta.index:
            skipped += 1
            continue
        years = _year_parts(f)
        if years and start_ts is not None and max(years) < start_ts.year:
            continue
        if years and end_ts is not None and min(years) > end_ts.year:
            continue
        df = load_cpcb_csv(f, sid, meta.loc[sid, "lat"], meta.loc[sid, "lon"], include_met=include_met)
        if start_ts is not None:
            df = df[df["ts"] >= start_ts]
        if end_ts is not None:
            df = df[df["ts"] <= end_ts]
        if len(df):
            frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"no usable CSVs in {cpcb_dir} for period {start}..{end} "
            f"(station ids must exist in {meta_csv})"
        )
    if skipped:
        print(f"skip {skipped} CSV(s): station_id not in {meta_csv}")
    return pd.concat(frames, ignore_index=True)


def fetch_openaq(api_key: str, bbox: dict, start: str, end: str) -> pd.DataFrame:
    """UNTESTED best-effort OpenAQ v3 pull. Verify endpoints/params at https://docs.openaq.org before relying on it."""
    import requests
    base, hdr = "https://api.openaq.org/v3", {"X-API-Key": api_key}
    box = f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']}"
    locs = requests.get(f"{base}/locations", headers=hdr, params={"bbox": box, "limit": 1000}, timeout=60).json().get("results", [])
    rows = []
    for loc in locs:
        coords = loc.get("coordinates") or {}
        for s in loc.get("sensors", []):
            pname = (s.get("parameter") or {}).get("name", "").replace(".", "")
            if pname not in POLLUTANTS:
                continue
            page = 1
            while True:
                r = requests.get(f"{base}/sensors/{s['id']}/hours", headers=hdr,
                                 params={"datetime_from": start, "datetime_to": end, "limit": 1000, "page": page}, timeout=60).json()
                res = r.get("results", [])
                if not res:
                    break
                for x in res:
                    rows.append({"station_id": str(loc["id"]), "ts": x["period"]["datetimeFrom"]["utc"], "lat": coords.get("latitude"),
                                 "lon": coords.get("longitude"), pname: x["value"]})
                page += 1
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["station_id", "ts", "lat", "lon"] + POLLUTANTS)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    return df.groupby(["station_id", "ts"], as_index=False).first()


def clean_stations(
    df: pd.DataFrame,
    flat_run: int = 6,
    spike_k: float = 8.0,
    pm_max: float = 1500.0,
    *,
    include_met: bool = False,
) -> pd.DataFrame:
    """Hourly aggregate + quality flags. Rules (documented, tune on your data):
    neg: value < 0 -> NaN | range: value > pollutant bound -> NaN | flat: >= flat_run identical consecutive PM2.5 values -> NaN |
    spike: PM2.5 far from its rolling median (kept, only flagged)."""
    d = df.copy()
    d["ts"] = pd.to_datetime(d["ts"]).dt.floor("h")
    for p in POLLUTANTS:
        if p not in d.columns:
            d[p] = np.nan
    agg_spec: dict[str, str] = {"lat": "first", "lon": "first", **{p: "mean" for p in POLLUTANTS}}
    extra_met = [c for c in (*MET_COLS, "pressure_hpa") if include_met and c in d.columns]
    for c in extra_met:
        agg_spec[c] = "mean"
    d = d.groupby(["station_id", "ts"], as_index=False).agg(agg_spec)
    d = d.sort_values(["station_id", "ts"]).reset_index(drop=True)
    flags = [[] for _ in range(len(d))]

    def add(mask, label):
        for i in np.flatnonzero(mask.to_numpy()):
            flags[i].append(label)

    for p in POLLUTANTS:
        neg = d[p] < 0
        add(neg, f"neg_{p}")
        d.loc[neg, p] = np.nan
        upper = pm_max if p in ("pm25", "pm10") else POLLUTANT_MAX.get(p, pm_max)
        big = d[p] > upper
        add(big, f"range_{p}")
        d.loc[big, p] = np.nan

    for sid, g in d.groupby("station_id"):
        x = g["pm25"]
        run_id = (x != x.shift()).cumsum()
        run_len = x.groupby(run_id).transform("size")
        flat = x.notna() & (run_len >= flat_run)
        add(flat.reindex(d.index, fill_value=False), "flat_pm25")
        d.loc[flat[flat].index, "pm25"] = np.nan
        x = d.loc[g.index, "pm25"]
        med = x.rolling(25, center=True, min_periods=6).median()
        mad = (x - med).abs().rolling(25, center=True, min_periods=6).median() * 1.4826
        spike = (x - med).abs() > spike_k * np.maximum(mad, 5.0)
        add(spike.reindex(d.index, fill_value=False), "spike_pm25")

    d["quality_flag"] = [",".join(f) if f else "ok" for f in flags]
    cols = OUT_COLS + [c for c in extra_met if c not in OUT_COLS]
    return d[cols]


def coverage_report(df: pd.DataFrame) -> dict:
    """Station-hours per hour and per-station completeness, for the Phase 2 'documented gaps' check."""
    per_hour = df[df["pm25"].notna()].groupby("ts")["station_id"].nunique()
    span = (df["ts"].max() - df["ts"].min()).total_seconds() / 3600 + 1 if len(df) else 0
    per_station = df.groupby("station_id")["pm25"].apply(lambda s: s.notna().sum() / span if span else 0.0)
    return {"stations_per_hour": per_hour, "completeness": per_station.sort_values()}
