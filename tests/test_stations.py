import numpy as np
import pandas as pd

from src.data.firms import normalise_firms
from src.data.stations import (
    clean_stations,
    coverage_report,
    load_cpcb_csv,
    load_cpcb_dir,
    station_id_from_path,
)


def base(n=48, val=100.0):
    return pd.DataFrame({"station_id": "S1", "ts": pd.date_range("2025-11-01", periods=n, freq="h"), "lat": 28.6, "lon": 77.2,
                         "pm25": val + np.random.default_rng(0).normal(0, 3, n), "pm10": 150.0, "no2": 40.0, "co": 1.0, "so2": 10.0})


def test_negative_and_range_become_nan_and_flagged():
    d = base()
    d.loc[3, "pm25"] = -5
    d.loc[4, "pm25"] = 5000
    c = clean_stations(d)
    assert np.isnan(c.loc[3, "pm25"]) and "neg_pm25" in c.loc[3, "quality_flag"]
    assert np.isnan(c.loc[4, "pm25"]) and "range_pm25" in c.loc[4, "quality_flag"]


def test_flat_line_removed():
    d = base()
    d.loc[10:17, "pm25"] = 77.0   # 8 identical hours
    c = clean_stations(d)
    assert c.loc[10:17, "pm25"].isna().all() and c.loc[10, "quality_flag"].find("flat_pm25") >= 0
    assert c.loc[20, "quality_flag"] == "ok"


def test_spike_flagged_but_kept():
    d = base()
    d.loc[24, "pm25"] = 900.0
    c = clean_stations(d)
    assert "spike_pm25" in c.loc[24, "quality_flag"] and c.loc[24, "pm25"] == 900.0


def test_hourly_aggregation():
    d = pd.concat([base(5), base(5)], ignore_index=True)
    d["ts"] = d["ts"] + pd.to_timedelta([10] * 10, unit="m")
    assert len(clean_stations(d)) == 5


def test_load_cpcb_csv(tmp_path):
    p = tmp_path / "ITO.csv"
    pd.DataFrame({"From Date": ["01-11-2025 00:00", "01-11-2025 01:00"], "PM2.5 (ug/m3)": [120, 130], "PM10 (ug/m3)": [200, 210],
                  "NO2 (ug/m3)": [50, 55], "CO (mg/m3)": [1.2, 1.3], "SO2 (ug/m3)": [9, 8]}).to_csv(p, index=False)
    d = load_cpcb_csv(p, "ITO", 28.63, 77.24)
    assert list(d["pm25"]) == [120, 130] and list(d["co"]) == [1.2, 1.3]
    assert d["ts"].iloc[1] == pd.Timestamp("2025-11-01 01:00")


def test_coverage_report():
    c = clean_stations(base())
    rep = coverage_report(c)
    assert rep["stations_per_hour"].max() == 1 and 0 < rep["completeness"].iloc[0] <= 1


def test_normalise_firms():
    raw = pd.DataFrame({"latitude": [29.1, 29.2], "longitude": [75.1, 75.2], "acq_date": ["2025-11-05", "2025-11-05"],
                        "acq_time": [130, 1330], "frp": [5.0, 7.0], "confidence": ["l", "n"]})
    n = normalise_firms(raw)
    assert len(n) == 1 and n.iloc[0]["acq_ts"] == pd.Timestamp("2025-11-05 13:30")


def test_station_id_from_path():
    assert station_id_from_path("site_117_ITO_Delhi_CPCB_1Hr.csv") == "site_117"
    assert station_id_from_path("site_1420.csv") == "site_1420"
    assert station_id_from_path("ITO.csv") == "ITO"


def test_load_cpcb_dir_year_folders_and_period(tmp_path):
    meta = tmp_path / "stations_meta.csv"
    pd.DataFrame({"station_id": ["site_117", "site_301"],
                  "lat": [28.63, 28.65], "lon": [77.24, 77.32]}).to_csv(meta, index=False)
    for year in (2024, 2025):
        d = tmp_path / str(year)
        d.mkdir()
        for sid, name in (("site_117", "ITO"), ("site_301", "Anand_Vihar")):
            pd.DataFrame({
                "Timestamp": [f"{year}-11-01 00:00", f"{year}-11-01 01:00"],
                "PM2.5 (µg/m³)": [100, 110], "PM10 (µg/m³)": [180, 190],
                "NO2 (µg/m³)": [40, 45], "CO (mg/m³)": [1.0, 1.1],
                "SO2 (µg/m³)": [8, 9],
            }).to_csv(d / f"{sid}_{name}_Delhi_CPCB_1Hr.csv", index=False)

    out = load_cpcb_dir(tmp_path, meta, start="2025-11-01", end="2025-11-01 01:00")
    assert set(out["station_id"]) == {"site_117", "site_301"}
    assert len(out) == 4
    assert out["ts"].min() == pd.Timestamp("2025-11-01 00:00")
    assert out["lat"].notna().all()
