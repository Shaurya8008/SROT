"""Official Indian CPCB National Air Quality Index (NAQI) calculator.

Implements official CPCB breakpoint sub-indices, concentration units, and
averaging-period eligibility checks (24h for PM2.5, PM10, NO2, SO2, NH3;
8h for O3, CO). Explicitly distinguishes complete rolling-window forecast AQI
from partial / single-hour point estimates and never labels a single hourly
concentration as an official daily AQI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Breakpoint format: (bp_lo, bp_hi, idx_lo, idx_hi)
# Source: CPCB National Air Quality Index (FINAL-REPORT_AQI_.pdf)
CPCB_BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "pm25": [  # 24-hr avg, ug/m3
        (0.0, 30.0, 0, 50),
        (30.0, 60.0, 51, 100),
        (60.0, 90.0, 101, 200),
        (90.0, 120.0, 201, 300),
        (120.0, 250.0, 301, 400),
        (250.0, 380.0, 401, 500),
    ],
    "pm10": [  # 24-hr avg, ug/m3
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 250.0, 101, 200),
        (250.0, 350.0, 201, 300),
        (350.0, 430.0, 301, 400),
        (430.0, 510.0, 401, 500),
    ],
    "no2": [  # 24-hr avg, ug/m3
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 180.0, 101, 200),
        (180.0, 280.0, 201, 300),
        (280.0, 400.0, 301, 400),
        (400.0, 520.0, 401, 500),
    ],
    "o3": [  # 8-hr avg, ug/m3
        (0.0, 50.0, 0, 50),
        (50.0, 100.0, 51, 100),
        (100.0, 168.0, 101, 200),
        (168.0, 208.0, 201, 300),
        (208.0, 748.0, 301, 400),
        (748.0, 999.0, 401, 500),
    ],
    "so2": [  # 24-hr avg, ug/m3
        (0.0, 40.0, 0, 50),
        (40.0, 80.0, 51, 100),
        (80.0, 380.0, 101, 200),
        (380.0, 800.0, 201, 300),
        (800.0, 1600.0, 301, 400),
        (1600.0, 2400.0, 401, 500),
    ],
    "co": [  # 8-hr avg, mg/m3
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 51.0, 401, 500),
    ],
    "nh3": [  # 24-hr avg, ug/m3
        (0.0, 200.0, 0, 50),
        (200.0, 400.0, 51, 100),
        (400.0, 800.0, 101, 200),
        (800.0, 1200.0, 201, 300),
        (1200.0, 1800.0, 301, 400),
        (1800.0, 2400.0, 401, 500),
    ],
}

AVERAGING_HOURS: dict[str, int] = {
    "pm25": 24,
    "pm10": 24,
    "no2": 24,
    "so2": 24,
    "nh3": 24,
    "o3": 8,
    "co": 8,
}

# Minimum valid hourly readings required by CPCB (16/24 for 24h, 6/8 for 8h)
MIN_VALID_HOURS: dict[str, int] = {
    "pm25": 16,
    "pm10": 16,
    "no2": 16,
    "so2": 16,
    "nh3": 16,
    "o3": 6,
    "co": 6,
}

POLLUTANT_DISPLAY_NAMES: dict[str, str] = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no2": "NO2",
    "o3": "O3",
    "so2": "SO2",
    "co": "CO",
    "nh3": "NH3",
}

POLLUTANT_UNITS: dict[str, str] = {
    "pm25": "µg/m³",
    "pm10": "µg/m³",
    "no2": "µg/m³",
    "o3": "µg/m³",
    "so2": "µg/m³",
    "co": "mg/m³",
    "nh3": "µg/m³",
}

AQI_CATEGORIES: list[tuple[int, int, str, str]] = [
    (0, 50, "Good", "Minimal impact."),
    (51, 100, "Satisfactory", "Minor breathing discomfort to sensitive people."),
    (101, 200, "Moderate", "Breathing discomfort to people with lung, asthma, and heart diseases."),
    (201, 300, "Poor", "Breathing discomfort to most people on prolonged exposure."),
    (301, 400, "Very Poor", "Respiratory illness on prolonged exposure; avoid strenuous outdoor activity."),
    (401, 500, "Severe", "Affects healthy people and seriously impacts those with existing respiratory or heart conditions."),
]


@dataclass(frozen=True)
class AQICalculationResult:
    """Structured Indian CPCB AQI result with explicit qualification metadata."""

    aqi: int | None
    category: str | None
    dominant_pollutant: str | None
    sub_indices: dict[str, int]
    is_forecast: bool
    is_official_daily_aqi: bool
    completeness_status: str  # "official_24h_8h" | "complete_rolling_forecast" | "partial_point_estimate" | "insufficient"
    methodology: str
    qualification_note: str
    health_advisory: str | None


def compute_sub_index(pollutant: str, concentration: float | None) -> int | None:
    """Calculate the CPCB sub-index (0-500) for one averaged pollutant concentration."""
    key = pollutant.lower().strip()
    if key not in CPCB_BREAKPOINTS or concentration is None or not np.isfinite(concentration):
        return None
    val = float(concentration)
    if val < 0:
        return None

    table = CPCB_BREAKPOINTS[key]
    for bp_lo, bp_hi, idx_lo, idx_hi in table:
        if val <= bp_hi:
            span = bp_hi - bp_lo
            sub = idx_lo + ((val - bp_lo) / span) * (idx_hi - idx_lo) if span > 0 else idx_lo
            return round(max(0.0, min(500.0, sub)))

    # Above top breakpoint: extrapolate along the top Severe slope and clamp at 500.
    bp_lo, bp_hi, idx_lo, idx_hi = table[-1]
    span = bp_hi - bp_lo
    sub = idx_lo + ((val - bp_lo) / span) * (idx_hi - idx_lo)
    return round(max(0.0, min(500.0, sub)))


def aqi_category_and_advisory(aqi: float | None) -> tuple[str | None, str | None]:
    """Return CPCB AQI category name and official health advisory statement."""
    if aqi is None or not np.isfinite(aqi):
        return None, None
    score = round(float(aqi))
    score = max(0, min(500, score))
    for lo, hi, cat, advisory in AQI_CATEGORIES:
        if lo <= score <= hi:
            return cat, advisory
    return "Severe", AQI_CATEGORIES[-1][3]


def calculate_aqi_from_concentrations(
    concentrations: dict[str, float | None],
    *,
    is_averaged_windows: bool = False,
    is_forecast: bool = True,
    valid_hour_counts: dict[str, int] | None = None,
) -> AQICalculationResult:
    """Compute CPCB AQI from pollutant concentrations with explicit qualification.

    When ``is_averaged_windows=False`` (e.g. a single future hour concentration vector),
    the result is explicitly marked ``is_official_daily_aqi=False`` and
    ``completeness_status='partial_point_estimate'``.
    """
    sub_indices: dict[str, int] = {}
    eligible_for_official: list[str] = []

    for raw_name, conc in concentrations.items():
        pol = raw_name.lower().strip()
        if pol not in CPCB_BREAKPOINTS or conc is None or not np.isfinite(conc):
            continue
        sub = compute_sub_index(pol, float(conc))
        if sub is None:
            continue
        sub_indices[pol] = sub
        if is_averaged_windows and (
            valid_hour_counts is None or valid_hour_counts.get(pol, 0) >= MIN_VALID_HOURS[pol]
        ):
            eligible_for_official.append(pol)

    if not sub_indices:
        return AQICalculationResult(
            aqi=None,
            category=None,
            dominant_pollutant=None,
            sub_indices={},
            is_forecast=is_forecast,
            is_official_daily_aqi=False,
            completeness_status="insufficient",
            methodology="cpcb_naqi",
            qualification_note="No valid pollutant concentrations available to compute AQI.",
            health_advisory=None,
        )

    has_pm = any(p in sub_indices for p in ("pm25", "pm10"))
    meets_3_pollutants = len(sub_indices) >= 3 and has_pm

    if is_averaged_windows:
        has_pm_eligible = any(p in eligible_for_official for p in ("pm25", "pm10"))
        if len(eligible_for_official) >= 3 and has_pm_eligible:
            used_subs = {p: sub_indices[p] for p in eligible_for_official}
            status = "complete_rolling_forecast" if is_forecast else "official_24h_8h"
            is_official = not is_forecast
            note = (
                "Forecast AQI derived from 24h (PM2.5/PM10/NO2) and 8h (O3) trailing windows meeting CPCB >=3-pollutant completeness."
                if is_forecast
                else "Meets CPCB 24h/8h averaging and >=3-pollutant (with PM2.5 or PM10) eligibility."
            )
        else:
            used_subs = sub_indices
            status = "partial_estimate"
            is_official = False
            note = (
                "Partial AQI forecast estimate: trailing window has fewer valid hours or <3 eligible pollutants."
                if is_forecast
                else "Partial AQI estimate: does not meet full CPCB 16h/24h (or 6h/8h) and >=3-pollutant completeness."
            )
    else:
        used_subs = sub_indices
        status = "partial_point_estimate"
        is_official = False
        if meets_3_pollutants:
            note = (
                "Single-horizon point-concentration AQI proxy (not an official 24h/8h averaged daily AQI)."
            )
        else:
            note = (
                "Partial single-horizon point proxy (<3 pollutants or missing PM); not an official daily AQI."
            )

    dom_key = max(used_subs, key=lambda p: used_subs[p])
    aqi_val = int(used_subs[dom_key])
    cat, advisory = aqi_category_and_advisory(aqi_val)
    return AQICalculationResult(
        aqi=aqi_val,
        category=cat,
        dominant_pollutant=POLLUTANT_DISPLAY_NAMES.get(dom_key, dom_key.upper()),
        sub_indices=sub_indices,
        is_forecast=is_forecast,
        is_official_daily_aqi=is_official,
        completeness_status=status,
        methodology="cpcb_naqi_rolling_window" if is_averaged_windows else "cpcb_naqi_point_proxy",
        qualification_note=note,
        health_advisory=advisory,
    )


def estimate_forecast_aqi_rows(
    forecast_rows: list[dict[str, Any]],
    history_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Attach CPCB AQI estimates to hybrid forecast records.

    - For contiguous short-term hourly forecasts (``1h..6h`` via BiLSTM), constructs
      trailing 24h (PM2.5, PM10, NO2) and 8h (O3) windows by appending the sequential
      hourly predictions onto observed ``history_df`` ending at ``issue_ts``.
    - For point horizons (``24h, 48h, 72h`` via LightGBM), computes a clearly labeled
      single-horizon point-concentration CPCB proxy (plus ``aqi_lo``/``aqi_hi`` when
      quantile bounds are present) rather than pretending a single hour is a 24h mean.
    """
    if not forecast_rows:
        return forecast_rows

    # Build a lookup of observed hourly concentrations up to issue_ts.
    hist_lookup = pd.DataFrame()
    if history_df is not None and not history_df.empty:
        h = history_df.copy()
        h["ts"] = pd.to_datetime(h["ts"])
        hist_lookup = h.sort_values("ts").drop_duplicates("ts", keep="last").set_index("ts")

    # Separate contiguous BiLSTM hourly steps (1..6h) so each step rolls forward sequentially.
    bilstm_rows = sorted(
        [r for r in forecast_rows if r.get("model_family") == "BiLSTM" or int(r["horizon_hours"]) <= 6],
        key=lambda r: int(r["horizon_hours"]),
    )
    pred_series_by_ts: dict[pd.Timestamp, dict[str, float]] = {}
    for r in bilstm_rows:
        tts = pd.Timestamp(r["target_ts"])
        pred_series_by_ts[tts] = dict(r.get("concentrations") or {})

    enriched: list[dict[str, Any]] = []
    for row in forecast_rows:
        out = dict(row)
        concs = dict(row.get("concentrations") or {})
        horizon = int(row["horizon_hours"])
        target_ts = pd.Timestamp(row["target_ts"])
        is_contiguous_bilstm = row.get("model_family") == "BiLSTM" or horizon <= 6

        if is_contiguous_bilstm and not hist_lookup.empty:
            avg_concs: dict[str, float | None] = {}
            valid_counts: dict[str, int] = {}
            for pol in ("pm25", "pm10", "no2", "o3"):
                win_hours = AVERAGING_HOURS[pol]
                win_times = pd.date_range(target_ts - pd.Timedelta(hours=win_hours - 1), target_ts, freq="1h")
                vals: list[float] = []
                for wt in win_times:
                    if wt in pred_series_by_ts and pol in pred_series_by_ts[wt]:
                        v = pred_series_by_ts[wt][pol]
                        if v is not None and np.isfinite(v):
                            vals.append(float(v))
                    elif wt in hist_lookup.index and pol in hist_lookup.columns:
                        v = hist_lookup.loc[wt, pol]
                        if pd.notna(v) and np.isfinite(v):
                            vals.append(float(v))
                valid_counts[pol] = len(vals)
                avg_concs[pol] = float(np.mean(vals)) if vals else concs.get(pol)

            res = calculate_aqi_from_concentrations(
                avg_concs,
                is_averaged_windows=True,
                is_forecast=True,
                valid_hour_counts=valid_counts,
            )
            out["averaged_concentrations"] = {
                k: (round(v, 2) if v is not None else None) for k, v in avg_concs.items()
            }
            out["valid_window_hours"] = valid_counts
        else:
            res = calculate_aqi_from_concentrations(
                concs,
                is_averaged_windows=False,
                is_forecast=True,
            )

        out["aqi"] = res.aqi
        out["aqi_category"] = res.category
        out["dominant_pollutant"] = res.dominant_pollutant
        out["sub_indices"] = res.sub_indices
        out["is_forecast"] = res.is_forecast
        out["is_official_daily_aqi"] = res.is_official_daily_aqi
        out["aqi_completeness_status"] = res.completeness_status
        out["aqi_methodology"] = res.methodology
        out["aqi_qualification_note"] = res.qualification_note
        out["health_advisory"] = res.health_advisory

        intervals = row.get("intervals")
        if isinstance(intervals, dict) and intervals:
            lo_concs = {pol: (intervals[pol]["lo"] if pol in intervals else None) for pol in concs}
            hi_concs = {pol: (intervals[pol]["hi"] if pol in intervals else None) for pol in concs}
            lo_res = calculate_aqi_from_concentrations(lo_concs, is_averaged_windows=False, is_forecast=True)
            hi_res = calculate_aqi_from_concentrations(hi_concs, is_averaged_windows=False, is_forecast=True)
            out["aqi_interval"] = {
                "lo": lo_res.aqi,
                "hi": hi_res.aqi,
            }
        else:
            out["aqi_interval"] = None

        enriched.append(out)
    return enriched


__all__ = [
    "AQI_CATEGORIES",
    "AVERAGING_HOURS",
    "CPCB_BREAKPOINTS",
    "MIN_VALID_HOURS",
    "POLLUTANT_DISPLAY_NAMES",
    "POLLUTANT_UNITS",
    "AQICalculationResult",
    "aqi_category_and_advisory",
    "calculate_aqi_from_concentrations",
    "compute_sub_index",
    "estimate_forecast_aqi_rows",
]
