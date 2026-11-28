"""PREDICTIVE AIR INTELLIGENCE dashboard section (BiLSTM 1-6h + LightGBM 24-72h)."""
from __future__ import annotations

import json
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from src.models.aqi_calculator import (
    POLLUTANT_DISPLAY_NAMES,
    aqi_category_and_advisory,
    calculate_aqi_from_concentrations,
)
from src.utils.config import resolve

from app.graphics import CLAY, INK, TEAL, UNIT, frame

try:
    from src.models.hybrid_predictor import DEFAULT_FORECAST_DIR, DEFAULT_REPORTS_DIR
    from src.models.ward_forecaster import build_ward_detail_from_grid

    from app.forecast_service import (
        build_all_forecasts_payload,
        build_all_wards_forecast_payload,
        build_model_performance_payload,
        list_available_stations,
        list_available_wards,
    )
    _ML_IMPORT_ERROR: str | None = None
except ImportError as exc:
    build_all_forecasts_payload = None  # type: ignore[assignment]
    build_all_wards_forecast_payload = None  # type: ignore[assignment]
    build_model_performance_payload = None  # type: ignore[assignment]
    list_available_stations = None  # type: ignore[assignment]
    list_available_wards = None  # type: ignore[assignment]
    build_ward_detail_from_grid = None  # type: ignore[assignment]
    DEFAULT_FORECAST_DIR = "data/processed/forecast"
    DEFAULT_REPORTS_DIR = "reports"
    _ML_IMPORT_ERROR = str(exc)

PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}
WARDS_GEO_PATH = Path(__file__).resolve().parent / "assets" / "wards.json"

CATEGORY_COLORS = {
    "Good": "#2f7d5b",
    "Satisfactory": "#5a9a6e",
    "Moderate": "#c49a2a",
    "Poor": "#c97434",
    "Very Poor": "#b84a32",
    "Severe": "#843e3d",
}

POLLUTANT_KEYS = ("pm25", "pm10", "no2", "o3")


def _models_ready(forecast_dir: str | Path = DEFAULT_FORECAST_DIR) -> bool:
    fdir = resolve(forecast_dir)
    return (
        (fdir / "bilstm" / "weights.pt").is_file()
        and (fdir / "bilstm" / "model_config.json").is_file()
        and (fdir / "lgbm" / "lgbm_models.joblib").is_file()
        and (fdir / "lgbm" / "model_config.json").is_file()
    )


def _format_ts(ts_str: str | None) -> str:
    if not ts_str:
        return "Unavailable"
    stamp = pd.to_datetime(ts_str, errors="coerce")
    return stamp.strftime("%d %b %Y, %H:%M IST") if pd.notna(stamp) else str(ts_str)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_250_ward_grid(prefer_live: bool) -> dict[str, Any]:
    return build_all_wards_forecast_payload(prefer_live=prefer_live)


@st.cache_data
def _load_wards_geo() -> tuple[dict[str, Any], dict[str, str]]:
    geo = json.loads(WARDS_GEO_PATH.read_text(encoding="utf-8"))
    names = {str(f["id"]): str(f["properties"]["WardName"]) for f in geo["features"]}
    return geo, names


def _compute_history_aqi_series(recent_history: list[dict[str, Any]]) -> pd.DataFrame:
    if not recent_history:
        return pd.DataFrame(columns=["ts", "aqi", *POLLUTANT_KEYS])
    hist = pd.DataFrame(recent_history)
    hist["ts"] = pd.to_datetime(hist["ts"])
    hist = hist.sort_values("ts").reset_index(drop=True)
    aqis = []
    for row in hist.itertuples(index=False):
        concs = {pol: getattr(row, pol, None) for pol in POLLUTANT_KEYS}
        res = calculate_aqi_from_concentrations(concs, is_averaged_windows=False, is_forecast=False)
        aqis.append(res.aqi)
    hist["aqi"] = aqis
    return hist


def _describe_trend(
    hist_df: pd.DataFrame,
    horizons: dict[str, dict[str, Any] | None],
) -> tuple[str, str]:
    valid_hist = hist_df["aqi"].dropna() if "aqi" in hist_df.columns else pd.Series(dtype=float)
    baseline_aqi = float(valid_hist.iloc[-1]) if not valid_hist.empty else None
    h6 = (horizons.get("6h") or {}).get("predicted_aqi")
    h24 = (horizons.get("24h") or {}).get("predicted_aqi")
    h72 = (horizons.get("72h") or {}).get("predicted_aqi")

    available = [(lbl, val) for lbl, val in (("6h", h6), ("24h", h24), ("72h", h72)) if val is not None]
    if not available:
        return "Trend unavailable", "Insufficient predicted AQI values to assess trajectory."

    peak_lbl, peak_aqi = max(available, key=lambda pair: float(pair[1]))
    if baseline_aqi is not None and h6 is not None:
        delta_6h = float(h6) - baseline_aqi
        if delta_6h >= 15:
            direction = f"Rising (+{delta_6h:.0f} AQI points by +6h)"
        elif delta_6h <= -15:
            direction = f"Easing ({delta_6h:+.0f} AQI points by +6h)"
        else:
            direction = f"Steady ({delta_6h:+.0f} AQI points by +6h)"
    elif h6 is not None and h72 is not None:
        delta = float(h72) - float(h6)
        direction = f"72h vs 6h shift: {delta:+.0f} AQI points"
    else:
        direction = "Forecast trajectory available"

    detail = f"Peak forecast AQI {round(peak_aqi)} at +{peak_lbl}"
    if baseline_aqi is not None:
        detail += f" (latest issue-hour proxy AQI {round(baseline_aqi)})."
    return direction, detail


def _horizon_card_html(label: str, item: dict[str, Any] | None) -> str:
    if not item or item.get("predicted_aqi") is None:
        return (
            f'<div class="dossier"><span class="kicker">{escape(label)}</span>'
            f'<h3>Unavailable</h3><div class="reading">—</div>'
            f'<dl class="stats"><div><dt>Status</dt><dd>No valid forecast</dd></div></dl></div>'
        )
    aqi = int(item["predicted_aqi"])
    cat = str(item.get("aqi_category") or "Unknown")
    dom = str(item.get("dominant_pollutant") or "—")
    model_name = str(item.get("model_name") or "—")
    color = CATEGORY_COLORS.get(cat, INK)
    status_lbl = (
        "24h/8h rolling window"
        if item.get("aqi_completeness_status") == "complete_rolling_forecast"
        else "Single-hour point proxy"
    )
    interval = (item.get("prediction_interval") or {}).get("aqi")
    interval_row = (
        f"<div><dt>p10–p90 AQI range</dt><dd>{interval['lo']}–{interval['hi']}</dd></div>"
        if isinstance(interval, dict) and interval.get("lo") is not None and interval.get("hi") is not None
        else ""
    )
    return (
        f'<div class="dossier" style="border-top-color:{color}">'
        f'<span class="kicker">{escape(label)} · {escape(model_name)}</span>'
        f'<div class="reading">{aqi}<small style="color:{color};font-weight:700">{escape(cat)}</small></div>'
        f'<dl class="stats">'
        f'<div><dt>Dominant driver</dt><dd>{escape(dom)}</dd></div>'
        f'{interval_row}'
        f'<div><dt>Target (IST)</dt><dd>{escape(_format_ts(item.get("target_timestamp")))}</dd></div>'
        f'<div><dt>Qualification</dt><dd>{escape(status_lbl)}</dd></div>'
        f'</dl></div>'
    )


def _historical_vs_predicted_aqi_chart(hist_df: pd.DataFrame, forecasts: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    if not hist_df.empty and hist_df["aqi"].notna().any():
        fig.add_scatter(
            x=hist_df["ts"],
            y=hist_df["aqi"],
            name="Historical (issue proxy AQI)",
            mode="lines",
            line={"color": INK, "width": 2},
        )
    f_df = pd.DataFrame(forecasts)
    if not f_df.empty:
        f_df["target_ts"] = pd.to_datetime(f_df["target_ts"] if "target_ts" in f_df.columns else f_df["target_timestamp"])
        bilstm = f_df[f_df["model_family"] == "BiLSTM"].sort_values("target_ts")
        lgbm = f_df[f_df["model_family"] == "LightGBM"].sort_values("target_ts")
        if not bilstm.empty:
            fig.add_scatter(
                x=bilstm["target_ts"],
                y=bilstm["predicted_aqi"],
                name="BiLSTM (1–6h forecast)",
                mode="lines+markers",
                line={"color": TEAL, "width": 2.5},
                marker={"size": 7},
            )
        if not lgbm.empty:
            lo_vals = [
                (iv or {}).get("aqi", {}).get("lo") if isinstance(iv, dict) else None
                for iv in lgbm["prediction_interval"]
            ]
            hi_vals = [
                (iv or {}).get("aqi", {}).get("hi") if isinstance(iv, dict) else None
                for iv in lgbm["prediction_interval"]
            ]
            if any(v is not None for v in lo_vals) and any(v is not None for v in hi_vals):
                fig.add_scatter(
                    x=list(lgbm["target_ts"]) + list(lgbm["target_ts"])[::-1],
                    y=list(hi_vals) + list(lo_vals)[::-1],
                    fill="toself",
                    fillcolor="rgba(174, 68, 43, 0.14)",
                    line={"width": 0},
                    name="LightGBM p10–p90 band",
                    hoverinfo="skip",
                )
            fig.add_scatter(
                x=lgbm["target_ts"],
                y=lgbm["predicted_aqi"],
                name="LightGBM (24–72h forecast)",
                mode="lines+markers",
                line={"color": CLAY, "width": 2.5, "dash": "dot"},
                marker={"size": 8, "symbol": "diamond"},
            )
    frame(fig, 310)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title_text="Estimated CPCB AQI (forecast)", rangemode="tozero")
    return fig


def _pollutant_chart(hist_df: pd.DataFrame, forecasts: list[dict[str, Any]], pollutant: str) -> go.Figure:
    fig = go.Figure()
    label = POLLUTANT_DISPLAY_NAMES.get(pollutant, pollutant.upper())
    if not hist_df.empty and pollutant in hist_df.columns:
        fig.add_scatter(
            x=hist_df["ts"],
            y=hist_df[pollutant],
            name="Observed (last 48h)",
            mode="lines",
            line={"color": INK, "width": 2},
        )
    f_df = pd.DataFrame(forecasts)
    if not f_df.empty:
        f_df["target_ts"] = pd.to_datetime(f_df["target_timestamp"])
        f_df["val"] = f_df["predicted_concentrations"].map(lambda d: (d or {}).get(pollutant))
        bilstm = f_df[f_df["model_family"] == "BiLSTM"].sort_values("target_ts")
        lgbm = f_df[f_df["model_family"] == "LightGBM"].sort_values("target_ts")
        if not bilstm.empty:
            fig.add_scatter(
                x=bilstm["target_ts"],
                y=bilstm["val"],
                name="BiLSTM (1–6h)",
                mode="lines+markers",
                line={"color": TEAL, "width": 2.2},
            )
        if not lgbm.empty:
            lo_vals = [
                ((iv or {}).get("concentrations") or {}).get(pollutant, {}).get("lo") if isinstance(iv, dict) else None
                for iv in lgbm["prediction_interval"]
            ]
            hi_vals = [
                ((iv or {}).get("concentrations") or {}).get(pollutant, {}).get("hi") if isinstance(iv, dict) else None
                for iv in lgbm["prediction_interval"]
            ]
            if any(v is not None for v in lo_vals) and any(v is not None for v in hi_vals):
                fig.add_scatter(
                    x=list(lgbm["target_ts"]) + list(lgbm["target_ts"])[::-1],
                    y=list(hi_vals) + list(lo_vals)[::-1],
                    fill="toself",
                    fillcolor="rgba(174, 68, 43, 0.14)",
                    line={"width": 0},
                    name="p10–p90 band",
                    hoverinfo="skip",
                )
            fig.add_scatter(
                x=lgbm["target_ts"],
                y=lgbm["val"],
                name="LightGBM (24–72h)",
                mode="lines+markers",
                line={"color": CLAY, "width": 2.2, "dash": "dot"},
                marker={"symbol": "diamond", "size": 7},
            )
    frame(fig, 240)
    fig.update_layout(hovermode="x unified", title={"text": f"{label} ({UNIT})", "font": {"size": 14}})
    fig.update_yaxes(title_text=UNIT, rangemode="tozero")
    return fig


def _render_ward_mode(
    prefer_live: bool,
    map_renderer: Callable[..., None] | None,
) -> dict[str, Any] | None:
    wards = list_available_wards()
    if not wards:
        st.error("250 MCD ward metadata is unavailable.")
        return None

    with st.spinner("Generating 250-ward BiLSTM (1–6h) & LightGBM (24–72h) spatial forecasts…"):
        grid = _cached_250_ward_grid(prefer_live)

    ward_options = [w["ward"] for w in wards]
    ward_labels = {
        w["ward"]: f"{w['ward_name'].title()} · Ward {int(w['ward']):03d} ({w['mcd_zone']})"
        for w in wards
    }
    default_ward = "206" if "206" in ward_options else ward_options[0]

    sel_col, horizon_col, metric_col = st.columns([1.6, 1.0, 1.0])
    selected_ward = sel_col.selectbox(
        f"Inspect ward ({len(ward_options)} MCD wards)",
        ward_options,
        index=ward_options.index(default_ward),
        format_func=lambda w: ward_labels[w],
        key="predictive_ward",
    )
    map_horizon = horizon_col.selectbox(
        "Map horizon",
        ["6h", "24h", "48h", "72h"],
        format_func=lambda h: f"+{h} ({'BiLSTM' if h == '6h' else 'LightGBM'})",
        key="predictive_map_horizon",
    )
    map_metric = metric_col.selectbox(
        "Map layer",
        ["aqi", "pm25", "pm10", "no2", "o3"],
        format_func=lambda m: "Forecast AQI" if m == "aqi" else f"{POLLUTANT_DISPLAY_NAMES.get(m, m.upper())} ({UNIT})",
        key="predictive_map_metric",
    )

    ward_rows = grid["wards"]
    ward_series = pd.Series(
        {str(r["ward"]): float(r[map_metric] if map_metric in r else r[map_horizon][map_metric]) for r in ward_rows}
    )

    if map_renderer is not None and WARDS_GEO_PATH.is_file():
        geo, names = _load_wards_geo()
        stations_df = grid["stations_df"][["lon", "lat"]] if "stations_df" in grid else None
        left_map, right_summary = st.columns([1.55, 1.0], gap="large")
        with left_map:
            st.html(
                f'<div class="kicker">All {len(ward_rows)} Delhi MCD wards · +{map_horizon} forecast '
                f'({ "AQI" if map_metric == "aqi" else POLLUTANT_DISPLAY_NAMES.get(map_metric, map_metric) })</div>'
            )
            map_renderer(geo, ward_series, names, str(selected_ward), "predictive", stations_df)
            st.caption(
                f"Click any of the {len(ward_rows)} wards on the map or use the selector above. "
                f"Interpolated via inverse-square distance across {grid['station_count']} reporting CPCB stations."
            )
        with right_summary:
            top5 = pd.DataFrame([
                {
                    "Ward": f"{r['ward_name'].title()} ({int(r['ward']):03d})",
                    "Zone": r["mcd_zone"],
                    "6h AQI": r["6h"]["aqi"],
                    "24h AQI": r["24h"]["aqi"],
                    "72h AQI": r["72h"]["aqi"],
                    "Driver": r[map_horizon]["dominant_pollutant"],
                }
                for r in ward_rows
            ]).sort_values(f"{map_horizon} AQI" if f"{map_horizon} AQI" in ["6h AQI", "24h AQI", "72h AQI"] else "6h AQI", ascending=False)
            st.subheader(f"Top hotspots across {len(ward_rows)} wards")
            st.dataframe(top5.head(8), hide_index=True, width="stretch")

    payload = build_ward_detail_from_grid(grid, str(selected_ward))
    st.info(
        f"**{payload['location']} ({payload['mcd_zone']})** · Nearest monitor: **{payload['nearest_station_name']}** "
        f"({payload['nearest_km']} km away, {payload['monitors_within_5km']} within 5 km) · "
        + " · ".join(
            f"{s['station_name']} ({s['distance_km']} km, {s['weight']:.0%})"
            for s in payload["top_contributing_stations"]
        )
    )
    with st.expander(f"View all {len(ward_rows)} Delhi wards forecast table"):
        all_tbl = pd.DataFrame([
            {
                "Ward": int(r["ward"]),
                "Ward Name": r["ward_name"].title(),
                "MCD Zone": r["mcd_zone"],
                "6h AQI": r["6h"]["aqi"],
                "6h PM2.5": r["6h"]["pm25"],
                "24h AQI": r["24h"]["aqi"],
                "48h AQI": r["48h"]["aqi"],
                "72h AQI": r["72h"]["aqi"],
                "6h Driver": r["6h"]["dominant_pollutant"],
                "Nearest Monitor (km)": r["nearest_km"],
            }
            for r in ward_rows
        ]).sort_values("Ward")
        st.dataframe(all_tbl, hide_index=True, width="stretch")

    return payload


def show_predictive_air_intelligence(
    *,
    forecast_dir: str | Path = DEFAULT_FORECAST_DIR,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    map_renderer: Callable[..., None] | None = None,
) -> None:
    """Render the PREDICTIVE AIR INTELLIGENCE section inside the SROT dashboard."""
    st.html(
        '<div class="plate"><h1>PREDICTIVE AIR INTELLIGENCE</h1>'
        '<p>Hybrid multi-horizon forecasting across all 250 Delhi MCD wards and 37 CPCB stations, '
        'combining a 2-layer PyTorch BiLSTM (1–6 hours) and 12 independent LightGBM regressors (24, 48, 72 hours) '
        'over raw PM2.5, PM10, NO2, and O3 concentrations.</p></div>'
    )

    if not _models_ready(forecast_dir):
        st.warning(
            "Forecasting models are not trained yet. Train both models before running predictions: "
            "`python scripts/prepare_forecast_data.py`, `python scripts/train_bilstm.py`, and `python scripts/train_lgbm.py`."
        )
        return

    if (
        build_all_forecasts_payload is None
        or list_available_stations is None
        or build_model_performance_payload is None
        or build_all_wards_forecast_payload is None
        or list_available_wards is None
    ):
        st.warning(f"Forecast ML dependencies are unavailable in this runtime: {_ML_IMPORT_ERROR}")
        return

    mode_col, live_col = st.columns([1.8, 1.2])
    scope = mode_col.radio(
        "Forecast granularity",
        ["All 250 Delhi Wards (Spatial IDW)", "Individual CPCB Station (37 Monitors)"],
        horizontal=True,
        key="predictive_scope",
    )
    prefer_live = live_col.checkbox(
        "Use live OpenAQ + Open-Meteo (fallback to local archive)",
        value=True,
        key="predictive_prefer_live",
    )

    try:
        if scope.startswith("All 250"):
            payload = _render_ward_mode(prefer_live, map_renderer)
            if payload is None:
                return
        else:
            stations = list_available_stations()
            if not stations:
                st.error("Station metadata is unavailable (`configs/stations_meta.csv` missing or empty).")
                return
            cpcb_stations = [s for s in stations if s.get("has_cpcb_history")] or stations
            station_labels = {s["station_id"]: f"{s['station_name']} ({s['station_id']})" for s in cpcb_stations}
            station_ids = list(station_labels)
            default_idx = station_ids.index("site_301") if "site_301" in station_ids else 0
            selected_sid = st.selectbox(
                f"Monitoring station ({len(station_ids)} CPCB stations)",
                station_ids,
                index=default_idx,
                format_func=lambda sid: station_labels[sid],
                key="predictive_station_id",
            )
            with st.spinner("Generating hybrid BiLSTM + LightGBM station forecast…"):
                payload = build_all_forecasts_payload(
                    station_id=selected_sid,
                    prefer_live=prefer_live,
                )
    except FileNotFoundError as exc:
        st.warning(f"Forecast artifacts or historical observations unavailable: {exc}")
        return
    except (ValueError, RuntimeError, requests.RequestException) as exc:
        st.error(f"Could not generate forecast: {exc}")
        return

    quality = payload.get("data_quality") or {}
    # 12. Last updated & issue timestamp
    st.caption(
        f"Location: {payload.get('location', 'Delhi')} · "
        f"Issue timestamp: {_format_ts(payload.get('issue_timestamp'))} · "
        f"Last updated: {_format_ts(payload.get('generated_at_utc'))} · "
        f"Source: {quality.get('data_source', 'unknown')} · "
        f"Window: {quality.get('window_hours_available', 0)}/{quality.get('window_hours_required', 48)}h"
    )
    if quality.get("status") != "ok":
        st.warning(
            "Input observation or local coverage quality is degraded (stale reading, zero monitors within 5 km, "
            "incomplete 48h window, or missing primary pollutant). Treat forecast outputs with caution."
        )

    horizons = payload.get("horizons") or {}
    # 1–4. Next 6h, 24h, 48h, 72h AQI forecast cards (with #8 Dominant pollutant)
    c6, c24, c48, c72 = st.columns(4, gap="medium")
    c6.html(_horizon_card_html("Next 6 hours", horizons.get("6h")))
    c24.html(_horizon_card_html("Next 24 hours", horizons.get("24h")))
    c48.html(_horizon_card_html("Next 48 hours", horizons.get("48h")))
    c72.html(_horizon_card_html("Next 72 hours", horizons.get("72h")))

    hist_df = _compute_history_aqi_series(payload.get("recent_history") or [])
    forecasts = payload.get("forecasts") or []

    # 9. Predicted pollution trend & 10. Health advisory
    trend_title, trend_detail = _describe_trend(hist_df, horizons)
    peak_aqi = max((r.get("predicted_aqi") or 0) for r in forecasts) if forecasts else None
    peak_cat, advisory = aqi_category_and_advisory(peak_aqi)
    adv_color = CATEGORY_COLORS.get(peak_cat or "", INK)
    trend_col, adv_col = st.columns(2, gap="large")
    with trend_col:
        st.html(
            f'<div class="action-card" style="--card-accent:{TEAL}">'
            f'<div class="action-card__head"><span class="action-card__kicker">Predicted pollution trend</span>'
            f'<span class="action-card__badge">Forecast</span></div>'
            f'<div class="action-card__bodywrap"><p class="action-card__lead">{escape(trend_title)}</p>'
            f'<p class="action-card__body">{escape(trend_detail)}</p></div></div>'
        )
    with adv_col:
        st.html(
            f'<div class="action-card" style="--card-accent:{adv_color}">'
            f'<div class="action-card__head"><span class="action-card__kicker">CPCB Health Advisory</span>'
            f'<span class="action-card__badge" style="background:{adv_color}">{escape(peak_cat or "Unavailable")}</span></div>'
            f'<div class="action-card__bodywrap"><p class="action-card__lead">Peak forecast AQI: {escape(str(peak_aqi if peak_aqi is not None else "—"))}</p>'
            f'<p class="action-card__body">{escape(advisory or "Advisory unavailable.")}</p>'
            f'<div class="action-card__meta">All future AQI figures are model forecasts, not official 24h daily portal reports.</div></div></div>'
        )

    # 6. Historical vs predicted AQI trajectory chart
    st.subheader("Historical vs predicted AQI trajectory")
    st.plotly_chart(_historical_vs_predicted_aqi_chart(hist_df, forecasts), theme=None, config=PLOT_CONFIG)

    # 7. Individual PM2.5, PM10, NO2 and O3 charts
    st.subheader("Primary driver concentration forecasts (PM2.5, PM10, NO2, O3)")
    r1_left, r1_right = st.columns(2, gap="large")
    r2_left, r2_right = st.columns(2, gap="large")
    for container, pol in ((r1_left, "pm25"), (r1_right, "pm10"), (r2_left, "no2"), (r2_right, "o3")):
        with container:
            st.plotly_chart(_pollutant_chart(hist_df, forecasts, pol), theme=None, config=PLOT_CONFIG)

    # 5. Pollutant-wise concentration prediction table
    st.subheader("Horizon-wise pollutant & AQI forecast table")
    table_rows = []
    for item in forecasts:
        concs = item.get("predicted_concentrations") or {}
        table_rows.append({
            "Horizon": f"+{item['forecast_horizon_hours']}h",
            "Target (IST)": _format_ts(item.get("target_timestamp")),
            "Model": item.get("model_name"),
            "PM2.5 (µg/m³)": round(float(concs.get("pm25", 0.0)), 1),
            "PM10 (µg/m³)": round(float(concs.get("pm10", 0.0)), 1),
            "NO2 (µg/m³)": round(float(concs.get("no2", 0.0)), 1),
            "O3 (µg/m³)": round(float(concs.get("o3", 0.0)), 1),
            "Forecast AQI": item.get("predicted_aqi"),
            "Category": item.get("aqi_category"),
            "Dominant": item.get("dominant_pollutant"),
            "Method": "Rolling 24h/8h" if item.get("aqi_completeness_status") == "complete_rolling_forecast" else "Point proxy",
        })
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    # 11. Model performance information
    st.subheader("Model performance (held-out chronological test)")
    try:
        perf = build_model_performance_payload(reports_dir)["models"]
        bilstm_test = (perf.get("bilstm") or {}).get("test") or {}
        lgbm_test = (perf.get("lightgbm") or {}).get("test") or {}

        perf_rows = []
        for label, block in (
            ("BiLSTM · +6h", (bilstm_test.get("by_horizon") or {}).get("6h")),
            ("LightGBM · +24h", (lgbm_test.get("by_horizon") or {}).get("24h")),
            ("LightGBM · +48h", (lgbm_test.get("by_horizon") or {}).get("48h")),
            ("LightGBM · +72h", (lgbm_test.get("by_horizon") or {}).get("72h")),
        ):
            if not block:
                continue
            ov = block.get("overall") or {}
            pers = block.get("persistence_overall") or {}
            perf_rows.append({
                "Model & Horizon": label,
                "Test samples": ov.get("n"),
                "MAE": ov.get("mae"),
                "Persistence MAE": pers.get("mae"),
                "RMSE": ov.get("rmse"),
                "Persistence RMSE": pers.get("rmse"),
                "R²": ov.get("r2"),
            })
        if perf_rows:
            st.dataframe(pd.DataFrame(perf_rows), hide_index=True, width="stretch")
        with st.expander("Pollutant-wise held-out test metrics"):
            pol_rows = []
            for model_label, test_block in (("BiLSTM (1–6h)", bilstm_test), ("LightGBM (24–72h)", lgbm_test)):
                for pol, stats in (test_block.get("by_pollutant") or {}).items():
                    m = stats.get("model") or {}
                    p = stats.get("persistence") or {}
                    pol_rows.append({
                        "Model": model_label,
                        "Pollutant": POLLUTANT_DISPLAY_NAMES.get(pol, pol.upper()),
                        "MAE": m.get("mae"),
                        "Persistence MAE": p.get("mae"),
                        "RMSE": m.get("rmse"),
                        "Persistence RMSE": p.get("rmse"),
                        "R²": m.get("r2"),
                    })
            if pol_rows:
                st.dataframe(pd.DataFrame(pol_rows), hide_index=True, width="stretch")
    except FileNotFoundError:
        st.info("Evaluation reports (`reports/bilstm_evaluation.json`, `reports/lgbm_evaluation.json`) not found yet.")
