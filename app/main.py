"""Streamlit entry point for SROT's Delhi winter atlas."""

import json
import sys
from functools import partial
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.action.actions import action_for
from src.data.synthetic import ACTIONS, COLORS, SCENARIOS, SOURCES, make_wards, simulate

from app.alerts import show_alerts
from app.graphics import INK, PALETTE, UNIT, frame, timeline
from app.predictive_ai import show_predictive_air_intelligence
from app.source_evidence import nearest_fresh_pollutant
from app.today import POLLUTANT_CHECKS, show_today, station_status

ASSETS = ROOT / "app/assets"
STATION_DAILY = ROOT / "data/processed/station_daily.csv"
LIVE_PM25 = ROOT / "data/processed/live_pm25_snapshot.json"
WARD_STATIC = ROOT / "data/processed/ward_static.parquet"
ACTION_VALIDATION = ROOT / "data/processed/daily_action_validation.json"
SHARES = ROOT / "data/processed/source_shares.parquet"
CONFIG = {"displayModeBar": False, "scrollZoom": False}
st.set_page_config(page_title="SROT · Delhi air atlas", page_icon="🌫️", layout="wide")
st.html(ROOT / "app/style.css")


@st.cache_data
def archive():
    geo = json.loads((ASSETS / "wards.json").read_text())
    daily = pd.read_csv(ASSETS / "ward_daily.csv", index_col="date", parse_dates=True)
    names = {f["id"]: f["properties"]["WardName"] for f in geo["features"]}
    return geo, daily, names


@st.cache_data
def station_days():
    daily = pd.read_csv(STATION_DAILY, dtype={"ward": str}, parse_dates=["date"])
    stations = pd.read_csv(ROOT / "configs/stations_meta.csv")[
        ["station_id", "station_name"]
    ]
    return daily.merge(stations, on="station_id", validate="m:1")


@st.cache_data
def synthetic_day(scenario):
    geo, wards = make_wards()
    day = pd.concat([simulate(wards, h, scenario).assign(hour=h) for h in range(24)])
    return geo, wards, day


def heading(title, detail):
    st.html(f'<div class="plate"><h1>{escape(title)}</h1><p>{escape(detail)}</p></div>')


def dossier(kicker, title, value, stats):
    rows = "".join(
        f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in stats
    )
    st.html(
        f'<div class="dossier"><span class="kicker">{escape(kicker)}</span>'
        f'<h2>{escape(title)}</h2><div class="reading">{value:,.1f}<small>{UNIT}</small></div>'
        f'<dl class="stats">{rows}</dl></div>'
    )


map_component = st.components.v2.component(
    "srot_ward_map",
    html='<div class="map"><canvas aria-label="Ward concentration map. Use the ward selector for keyboard navigation."></canvas><button type="button"></button><output hidden></output></div>',
    css="""
    .map { position:relative; width:100%; }
    canvas { width:100%; height:400px; display:block; }
    button,output { position:absolute; padding:5px 9px; background:#faf8f1; border:1px solid #b6c1b6;
                    color:#173d38; font:12px Arial,sans-serif; }
    button { right:10px;top:10px;cursor:pointer;border-radius:3px; }
    output { right:10px;bottom:10px;pointer-events:none; }
    """,
    js=(ROOT / "app/ward_map.js").read_text(),
)


def select_on_map(map_key, ward_key):
    picked = st.session_state[map_key].picked
    if picked:
        st.session_state[ward_key] = str(picked)


def show_map(geo, values, names, ward, prefix, stations=None):
    key = prefix + "_map"
    points = [] if stations is None else stations[["lon", "lat"]].values.tolist()
    map_component(
        key=key,
        data={
            "geo": geo,
            "values": values.to_dict(),
            "names": names,
            "selected": ward,
            "stations": points,
            "palette": PALETTE,
            "landmarks": prefix in {"atlas", "recent"},
        },
        on_picked_change=partial(select_on_map, key, prefix + "_ward"),
    )
    st.html(
        f'<div class="scale"><span>{values.min():.0f}</span><i></i>'
        f"<span>{values.max():.0f} {UNIT}</span></div>"
    )


def winter():
    geo, daily, names = archive()
    heading(
        "Delhi’s winter air",
        "Explore how estimated fine-particle pollution changed across 250 municipal wards from October 2025 to February 2026.",
    )
    dates, wards, compare = st.columns([1, 1.25, 1.25])
    date = dates.date_input(
        "Archive date · IST",
        pd.Timestamp("2025-11-01").date(),
        min_value=daily.index.min().date(),
        max_value=daily.index.max().date(),
        format="DD/MM/YYYY",
    )
    day = pd.Timestamp(date)
    options = sorted(names, key=names.get)

    def label(i):
        return f"{names[i]} · {int(i):03}"

    ward = wards.selectbox(
        "Inspect ward",
        options,
        index=options.index("206"),
        format_func=label,
        key="atlas_ward",
    )
    other = compare.selectbox(
        "Compare with",
        ["median", *[i for i in options if i != ward]],
        format_func=lambda i: "Median across wards" if i == "median" else label(i),
    )
    values = daily.loc[day]
    reference = daily.median(axis=1) if other == "median" else daily[other]
    ref_name = "Ward median" if other == "median" else names[other]
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.html('<div class="kicker">Daily mean PM2.5 · MCD ward boundaries</div>')
        show_map(geo, values, names, ward, "atlas")
        st.caption(
            "Colours span the selected day’s range. Select a ward on the map or use the search above."
        )
    with right:
        delta = values[ward] - reference.at[day]
        prior = daily[ward].shift(1).at[day]
        change = (
            "First archive day"
            if pd.isna(prior)
            else f"{values[ward] - prior:+.1f} {UNIT}"
        )
        dossier(
            f"Ward {int(ward):03}  /  {day:%d %b %Y}",
            names[ward],
            values[ward],
            [
                ("Daily estimate", "24 hourly values"),
                ("Change from previous day", change),
                (f"Difference from {ref_name.lower()}", f"{delta:+.1f} {UNIT}"),
                (
                    "Rank by concentration",
                    f"{int(values.rank(ascending=False, method='min')[ward])} of {len(values)}",
                ),
            ],
        )
        st.caption(
            "Nearby CPCB stations contribute to each hourly estimate in proportion to inverse squared distance."
        )
    monitored = (
        station_days().query("ward == @ward") if STATION_DAILY.is_file() else None
    )
    with right:
        if monitored is None:
            st.caption(
                "Measured station overlays are available with the local research data."
            )
        elif monitored.empty:
            st.caption("This ward has no station in the 32-monitor winter analysis.")
        else:
            for station, records in monitored.groupby("station_name"):
                current = records[records.date == day]
                if current.empty:
                    st.caption(f"{station} monitor · no valid reading on this date.")
                else:
                    reading = current.iloc[0]
                    st.caption(
                        f"{station} monitor · measured mean {reading['mean']:.1f} {UNIT} across {reading.hours} of 24 hours."
                    )
    st.subheader("Through the winter")
    trends = pd.DataFrame(
        {
            label(ward): daily[ward],
            "Median across wards" if other == "median" else label(other): reference,
        }
    )
    if (
        monitored is not None
        and not monitored.empty
        and st.checkbox("Overlay measured station means")
    ):
        for station, records in monitored.groupby("station_name"):
            trends[f"{station} · measured"] = records.set_index("date")["mean"]
        st.caption(
            "Monitor lines average available readings. The selected-day detail gives the hours reported. These monitors also feed the IDW estimates."
        )
    st.plotly_chart(timeline(trends, day), theme=None, config=CONFIG)
    st.download_button(
        "Download comparison · CSV",
        trends.rename_axis("date_IST").to_csv().encode(),
        f"srot-PM25-daily-ward-{ward}-vs-{other}.csv",
        "text/csv",
    )
    with st.expander("Data and cartography"):
        st.write(
            "Each value averages 24 hourly IDW estimates at the ward centroid. The median weights each ward equally. Values are rounded to 0.1 µg/m³ before display. Boundaries have been simplified for the map."
        )
        st.markdown(
            "[GSDL Delhi ward map via OpenCity](https://staging.opencity.in/ca/dataset/delhi-wards-information/resource/21fff296-b1f4-4dbc-bbd1-189cf572717a) · [Project methods and sources](https://github.com/Shaurya8008/SROT/blob/main/docs/PROGRESS.md)"
        )


def validation():
    summary = json.loads((ROOT / "reports/model_a_summary.json").read_text())
    heading(
        "The station test",
        f"How close can we get to a monitor’s reading when we hide that station? Both methods estimated the same {summary['n_rows']:,} hourly observations across {summary['n_stations']} held-out stations.",
    )
    metric = st.radio("Compare errors", ["MAE", "RMSE"], horizontal=True)
    col = metric.lower()
    st.caption(
        {
            "MAE": "Mean absolute error averages the size of each miss. Lower values are better.",
            "RMSE": "Root mean square error gives larger misses more weight. Lower values are better.",
        }[metric]
    )
    pooled = summary["pooled"]
    left, right = st.columns(2)
    for container, method, name in [
        (left, "idw", "Inverse-distance weighting"),
        (right, "lightgbm", "LightGBM correction"),
    ]:
        with container:
            dossier(
                "All held-out station-hours",
                name,
                pooled[method][col],
                [(f"Pooled {metric}", f"{summary['n_stations']} station folds")],
            )
    winner = (
        "LightGBM correction"
        if pooled["lightgbm"][col] < pooled["idw"][col]
        else "IDW"
    )
    st.caption(
        f"LightGBM had lower RMSE at {summary['stations_with_lower_lightgbm_rmse']} of {summary['n_stations']} held-out stations. Lower pooled {metric}: {winner}."
    )
    if not (ROOT / "reports/model_a_folds.csv").is_file():
        st.info(
            "The local research dashboard also includes per-station errors and test counts."
        )
        return
    folds = pd.read_csv(ROOT / "reports/model_a_folds.csv").merge(
        pd.read_csv(ROOT / "configs/stations_meta.csv")[["station_id", "station_name"]],
        on="station_id",
        validate="1:1",
    )
    st.subheader("Where the methods differ")
    station = st.selectbox(
        "Held-out station", folds.sort_values("station_name").station_name
    )
    row = folds.set_index("station_name").loc[station]
    st.write(
        f"At **{station}**, IDW scored **{row['idw_' + col]:.2f}** and LightGBM scored **{row['lightgbm_' + col]:.2f} {UNIT}** across {int(row.n_test):,} station-hours."
    )
    display = folds[["station_name", "n_test", "idw_" + col, "lightgbm_" + col]].copy()
    display.columns = ["Station", "Hours", "IDW", "LightGBM"]
    st.dataframe(
        display.sort_values("Station"),
        hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(format="%.2f")
            for name in ["IDW", "LightGBM"]
        },
    )
    st.caption(
        f"The archive uses IDW. LightGBM lowered RMSE at {summary['stations_with_lower_lightgbm_rmse']} of {summary['n_stations']} stations. These scores evaluate historical spatial estimates using same-hour readings at other stations."
    )
    st.download_button(
        "Download station scores · CSV",
        folds.to_csv(index=False).encode(),
        "srot-held-out-station-scores.csv",
        "text/csv",
    )


@st.cache_data
def load_pipeline_shares(path, modified_ns):
    from src.data.reader import load_source_shares

    saved = load_source_shares(path)
    saved["ward"] = saved.ward.astype(str)
    saved["ts"] = pd.to_datetime(saved.ts)
    return saved


def pipeline_sources():
    geo, _, names = archive()
    saved = load_pipeline_shares(SHARES, SHARES.stat().st_mtime_ns)
    saved = saved[saved.ward.isin(names)].sort_values("ts")
    if saved.empty or saved.duplicated(["ward", "ts"]).any():
        st.warning(
            "The source file needs unique ward-hours on the mapped 2022 MCD boundaries."
        )
        return
    # A changed model output must not silently make proxy shares operational.
    validation_path = ROOT / "reports/source_validation.json"
    validation = json.loads(validation_path.read_text()) if validation_path.is_file() else {}
    if not validation.get("approved_for_display"):
        st.error(
            "Source attribution is not validated for ward decisions. Proxy percentages "
            "and source-specific dispatch actions are withheld."
        )
        st.caption("Independent source evidence and predeclared event tests are required before display.")
        with st.expander("Why these source shares are withheld"):
            for reason in validation.get("reasons", []):
                st.write(f"• {reason}")
        return
    if saved["dominant"].nunique() == 1:
        source = str(saved["dominant"].iloc[0])
        st.error(
            f"The experimental source model labels {source} as dominant in all "
            f"{len(saved):,} ward-hours. This fails a basic plausibility check, so its "
            "percentages and source-specific field actions are withheld."
        )
        st.caption(
            "The file is a model proxy, not measured chemical composition. "
            "Validate the feature groups and independent source evidence before displaying shares."
        )
        return
    stamp = st.selectbox(
        "Pipeline timestamp · IST",
        saved.ts.unique(),
        format_func=lambda t: pd.Timestamp(t).strftime("%d %b %Y · %H:%M"),
    )
    snapshot = saved.loc[saved.ts == stamp].set_index("ward")
    ward = st.selectbox(
        "Pipeline ward",
        sorted(snapshot.index, key=names.get),
        format_func=names.get,
        key="pipeline_ward",
    )
    row = snapshot.loc[ward]
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        show_map(geo, snapshot["PM2.5"], names, ward, "pipeline")
    with right:
        dossier(
            "Pipeline source estimates",
            names[ward],
            row["PM2.5"],
            [(s, f"{row[s]:.1%}") for s in SOURCES],
        )
        rec = row.to_dict()
        rec["pm25"] = rec.get("PM2.5", 0)
        action_text = action_for(rec)
        conf = str(row.get("confidence", "low")).lower()
        dominant = str(row.get("dominant", "Mixed"))
        dom_share = float(row.get(dominant, 0) or 0)
        accent = COLORS.get(dominant, INK)
        lead = (
            f"Verification required · {dominant} ({dom_share:.0%})"
            if conf == "low"
            else f"{dominant} leads · {dom_share:.0%} estimated share"
        )
        meta_parts = []
        if pd.notna(row.get("lo")) and pd.notna(row.get("hi")):
            meta_parts.append(f"Range {row.lo:.0f}–{row.hi:.0f} {UNIT}")
        if pd.notna(row.get("nearest_km")):
            meta_parts.append(f"Nearest monitor {row.nearest_km:.2f} km")
        meta_html = (
            f'<div class="action-card__meta">{escape(" · ".join(meta_parts))}</div>'
            if meta_parts
            else ""
        )
        st.html(
            f'<div class="action-card action-card--{escape(conf)}" style="--card-accent:{accent}">'
            f'<div class="action-card__head">'
            f'<span class="action-card__kicker">Aaj ka action · Field dispatch</span>'
            f'<span class="action-card__badge">{escape(conf)} confidence</span>'
            f"</div>"
            f'<div class="action-card__bodywrap">'
            f'<p class="action-card__lead">{escape(lead)}</p>'
            f'<p class="action-card__body">{escape(action_text)}</p>'
            f"{meta_html}"
            f"</div>"
            f"</div>"
        )
        st.caption(
            "Model-based source proxies (TreeSHAP + pollutant fingerprints). Confirm locally before enforcement."
        )
    series = saved[
        saved.ward.eq(ward)
        & saved.ts.dt.normalize().eq(pd.Timestamp(stamp).normalize())
    ]
    st.subheader("Estimated shares across the day")
    st.line_chart(series.set_index("ts")[SOURCES].mul(100), y_label="Source share (%)")


def source_attribution_page():
    heading(
        "Estimated source mix",
        "Explore model-based source proxies for an individual ward and timestamp.",
    )
    pipeline_sources()


def sources():
    if SHARES.is_file() and st.toggle("Explore pipeline source estimates"):
        source_attribution_page()
        return
    heading(
        "Source scenarios",
        "Explore how traffic, dust, burning, industry and regional smoke vary across a simulated day.",
    )
    scenario_col, hour_col, ward_col = st.columns([1.25, 1.2, 1])
    scenario = scenario_col.selectbox("Synthetic scenario", list(SCENARIOS))
    hour = hour_col.slider("Hour of day · IST", 0, 23, 20, format="%02d:00")
    geo, wards, day = synthetic_day(scenario)
    snapshot = day[day.hour == hour].set_index("ward")
    ids = sorted(snapshot.index)
    ward = ward_col.selectbox(
        "Synthetic ward",
        ids,
        index=ids.index(snapshot["PM2.5"].idxmax()),
        key="demo_ward",
    )
    st.caption(
        f"Synthetic data · {len(ids)} simulated grid cells. The scenario generator sets each source contribution."
    )
    left, right = st.columns([1.4, 1], gap="large")
    row = snapshot.loc[ward]
    with left:
        stations = (
            wards[wards.has_station]
            if st.checkbox("Mark simulated stations", value=True)
            else None
        )
        show_map(geo, snapshot["PM2.5"], {w: w for w in ids}, ward, "demo", stations)
    with right:
        shares = (
            row[SOURCES].astype(float).div(row["PM2.5"]).sort_values(ascending=False)
        )
        dossier(
            f"Simulated ward {ward} / {hour:02}:00 IST",
            "Source mix",
            row["PM2.5"],
            [(s, f"{value:.1%}") for s, value in shares.items()],
        )
        st.caption(f"Illustrative PM2.5 range {row.lo:.0f}–{row.hi:.0f} {UNIT}.")
    st.subheader("How the mix changes")
    trend = day[day.ward == ward].sort_values("hour")
    fig = go.Figure()
    for source in SOURCES:
        fig.add_scatter(
            x=trend.hour,
            y=trend[source],
            stackgroup="source",
            name=source,
            line={"color": COLORS[source], "width": 1},
            hovertemplate="%{y:.1f} µg/m³<extra>%{fullData.name}</extra>",
        )
    frame(fig, 285)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Hour · IST", dtick=3)
    fig.update_yaxes(title=f"PM2.5 · {UNIT}")
    fig.add_vline(x=hour, line_dash="dot", line_color=INK)
    st.plotly_chart(fig, theme=None, config=CONFIG)
    with st.expander("Illustrative action for this scenario"):
        st.write(ACTIONS[row.dominant])
        st.caption(
            "Generated from the leading synthetic source. Real ward actions still need validated source estimates."
        )


@st.cache_data
def mapped_ward_features(path, modified_ns):
    fields = ["ward", "centroid_lat", "centroid_lon", "road_density_km_per_km2", "n_construction", "dist_industrial_km"]
    return (
        pd.read_parquet(path, columns=fields)
        .assign(ward=lambda rows: rows.ward.astype(str))
        .set_index("ward")
    )


def ward_pm25_evidence(snapshot, ward):
    st.subheader("What drives this estimate?")
    inputs = snapshot.get("ward_monitor_inputs", {}).get(ward, [])
    if inputs:
        for monitor in inputs:
            st.write(f"{monitor['station']} · {monitor['measured_pm25']:.1f} {UNIT}")
            st.caption(
                f"{monitor['distance_km']:.2f} km away · {monitor['weight']:.1%} model weight"
            )
        shown_weight = sum(monitor["weight"] for monitor in inputs)
        if shown_weight < 0.9995:
            st.caption(
                f"Other reporting monitors carry {1 - shown_weight:.1%} of the model weight."
            )
        st.caption(
            "Weights show each monitor’s influence on the same-hour PM2.5 estimate."
        )
    else:
        st.caption(
            "This saved snapshot has the ward estimate and coverage. A regenerated snapshot includes individual monitor inputs."
        )

    ward_source_mix(ward)


def ward_source_mix(ward):
    st.subheader("Source evidence for field review")
    st.write(
        "No measured source percentages are available for this ward-hour."
    )
    st.caption(
        "For separate Delhi-wide model source estimates, see "
        "[IITM AIRWISE](https://ews.tropmet.res.in/). Its city summary is not a measured split for this ward."
    )
    site = None
    if WARD_STATIC.is_file():
        mapped = mapped_ward_features(WARD_STATIC, WARD_STATIC.stat().st_mtime_ns)
        if ward in mapped.index:
            site = mapped.loc[ward]
    evidence = {
        "Traffic": (
            "Needs live evidence",
            "Check traffic counts or a local exhaust report.",
        ),
        "Dust": ("Needs live evidence", "Check active construction and road dust."),
        "Burning": (
            "Needs live evidence",
            "Check time-stamped reports of local open burning.",
        ),
        "Industry": (
            "Needs live evidence",
            "Check facility activity and same-hour wind direction.",
        ),
        "Regional smoke": (
            "Needs live evidence",
            "Match same-hour winds with upwind fire detections.",
        ),
    }
    if site is not None:
        payload = st.session_state.get("today_last_snapshot")
        if payload:
            nearby = nearest_fresh_pollutant(
                station_status(payload, pd.Timestamp.now(tz="Asia/Kolkata")),
                site.centroid_lat, site.centroid_lon,
            )
            if nearby:
                st.write(
                    f"**Nearest fresh AQI station:** {nearby['station_name']} "
                    f"({nearby['distance_km']:.1f} km) reports AQI {nearby['aqi']:.0f}; "
                    f"lead pollutant {nearby['predominant_pollutant']}."
                )
                st.caption(
                    f"Station reading {nearby['updated']:%d %b %H:%M IST}. "
                    "This identifies the pollutant driving that station's AQI, not the emission source or this ward's composition."
                )
                if nearby["distance_km"] > 5:
                    st.warning("The AQI station is over 5 km away; treat its pollutant as regional context only.")
                elif nearby["predominant_pollutant"] in POLLUTANT_CHECKS:
                    check, response = POLLUTANT_CHECKS[nearby["predominant_pollutant"]]
                    st.write(f"**Verify first:** {check}")
                    st.write(f"**If field evidence confirms it:** {response}")
        if pd.notna(site.road_density_km_per_km2):
            evidence["Traffic"] = (
                "Map context",
                f"{site.road_density_km_per_km2:.1f} km of mapped roads per km². Check actual traffic activity.",
            )
        if pd.notna(site.n_construction):
            evidence["Dust"] = (
                "Map context",
                f"{int(site.n_construction)} mapped construction features. Check current construction and road dust.",
            )
        if pd.notna(site.dist_industrial_km):
            evidence["Industry"] = (
                "Map context",
                f"Nearest mapped industrial area is {site.dist_industrial_km:.2f} km away. Check operations and wind.",
            )
    rows = []
    for name in SOURCES:
        status, detail = evidence[name]
        rows.append(
            f'<li style="--source-color:{COLORS[name]}"><div><strong>{escape(name)}</strong>'
            f"<span>{escape(status)}</span></div><p>{escape(detail)}</p></li>"
        )
    st.html(
        '<ul class="source-evidence" aria-label="Evidence by possible PM2.5 source">'
        + "".join(rows)
        + "</ul>"
    )
    st.caption(
        "Map context comes from static OpenStreetMap features. Total PM2.5 alone cannot resolve source percentages."
    )
    st.markdown(
        "[See how a simulated mix looks in Source Scenarios](?view=Source+scenarios)"
    )


def recent_wards():
    if not LIVE_PM25.is_file():
        return

    snapshot = json.loads(LIVE_PM25.read_text())
    start = pd.Timestamp(snapshot["window_start_ist"])
    end = pd.Timestamp(snapshot["window_end_ist"])
    now = pd.Timestamp.now(tz=end.tz)
    st.subheader("Recent ward PM2.5 estimates", anchor="recent-ward-pm25")
    st.caption(
        f"{start:%d %b %Y · %H:%M}–{end:%H:%M} IST · {snapshot['monitors']} OpenAQ/CPCB monitors reporting in the same hour."
    )
    refresh_status = LIVE_PM25.with_name("live_pm25_status.json")
    if refresh_status.is_file():
        status = json.loads(refresh_status.read_text())
        if status.get("state") == "failed":
            st.warning("The latest OpenAQ refresh failed. Showing the last successful ward snapshot with its original timestamp.")
    if end.date() != now.date() or now - end > pd.Timedelta(hours=3):
        st.warning(
            "This PM2.5 snapshot is older. The map below shows the timestamp above."
        )
    if snapshot["failed_sensor_requests"]:
        st.warning(
            "Some OpenAQ sensor requests failed. The map uses available observations."
        )
    audit = snapshot.get("ncr_audit")
    if audit:
        st.caption(
            f"Same-hour NCR coverage audit · {audit['additional_monitors']} extra monitors "
            f"outside the original study box. Wards without a monitor within 5 km went from "
            f"{audit['baseline_wards_without_monitor_5km']} to {audit['expanded_wards_without_monitor_5km']}."
        )
    st.caption(
        "Experimental interpolation at ward centroids. Coverage describes nearby monitors. Ward actions need separate alert and source validation."
    )
    geo, _, names = archive()
    wards = pd.DataFrame(snapshot["wards"]).set_index("ward")
    uncovered = int(wards.monitors_within_5km.eq(0).sum())
    st.caption(
        f"{uncovered} of {len(wards)} ward centroids had no reporting monitor within 5 km."
    )
    options = sorted(wards.index, key=names.get)
    ward = st.selectbox(
        "Inspect recent ward",
        options,
        format_func=lambda w: f"{names[w]} · {int(w):03}",
        key="recent_ward",
    )
    left, right = st.columns([1.65, 1], gap="large")
    with left:
        show_map(geo, wards.estimated_pm25, names, ward, "recent")
    with right:
        selected = wards.loc[ward]
        values = wards.estimated_pm25
        median = values.median()
        difference = round(selected.estimated_pm25 - median, 1)
        if difference:
            relative = "above" if difference > 0 else "below"
            comparison = f"{abs(difference):.1f} {UNIT} {relative} median"
        else:
            comparison = "At the ward median"
        count = int(selected.monitors_within_5km)
        dossier(
            "Hourly PM2.5 estimate",
            names[ward],
            selected.estimated_pm25,
            [
                ("Same-hour ward median", f"{median:.1f} {UNIT}"),
                ("Compared with median", comparison),
                ("Nearest reporting monitor", f"{selected.nearest_km:.2f} km"),
                ("Reporting monitors within 5 km", str(count)),
            ],
        )
        if not count:
            st.warning(
                "Low local coverage. Verify with a local monitor before acting on this estimate."
            )
        ward_pm25_evidence(snapshot, ward)
        brief = "\n".join(
            [
                f"SROT Ward Inspection Brief — {names[ward]} (Ward {int(ward):03})",
                f"Window: {start:%d %b %Y %H:%M}-{end:%H:%M} IST",
                f"Estimated PM2.5: {selected.estimated_pm25:.1f} {UNIT} ({comparison})",
                f"Nearest reporting monitor: {selected.nearest_km:.2f} km ({count} within 5 km)",
                f"Coverage status: {'Low local coverage - verify locally' if not count else 'Monitor coverage within 5 km'}",
            ]
        )
        st.download_button(
            "Download ward inspection brief · TXT",
            brief.encode(),
            f"srot-ward-{ward}-brief.txt",
            "text/plain",
        )
    st.markdown(
        "[OpenAQ hourly measurements](https://docs.openaq.org/api/operations/sensor_hourly_measurements_get_v3_sensors__sensors_id__hours_get)"
    )


def action_validation():
    if not ACTION_VALIDATION.is_file():
        return
    results = json.loads(ACTION_VALIDATION.read_text())
    alerts = results["daily_alerts"]
    sparse = alerts["all_valid_outside_5km_holdout"]
    smoke = results["regional_smoke"]["december_february_primary"]
    up = smoke["upwind_only"]["weighted_difference_ug_m3"]
    down = smoke["downwind_only_control"]["weighted_difference_ug_m3"]
    with st.expander("Evidence behind ward actions"):
        st.write(
            f"In the winter test, with monitors within 5 km removed, the research "
            f"cutoff of {alerts['cutoff_ug_m3']:.0f} µg/m³ daily mean missed "
            f"{sparse['missed_alerts']:,} of {sparse['observed_high']:,} high station-days "
            f"and generated {sparse['false_alerts']:,} false alerts among {sparse['false_alerts'] + sparse['correct_below_cutoff']:,} days below the cutoff. "
            "The daily cutoff is for model evaluation."
        )
        if up is None or down is None:
            st.write(
                "The December–February fire comparison lacked enough matched hours to validate both wind directions."
            )
        else:
            st.write(
                f"In December–February, measured PM2.5 differed by {up:+.1f} µg/m³ "
                f"with strong upwind fires and by {down:+.1f} µg/m³ in the downwind control, "
                "each compared with its matched no-fire hours."
            )
        st.caption(
            "Today's station cards use direct AQI reports. Source-specific ward actions require stronger evidence."
        )


def today():
    heading(
        "Delhi’s air today",
        "See the latest AQI reported by Delhi’s monitoring stations and when each station last updated.",
    )
    show_today()
    recent_wards()
    action_validation()


st.html(
    '<header class="mast"><div><span class="wordmark">SROT</span><small>Delhi air observatory</small></div>'
    '<span class="folio">Delhi &nbsp; / &nbsp; Air quality</span></header>'
)
def municipal_alerts():
    show_alerts()


def predictive_intelligence():
    show_predictive_air_intelligence(map_renderer=show_map)


pages = {
    "🚨 Alerts": municipal_alerts,
    "Today": today,
    "Predictive Air Intelligence": predictive_intelligence,
    "Ward atlas": winter,
    "Station benchmark": validation,
    **({"Source attribution": source_attribution_page} if SHARES.is_file() else {}),
    "Source scenarios": sources,
}
page = st.segmented_control(
    "View",
    list(pages),
    default="🚨 Alerts",
    key="view",
    bind="query-params",
    required=True,
    label_visibility="collapsed",
)
pages[page]()
st.markdown(
    "[Project brief and roadmap](https://github.com/Shaurya8008/SROT/blob/main/docs/PROGRESS.md) · [SROT on GitHub](https://github.com/Shaurya8008/SROT)"
)
