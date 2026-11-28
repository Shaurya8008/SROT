"""Show the Delhi government's reported AQI and station freshness."""

from html import escape

import pandas as pd
import streamlit as st

from src.data.delhi_aqi import IST, delhi_summary, fetch_live_aqi, normalise_live_aqi

# Feed freshness for this display, independent of the portal's reporting flag.
FRESH_FOR = pd.Timedelta(hours=2)
VERY_POOR_AQI = 301
SHANGHAI_PLAN = (
    "https://www.shanghai.gov.cn/gwk/search/content/1c8313a77dc14be49b7480db1fc9c1a6"
)
CAQM_ORDERS = "https://caqm.nic.in/landingpage/pages/home"
PORTAL_LINK = "[Delhi government AQI · stations](https://aqi.delhi.gov.in/stations)"


POLLUTANT_CHECKS = {
    "PM2.5": (
        "Compare nearby monitors and wind. Check for a verified local fire or a rise across multiple stations aligned with upwind smoke.",
        "If local open burning is confirmed, ask the responsible team to stop it safely. If evidence points to regional transport, share the episode with the regional air-quality team for coordinated review.",
    ),
    "PM10": (
        "Look for active construction, uncovered material or trucks, and visible road dust near the monitor.",
        "If dust is confirmed, cover stockpiles and loads, suppress dust at the site, and target accumulated road dust for mechanical cleaning.",
    ),
    "NO2": (
        "Compare rush-hour and nearby monitor readings. Check for idling traffic, diesel generators or other combustion.",
        "If vehicle idling is observed, reduce idling at that location. If a generator or other equipment is implicated, verify its operation and emissions controls.",
    ),
    "CO": (
        "Check for incomplete combustion, such as idling vehicles, diesel equipment or open burning.",
        "If an emitting activity is confirmed, refer it for correction and recheck the monitor afterward.",
    ),
    "SO2": (
        "Compare nearby monitors and wind, and check whether a documented fuel-burning facility was operating upwind.",
        "If a specific source is confirmed, have the responsible team inspect its fuel use and emissions controls.",
    ),
}
DEFAULT_CHECK = (
    "Compare this station with nearby monitors and check the pollutant records before dispatching.",
    "Use local evidence to identify the emitting activity, then select a control that addresses it.",
)
REVIEW_TEAMS = {
    "PM2.5": "Municipal field team for a local report, or NCR air-quality coordination for suspected transport",
    "PM10": "Municipal dust team, road-maintenance team or site operator",
    "NO2": "Traffic or transport team, or the operator of suspected combustion equipment",
    "CO": "Municipal field team or the operator of suspected combustion equipment",
    "SO2": "Pollution control field team",
}
RECHECK = (
    "Log what was found and compare the next reported reading with nearby stations."
)
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def normalize_pollutant(value):
    if pd.isna(value):
        return None
    name = "".join(str(value).upper().translate(SUBSCRIPTS).replace("_", "").split())
    return {
        "PM25": "PM2.5",
        "PM2.5": "PM2.5",
        "PM10": "PM10",
        "NO2": "NO2",
        "CO": "CO",
        "SO2": "SO2",
        "O3": "O3",
        "NH3": "NH3",
        "PB": "Pb",
    }.get(name)


def pollutant_guidance(pollutant, *, include_followup=False):
    check, response = POLLUTANT_CHECKS.get(pollutant, DEFAULT_CHECK)
    st.markdown(f"**Check first**  \n{check}")
    st.markdown(f"**If confirmed**  \n{response}")
    if include_followup:
        team = REVIEW_TEAMS.get(pollutant, "Local air-quality review team")
        st.markdown(f"**Suggested team**  \n{team}")
        st.markdown(f"**Follow-up**  \n{RECHECK}")


def driver_summary(fresh):
    st.subheader("What’s driving AQI?")
    counts = fresh.predominant_pollutant.dropna().value_counts()
    if counts.empty:
        st.caption(
            "The portal did not supply a recognized lead pollutant for any fresh station."
        )
        return
    leading = counts[counts.eq(counts.max())]
    with st.container(border=True):
        st.write(
            f"{', '.join(leading.index)} led at {int(leading.iloc[0])} "
            f"of {int(counts.sum())} fresh stations with a reported lead pollutant"
            + (" each." if len(leading) > 1 else ".")
        )
        st.caption(
            " · ".join(f"{pollutant} {count}" for pollutant, count in counts.items())
        )
        st.caption(
            "These counts show which pollutants set the station AQI most often. Emission sources are unconfirmed."
        )
        for pollutant in leading.index:
            if len(leading) > 1:
                st.markdown(f"#### {pollutant}")
            pollutant_guidance(pollutant)


@st.cache_data(ttl=300, show_spinner=False)
def portal_snapshot():
    payload = fetch_live_aqi(timeout=8, retries=1)
    if not payload["data"].get("stations"):
        raise RuntimeError("The portal did not return stations")
    return payload


def as_ist(value):
    stamp = pd.to_datetime(value, utc=True, errors="coerce")
    return stamp.tz_convert(IST) if pd.notna(stamp) else pd.NaT


def format_stamp(stamp):
    return stamp.strftime("%d %b %Y, %H:%M IST") if pd.notna(stamp) else "Unavailable"


def station_status(payload, now):
    stations = normalise_live_aqi(payload)
    # A feed-level timestamp cannot establish when an individual monitor last read.
    stamps = [
        station.get("last_reading_time") for station in payload["data"]["stations"]
    ]
    stations["updated"] = pd.to_datetime(
        stamps, utc=True, errors="coerce", format="mixed"
    ).tz_convert(IST)
    stations["aqi"] = pd.to_numeric(stations.aqi, errors="coerce")
    stations["predominant_pollutant"] = stations.predominant_pollutant.map(
        normalize_pollutant
    )
    stations["status"] = "Fresh"
    age = now - stations.updated
    stations.loc[
        age.gt(FRESH_FOR) | stations.updated.dt.date.lt(now.date()), "status"
    ] = "Delayed"
    stations.loc[age.isna() | age.lt(pd.Timedelta(0)), "status"] = (
        "Timestamp unverified"
    )
    stations.loc[~stations.aqi.between(0, 500), "status"] = "AQI unavailable"
    stations.loc[~stations.is_reporting.eq(True), "status"] = "Not reporting"
    return stations


def action_status(title, detail):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(detail)


def hotspot_review(stations):
    fresh = stations[stations.status.eq("Fresh")]
    driver_summary(fresh)
    hotspots = fresh[fresh.aqi.ge(VERY_POOR_AQI)]
    hotspots = hotspots.sort_values(
        ["aqi", "updated", "station_name"], ascending=[False, False, True]
    )
    if hotspots.empty:
        action_status(
            "No fresh hotspot to review",
            "No fresh station reported AQI 301 or higher. Use the station table below to see current readings.",
        )
        return

    st.subheader("Priority stations")
    st.caption(
        f"{len(hotspots)} monitoring locations at AQI 301 or higher. Start with the highest reported readings."
    )
    for row in hotspots.head(3).itertuples(index=False):
        with st.container(border=True):
            category = "Severe" if row.aqi >= 401 else "Very Poor"
            banner_cls = "hotspot-banner hotspot-banner--severe" if row.aqi >= 401 else "hotspot-banner"
            pollutant = (
                row.predominant_pollutant
                if pd.notna(row.predominant_pollutant) and row.predominant_pollutant
                else "unavailable"
            )
            st.html(
                f'<div class="{banner_cls}">'
                f'<span class="hotspot-banner__title">{escape(str(row.station_name))}</span>'
                f'<span class="hotspot-banner__pill">AQI {row.aqi:.0f} · {escape(category)}</span>'
                f"</div>"
            )
            st.caption(
                f"Reported {format_stamp(row.updated)} · Lead pollutant: {pollutant} · Source: unconfirmed"
            )
            pollutant_guidance(pollutant, include_followup=True)
    if len(hotspots) > 3:
        st.caption(
            "The station table below shows the rest of the locations. It is sorted by reported AQI."
        )
    with st.expander("How the response workflow works"):
        st.write(
            "Shanghai’s heavy-pollution plan coordinates monitoring, response by the responsible "
            "teams and review after an episode. SROT applies that workflow to Delhi station checks. "
            "Field verification determines the response, and the next reading helps assess what changed."
        )
        st.markdown(
            f"[Shanghai emergency response plan]({SHANGHAI_PLAN}) · "
            f"[CAQM orders for Delhi–NCR]({CAQM_ORDERS})"
        )
    st.markdown(
        "[Official AQI categories and methodology](https://aqi.delhi.gov.in/about)"
    )


def show_today():
    st.subheader("Action plan of the day", anchor="action-plan-of-the-day")
    action_panel = st.container()
    st.button(
        "Check for updates",
        help="The portal snapshot is checked at most once every five minutes.",
    )
    try:
        with st.spinner("Checking the Delhi AQI feed…"):
            payload = portal_snapshot()
        st.session_state.today_last_snapshot = payload
        cached = False
    except RuntimeError:
        payload = st.session_state.get("today_last_snapshot")
        if payload is None:
            st.warning(
                "The Delhi AQI feed could not be reached. Check for updates or open the government portal."
            )
            with action_panel:
                action_status(
                    "AQI feed unavailable",
                    "Use Check for updates to retry or open the Delhi AQI portal below.",
                )
            st.markdown(PORTAL_LINK)
            return
        cached = True
        st.warning(
            "The Delhi AQI feed could not be reached. Showing the last snapshot loaded in this session."
        )

    now = pd.Timestamp.now(tz=IST)
    city = delhi_summary(payload)
    updated = as_ist(city.get("last_updated"))
    fresh_snapshot = (
        pd.notna(updated)
        and updated.date() == now.date()
        and pd.Timedelta(0) <= now - updated <= FRESH_FOR
    )
    if not fresh_snapshot:
        st.warning(
            "The portal snapshot is delayed or its timestamp could not be verified."
        )
    stations = station_status(payload, now)
    fresh = stations.status.eq("Fresh")
    city_aqi = pd.to_numeric(city.get("current_aqi"), errors="coerce")
    current = not cached and fresh_snapshot
    with action_panel:
        if cached:
            action_status(
                "AQI feed unavailable",
                f"The portal could not be reached. The last snapshot loaded was {format_stamp(updated)}.",
            )
        elif not fresh_snapshot:
            action_status(
                "Waiting for fresh AQI",
                f"Last portal update: {format_stamp(updated)}. A hotspot card requires a verified, same-day update within two hours.",
            )
        else:
            hotspot_review(stations)
    city_col, coverage_col = st.columns(2)
    city_col.metric(
        "Delhi AQI" if current else "Delhi AQI · previous snapshot",
        f"{city_aqi:.0f}" if pd.notna(city_aqi) and 0 <= city_aqi <= 500 else "—",
    )
    city_col.caption(str(city.get("category") or "Category unavailable"))
    coverage_col.metric(
        "Fresh reporting stations"
        if current
        else "Fresh stations in previous snapshot",
        f"{fresh.sum()} / {len(stations)}",
    )
    coverage_col.caption("Dated today in IST and no more than two hours old.")
    st.caption(f"Portal updated {format_stamp(updated)} · Checked {format_stamp(now)}")

    st.subheader("Station readings")
    controls = st.columns([1.6, 1])
    query = controls[0].text_input("Find a station", placeholder="Example: Anand Vihar")
    only_fresh = controls[1].checkbox(
        "Fresh readings only", value=current, disabled=not current
    )
    visible = stations[fresh] if only_fresh else stations
    if query.strip():
        visible = visible[
            visible.station_name.str.contains(
                query.strip(), case=False, regex=False, na=False
            )
        ]
    if visible.empty:
        st.info(
            "No stations match these filters. Clear the search or include all stations."
        )
    else:
        display = visible.sort_values(
            ["aqi", "station_name"], ascending=[False, True]
        ).copy()
        display.loc[
            display.status.isin(["Not reporting", "AQI unavailable"]),
            ["aqi", "category", "predominant_pollutant"],
        ] = None
        display["updated"] = display.updated.map(format_stamp)
        if not current:
            display["status"] = display.status.replace("Fresh", "Previous snapshot")
        display = display.rename(
            columns={
                "station_name": "Station",
                "aqi": "AQI",
                "category": "Category",
                "predominant_pollutant": "Lead pollutant",
                "updated": "Last reading (IST)",
                "status": "Status",
            }
        )
        st.dataframe(
            display[
                [
                    "Station",
                    "AQI",
                    "Category",
                    "Lead pollutant",
                    "Last reading (IST)",
                    "Status",
                ]
            ],
            hide_index=True,
            width="stretch",
            column_config={"AQI": st.column_config.NumberColumn(format="%.0f")},
        )

    with st.expander("How this relates to ward estimates"):
        st.write(
            "Today shows the AQI published for each monitoring location. It uses the station’s own readings. "
            "The winter atlas estimates PM2.5 between monitoring locations. Its held-out hourly average miss "
            "was 38.67 µg/m³. A station’s AQI describes conditions at that monitor, and coverage varies across wards."
        )
        st.write(
            "The lead pollutant identifies what drove the station’s AQI. Identifying its source needs separate evidence."
        )
    st.markdown(PORTAL_LINK)
