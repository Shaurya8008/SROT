"""Simulated ward-zone field team inbox and finding form."""

from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from app.operations import is_current, reading_time

API = "http://127.0.0.1:8765"
IST = "Asia/Kolkata"


def short_time(value):
    stamp = reading_time(value)
    return stamp.strftime("%d %b · %H:%M IST") if pd.notna(stamp) else "Unknown"


st.set_page_config(page_title="SROT · Field team", page_icon="🦺", layout="wide")
st.html(Path(__file__).with_name("style.css"))
st.html('<header class="mast"><div><span class="wordmark">SROT</span><small>Field team</small></div><span class="folio">Operations / Local demo</span></header>')
st.html('<div class="ops-hero"><span class="kicker">Ward-zone field review</span><h1>Assigned checks</h1><p>Accept a dispatched review, inspect the evidence, and submit a finding for the zonal reviewer to close.</p></div>')
st.info("Simulated inbox only. No real field team is contacted and this page cannot issue an enforcement order.", icon="ℹ️")
credential = st.text_input("Field-team access token", type="password")
member = st.text_input("Team member name")
if st.button("Refresh assignments"):
    st.rerun()
if not credential:
    st.info("Enter the local token for your zone from data/processed/municipal_field_tokens.json.")
    st.stop()

auth = {"Authorization": f"Bearer {credential}"}
try:
    me = requests.get(f"{API}/me", headers=auth, timeout=5)
    me.raise_for_status()
    identity = me.json()
    if identity.get("role") != "field":
        st.error("A field-team credential is required.")
        st.stop()
    zone = identity["mcd_zone"]
    response = requests.get(f"{API}/field/assignments", headers=auth, timeout=5)
    response.raise_for_status()
    alerts = response.json()["alerts"]
except (requests.RequestException, ValueError, KeyError) as exc:
    st.error(f"Field-team inbox unavailable: {exc}")
    st.stop()

st.subheader(f"{zone} · assigned field checks")
new, accepted, reported = st.columns(3)
new.metric("Awaiting acceptance", sum(a["status"] == "DISPATCHED" for a in alerts))
accepted.metric("Checks in progress", sum(a["status"] == "FIELD_ACCEPTED" for a in alerts))
reported.metric("Findings sent", sum(a["status"] == "FIELD_REPORTED" for a in alerts))
if not alerts:
    st.success("No dispatched checks are assigned to this zone.")
    st.stop()

queue = pd.DataFrame([{
    "Station": a.get("station_name") or "Station",
    "Ward": a.get("ward") or "—",
    "AQI": a.get("aqi"),
    "Status": a["status"].replace("_", " ").title(),
    "Reading": short_time(a.get("timestamp")),
} for a in alerts])
st.dataframe(queue, hide_index=True, width="stretch")
selected_id = st.selectbox(
    "Open assignment", [a["id"] for a in alerts],
    format_func=lambda aid: next(
        f"{a.get('station_name', 'Station')} · AQI {float(a.get('aqi') or 0):.0f} · {a['status'].replace('_', ' ').title()}"
        for a in alerts if a["id"] == aid
    ),
)
alert = next(a for a in alerts if a["id"] == selected_id)
now = pd.Timestamp.now(tz=IST)
with st.container(border=True):
    st.html(
        f'<div class="ops-alert-head"><div><span class="kicker">Ward {escape(str(alert.get("ward") or "—"))} / {escape(zone)}</span>'
        f'<h3>{escape(str(alert.get("station_name") or "Station"))}</h3></div>'
        f'<div class="ops-aqi"><strong>{float(alert.get("aqi") or 0):.0f}</strong><span>AQI · {escape(str(alert.get("severity") or "Review").replace("_", " ").title())}</span></div></div>'
    )
    st.write(f"**Reading:** {short_time(alert.get('timestamp'))} · **Dispatched:** {short_time(next((e['at'] for e in alert.get('state_history', []) if e['status'] == 'DISPATCHED'), None))}")
    st.write(f"**Lead pollutant:** {alert.get('pollutant') or 'unavailable'} · Emission source unconfirmed")
    lat, lon = alert.get("station_lat"), alert.get("station_lon")
    if lat is not None and lon is not None:
        st.caption(f"Monitor coordinates: {float(lat):.5f}, {float(lon):.5f}. The emitting source may be elsewhere.")
    else:
        st.warning("Monitor coordinates unavailable. Confirm the location with the zonal reviewer before a site visit.")
    st.write(f"**Zone instruction:** {next((e.get('note') for e in reversed(alert.get('state_history', [])) if e['status'] == 'DISPATCHED'), 'Verify the reported reading and record findings.')}")
    if not is_current(alert, now) and not alert.get("demo"):
        st.warning("The reading is no longer fresh. Recheck current measurements before any field visit.")
    if alert.get("field_finding"):
        st.write(f"**Recorded finding:** {alert['field_finding']}")
    with st.expander("Action history"):
        for event in alert.get("state_history", []):
            st.write(f"{event['status']} · {short_time(event['at'])} · {event['by']}"
                     + (f" · {event['note']}" if event.get("note") else ""))
    next_status = {"DISPATCHED": "FIELD_ACCEPTED", "FIELD_ACCEPTED": "FIELD_REPORTED"}.get(alert["status"])
    if next_status:
        finding = st.text_area("Field observation or finding", key=f"finding_{alert['id']}")
        label = "Accept assignment" if next_status == "FIELD_ACCEPTED" else "Submit finding to zone desk"
        if st.button(label, type="primary", key=f"field_{alert['id']}"):
            if not member.strip() or (next_status == "FIELD_REPORTED" and not finding.strip()):
                st.warning("Enter team member name and a finding before submitting the field report.")
            else:
                try:
                    saved = requests.post(
                        f"{API}/alerts/{alert['id']}", headers=auth, timeout=5,
                        json={"status": next_status, "officer": member, "note": finding},
                    )
                    saved.raise_for_status()
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Could not record field action: {exc}")
    elif alert["status"] == "FIELD_REPORTED":
        st.info("Finding submitted. The zonal reviewer must decide whether to resolve the case.")
