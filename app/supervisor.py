"""Read-only local supervisor view for missed municipal acknowledgements."""

from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from app.operations import reading_time

API = "http://127.0.0.1:8765"
IST = "Asia/Kolkata"


def short_time(value):
    stamp = reading_time(value)
    return stamp.strftime("%d %b · %H:%M IST") if pd.notna(stamp) else "Unknown"


st.set_page_config(page_title="SROT · Supervisor queue", page_icon="🚨", layout="wide")
st.html(Path(__file__).with_name("style.css"))
st.html('<header class="mast"><div><span class="wordmark">SROT</span><small>Supervisor queue</small></div><span class="folio">Operations / Local demo</span></header>')
st.html('<div class="ops-hero"><span class="kicker">Cross-zone review</span><h1>Missed acknowledgements</h1><p>See same-day cases that passed the demo 30-minute acknowledgement deadline. Review the evidence and follow up with the zone desk.</p></div>')
st.info("Read-only local simulation. This queue does not message an officer or field team.", icon="ℹ️")
credential = st.text_input("Supervisor access token", type="password")
if st.button("Refresh queue"):
    st.rerun()
if not credential:
    st.info("Enter the local token stored in data/processed/municipal_supervisor_token.")
    st.stop()

auth = {"Authorization": f"Bearer {credential}"}
try:
    me = requests.get(f"{API}/me", headers=auth, timeout=5)
    me.raise_for_status()
    if me.json().get("role") != "supervisor":
        st.error("A supervisor credential is required.")
        st.stop()
    response = requests.get(f"{API}/supervisor/overdue", headers=auth, timeout=5)
    response.raise_for_status()
    alerts = response.json()["alerts"]
except (requests.RequestException, ValueError, KeyError) as exc:
    st.error(f"Supervisor queue unavailable: {exc}")
    st.stop()

now = pd.Timestamp.now(tz=IST)
total, affected = st.columns(2)
total.metric("Overdue today", len(alerts))
affected.metric("Zones needing review", len({a.get("mcd_zone") for a in alerts}))
if not alerts:
    st.success("No same-day acknowledgements are overdue.")
    st.stop()

st.error(f"{len(alerts)} cases passed the 30-minute demo deadline. No external escalation has been sent.")
zones = sorted({str(a.get("mcd_zone") or "Unmapped") for a in alerts})
zone_filter = st.selectbox("Focus on zone", ["All zones", *zones])
visible = alerts if zone_filter == "All zones" else [a for a in alerts if a.get("mcd_zone") == zone_filter]
rows = []
for alert in visible:
    first = reading_time(alert.get("received_at"))
    age = max(0, int((now - first).total_seconds() // 60)) if pd.notna(first) else None
    rows.append({
        "Zone": alert.get("mcd_zone") or "Unmapped",
        "Station": alert.get("station_name") or "Station",
        "Ward": alert.get("ward") or "—",
        "AQI": alert.get("aqi"),
        "Minutes since receipt": age,
        "Reading": short_time(alert.get("timestamp")),
    })
queue = pd.DataFrame(rows).sort_values(["Minutes since receipt", "AQI"], ascending=False)
st.subheader("Zone escalation queue")
st.dataframe(queue, hide_index=True, width="stretch")
st.caption("This queue records an ESCALATED_FOR_REVIEW audit event once per alert. A zone reviewer may still acknowledge or close the case with a reason.")
selected_id = st.selectbox(
    "Inspect overdue case", [a["id"] for a in visible],
    format_func=lambda aid: next(
        f"{a.get('mcd_zone', 'Unmapped')} · {a.get('station_name', 'Station')} · AQI {float(a.get('aqi') or 0):.0f}"
        for a in visible if a["id"] == aid
    ),
)
selected = next(a for a in visible if a["id"] == selected_id)
with st.container(border=True):
    st.html(
        f'<div class="ops-alert-head"><div><span class="kicker">{escape(str(selected.get("mcd_zone") or "Unmapped"))} / Ward {escape(str(selected.get("ward") or "—"))}</span>'
        f'<h3>{escape(str(selected.get("station_name") or "Station"))}</h3></div>'
        f'<div class="ops-aqi"><strong>{float(selected.get("aqi") or 0):.0f}</strong><span>AQI · {escape(str(selected.get("severity") or "Review").replace("_", " ").title())}</span></div></div>'
    )
    st.write(f"**Reading:** {short_time(selected.get('timestamp'))} · **First received:** {short_time(selected.get('received_at'))}")
    st.write(f"**Evidence:** Station AQI; lead pollutant {selected.get('pollutant') or 'unavailable'}. Emission source unconfirmed.")
    st.write("**Follow-up:** Ask the zonal reviewer to verify the reading and record acknowledgement or a dismissal reason. No field instruction is issued from this view.")
    with st.expander("Audit history"):
        for event in selected.get("state_history", []):
            st.write(f"{event['status']} · {short_time(event['at'])} · {event['by']}"
                     + (f" · {event['note']}" if event.get("note") else ""))
