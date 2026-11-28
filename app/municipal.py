"""Municipal receiver prototype: run separately from the public SROT dashboard."""

import json
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from app.operations import ack_overdue, is_current, reading_time
from app.today import POLLUTANT_CHECKS

API = "http://127.0.0.1:8765"
IST = "Asia/Kolkata"
PILOT_REPORT = Path(__file__).resolve().parents[1] / "data/processed/municipal_pilot.json"
PUBLISHER_STATUS = PILOT_REPORT.with_name("publisher_status.json")


def short_time(value):
    stamp = reading_time(value)
    return stamp.strftime("%d %b · %H:%M IST") if pd.notna(stamp) else "Unknown"


st.set_page_config(page_title="SROT · Municipal desk", page_icon="📋", layout="wide")
st.html(Path(__file__).with_name("style.css"))
st.html('<header class="mast"><div><span class="wordmark">SROT</span><small>Municipal desk</small></div><span class="folio">Operations / Local demo</span></header>')
st.html('<div class="ops-hero"><span class="kicker">Air quality response workspace</span><h1>Municipal alert desk</h1><p>Review incoming station alerts, assign the next step and keep an auditable record of action.</p></div>')
st.info("Official ward-zone mapping · Simulated office inboxes · Dispatch enters a local field-team queue; no person is notified.", icon="ℹ️")
st.markdown("[Open read-only supervisor queue →](http://127.0.0.1:8503)")
st.markdown("[Open simulated field-team inbox →](http://127.0.0.1:8504)")
if PILOT_REPORT.is_file():
    pilot = json.loads(PILOT_REPORT.read_text())
    with st.expander("Completed end-to-end pilot · automated simulation"):
        st.write(
            f"Ward {pilot['ward']} → {pilot['demo_office']} → received → acknowledged → "
            f"field assignment → finding submitted → {pilot['final_status'].lower()}."
        )
        st.caption(
            f"Local receiver HTTP {pilot['receiver_http_status']} · "
            f"Delivery to acknowledgement {pilot['delivery_to_ack_seconds']:.3f} s · "
            "Automated test timing, not staff response time."
        )
        if pilot.get("synthetic_recheck"):
            check = pilot["synthetic_recheck"]
            st.caption(
                f"Synthetic recheck: AQI {check['initial_aqi']} → {check['next_aqi']} "
                f"({check['change']:+d}). Both readings are test values."
            )

identity, refresh = st.columns([3, 1])
credential = identity.text_input("Zone access token", type="password", key="municipal_zone_token")
officer = identity.text_input("Reviewer name", key="municipal_reviewer")
if refresh.button("Refresh inbox", width="stretch"):
    st.rerun()

if not credential:
    st.info("Enter a demo zone token to open that zone's inbox. Tokens are stored locally in data/processed/municipal_zone_tokens.json.")
    st.stop()

auth = {"Authorization": f"Bearer {credential}"}

try:
    me = requests.get(f"{API}/me", headers=auth, timeout=5)
    me.raise_for_status()
    zone = me.json()["mcd_zone"]
    response = requests.get(f"{API}/alerts", headers=auth, timeout=5)
    response.raise_for_status()
    alerts = response.json()["alerts"]
except (requests.RequestException, ValueError, KeyError) as exc:
    st.error(f"Local receiver unavailable: {exc}")
    st.stop()

now = pd.Timestamp.now(tz=IST)
st.subheader(f"{zone} · demo zone inbox")
st.caption("The receiver limits this token to one MCD zone. This is a local demo credential, not an official staff login.")
if PUBLISHER_STATUS.is_file():
    feed = json.loads(PUBLISHER_STATUS.read_text())
    checked = reading_time(feed.get("checked_at"))
    if feed.get("state") != "delivered" or pd.isna(checked) or now - checked > pd.Timedelta(minutes=15):
        st.warning("Publisher feed needs attention. Current alerts may be incomplete; check the local publisher status.")
    else:
        st.caption(f"Publisher last delivered {short_time(feed['checked_at'])} · {feed.get('fresh_stations', 0)} fresh stations")
new, overdue, in_progress, resolved = st.columns(4)
new.metric("Needs acknowledgement", sum(a["status"] == "NEW" and is_current(a, now) for a in alerts))
overdue.metric("Overdue acknowledgement", sum(ack_overdue(a, now) for a in alerts), help="Demo threshold: 30 minutes after receipt. No automatic field escalation is sent.")
in_progress.metric("In progress", sum(a["status"] in {"ACKNOWLEDGED", "DISPATCHED", "FIELD_ACCEPTED", "FIELD_REPORTED"} and is_current(a, now) for a in alerts))
resolved.metric("Closed", sum(a["status"] in {"RESOLVED", "DISMISSED"} and not a.get("demo") for a in alerts))
status_filter, search_col = st.columns([1, 2])
status = status_filter.selectbox("Status", ["Current", "Past readings", "Closed", "Demo cases", "All"])
search = search_col.text_input("Search station", placeholder="Station name")
alerts = [a for a in alerts if (status == "All"
          or (status == "Current" and a["status"] not in {"RESOLVED", "DISMISSED"} and is_current(a, now))
          or (status == "Past readings" and a["status"] not in {"RESOLVED", "DISMISSED"} and not is_current(a, now) and not a.get("demo"))
          or (status == "Closed" and a["status"] in {"RESOLVED", "DISMISSED"} and not a.get("demo"))
          or (status == "Demo cases" and a.get("demo")))
          and search.casefold() in str(a.get("station_name", "")).casefold()]
alerts.sort(key=lambda a: (a["status"] in {"RESOLVED", "DISMISSED"}, -float(a.get("aqi") or 0)))
if not alerts:
    st.info("No matching alerts in this office inbox.")
    st.stop()
st.subheader("Alert queue")
queue = pd.DataFrame(alerts)[["station_name", "ward", "aqi", "severity", "status", "pollutant", "timestamp"]]
queue["overdue"] = ["Overdue" if ack_overdue(a, now) else "" for a in alerts]
queue.columns = ["Station", "Ward", "AQI", "Priority", "Status", "Lead pollutant", "Reading time", "Ack deadline"]
queue["Reading time"] = queue["Reading time"].map(short_time)
queue["Priority"] = queue["Priority"].str.replace("_", " ").str.title()
queue["Status"] = queue["Status"].str.title()
st.dataframe(queue, hide_index=True, width="stretch",
             column_config={"AQI": st.column_config.NumberColumn(format="%d")})
selected_id = st.selectbox("Open alert", [a["id"] for a in alerts],
                           format_func=lambda aid: next(f"{a['station_name']} · AQI {a['aqi']:.0f} · {a['status'].title()}" for a in alerts if a["id"] == aid))
alerts = [a for a in alerts if a["id"] == selected_id]
st.subheader("Review & action")
for alert in alerts:
    with st.container(border=True):
        st.html(
            f'<div class="ops-alert-head"><div><span class="kicker">Ward {escape(str(alert.get("ward") or "unmapped"))} / {escape(str(alert.get("assigned_office") or "Unrouted"))}</span>'
            f'<h3>{escape(str(alert.get("station_name") or "Station"))}</h3></div>'
            f'<div class="ops-aqi"><strong>{float(alert.get("aqi") or 0):.0f}</strong><span>AQI · {escape(str(alert.get("severity", "Review")).replace("_", " ").title())}</span></div></div>'
        )
        st.write(f"**{alert['status'].replace('_', ' ').title()}** · Lead pollutant {alert.get('pollutant') or 'unavailable'} · Emission source unconfirmed")
        if ack_overdue(alert, now):
            st.error("Acknowledgement overdue. This case is visible in the simulated supervisor queue; no person has been notified.")
        location_basis = str(alert.get("routing_basis") or "route unavailable")
        location_quality = "Ward boundary match" if location_basis == "inside mapped ward" else "Boundary or coordinate review needed"
        st.caption(
            f"Reading: {short_time(alert.get('timestamp'))} · "
            f"Received: {short_time(alert.get('received_at'))} · "
            f"Last refreshed: {short_time(alert.get('last_updated_at'))} · "
            f"Ward {alert.get('ward') or 'unmapped'} · {location_quality} ({location_basis}) · "
            "Location-based demo routing"
        )
        st.write("**Evidence:** Reported station AQI and lead pollutant. The emission source has not been measured here.")
        if not is_current(alert, now) and not alert.get("demo"):
            st.warning("This station reading is no longer fresh. Recheck current measurements before any field dispatch.")
        check, response = POLLUTANT_CHECKS.get(alert.get("pollutant"), ("Compare nearby monitors and inspect local conditions.", "Record the verified finding and refer it to the responsible team."))
        st.write(f"**Verify first:** {check}")
        st.write(f"**If confirmed:** {response}")
        if alert["status"] in {"DISPATCHED", "FIELD_ACCEPTED"}:
            st.info("Waiting for the simulated field-team finding before zone closure.")
        if alert.get("field_finding"):
            st.write(f"**Field-team finding:** {alert['field_finding']}")
        if alert.get("officer_notes"):
            st.write(f"**Latest field note:** {alert['officer_notes']}")
        history = alert.get("state_history", [])
        with st.expander(f"Action history · {len(history)} entries"):
            for event in history:
                st.write(
                    f"{event['status']} · {event['at']} · {event['by']}"
                    + (f" · {event['note']}" if event.get("note") else "")
                )
        next_status = {
            "NEW": "ACKNOWLEDGED",
            "ACKNOWLEDGED": "DISPATCHED",
            "FIELD_REPORTED": "RESOLVED",
        }.get(alert["status"]) if (is_current(alert, now) or alert["status"] == "FIELD_REPORTED") else None
        dismissible = alert["status"] in {"NEW", "ACKNOWLEDGED"}
        if next_status or dismissible:
            note = st.text_input("Observation or action note", key=f"note_{alert['id']}")
        if next_status and st.button(next_status.title(), key=f"action_{alert['id']}"):
            if not officer.strip():
                st.warning("Enter your reviewer name before recording an action.")
            elif next_status in {"DISPATCHED", "RESOLVED"} and not note.strip():
                st.warning("Enter who was contacted or what was verified before recording this step.")
            else:
                try:
                    result = requests.post(
                        f"{API}/alerts/{alert['id']}",
                        json={"status": next_status, "officer": officer, "note": note},
                        headers=auth,
                        timeout=5,
                    )
                    result.raise_for_status()
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Could not record action: {exc}")
        if dismissible and st.button("Close without dispatch", key=f"dismiss_{alert['id']}"):
            if not officer.strip() or not note.strip():
                st.warning("Enter reviewer name and a reason, such as monitor fault or no local cause verified.")
            else:
                try:
                    result = requests.post(
                        f"{API}/alerts/{alert['id']}",
                        json={"status": "DISMISSED", "officer": officer, "note": note},
                        headers=auth, timeout=5,
                    )
                    result.raise_for_status()
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Could not close alert: {exc}")
