"""Station AQI review queue and local municipal prototype publisher."""
from __future__ import annotations

import hashlib
import json
from html import escape
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from app.demo_routing import route_location
from app.today import station_status
from src.data.delhi_aqi import IST, fetch_live_aqi

ROOT = Path(__file__).resolve().parents[1]
ALERT_LOG = ROOT / "data/processed/alert_log.json"
LIVE_PM25 = ROOT / "data/processed/live_pm25_snapshot.json"

# ---------------------------------------------------------------------------
# Severity thresholds
# ---------------------------------------------------------------------------
SEVERITY_LEVELS = {
    "SEVERE":    {"aqi_min": 401, "color": "#843e3d", "bg": "#fbeae9"},
    "VERY_POOR": {"aqi_min": 301, "color": "#c36440", "bg": "#fdf0e6"},
    "POOR":      {"aqi_min": 201, "color": "#d49b30", "bg": "#fdf6e6"},
}

DEFAULT_TEAM = ("Municipal Field Team", "📋")

RECOMMENDED_ACTIONS = {
    "Municipal Field Team": "Compare nearby monitors, verify the local conditions, and record findings before selecting a source-specific response.",
}

WHAT_NOT_TO_DO = {
    "Municipal Field Team": "Do not attribute an emitting source from AQI alone.",
}

# ---------------------------------------------------------------------------
# Alert generation
# ---------------------------------------------------------------------------

def _alert_id(source_type: str, name: str, ts: str) -> str:
    """Deterministic short hash to deduplicate alerts."""
    return hashlib.sha256(f"{source_type}:{name}:{ts}".encode()).hexdigest()[:12]


def _severity_from_aqi(aqi: float) -> str | None:
    for level, cfg in SEVERITY_LEVELS.items():
        if aqi >= cfg["aqi_min"]:
            return level
    return None


def generate_alerts(
    portal_payload: dict | None,
    ward_snapshot: dict | None,
    now: pd.Timestamp | None = None,
) -> list[dict]:
    """Produce alert dicts from portal AQI + ward PM2.5 snapshot."""
    if now is None:
        now = pd.Timestamp.now(tz=IST)
    ts = now.isoformat()
    incident_day = now.date().isoformat()
    alerts: list[dict] = []

    # --- Station alerts from portal AQI ---
    if portal_payload:
        stations = station_status(portal_payload, now)
        for row in stations.itertuples(index=False):
            if row.status != "Fresh" or pd.isna(row.aqi) or row.aqi < 201:
                continue
            severity = _severity_from_aqi(row.aqi)
            if severity is None:
                continue
            pollutant = str(row.predominant_pollutant) if pd.notna(row.predominant_pollutant) else None
            team_name, team_icon = DEFAULT_TEAM
            try:
                route = route_location(row.lat, row.lon)
            except ValueError:
                route = {"ward": None, "ward_name": None, "mcd_zone": None,
                         "assigned_office": "Unrouted review", "routing_basis": "coordinates unavailable"}
            alerts.append({
                "id": _alert_id("station", str(row.station_id or row.station_name), incident_day),
                "source_type": "station",
                "severity": severity,
                "station_name": str(row.station_name),
                "station_lat": float(row.lat) if pd.notna(row.lat) else None,
                "station_lon": float(row.lon) if pd.notna(row.lon) else None,
                "ward": route["ward"],
                "ward_name": route["ward_name"],
                "mcd_zone": route["mcd_zone"],
                "assigned_office": route["assigned_office"],
                "routing_basis": route["routing_basis"],
                "zone": None,
                "aqi": float(row.aqi),
                "pm25": None,
                "pollutant": pollutant,
                "assigned_team": team_name,
                "team_icon": team_icon,
                "recommended_action": RECOMMENDED_ACTIONS.get(team_name, ""),
                "what_not_to_do": WHAT_NOT_TO_DO.get(team_name, ""),
                "timestamp": row.updated.isoformat(),
                "status": "NEW",
                "officer_notes": "",
                "state_history": [{"status": "NEW", "at": ts, "by": "system"}],
            })

    # Sort: SEVERE first, then VERY_POOR, then POOR
    priority = {"SEVERE": 0, "VERY_POOR": 1, "POOR": 2}
    alerts.sort(key=lambda a: (priority.get(a["severity"], 9), -(a.get("aqi") or a.get("pm25") or 0)))
    return alerts


# ---------------------------------------------------------------------------
# Persistent audit log
# ---------------------------------------------------------------------------

def load_alert_log(path: Path | None = None) -> list[dict]:
    p = path or ALERT_LOG
    if not p.is_file():
        return []
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return []


def save_alert_log(alerts: list[dict], path: Path | None = None) -> None:
    p = path or ALERT_LOG
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(alerts, indent=2, default=str))


def transition_alert(alert: dict, new_status: str, officer: str = "operator") -> dict:
    """Move an alert to a new status and append to its state_history."""
    alert["status"] = new_status
    alert["state_history"].append({
        "status": new_status,
        "at": pd.Timestamp.now(tz=IST).isoformat(),
        "by": officer,
    })
    return alert


# ---------------------------------------------------------------------------
# Webhook / push trigger
# ---------------------------------------------------------------------------

def send_webhook(alerts: list[dict], url: str) -> dict:
    """POST alert payload to a webhook URL. Returns response info."""
    body = {
        "source": "SROT Municipal Alerts",
        "generated_at": pd.Timestamp.now(tz=IST).isoformat(),
        "total_alerts": len(alerts),
        "alerts": alerts,
    }
    headers = {}
    if url.startswith("http://127.0.0.1:") and url.endswith("/alerts"):
        from app.municipal_api import local_token
        headers["Authorization"] = f"Bearer {local_token()}"
    resp = requests.post(url, json=body, headers=headers, timeout=10)
    resp.raise_for_status()
    if url.startswith("http://127.0.0.1:") and url.endswith("/alerts"):
        receipt = resp.json()
        if receipt.get("received") != len(alerts) or receipt.get("ids") != [a["id"] for a in alerts]:
            raise ValueError("Receiver receipt did not match the sent alerts")
    return {"status_code": resp.status_code, "body": resp.text[:500]}


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def _severity_badge(severity: str) -> str:
    cfg = SEVERITY_LEVELS.get(severity, {"color": "#666", "bg": "#eee"})
    return (
        f'<span class="alert-severity-badge" '
        f'style="background:{cfg["color"]}">{escape(severity.replace("_", " "))}</span>'
    )


def _status_pill(status: str) -> str:
    cls_map = {
        "NEW": "alert-status--new",
        "ACKNOWLEDGED": "alert-status--ack",
        "DISPATCHED": "alert-status--dispatched",
        "RESOLVED": "alert-status--resolved",
    }
    cls = cls_map.get(status, "")
    return f'<span class="alert-status-pill {cls}">{escape(status)}</span>'


def _team_badge(team: str, icon: str) -> str:
    return f'<span class="alert-team-badge">{icon} {escape(team)}</span>'


def show_alerts():
    """Show a compact live intake dashboard and local delivery control."""
    now = pd.Timestamp.now(tz=IST)
    st.html('<div class="ops-hero"><span class="kicker">SROT / Live operations</span><h1>Alert command center</h1><p>Prioritize fresh station readings, see where reviews are routed, and open the municipal action desk.</p></div>')
    try:
        with st.spinner("Checking Delhi station AQI…"):
            payload = fetch_live_aqi(timeout=8, retries=1)
    except RuntimeError as exc:
        st.warning(f"Delhi portal unavailable: {exc}")
        return
    alerts = generate_alerts(payload, None, now)
    st.caption(f"Checked {now:%d %b %Y · %H:%M IST} · Fresh station AQI only · Emission sources unconfirmed")
    counts = {level: sum(a["severity"] == level for a in alerts) for level in ("SEVERE", "VERY_POOR", "POOR")}
    cols = st.columns(4)
    for col, label, value in zip(cols, ("Severe", "Very poor", "Poor", "Routed"),
                                 (counts["SEVERE"], counts["VERY_POOR"], counts["POOR"],
                                  sum(a.get("assigned_office") != "Unrouted review" for a in alerts))):
        col.metric(label, value)
    st.markdown("[Open municipal action desk →](http://127.0.0.1:8502)")
    st.caption("Local prototype. The desk records review actions; it is not connected to a government account.")
    if not alerts:
        st.info("No fresh station AQI at 201 or above is available for review.")
        return

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("Priority now")
        for alert in alerts[:3]:
            with st.container(border=True):
                st.html(
                    f'<div class="ops-alert-head"><div><span class="kicker">{escape(str(alert.get("assigned_office") or "Unrouted"))} · Ward {escape(str(alert.get("ward") or "?"))}</span>'
                    f'<h3>{escape(str(alert["station_name"]))}</h3></div>'
                    f'<div class="ops-aqi"><strong>{alert["aqi"]:.0f}</strong><span>AQI · {escape(alert["severity"].replace("_", " ").title())}</span></div></div>'
                )
                st.caption(f"{alert['timestamp']} · Lead pollutant {alert.get('pollutant') or 'unknown'} · Check nearby readings")
    with right:
        st.subheader("Office workload")
        workload = pd.DataFrame(alerts).groupby("assigned_office", dropna=False).agg(
            Alerts=("id", "count"), Highest_AQI=("aqi", "max")
        ).sort_values(["Alerts", "Highest_AQI"], ascending=False)
        workload.index.name = "Demo zonal inbox"
        st.dataframe(workload, width="stretch")
        st.caption("Wards use the 2022 MCD zone mapping. Inbox destinations are simulated and have no official account attached.")

    st.subheader("Station alert queue")
    queue = pd.DataFrame(alerts)[["station_name", "ward", "assigned_office", "aqi", "severity", "pollutant", "timestamp"]]
    queue.columns = ["Station", "Ward", "Demo zonal inbox", "AQI", "Priority", "Lead pollutant", "Reading time"]
    queue["Priority"] = queue["Priority"].str.replace("_", " ").str.title()
    queue["Reading time"] = pd.to_datetime(queue["Reading time"], utc=True).dt.tz_convert(IST).dt.strftime("%d %b · %H:%M IST")
    st.dataframe(queue, hide_index=True, width="stretch",
                 column_config={"AQI": st.column_config.NumberColumn(format="%d")})
    with st.expander("Delivery settings · local prototype"):
        st.caption("The background publisher sends fresh reviews every five minutes. Manual delivery is available for testing.")
        receiver = st.text_input("Receiver URL", value="http://127.0.0.1:8765/alerts", key="webhook_url")
        if st.button("Deliver current alerts", type="primary"):
            try:
                deliverable = [a for a in alerts if a.get("mcd_zone")]
                result = send_webhook(deliverable, receiver.strip())
                skipped = len(alerts) - len(deliverable)
                st.success(f"Receiver accepted {len(deliverable)} alerts · HTTP {result['status_code']}")
                if skipped:
                    st.warning(f"{skipped} alerts need coordinate review before zonal delivery.")
            except (requests.RequestException, ValueError) as exc:
                st.error(f"Delivery failed: {exc}")


__all__ = [
    "SEVERITY_LEVELS",
    "generate_alerts", "load_alert_log", "save_alert_log",
    "send_webhook", "show_alerts", "transition_alert",
]
