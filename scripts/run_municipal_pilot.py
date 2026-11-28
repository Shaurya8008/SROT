"""Exercise one synthetic alert through the local municipal receiver."""

import json
import uuid
from pathlib import Path

import pandas as pd
import requests

from app.alerts import send_webhook
from app.demo_routing import routing_data
from app.municipal_api import field_tokens, zone_tokens

API = "http://127.0.0.1:8765"
REPORT = Path(__file__).resolve().parents[1] / "data/processed/municipal_pilot.json"


def run_pilot():
    ward = routing_data()[0].iloc[0]
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    alert = {
        "id": f"demo-{uuid.uuid4().hex[:12]}",
        "demo": True,
        "station_name": "SIMULATION · Narela test monitor",
        "station_id": "demo-monitor",
        "ward": str(ward.ward),
        "ward_name": str(ward.ward_name),
        "mcd_zone": str(ward.mcd_zone),
        "assigned_office": str(ward.demo_office),
        "routing_basis": "synthetic ward-centroid test",
        "aqi": 310.0,
        "severity": "VERY_POOR",
        "pollutant": "PM2.5",
        "timestamp": now.isoformat(),
        "recommended_action": "Simulated review only. Compare monitor evidence and record a field finding.",
    }
    response = send_webhook([alert], f"{API}/alerts")
    auth = {"Authorization": f"Bearer {zone_tokens()[str(ward.mcd_zone)]}"}
    received = requests.get(f"{API}/alerts", headers=auth, timeout=5)
    received.raise_for_status()
    item = next(a for a in received.json()["alerts"] if a["id"] == alert["id"])
    field_auth = {"Authorization": f"Bearer {field_tokens()[str(ward.mcd_zone)]}"}
    for status, note, headers in [
        ("ACKNOWLEDGED", "Simulation: reviewer accepted the case.", auth),
        ("DISPATCHED", "Simulation: assigned to local field-team inbox; no team was notified.", auth),
        ("FIELD_ACCEPTED", "Simulation: field member accepted the local case.", field_auth),
        ("FIELD_REPORTED", "Simulation: mock field check found no confirmed source.", field_auth),
        ("RESOLVED", "Simulation: reviewed mock finding. Synthetic recheck AQI 280 versus synthetic initial AQI 310; no real observation or enforcement.", auth),
    ]:
        action = requests.post(
            f"{API}/alerts/{alert['id']}",
            json={"status": status, "officer": "Demo operator", "note": note},
            headers=headers, timeout=5,
        )
        action.raise_for_status()
    final = requests.get(f"{API}/alerts", headers=auth, timeout=5)
    final.raise_for_status()
    final_item = next(a for a in final.json()["alerts"] if a["id"] == alert["id"])
    history = final_item["state_history"]
    events = {event["status"]: event["at"] for event in history}
    def seconds(start, end):
        return round((pd.Timestamp(events[end]) - pd.Timestamp(events[start])).total_seconds(), 3)
    report = {
        "mode": "automated local simulation; no municipal staff or field team involved",
        "alert_id": alert["id"], "ward": alert["ward"], "demo_office": alert["assigned_office"],
        "receiver_http_status": response["status_code"],
        "receiver_recorded": item["id"] == alert["id"],
        "final_status": final_item["status"],
        "history": history,
        "delivery_to_ack_seconds": seconds("NEW", "ACKNOWLEDGED"),
        "ack_to_dispatch_seconds": seconds("ACKNOWLEDGED", "DISPATCHED"),
        "dispatch_to_resolution_seconds": seconds("DISPATCHED", "RESOLVED"),
        "synthetic_recheck": {"initial_aqi": 310, "next_aqi": 280, "change": -30},
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run_pilot(), indent=2))
