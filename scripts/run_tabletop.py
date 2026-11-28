"""Exercise all twelve simulated MCD zone inboxes with synthetic alerts."""

import json
import uuid
from pathlib import Path

import pandas as pd
import requests

from app.alerts import send_webhook
from app.demo_routing import routing_data
from app.municipal_api import field_tokens, zone_tokens

API = "http://127.0.0.1:8765"
REPORT = Path(__file__).resolve().parents[1] / "data/processed/tabletop_report.json"


def run() -> dict:
    wards = routing_data()[0].drop_duplicates("mcd_zone").sort_values("mcd_zone")
    if len(wards) != 12:
        raise ValueError("Expected one test ward per MCD zone")
    now = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
    alerts = [{
        "id": f"tabletop-{uuid.uuid4().hex[:12]}",
        "demo": True,
        "station_name": f"SIMULATION · {ward.mcd_zone}",
        "ward": str(ward.ward),
        "ward_name": str(ward.ward_name),
        "mcd_zone": str(ward.mcd_zone),
        "assigned_office": str(ward.demo_office),
        "routing_basis": "synthetic ward-centroid test",
        "aqi": 310.0,
        "severity": "VERY_POOR",
        "pollutant": "PM2.5",
        "timestamp": now,
        "recommended_action": "Simulation only; no field team notified.",
    } for ward in wards.itertuples(index=False)]
    receipt = send_webhook(alerts, f"{API}/alerts")
    credentials = zone_tokens()
    field_credentials = field_tokens()
    checks = []
    for index, alert in enumerate(alerts):
        headers = {"Authorization": f"Bearer {credentials[alert['mcd_zone']]}"}
        inbox = requests.get(f"{API}/alerts", headers=headers, timeout=5)
        inbox.raise_for_status()
        visible = {item["id"] for item in inbox.json()["alerts"]}
        if alert["id"] not in visible or any(
            other["id"] in visible for other in alerts if other["mcd_zone"] != alert["mcd_zone"]
        ):
            raise RuntimeError(f"Zone isolation failed for {alert['mcd_zone']}")
        expected = "DISMISSED" if index % 2 else "RESOLVED"
        path = ("ACKNOWLEDGED", "DISMISSED") if expected == "DISMISSED" else (
            "ACKNOWLEDGED", "DISPATCHED", "FIELD_ACCEPTED", "FIELD_REPORTED", "RESOLVED"
        )
        for status in path:
            action_headers = (
                {"Authorization": f"Bearer {field_credentials[alert['mcd_zone']]}"}
                if status in {"FIELD_ACCEPTED", "FIELD_REPORTED"} else headers
            )
            response = requests.post(
                f"{API}/alerts/{alert['id']}",
                headers=action_headers, timeout=5,
                json={"status": status, "officer": "Tabletop simulator",
                      "note": f"Synthetic {status.lower()} step; no staff or field team involved."},
            )
            response.raise_for_status()
        checks.append({"zone": alert["mcd_zone"], "ward": alert["ward"],
                       "inbox_isolated": True, "final_status": expected})
    report = {
        "mode": "automated local simulation; no MCD staff or field team involved",
        "run_at_ist": now,
        "receiver_http_status": receipt["status_code"],
        "zones_tested": len(checks),
        "alerts_delivered": len(alerts),
        "simulated_resolutions": sum(c["final_status"] == "RESOLVED" for c in checks),
        "simulated_dismissals": sum(c["final_status"] == "DISMISSED" for c in checks),
        "cases": checks,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: result[k] for k in ("zones_tested", "alerts_delivered", "receiver_http_status")}, indent=2))
