"""Create one open synthetic field assignment in each simulated MCD zone."""

import json
import uuid
from pathlib import Path

import pandas as pd
import requests

from app.alerts import send_webhook
from app.demo_routing import routing_data
from app.municipal_api import zone_tokens

API = "http://127.0.0.1:8765"
REPORT = Path(__file__).resolve().parents[1] / "data/processed/field_demo_assignments.json"


def seed() -> dict:
    wards = routing_data()[0].drop_duplicates("mcd_zone").sort_values("mcd_zone")
    now = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
    alerts = [{
        "id": f"field-demo-{uuid.uuid4().hex[:12]}",
        "demo": True,
        "station_name": f"SIMULATION · {ward.mcd_zone} monitor",
        "station_lat": float(ward.lat),
        "station_lon": float(ward.lon),
        "ward": str(ward.ward),
        "ward_name": str(ward.ward_name),
        "mcd_zone": str(ward.mcd_zone),
        "assigned_office": str(ward.demo_office),
        "routing_basis": "synthetic ward-centroid test",
        "aqi": 310.0,
        "severity": "VERY_POOR",
        "pollutant": "PM2.5",
        "timestamp": now,
    } for ward in wards.itertuples(index=False)]
    send_webhook(alerts, f"{API}/alerts")
    tokens = zone_tokens()
    for alert in alerts:
        auth = {"Authorization": f"Bearer {tokens[alert['mcd_zone']]}"}
        for status, note in [
            ("ACKNOWLEDGED", "Simulation: zonal reviewer accepted this test case."),
            ("DISPATCHED", "Simulation: verify monitor reading and record a mock finding. No visit or contact is required."),
        ]:
            response = requests.post(
                f"{API}/alerts/{alert['id']}", headers=auth, timeout=5,
                json={"status": status, "officer": "Demo zone reviewer", "note": note},
            )
            response.raise_for_status()
    report = {
        "mode": "synthetic open assignments; no real team notified",
        "created_at_ist": now,
        "assignments": [{"zone": a["mcd_zone"], "ward": a["ward"], "id": a["id"]} for a in alerts],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(f"Created {len(seed()['assignments'])} synthetic field assignments")
