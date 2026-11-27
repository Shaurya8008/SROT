"""SROT demo engine: SYNTHETIC data with the same output contract the real pipeline will use.

Replace `simulate()` with the real model output (Model A PM2.5 + Model B source shares) and the
Streamlit app keeps working unchanged. Output columns are documented in README.md.
"""
import numpy as np
import pandas as pd

SOURCES = ["Traffic", "Dust", "Burning", "Industry", "Regional smoke"]
COLORS = {"Traffic": "#22D3EE", "Dust": "#F5B700", "Burning": "#FF5A36", "Industry": "#A78BFA", "Regional smoke": "#94A3B8"}
SCENARIOS = {
    "Normal winter day": {"fire": 0.35, "regional": 1.0, "dust": 1.0, "festival": 0.0},
    "Stubble-peak week": {"fire": 1.6, "regional": 1.7, "dust": 0.9, "festival": 0.0},
    "Diwali night": {"fire": 0.8, "regional": 1.2, "dust": 0.8, "festival": 1.0},
}
LAT0, LAT1, LON0, LON1 = 28.40, 28.88, 76.84, 77.35
N = 12


def make_wards(seed: int = 7):
    """Synthetic 'wards': a grid clipped to an ellipse. Swap for the real MCD ward GeoJSON."""
    rng = np.random.default_rng(seed)
    feats, rows = [], []
    dlat, dlon = (LAT1 - LAT0) / N, (LON1 - LON0) / N
    k = 0
    for i in range(N):
        for j in range(N):
            clat, clon = LAT0 + (i + .5) * dlat, LON0 + (j + .5) * dlon
            u, v = (clat - (LAT0 + LAT1) / 2) / ((LAT1 - LAT0) / 2), (clon - (LON0 + LON1) / 2) / ((LON1 - LON0) / 2)
            if u * u + v * v > 1.0:
                continue
            k += 1
            wid = f"W{k:03d}"
            ring = [[LON0 + j * dlon, LAT0 + i * dlat], [LON0 + (j + 1) * dlon, LAT0 + i * dlat],
                    [LON0 + (j + 1) * dlon, LAT0 + (i + 1) * dlat], [LON0 + j * dlon, LAT0 + (i + 1) * dlat], [LON0 + j * dlon, LAT0 + i * dlat]]
            feats.append({"type": "Feature", "id": wid, "properties": {"ward": wid}, "geometry": {"type": "Polygon", "coordinates": [ring]}})
            core = np.exp(-((u * .7) ** 2 + (v * .7) ** 2) * 2.2)
            rows.append({"ward": wid, "lat": clat, "lon": clon,
                             "road": 0.4 + 0.9 * core + rng.uniform(0, .25),
                             "dust_idx": rng.uniform(.4, 1.2) + (0.3 if u < -.3 else 0),
                             "industry": float(rng.random() < .12) * rng.uniform(.6, 1.2),
                             "nw": np.clip(0.55 - 0.35 * (u - v), .15, 1.0)})  # NW wards see more upwind smoke
    wards = pd.DataFrame(rows)
    stations = set(rng.choice(wards["ward"], 14, replace=False))
    wards["has_station"] = wards["ward"].isin(stations)
    return {"type": "FeatureCollection", "features": feats}, wards


def _traffic_profile(h):
    return 0.35 + 0.65 * (np.exp(-((h - 9) ** 2) / 6) + 0.9 * np.exp(-((h - 20) ** 2) / 7))


def simulate(wards: pd.DataFrame, hour: int, scenario: str, seed: int = 11) -> pd.DataFrame:
    sc = SCENARIOS[scenario]
    rng = np.random.default_rng(seed + hour)
    night = float(hour >= 19 or hour <= 5)
    blh = 1.45 if night else (0.8 if 11 <= hour <= 16 else 1.1)  # shallow night mixing layer traps pollution
    out = wards.copy()
    out["Traffic"] = 70 * out["road"] * _traffic_profile(hour) * blh
    out["Dust"] = 38 * out["dust_idx"] * sc["dust"] * (0.6 + 0.4 * (7 <= hour <= 18)) * blh
    burn_local = 10 * (0.4 + 0.6 * night) * rng.uniform(.5, 1.5, len(out))
    burn_fire = 60 * sc["fire"] * out["nw"] * (0.6 + 0.8 * night)
    out["Burning"] = (burn_local + burn_fire + 130 * sc["festival"] * night * rng.uniform(.6, 1.4, len(out))) * blh
    out["Industry"] = 55 * out["industry"] * blh
    out["Regional smoke"] = 65 * sc["regional"] * out["nw"] * blh
    out[SOURCES] = out[SOURCES].clip(lower=1)
    out["PM2.5"] = out[SOURCES].sum(axis=1)
    out["lo"] = out["PM2.5"] * np.where(out["has_station"], 0.90, 0.78)  # wider range where no sensor
    out["hi"] = out["PM2.5"] * np.where(out["has_station"], 1.10, 1.24)
    out["dominant"] = out[SOURCES].idxmax(axis=1)
    return out


ACTIONS = {
    "Traffic": "Traffic exhaust leads here. Stagger peak-hour traffic, enforce PUC checks, add bus priority on this corridor.",
    "Dust": "Dust leads here. Mechanical sweeping and sprinkling will actually help. Check construction sites for covers.",
    "Burning": "Local burning is high. Inspect waste/biomass fires in this ward; sprinkling will not help against smoke.",
    "Industry": "An industrial source stands out. Send an enforcement inspection to units in this ward.",
    "Regional smoke": "Upwind smoke dominates. Local sprinkling will not help; issue a health advisory and protect sensitive groups.",
}


def action_for(row) -> str:
    return ACTIONS[row["dominant"]]
