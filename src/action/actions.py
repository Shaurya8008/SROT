"""Phase 8: action engine — dominant source + share threshold + confidence gate.

Wide uncertainty range => "low confidence" instead of a prescriptive action.
"""
from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_ACTIONS = {
    "Traffic": "Traffic exhaust leads here. Stagger peak-hour traffic, enforce PUC checks, add bus priority on this corridor.",
    "Dust": "Dust leads here. Mechanical sweeping and sprinkling will actually help. Check construction sites for covers.",
    "Burning": "Local burning is high. Inspect waste/biomass fires in this ward; sprinkling will not help against smoke.",
    "Industry": "An industrial source stands out. Send an enforcement inspection to units in this ward.",
    "Regional smoke": "Upwind smoke dominates. Local sprinkling will not help; issue a health advisory and protect sensitive groups.",
}

LOW_CONFIDENCE_TEXT = "Low confidence in attribution (wide range). Verify with local sensors before acting."


def load_actions(path: str | Path | None = None) -> dict:
    if path is None:
        return dict(DEFAULT_ACTIONS)
    p = Path(path)
    if not p.exists():
        return dict(DEFAULT_ACTIONS)
    with open(p) as f:
        data = yaml.safe_load(f) or {}
    return {**DEFAULT_ACTIONS, **(data.get("actions", {}) if isinstance(data, dict) else {})}


def confidence_ok(lo: float, hi: float, pm25: float, max_ratio: float = 1.35) -> bool:
    """True if the relative range is tight enough to recommend an action."""
    if pm25 is None or pm25 <= 0:
        return False
    return (hi / lo) <= max_ratio if lo and lo > 0 else False


def action_for(row: dict, actions: dict | None = None, threshold: float = 0.35,
               max_ratio: float = 1.35) -> str:
    actions = actions or DEFAULT_ACTIONS
    dominant = row.get("dominant")
    share = float(row.get(dominant, 0) or 0) if dominant else 0.0
    lo = float(row.get("lo", 0) or 0)
    hi = float(row.get("hi", 0) or 0)
    pm25 = float(row.get("pm25", row.get("PM2.5", 0)) or 0)
    if not confidence_ok(lo, hi, pm25, max_ratio):
        return LOW_CONFIDENCE_TEXT
    if share < threshold:
        return "No single dominant source. Apply a mixed bundle and re-check tomorrow."
    return actions.get(dominant, LOW_CONFIDENCE_TEXT)


__all__ = ["DEFAULT_ACTIONS", "LOW_CONFIDENCE_TEXT", "action_for", "confidence_ok", "load_actions"]
