"""“Aaj ka Action” card generation.

``ActionCardGenerator`` maps a dominant source (plus share threshold and confidence
gate) to a short, actionable recommendation for a municipal officer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.action.actions import (
    DEFAULT_ACTIONS,
    LOW_CONFIDENCE_TEXT,
    action_for,
    load_actions,
)
from src.utils.confidence import confidence_label


@dataclass
class ActionCardGenerator:
    """Generate action cards from source-share rows.

    Parameters
    ----------
    actions_path : optional YAML file with ``actions``, ``threshold`` and ``max_ratio``.
    threshold : minimum dominant-source share to recommend a targeted action.
    max_ratio : maximum ``hi/lo`` ratio accepted before falling back to low confidence.
    """

    actions_path: str | Path | None = None
    threshold: float = 0.35
    max_ratio: float = 1.35
    actions: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self.actions = load_actions(self.actions_path)

    # ---------------------------------------------------------------- single
    def generate(self, row: dict[str, Any] | pd.Series) -> dict[str, Any]:
        """Return a card dict for one ward-hour row."""
        r = dict(row)
        dominant = r.get("dominant")
        share = float(r.get(dominant, 0) or 0) if dominant else 0.0
        lo = float(r.get("lo", 0) or 0)
        hi = float(r.get("hi", 0) or 0)
        text = action_for(r, self.actions, self.threshold, self.max_ratio)
        return {
            "ward": r.get("ward"),
            "dominant": dominant,
            "share": round(share, 3),
            "confidence": confidence_label(lo, hi),
            "action": text,
        }

    # ----------------------------------------------------------------- table
    def generate_table(self, shares: pd.DataFrame) -> pd.DataFrame:
        """Generate one card per row of the dashboard-contract DataFrame."""
        if "dominant" not in shares.columns:
            raise ValueError("shares must contain a 'dominant' column")
        cards = [self.generate(row) for _, row in shares.iterrows()]
        return pd.DataFrame(cards)


__all__ = ["DEFAULT_ACTIONS", "LOW_CONFIDENCE_TEXT", "ActionCardGenerator"]
