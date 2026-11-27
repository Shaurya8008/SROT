"""Shared confidence labels for PM2.5 ranges."""
from __future__ import annotations


def confidence_label(lo: float, hi: float) -> str:
    """Map the relative width of a PM2.5 range to ``high`` / ``medium`` / ``low``."""
    if lo is None or hi is None or lo <= 0 or hi <= 0:
        return "low"
    ratio = hi / lo
    if ratio <= 1.20:
        return "high"
    if ratio <= 1.35:
        return "medium"
    return "low"


__all__ = ["confidence_label"]
