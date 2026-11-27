from pathlib import Path

import pandas as pd
import yaml

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except Exception:  # noqa: BLE001, S110
    pass

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """Resolve a config path relative to the repo root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def period_hours(period: dict) -> pd.DatetimeIndex:
    """Return the configured local hours, including all of a date-only end day."""
    end = pd.Timestamp(period["end"])
    if len(str(period["end"])) == 10:
        end += pd.Timedelta(hours=23)
    return pd.date_range(period["start"], end, freq="h")
