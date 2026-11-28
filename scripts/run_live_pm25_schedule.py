"""Refresh the local OpenAQ ward snapshot hourly and record feed health."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/processed/live_pm25_snapshot.json"
STATUS = SNAPSHOT.with_name("live_pm25_status.json")


def run_once() -> bool:
    checked = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
    try:
        result = subprocess.run(
            [sys.executable, "scripts/run_live_pm25.py"],
            cwd=ROOT, capture_output=True, text=True, timeout=300, check=False,
        )
        error = (result.stderr or result.stdout).strip()[-300:] if result.returncode else ""
        success = result.returncode == 0
    except subprocess.TimeoutExpired:
        error = "OpenAQ refresh timed out after 300 seconds"
        success = False
    state = {
        "checked_at_ist": checked,
        "state": "updated" if success else "failed",
        "last_good_snapshot_present": SNAPSHOT.is_file(),
    }
    if not success:
        state["error"] = error
    pending = STATUS.with_suffix(".tmp")
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(json.dumps(state) + "\n")
    pending.chmod(0o600)
    pending.replace(STATUS)
    print(f"{checked} PM2.5 refresh: {state['state']}", flush=True)
    return success


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, default=3600, help="Seconds between checks")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 1800:
        parser.error("interval must be at least 1800 seconds")
    if not args.once and STATUS.is_file():
        previous = pd.to_datetime(json.loads(STATUS.read_text()).get("checked_at_ist"), utc=True, errors="coerce")
        if pd.notna(previous):
            elapsed = (pd.Timestamp.now(tz="UTC") - previous).total_seconds()
            if 0 <= elapsed < args.interval:
                time.sleep(args.interval - elapsed)
    while True:
        run_once()
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
