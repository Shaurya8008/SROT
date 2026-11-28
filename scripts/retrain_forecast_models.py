"""Scheduled retraining runner for the BiLSTM + LightGBM hybrid forecasting suite."""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import resolve

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]


def run_retrain_once(
    *,
    sample: bool = False,
    epochs: int = 12,
    train_stride: int = 12,
    version: str | None = None,
    data_dir: str = "data/processed/forecast",
    report_dir: str = "reports",
) -> dict:
    """Run preprocessing -> BiLSTM training -> LightGBM training and record status."""
    started_at = datetime.now(UTC).isoformat()
    ver = version or datetime.now(UTC).strftime("1.%Y%m%d.%H%M")
    dpath = resolve(data_dir)
    rpath = resolve(report_dir)
    status_path = dpath / "retrain_status.json"
    dpath.mkdir(parents=True, exist_ok=True)
    rpath.mkdir(parents=True, exist_ok=True)

    prep_cmd = [sys.executable, "scripts/prepare_forecast_data.py", "--out-dir", data_dir]
    if sample:
        prep_cmd.append("--sample")

    bilstm_cmd = [
        sys.executable,
        "scripts/train_bilstm.py",
        "--data-dir",
        data_dir,
        "--model-dir",
        f"{data_dir}/bilstm",
        "--report",
        f"{report_dir}/bilstm_evaluation.json",
        "--epochs",
        str(epochs),
        "--train-stride",
        str(train_stride),
    ]
    lgbm_cmd = [
        sys.executable,
        "scripts/train_lgbm.py",
        "--data-dir",
        data_dir,
        "--model-dir",
        f"{data_dir}/lgbm",
        "--report",
        f"{report_dir}/lgbm_evaluation.json",
    ]

    steps = [("preprocess", prep_cmd), ("bilstm", bilstm_cmd), ("lightgbm", lgbm_cmd)]
    step_logs: dict[str, dict] = {}
    ok = True
    failed_step = None

    for name, cmd in steps:
        t0 = time.monotonic()
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        elapsed = round(time.monotonic() - t0, 2)
        step_logs[name] = {
            "returncode": res.returncode,
            "seconds": elapsed,
            "tail": (res.stderr or res.stdout).strip()[-400:],
        }
        if res.returncode != 0:
            ok = False
            failed_step = name
            break

    status = {
        "version": ver,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "state": "succeeded" if ok else "failed",
        "failed_step": failed_step,
        "sample_mode": sample,
        "steps": step_logs,
    }
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    tmp.replace(status_path)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Run one retraining cycle and exit")
    parser.add_argument("--interval-hours", type=float, default=24.0, help="Hours between scheduled runs")
    parser.add_argument("--sample", action="store_true", help="Use offline sample data")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-stride", type=int, default=12)
    parser.add_argument("--version", default=None)
    args = parser.parse_args()

    if args.interval_hours < 1.0:
        parser.error("--interval-hours must be >= 1.0")

    while True:
        result = run_retrain_once(
            sample=args.sample,
            epochs=args.epochs,
            train_stride=args.train_stride,
            version=args.version,
        )
        print(json.dumps(result, indent=2), flush=True)
        if args.once:
            if result["state"] != "succeeded":
                raise SystemExit(1)
            break
        time.sleep(args.interval_hours * 3600.0)


if __name__ == "__main__":
    main()
