"""Ingestion smoke run: stations + fires + ward x hour grid -> data/processed/."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pipeline import run_ingest, save_ingest
from src.utils.config import load_config, resolve


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the SROT ingestion pipeline")
    ap.add_argument("--sample", action="store_true", help="use offline synthetic data")
    ap.add_argument("--days", type=int, default=None,
                    help="limit the run to N days from --start (default: config period)")
    ap.add_argument("--start", default=None, help="override period start (ISO date)")
    ap.add_argument("--end", default=None, help="override period end (ISO date)")
    ap.add_argument("--live-aqi", action="store_true",
                    help="also fetch the Delhi AQI portal snapshot (keyless)")
    ap.add_argument("--at", default=None, help="snapshot instant for --live-aqi (default: now)")
    args = ap.parse_args()

    cfg = load_config()
    period = dict(cfg["period"])
    if args.start:
        period["start"] = args.start
    if args.end:
        period["end"] = args.end
    elif args.days:
        import pandas as pd

        start = pd.Timestamp(period["start"])
        period["end"] = str(start + pd.Timedelta(days=args.days) - pd.Timedelta(hours=1))
    cfg = {**cfg, "period": period}

    outputs = run_ingest(cfg, use_sample=args.sample, include_live_aqi=args.live_aqi, at=args.at)
    proc = resolve(cfg["paths"]["processed"])
    save_ingest(outputs, proc)
    for name, df in outputs.items():
        print(f"{name:10s} {len(df):>8,} rows  {len(df.columns):>2} cols")
    print("wrote ->", proc)


if __name__ == "__main__":
    main()
