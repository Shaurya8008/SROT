"""Prepare the Kaggle CPCB hourly export for the pipeline.

Downloads ``yug201/delhi-air-quality-cpcb-hourly-2010-2026`` via kagglehub and
links the requested year folders into ``data/raw/cpcb/<year>/site_*.csv`` so
``src.data.pipeline`` can read them. Hardlinks are used when possible (no extra
disk); ``--copy`` forces a real copy.

Usage
-----
    python scripts/prepare_cpcb.py --years 2019-2026
    python scripts/prepare_cpcb.py --years 2025 --copy
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config, resolve

DATASET = "yug201/delhi-air-quality-cpcb-hourly-2010-2026"


def parse_years(spec: str) -> list[int]:
    """Parse ``2019-2026`` or ``2025,2026`` into a sorted list of years."""
    years: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            years.extend(range(lo, hi + 1))
        elif part:
            years.append(int(part))
    return sorted(set(years))


def download() -> Path:
    """Download (or reuse the cached copy of) the Kaggle dataset."""
    import kagglehub

    return Path(kagglehub.dataset_download(DATASET))


def link_years(source: Path, dest: Path, years: list[int], copy: bool = False) -> dict[int, int]:
    """Link/copy ``source/<year>/*.csv`` into ``dest/<year>/``; return counts."""
    counts: dict[int, int] = {}
    for year in years:
        src_dir = source / str(year)
        if not src_dir.is_dir():
            print(f"  {year}: not in dataset, skipped")
            continue
        out_dir = dest / str(year)
        out_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(src_dir.glob("*.csv")):
            target = out_dir / f.name
            if target.exists():
                n += 1
                continue
            if copy:
                shutil.copy2(f, target)
            else:
                try:
                    os.link(f, target)
                except OSError:
                    shutil.copy2(f, target)
            n += 1
        counts[year] = n
        print(f"  {year}: {n} station files")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare the Kaggle CPCB export")
    ap.add_argument("--years", default="2019-2026", help="e.g. 2019-2026 or 2025,2026")
    ap.add_argument("--dest", default=None, help="destination (default: config stations.cpcb_dir)")
    ap.add_argument("--copy", action="store_true", help="copy files instead of hardlinking")
    args = ap.parse_args()

    years = parse_years(args.years)
    cfg = load_config()
    dest = Path(args.dest) if args.dest else resolve(cfg["stations"]["cpcb_dir"])
    dest.mkdir(parents=True, exist_ok=True)

    print(f"dataset: {DATASET}")
    source = download()
    print(f"source:  {source}")
    counts = link_years(source, dest, years, copy=args.copy)
    total = sum(counts.values())
    print(f"ready:   {total} files across {len(counts)} year(s) -> {dest}")


if __name__ == "__main__":
    main()
