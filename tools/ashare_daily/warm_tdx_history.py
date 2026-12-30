"""Seed the daily TDX clock cache from complete, existing v2 sessions."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ashare_daily import tdx_only, tdx_static  # noqa: E402
from ashare_daily.common import data_dir, partition_path  # noqa: E402


def warm(root, raw, dest, day, workers):
    path = partition_path(root, "6_ml_datasets/l1_factors", day)
    universe = pd.read_parquet(path, columns=["symbol", "date", "volume"])
    active, inactive = tdx_only.inventory(raw, day, require_v2=True)
    tdx_only.check_universe(day, universe, active, inactive)
    frame = tdx_static.scan(raw, day, active, workers)
    if frame.symbol.tolist() != active:
        raise ValueError(f"{day}: incomplete TDX observations")
    from ashare_daily import tdx_history

    return tdx_history.save(dest, day, frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument(
        "--cache-root", type=Path, help="Daily raw root, defaults to --raw-root"
    )
    parser.add_argument("--data-dir", type=Path, default=data_dir())
    parser.add_argument("--days", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.days != sorted(set(args.days)):
        parser.error("Expected increasing dates and positive workers")
    for day in args.days:
        if len(day) != 8 or not day.isdigit():
            parser.error("Expected YYYYMMDD")
        datetime.strptime(day, "%Y%m%d")
    for day in args.days:
        dest = args.cache_root or args.raw_root
        path = warm(args.data_dir, args.raw_root, dest, day, args.workers)
        print(day, path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
