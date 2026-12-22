#!/usr/bin/env python3
"""Build QuantDB-style financial parquet files from local TDX pro data.

Examples:
  python tools/ashare_daily/build_tdx_financial.py --datasets all
  python tools/ashare_daily/build_tdx_financial.py --datasets balance,income \
      --start 20260101 --end 20261231 --out-root temp/tdx_fin_check
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.fin_schema import FIN_DATASETS  # noqa: E402
from ashare_daily.tdx_dividend import (  # noqa: E402
    DEFAULT_GBBQ_PATH,
    build_dividend_factors,
)
from ashare_daily.tdx_fin import (  # noqa: E402
    DEFAULT_GPCW_DIR,
    build_tdx_dataset,
)

log = logging.getLogger("build_tdx_financial")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default="all",
        help=f"comma list or all ({','.join([*FIN_DATASETS, 'dividend_factors'])})",
    )
    parser.add_argument(
        "--out-root",
        default=str(REPO_ROOT / "data" / "ashare_build" / "tdx_fin"),
        help="output root holding 3_financial_data/<dataset>/*.parquet",
    )
    parser.add_argument("--gpcw-dir", default=str(DEFAULT_GPCW_DIR))
    parser.add_argument("--gbbq-path", default=str(DEFAULT_GBBQ_PATH))
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "quantdb"))
    parser.add_argument("--announcements", default=None)
    parser.add_argument(
        "--start",
        default=None,
        help="start date; financial tables default 20160101, dividends default all",
    )
    parser.add_argument("--end", default=None)
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument(
        "--write-quantdb",
        action="store_true",
        help="write directly into data/quantdb (overwrites official files!)",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    if args.datasets.strip().lower() == "all":
        datasets = [*FIN_DATASETS, "dividend_factors"]
    else:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    out_root = (
        REPO_ROOT / "data" / "quantdb"
        if args.write_quantdb
        else Path(args.out_root)
    )
    write = not args.no_write
    all_stats = []
    for dataset in datasets:
        if dataset == "dividend_factors":
            stats = build_dividend_factors(
                out_root,
                args.gbbq_path,
                args.data_dir,
                start_date=args.start,
                end_date=args.end,
                write=write,
            )
        else:
            stats = build_tdx_dataset(
                dataset,
                out_root,
                args.gpcw_dir,
                start_date=args.start or "20160101",
                end_date=args.end,
                announcements=args.announcements,
                write=write,
            )
        log.info("%s", json.dumps(stats, ensure_ascii=False))
        all_stats.append(stats)
    print(json.dumps(all_stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
