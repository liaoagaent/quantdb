#!/usr/bin/env python3
"""Self-update the non-daily (low-frequency / external-factor) datasets.

Covers the 15 datasets that are not produced by the everyday OHLCV/L1/L2
pipeline, plus the supporting ``etf_kline`` input used by ``etf_factors``:

* snapshots: ``instrument_detail``, ``sector_concept``, ``index_weights``,
  ``trading_calendar``
* financial panels (append new keys only, official history preserved):
  ``balance``, ``income``, ``cashflow``, ``pershare_index``, ``per_share``,
  ``capital``, ``holder_num``, ``dividend_factors``, ``etf_adjust_factors``
* external formula snapshots: ``factor_dictionary``, ``etf_factors``

Default mode is local-only (local TDX files, ``D:\\tushare-data`` caches and
local project caches).  Pass ``--online`` to refresh remote Tushare/EastMoney
sources explicitly; the token is read from the environment or ``.env`` and is
never printed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.common import data_dir  # noqa: E402
from ashare_daily.reference_update import (  # noqa: E402
    ALL_SELF_UPDATE_DATASETS,
    reference_issues,
    update_reference_datasets,
)
from ashare_daily.tdx_fin import DEFAULT_GPCW_DIR  # noqa: E402
from ashare_daily.tdx_local import DEFAULT_TDX_DIR  # noqa: E402
from ashare_daily.tushare_fin import DEFAULT_TUSHARE_DIR  # noqa: E402


def _latest_local_trade_date() -> str:
    base = REPO_ROOT / "data" / "quantdb" / "1_kline_data" / "daily_unadjusted"
    dates = sorted(
        p.name[3:] for p in base.glob("dt=*") if p.name[3:].isdigit()
    )
    if not dates:
        raise RuntimeError("no local daily_unadjusted trade date found")
    return dates[-1]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", default=None, help="target trade date YYYYMMDD")
    ap.add_argument(
        "--datasets",
        default="all",
        help=(
            "comma list or all: "
            + ",".join(ALL_SELF_UPDATE_DATASETS)
        ),
    )
    ap.add_argument("--data-root", default=str(data_dir()))
    ap.add_argument("--tdx-root", default=str(DEFAULT_TDX_DIR))
    ap.add_argument("--tushare-root", default=str(DEFAULT_TUSHARE_DIR))
    ap.add_argument("--gpcw-dir", default=str(DEFAULT_GPCW_DIR))
    ap.add_argument(
        "--online",
        action="store_true",
        help="refresh remote Tushare/EastMoney sources (default: local caches only)",
    )
    ap.add_argument("--refresh", action="store_true", help="force remote refresh")
    ap.add_argument("--no-write", action="store_true", help="dry-run: do not write")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache-size", type=int, default=16)
    ap.add_argument(
        "--force-factor-snapshots",
        action="store_true",
        help="rebuild factor_dictionary/etf_factors partitions even if present",
    )
    ap.add_argument("--out-json", default=None)
    return ap.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    if args.datasets.strip().lower() == "all":
        datasets = list(ALL_SELF_UPDATE_DATASETS)
    else:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in datasets if d not in ALL_SELF_UPDATE_DATASETS]
    if unknown:
        raise SystemExit(
            f"unknown dataset(s): {unknown}; allowed: {','.join(ALL_SELF_UPDATE_DATASETS)}"
        )
    date = args.date or _latest_local_trade_date()
    report = update_reference_datasets(
        Path(args.data_root),
        date,
        datasets=datasets,
        tdx_root=Path(args.tdx_root),
        tushare_root=Path(args.tushare_root),
        gpcw_dir=Path(args.gpcw_dir),
        online=args.online,
        refresh=args.refresh,
        write=not args.no_write,
        workers=args.workers,
        cache_size=args.cache_size,
        force_factor_snapshots=args.force_factor_snapshots,
    )
    report["issues"] = reference_issues(report["datasets"])
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
