#!/usr/bin/env python3
"""Build legacy reference datasets from local TDX/Tushare + Tushare Pro API.

Datasets:
- ``instrument_detail`` (single snapshot: Tushare bak_daily/daily_basic + TDX local)
- ``sector_concept`` (TDX local tdxhy/tdxzs/infoharbor blocks + Tushare area)
- ``index_weights`` (Tushare Pro index_weight monthly snapshot)
- ``etf_adjust_factors`` (TDX local ETF day files + gbbq events + EastMoney F10)
- ``factor_dictionary`` (571-col V5 factor snapshot; l1_l2 base + NumPy formula engine)
- ``etf_factors`` (288-col ETF factor snapshot; adjusted ETF panel + formula engine)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.etf_adjust import build_etf_adjust_factors  # noqa: E402
from ashare_daily.etf_factors import build_etf_factor_snapshot  # noqa: E402
from ashare_daily.factor_dictionary import build_factor_dictionary_snapshot  # noqa: E402
from ashare_daily.index_weights import build_index_weights  # noqa: E402
from ashare_daily.instrument_detail import (  # noqa: E402
    DEFAULT_TUSHARE_DIR,
    build_instrument_detail,
)
from ashare_daily.sector_concept import build_sector_concept  # noqa: E402
from ashare_daily.tdx_local import DEFAULT_TDX_DIR  # noqa: E402
from ashare_daily.tushare_api import TushareApiClient  # noqa: E402

log = logging.getLogger("build_reference_datasets")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default="all",
        help="comma list: instrument_detail,sector_concept,index_weights,etf_adjust_factors,factor_dictionary,etf_factors",
    )
    parser.add_argument(
        "--out-root",
        default=str(REPO_ROOT / "data" / "ashare_build" / "reference"),
    )
    parser.add_argument("--trade-date", default=None, help="snapshot date; default latest local daily date")
    parser.add_argument(
        "--index-date",
        default=None,
        help="optional index_weight snapshot date (e.g. 20260731); default latest",
    )
    parser.add_argument("--tdx-root", default=str(DEFAULT_TDX_DIR))
    parser.add_argument("--tushare-root", default=str(DEFAULT_TUSHARE_DIR))
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--write-quantdb", action="store_true")
    parser.add_argument(
        "--em-online",
        action="store_true",
        help="fetch missing ETF dividend events from EastMoney public API (rate-limited); "
        "default uses local EastMoney cache only",
    )
    parser.add_argument(
        "--adj-root",
        default="",
        help="optional etf_adjust_factors directory for etf_factors build",
    )
    parser.add_argument("--factor-workers", type=int, default=8)
    parser.add_argument("--factor-cache-size", type=int, default=16)
    return parser.parse_args()


def _latest_local_trade_date() -> str:
    base = REPO_ROOT / "data" / "quantdb" / "1_kline_data" / "daily_unadjusted"
    dates = sorted(
        p.name[3:] for p in base.glob("dt=*") if p.name[3:].isdigit()
    )
    if not dates:
        raise RuntimeError("no local daily_unadjusted trade date found")
    return dates[-1]


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    if args.datasets.strip().lower() == "all":
        datasets = [
            "instrument_detail",
            "sector_concept",
            "index_weights",
            "etf_adjust_factors",
            "factor_dictionary",
            "etf_factors",
        ]
    else:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    out_root = (
        REPO_ROOT / "data" / "quantdb"
        if args.write_quantdb
        else Path(args.out_root)
    )
    trade_date = args.trade_date or _latest_local_trade_date()
    write = not args.no_write
    results: list[dict] = []
    client = TushareApiClient()
    if "instrument_detail" in datasets:
        stats = build_instrument_detail(
            out_root,
            trade_date,
            tdx_root=args.tdx_root,
            tushare_root=args.tushare_root,
            client=client,
            refresh=args.refresh,
            write=write,
        )
        log.info("%s", json.dumps(stats, ensure_ascii=False))
        results.append(stats)
    if "sector_concept" in datasets:
        try:
            bak = client.bak_daily(trade_date, refresh=args.refresh)
            area_map = {
                str(code).upper(): str(area).strip()
                for code, area in zip(bak["ts_code"], bak["area"], strict=True)
                if pd.notna(area) and str(area).strip()
            }
        except Exception as exc:  # pragma: no cover
            log.warning("bak_daily area unavailable: %s", exc)
            area_map = None
        stats = build_sector_concept(
            out_root,
            tdx_root=args.tdx_root,
            tushare_root=args.tushare_root,
            area_map=area_map,
            write=write,
        )
        log.info("%s", json.dumps(stats, ensure_ascii=False))
        results.append(stats)
    if "index_weights" in datasets:
        stats = build_index_weights(
            out_root,
            trade_date=args.index_date,
            client=client,
            refresh=args.refresh,
            write=write,
        )
        log.info("%s", json.dumps(stats, ensure_ascii=False))
        results.append({"dataset": "index_weights", "indices": stats})
    if "etf_adjust_factors" in datasets:
        stats = build_etf_adjust_factors(
            out_root,
            end_date=trade_date,
            tdx_root=args.tdx_root,
            tushare_root=args.tushare_root,
            write=write,
            em_offline=not args.em_online,
            official_root=REPO_ROOT
            / "data"
            / "quantdb"
            / "3_financial_data"
            / "etf_adjust_factors",
        )
        log.info("%s", json.dumps(stats, ensure_ascii=False))
        results.append(stats)
    if "factor_dictionary" in datasets:
        stats = build_factor_dictionary_snapshot(
            trade_date,
            out_root=out_root / "6_ml_datasets",
            workers=args.factor_workers,
            cache_size=args.factor_cache_size,
            write=write,
        )
        log.info("%s", json.dumps(stats, ensure_ascii=False))
        results.append(stats)
    if "etf_factors" in datasets:
        if args.adj_root:
            adj_root = Path(args.adj_root)
        else:
            candidate = out_root / "3_financial_data" / "etf_adjust_factors"
            adj_root = candidate if candidate.is_dir() else None
        stats = build_etf_factor_snapshot(
            trade_date,
            out_root=out_root,
            adj_root=adj_root,
            cache_size=args.factor_cache_size * 2,
            write=write,
        )
        log.info("%s", json.dumps(stats, ensure_ascii=False))
        results.append(stats)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
