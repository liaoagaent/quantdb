#!/usr/bin/env python3
"""Validate TDX / Tushare / EastMoney financial sources against official QuantDB.

Examples:
  # Validate TDX rebuild directory against official history
  python tools/ashare_daily/validate_fin_sources.py --source tdx \
      --src-root data/ashare_build/tdx_fin --datasets all

  # Validate Tushare local cache (recent 3 periods)
  python tools/ashare_daily/validate_fin_sources.py --source tushare \
      --datasets balance,income,cashflow,pershare_index,holder_num

  # Validate EastMoney F10 adapter on a sample
  python tools/ashare_daily/validate_fin_sources.py --source eastmoney \
      --symbols 000001.SZ,600519.SH,000002.SZ
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ashare_daily.eastmoney_fin import EastMoneyClient  # noqa: E402
from ashare_daily.fin_compare import (  # noqa: E402
    compare_against_quantdb,
    compare_frames,
    render_markdown,
    summarize_result,
)
from ashare_daily.fin_schema import (  # noqa: E402
    FIN_DATASETS,
    FIN_REL_DIRS,
)
from ashare_daily.tushare_fin import (  # noqa: E402
    DEFAULT_TUSHARE_DIR,
    load_trade_calendar,
    load_tushare_dataset,
)

log = logging.getLogger("validate_fin_sources")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", choices=["tdx", "tushare", "eastmoney"], required=True
    )
    parser.add_argument(
        "--datasets",
        default="all",
        help="comma list or all (financial 7 + dividend_factors)",
    )
    parser.add_argument("--src-root", default=None)
    parser.add_argument(
        "--quantdb-root", default=str(REPO_ROOT / "data" / "quantdb")
    )
    parser.add_argument("--tushare-root", default=str(DEFAULT_TUSHARE_DIR))
    parser.add_argument(
        "--symbols", default=None, help="comma list (eastmoney sample)"
    )
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--title", default=None)
    return parser.parse_args()


def _load_official_symbols(
    quantdb_root: Path, dataset: str, symbols: list[str]
) -> pd.DataFrame:
    base = quantdb_root / FIN_REL_DIRS[dataset]
    frames = []
    for sym in symbols:
        path = base / f"{sym}.parquet"
        if path.is_file():
            frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def validate_tdx(args, datasets: list[str]) -> dict[str, dict[str, Any]]:
    src_root = Path(args.src_root or REPO_ROOT / "data" / "ashare_build" / "tdx_fin")
    qroot = Path(args.quantdb_root)
    out: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        log.info("compare TDX %s ...", ds)
        res = compare_against_quantdb(src_root, qroot, ds)
        out[ds] = res
    return out


def validate_tushare(args, datasets: list[str]) -> dict[str, dict[str, Any]]:
    qroot = Path(args.quantdb_root)
    out: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        log.info("compare Tushare local %s ...", ds)
        src, stats = load_tushare_dataset(ds, root=args.tushare_root)
        ref = _load_all_official(qroot, ds, symbols=set(src["Symbol"].unique()))
        res = compare_frames(src, ref, ds)
        res["source_stats"] = stats
        out[ds] = res
    if "trading_calendar" in datasets:  # pragma: no cover
        pass
    return out


def _load_all_official(
    quantdb_root: Path, dataset: str, symbols: set[str] | None = None
) -> pd.DataFrame:
    base = quantdb_root / FIN_REL_DIRS[dataset]
    frames = []
    for path in sorted(base.glob("*.parquet")):
        if symbols is not None and path.stem.upper() not in symbols:
            continue
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def validate_eastmoney(args, datasets: list[str]) -> dict[str, dict[str, Any]]:
    qroot = Path(args.quantdb_root)
    symbols = [
        s.strip().upper()
        for s in (args.symbols or "000001.SZ,600519.SH,000002.SZ,300750.SZ,920000.BJ").split(",")
        if s.strip()
    ]
    client = EastMoneyClient()
    out: dict[str, dict[str, Any]] = {}
    statement_ds = [d for d in datasets if d in {"balance", "income", "cashflow"}]
    for ds in statement_ds:
        frames = []
        for sym in symbols:
            try:
                df = client.fetch_statement(sym, ds)
                if len(df):
                    frames.append(df)
            except Exception as exc:  # pragma: no cover - network
                log.warning("EastMoney %s %s failed: %s", ds, sym, exc)
        src = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        ref = _load_official_symbols(qroot, ds, symbols)
        out[ds] = compare_frames(src, ref, ds)
    if "pershare_index" in datasets:
        frames = []
        for sym in symbols:
            try:
                df = client.fetch_main_indicators(sym)
                if len(df):
                    frames.append(df)
            except Exception as exc:  # pragma: no cover
                log.warning("EastMoney indicators %s failed: %s", sym, exc)
        src = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        ref = _load_official_symbols(qroot, "pershare_index", symbols)
        out["pershare_index"] = compare_frames(src, ref, "pershare_index")
    if "holder_num" in datasets:
        frames = []
        for sym in symbols:
            try:
                df = client.fetch_holder_num(sym)
                if len(df):
                    frames.append(df)
            except Exception as exc:  # pragma: no cover
                log.warning("EastMoney holder %s failed: %s", sym, exc)
        src = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        ref = _load_official_symbols(qroot, "holder_num", symbols)
        out["holder_num"] = compare_frames(src, ref, "holder_num")
    if "capital" in datasets:
        frames = []
        for sym in symbols:
            try:
                df = client.fetch_equity_changes(sym)
                if len(df):
                    frames.append(df)
            except Exception as exc:  # pragma: no cover
                log.warning("EastMoney equity %s failed: %s", sym, exc)
        src = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        ref = _load_official_symbols(qroot, "capital", symbols)
        out["capital"] = compare_frames(src, ref, "capital")
    if "dividend_factors" in datasets:
        frames = []
        for sym in symbols:
            try:
                df = client.fetch_dividends(sym)
                if len(df):
                    frames.append(df)
            except Exception as exc:  # pragma: no cover
                log.warning("EastMoney dividend %s failed: %s", sym, exc)
        src = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        ref = _load_official_symbols(qroot, "dividend_factors", symbols)
        out["dividend_factors"] = compare_frames(src, ref, "dividend_factors")
    return out


def validate_trade_calendar(args) -> dict[str, Any]:
    src = load_trade_calendar(root=args.tushare_root)
    ref_path = (
        Path(args.quantdb_root)
        / "2_base_sector"
        / "trading_calendar"
        / "trading_days.parquet"
    )
    ref = pd.read_parquet(ref_path)
    a = set(src["TradingDate"].astype(str))
    b = set(ref["TradingDate"].astype(str))
    return {
        "dataset": "trading_calendar",
        "src_rows": len(a),
        "ref_rows": len(b),
        "missing_in_src": sorted(b - a)[:10],
        "extra_in_src": sorted(a - b)[:10],
        "exact_match": a == b,
    }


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
    if args.source == "tushare":
        datasets = [d for d in datasets if d != "trading_calendar"]
    if args.source == "tdx":
        results = validate_tdx(args, datasets)
    elif args.source == "tushare":
        results = validate_tushare(args, datasets)
    else:
        results = validate_eastmoney(args, datasets)
    calendar_result = None
    if args.source == "tushare":
        calendar_result = validate_trade_calendar(args)
    title = args.title or f"Financial source validation: {args.source}"
    metadata = {
        "source": args.source,
        "quantdb_root": str(args.quantdb_root),
    }
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"results": results, "trading_calendar": calendar_result}
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log.info("wrote %s", out_path)
    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md = render_markdown(results, title=title, metadata=metadata)
        if calendar_result:
            md += "\n## trading_calendar\n\n```json\n"
            md += json.dumps(calendar_result, ensure_ascii=False, indent=2)
            md += "\n```\n"
        md_path.write_text(md, encoding="utf-8")
        log.info("wrote %s", md_path)
    summaries = {ds: summarize_result(res) for ds, res in results.items()}
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    if calendar_result:
        print(json.dumps(calendar_result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
